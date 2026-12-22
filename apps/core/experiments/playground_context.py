"""Replay model generation with four context policies. Does not learn or write memory.
Run from apps/core: uv run python experiments/playground_context.py
"""
import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path
from statistics import mean
from urllib.request import build_opener, ProxyHandler, Request

CORE = Path(__file__).resolve().parents[1]
RESULTS = CORE / "experiments" / "results"
# The ten long-term recall questions plus five turns sensitive to dialogue context.
SELECTED = {5, 21, 23, 25, 35, *range(41, 60, 2)}
VARIANTS = {
    "A_original": (False, 10, 20),
    "B_dedup": (True, 10, 20),
    "C_neighbors4": (True, 4, 20),
    "D_neighbors4_recent12": (True, 4, 12),
}
OPENER = build_opener(ProxyHandler({}))


def read_export(path):
    text = path.read_text(encoding="utf-8-sig")
    decoder = json.JSONDecoder()
    records = [
        decoder.raw_decode(text, match.end())[0]
        for match in re.finditer(r"(?m)^COMPLETE EVENT RECORD\n\n(?=\{)", text)
    ]
    footer = re.search(r"Events exported: (\d+)\nIntegrity issues: (\d+)\s*$", text)
    if not footer or int(footer[1]) != len(records) or int(footer[2]) != 0:
        raise ValueError("Invalid or incomplete trace export")
    if len({r["user_id"] for r in records}) != 1:
        raise ValueError("Expected one user")
    return records


def collect_cases(records):
    turns = {}
    for record in records:
        turns.setdefault(record["turn_id"], []).append(record)

    cases = []
    for events in turns.values():
        def event(name, *, purpose=None, optional=False):
            matches = [
                e["payload"] for e in events if e["event"] == name
                and (purpose is None or e["payload"].get("purpose") == purpose)
            ]
            if not matches and optional:
                return None
            if len(matches) != 1:
                raise ValueError(f"Expected one {name} event, got {len(matches)}")
            return matches[0]

        source = event("learning.context")["source"]
        mid = source["id"]
        if mid not in SELECTED:
            continue

        request = event("llm.request", purpose="conversation")
        response = event("llm.response", purpose="conversation")
        if request["provider"] != "ollama" or request["model"] != "gemma4:12b":
            raise ValueError("Only the local Gemma Marcos run is supported")
        if request["options"].get("num_ctx") != 8192:
            raise ValueError("Expected the original 8192-token context setting")
        case = {
            "id": mid,
            "query": source["content"],
            "request": request,
            "original_answer": response["content"],
            "original_prompt_tokens": response["metrics"]["prompt_tokens"],
            "recent": event("context.recent")["messages"],
            "semantic": event("retrieval.semantic.completed")["observations"],
            "selection": event("retrieval.context.selected", optional=True),
            "episodic_final": (event("retrieval.context.final", optional=True) or {}).get("results", []),
        }
        cases.append(case)

    if {c["id"] for c in cases} != SELECTED or len(cases) != len(SELECTED):
        raise ValueError("The expected Marcos test turns were not found")
    return sorted(cases, key=lambda c: c["id"])


def source_key(message, id_field):
    return (
        message[id_field], message["role"], message["content"], message["created_at"]
    )


def render(case, policy):
    dedup, neighbors, recent_limit = policy
    recent = case["recent"][-recent_limit:]
    recent_ids = {m["id"] for m in recent}
    observations = case["semantic"]
    original = case["request"]["messages"]
    selection = case["selection"]
    if selection is None:
        episodic = []
    else:
        primary = [m for m in selection["results"] if m.get("is_primary", True)]
        context = [c["message"] for c in selection["ranked_candidates"][:neighbors]]
        episodic = sorted(primary + context, key=lambda m: m["message_id"])
        episodic = [m for m in episodic if m["message_id"] not in recent_ids]

    # Reuse the exact original headers. When a system block was absent in the
    # recorded prompt but becomes necessary with a shorter history, use the
    # corresponding header observed on another turn (set by collect_headers).
    epi_header = case["epi_header"]
    sem_header = case["sem_header"]
    removed = []
    if dedup:
        evidence = {
            source_key(e, "id")
            for observation in observations
            for e in observation["evidence"]
        }
        kept = []
        for m in episodic:
            # Only remove exact duplicates, with the original evidence retained
            # in full. Matching ID alone is insufficient.
            if source_key(m, "message_id") in evidence:
                removed.append(m["message_id"])
            else:
                kept.append(m)
        episodic = kept

    messages = []
    if episodic:
        context = "\n".join(
            f"[Mensaje {m['message_id']} | {m['created_at']}] {m['role']}: {m['content']}"
            for m in episodic
        )
        messages.append({"role": "system", "content": epi_header + context})
    if observations:
        knowledge = [
            {"observation_id": o["observation_id"], "learned_at": o["created_at"],
             "content": o["content"], "evidence": o["evidence"]}
            for o in observations
        ]
        if dedup:
            # Preserve JSON values exactly; omit only formatting whitespace.
            body = json.dumps(knowledge, ensure_ascii=False, separators=(",", ":"))
        else:
            body = json.dumps(knowledge, ensure_ascii=False, indent=2)
        messages.append({"role": "system", "content": sem_header + body})
    messages.extend({"role": m["role"], "content": m["content"]} for m in recent)
    messages.append({"role": "user", "content": case["query"]})
    if not dedup and neighbors == 10 and recent_limit == 20 and messages != original:
        raise ValueError(f"Baseline prompt mismatch in turn {case['id']}")
    return messages, {"deduplicated_episodic_ids": removed,
                      "episodic_ids": [m["message_id"] for m in episodic],
                      "recent_ids": [m["id"] for m in recent],
                      "semantic_ids": [o["observation_id"] for o in observations]}


def collect_headers(cases):
    headers = {}
    for c in cases:
        for message in c["request"]["messages"]:
            if message["role"] != "system":
                continue
            for marker, key in [("\n\nRecuerdos:\n", "epi_header"),
                                ("\n\nMemoria semántica:\n", "sem_header")]:
                if marker in message["content"]:
                    header = message["content"].split(marker, 1)[0] + marker
                    if key in headers and headers[key] != header:
                        raise ValueError("Inconsistent system prompt headers")
                    headers[key] = header
    if set(headers) != {"epi_header", "sem_header"}:
        raise ValueError("Expected both memory headers")
    for c in cases:
        c.update(headers)


def call_llm(case, messages):
    recorded = case["request"]
    options = dict(recorded["options"])
    # All variants use the same deterministic-ish sampling for comparison.
    # This is deliberately not the original conversational temperature (0.7).
    options["temperature"] = 0.0
    payload = {
        "model": recorded["model"],
        "messages": messages,
        "options": options,
        "think": recorded["think"],
        "keep_alive": recorded["keep_alive"],
        "stream": False,
    }
    start = time.perf_counter()
    request = Request("http://localhost:11434/api/chat",
                      data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                      headers={"Content-Type": "application/json"}, method="POST")
    with OPENER.open(request, timeout=300) as response:
        result = json.load(response)
    if result.get("done_reason") == "length" or not result.get("message", {}).get("content", "").strip():
        raise ValueError("Empty or truncated model response")
    return {
        "answer": result["message"]["content"],
        "prompt_tokens": result.get("prompt_eval_count"),
        "generated_tokens": result.get("eval_count"),
        "prompt_ms": result.get("prompt_eval_duration", 0) / 1e6,
        "elapsed_ms": (time.perf_counter() - start) * 1000,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    trace = args.trace
    if trace is None:
        paths = sorted(RESULTS.glob("marcos_replay_*/cognitive.txt"),
                       key=lambda p:p.stat().st_mtime)
        if not paths:
            parser.error("No Marcos trace found. Use --trace.")
        trace = paths[-1]
    records = read_export(trace)
    # Phase 3 must use a replay that already has the Phase 2 retrieval policy.
    if not any(r["event"] == "retrieval.hybrid.started" and
               r["payload"].get("vector_weight") == 2.0 for r in records):
        raise ValueError("Trace is not from the Phase 2 retrieval implementation")
    cases = collect_cases(records)
    collect_headers(cases)
    rendered = {c["id"]: {name: render(c, policy) for name, policy in VARIANTS.items()}
                for c in cases}
    print(f"Trace: {trace}\nCases: {len(cases)}; planned calls: {len(cases)*len(VARIANTS)}")
    if args.dry_run:
        for name in VARIANTS:
            total = sum(sum(len(m["content"]) for m in rendered[c["id"]][name][0]) for c in cases)
            print(name, "total content characters:", total)
        return
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / f"context_comparison_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    document = {"trace":str(trace),"temperature":0.0,"variants":VARIANTS,"cases":[],"metrics":{}}
    def save():
        for name in VARIANTS:
            rows = [c["results"][name] for c in document["cases"] if name in c["results"]]
            tokens = [r["prompt_tokens"] for r in rows if isinstance(r["prompt_tokens"], int)]
            document["metrics"][name] = {
                "completed": len(rows),
                "mean_prompt_tokens": mean(tokens) if tokens else None,
                "mean_elapsed_ms": mean(r["elapsed_ms"] for r in rows) if rows else None,
                "mean_prompt_ms": mean(r["prompt_ms"] for r in rows) if rows else None,
            }
        output.write_text(json.dumps(document,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Output:",output,flush=True)
    for i, case in enumerate(cases, 1):
        row = {"id":case["id"],"query":case["query"],
               "recorded_answer":case["original_answer"],
               "recorded_prompt_tokens":case["original_prompt_tokens"],"results":{}}
        document["cases"].append(row)
        print(f"[{i}/{len(cases)}] M{case['id']}: {case['query']}",flush=True)
        for name in VARIANTS:
            messages, selection = rendered[case["id"]][name]
            row["results"][name] = {**selection, **call_llm(case,messages)}
            save()
            print(f"  {name}: {row['results'][name]['prompt_tokens']} tokens",flush=True)
    print("Saved:",output)

if __name__ == "__main__":
    main()
