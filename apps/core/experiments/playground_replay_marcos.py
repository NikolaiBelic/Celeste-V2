"""Reproduce the original Marcos conversation through Celeste's real runtime.

Run from apps/core. Writes only to experiments/results, never to DEV/PROD.
The original export is read-only. Uses local Ollama and a fresh test database.
"""
import argparse
import asyncio
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4

CORE = Path(__file__).resolve().parents[1]
EXPECTED_CASES = 30


def read_export(path):
    content = path.read_text(encoding="utf-8-sig")
    decoder = json.JSONDecoder()
    records = [
        decoder.raw_decode(content, match.end())[0]
        for match in re.finditer(r"(?m)^COMPLETE EVENT RECORD\n\n(?=\{)", content)
    ]
    footer = re.search(
        r"Events exported: (\d+)\nIntegrity issues: (\d+)\s*$", content
    )
    if not footer or int(footer[1]) != len(records) or int(footer[2]) != 0:
        raise ValueError(f"Export incomplete or corrupt: {path}")
    if len({r["user_id"] for r in records}) != 1:
        raise ValueError("Expected a single user in the trace")
    return records


def collect_cases(records):
    contexts = {}
    decisions = {}
    for record in records:
        payload = record["payload"]
        if record["event"] in ("learning.context", "learning.completed"):
            target = contexts if record["event"] == "learning.context" else decisions
            message_id = payload["message_id"]
            if message_id in target:
                raise ValueError(f"Duplicate learning event: {message_id}")
            target[message_id] = payload

    if len(contexts) != EXPECTED_CASES or contexts.keys() != decisions.keys():
        raise ValueError("Expected the original 30 completed learning cases")

    cases = []
    for message_id, context in sorted(contexts.items()):
        source = context["source"]
        if source["id"] != message_id or source["role"] != "user":
            raise ValueError("Invalid source message")
        cases.append({
            "original_message_id": message_id,
            "message": source["content"],
            "previous_outcome": decisions[message_id]["outcome"],
        })
    return cases


def original_config(records):
    from celeste.config.inference import OllamaInferenceConfig

    def request_for(purpose):
        requests = [
            r["payload"] for r in records
            if r["event"] == "llm.request" and r["payload"].get("purpose") == purpose
        ]
        if len(requests) != EXPECTED_CASES:
            raise ValueError(f"Unexpected count for {purpose}")
        def parameters(p):
            return {k: p[k] for k in (
                "provider", "model", "think", "options", "keep_alive"
            )}
        first = parameters(requests[0])
        if any(parameters(p) != first for p in requests):
            raise ValueError(f"Configuration changed during {purpose}")
        if first["provider"] != "ollama":
            raise ValueError("Only local Ollama is allowed")
        return first

    conversation = request_for("conversation")
    learning = request_for("semantic_learning")
    planning = request_for("query_planning")
    if planning != conversation:
        raise ValueError("Query-planning settings do not match conversation")
    if any(conversation[k] != learning[k] for k in (
        "model", "think", "keep_alive"
    )) or conversation["options"]["num_ctx"] != learning["options"]["num_ctx"]:
        raise ValueError("Unexpected difference between inference providers")
    if set(conversation["options"]) != {"temperature", "num_ctx"}:
        raise ValueError("Unsupported conversation options")
    if set(learning["options"]) != {"temperature", "num_ctx", "num_predict"}:
        raise ValueError("Unsupported learning options")
    if conversation["model"] != "gemma4:12b":
        raise ValueError("This benchmark expects gemma4:12b")
    return OllamaInferenceConfig(
        model=conversation["model"],
        host="http://localhost:11434",
        think=conversation["think"],
        keep_alive=conversation["keep_alive"],
        num_ctx=conversation["options"]["num_ctx"],
        conversation_temperature=conversation["options"]["temperature"],
        learning_temperature=learning["options"]["temperature"],
        learning_num_predict=learning["options"]["num_predict"],
    )


async def replay(cases, config, output, *, user_name="Marcos"):
    from dataclasses import asdict
    from celeste.application.runtime import create_runtime
    from celeste.config.settings import Settings
    from celeste.diagnostics.export import TraceExporter
    from celeste.diagnostics.reader import TraceReader
    from celeste.embeddings.ollama import OllamaEmbeddingProvider
    from celeste.providers import create_provider

    settings = Settings(
        environment="dev", data_dir=output / "data",
        trace_enabled=True, inference=config,
    )
    shared = {
        "model": config.model, "host": config.host, "think": config.think,
        "num_ctx": config.num_ctx, "keep_alive": config.keep_alive,
        "local_transport": True,
    }
    conversation = create_provider(
        "ollama", temperature=config.conversation_temperature, **shared
    )
    learning = create_provider(
        "ollama", temperature=config.learning_temperature,
        num_predict=config.learning_num_predict, **shared
    )
    embeddings = OllamaEmbeddingProvider(model="bge-m3", host=config.host)
    runtime = create_runtime(settings, conversation, embeddings, learning)
    user = await runtime.register_initial_admin(user_name)
    turns = []
    error = None
    try:
        await runtime.select_user(user.id)
        for i, case in enumerate(cases, 1):
            print(f"[{i}/{len(cases)}] {user_name}: {case['message']}", flush=True)
            answer = await runtime.respond(
                case["message"], expected_user_id=user.id
            )
            turns.append({**case, "answer": answer})
            print(f"  Celeste: {answer}", flush=True)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        print(f"Run interrupted: {error}", flush=True)
    finally:
        # The real runtime waits for pending semantic learning on close.
        await runtime.close()
        await conversation.close()
        await learning.close()

    reader = TraceReader(settings.trace_dir)
    export = TraceExporter(reader).export(user.id)
    records = read_export(export.path)
    learned_by_turn = {}
    for record in records:
        if record["event"] in ("learning.completed", "learning.failed", "learning.cancelled"):
            learned_by_turn[record["turn_id"]] = {
                "event": record["event"], **record["payload"]
            }
    extraction = {
        r["turn_id"]: r["payload"]
        for r in records if r["event"] == "learning.extraction.decision"
    }
    conversation_metrics = {
        record["turn_id"]: record["payload"].get("metrics")
        for record in records
        if record["event"] == "llm.response"
        and record["payload"].get("purpose") == "conversation"
    }
    context_by_turn = {}
    for record in records:
        payload = record["payload"]
        event = record["event"]
        if event == "retrieval.context.final":
            context_by_turn.setdefault(record["turn_id"], {}).update({
                "recent_ids": payload["recent_ids"],
                "episodic_ids": [m["message_id"] for m in payload["results"]],
                "deduplicated_evidence_ids": payload.get("deduplicated_evidence_ids", []),
                "discarded_non_user_ids": payload.get("discarded_non_user_ids", []),
            })
        elif event == "retrieval.context.selected":
            context_by_turn.setdefault(record["turn_id"], {})["neighbor_limit"] = payload["context_limit"]
        elif event == "retrieval.semantic.completed":
            context_by_turn.setdefault(record["turn_id"], {})["semantic_ids"] = [
                o["observation_id"] for o in payload["observations"]
            ]
    turn_records = [r for r in records if r["event"] == "turn.started"]
    for turn, record in zip(turns, turn_records, strict=False):
        result = learned_by_turn.get(record["turn_id"], {})
        decision = extraction.get(record["turn_id"], {})
        turn["new_outcome"] = result.get("outcome", result.get("event", "MISSING"))
        turn["observation"] = decision.get("observation")
        turn["extraction_reason"] = decision.get("reason")
        turn["conversation_metrics"] = conversation_metrics.get(record["turn_id"])
        turn["context"] = context_by_turn.get(record["turn_id"], {})

    summary = {
        "user_id": user.id, "inference": asdict(config), "embedding_model": "bge-m3",
        "expected_turns": len(cases), "completed_turns": len(turns),
        "previous_counts": dict(Counter(c["previous_outcome"] for c in cases)),
        "new_counts": dict(Counter(t["new_outcome"] for t in turns)),
        "trace_integrity_issues": export.issue_count, "error": error, "turns": turns,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # Convenient copy at the top level; full logs remain in the isolated run.
    (output / "cognitive.txt").write_bytes(export.path.read_bytes())
    print("\nResults:", output)
    print("Previous:", summary["previous_counts"])
    print("New:", summary["new_counts"])
    print("Summary:", output / "summary.json")
    print("Trace:", output / "cognitive.txt")
    if error or len(turns) != len(cases) or export.issue_count:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    records = read_export(args.trace)
    cases = collect_cases(records)
    config = original_config(records)
    print(f"Loaded {len(cases)} messages from {args.trace}")
    print("Original inference configuration:", config)
    if args.dry_run:
        for i, case in enumerate(cases, 1):
            print(f"[{i}] {case['message']}")
        return
    run_name = f"marcos_replay_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    output = CORE / "experiments" / "results" / run_name
    output.mkdir(parents=True, exist_ok=False)
    print("Isolated run:", output, flush=True)
    asyncio.run(replay(cases, config, output))


if __name__ == "__main__":
    main()
