"""Replay recorded semantic-learning calls against local Ollama only.

Read cognitive.txt exported by Celeste. Never import or write memory stores.
Results contain private user messages; keep them out of version control.
"""
import argparse
import copy
import http.client
import json
from pathlib import Path
import re
import time

MARKER = "\n\nCONTEXTO ANTERIOR:\n"
INSTRUCTIONS = """Extrae únicamente información personal útil que el MENSAJE NUEVO comunica, confirma explícitamente, corrige o modifica.
Determina primero si el usuario está aportando información o solo solicitando una respuesta. Una consulta sobre sus propios recuerdos no comunica nuevamente los hechos solicitados. No deduzcas un hecho a partir de una pregunta, ni guardes la pregunta o la ausencia de información como recuerdo.
Una pregunta puede contener información personal nueva; conserva solo lo que el usuario realmente afirma o comunica, no aquello que pregunta. Por ejemplo: «¿Recuerdas mi profesión?» no aporta conocimiento; «¿Sabías que he cambiado de trabajo?» sí comunica un cambio, aunque falten detalles.
Usa el contexto anterior exclusivamente para interpretar referencias, respuestas breves, ironía y correcciones del MENSAJE NUEVO. No vuelvas a extraer información del contexto por sí sola. Las afirmaciones del asistente no son hechos del usuario salvo confirmación explícita. Si una referencia no se puede resolver, no inventes su significado.
Conserva preferencias duraderas, circunstancias personales relevantes, experiencias, objetivos e intenciones significativas. Omite preguntas de cultura general, saludos, agradecimientos y detalles cotidianos pasajeros sin utilidad futura aparente. Conserva negaciones, incertidumbre, condiciones, atribuciones y cambios temporales. No inventes causas, motivaciones ni conclusiones.
Redacta en tercera persona, en español, de forma breve y fiel. No respondas a la pregunta. No clasifiques ni compares registros de memoria."""
TEXT_FORMAT = "\nDevuelve únicamente la nota en lenguaje natural o exactamente NADA cuando no exista información útil nueva."
JSON_FORMAT = '\nDevuelve únicamente un objeto JSON con la propiedad "observation": una nota en lenguaje natural o null cuando no exista información útil nueva. No incluyas explicaciones.'
SCHEMA = {
    "type": "object",
    "properties": {"observation": {"type": ["string", "null"]}},
    "required": ["observation"],
    "additionalProperties": False,
}


def read_cases(path):
    content = path.read_text(encoding="utf-8-sig")
    decoder = json.JSONDecoder()
    records = []
    for match in re.finditer(r"(?m)^COMPLETE EVENT RECORD\n\n(?=\{)", content):
        record, _ = decoder.raw_decode(content, match.end())
        records.append(record)
    footer = re.search(r"Events exported: (\d+)\nIntegrity issues: (\d+)\s*$", content)
    if not footer or int(footer[1]) != len(records) or int(footer[2]) != 0:
        raise ValueError("Incomplete export or trace integrity issues")
    if len({r["user_id"] for r in records}) != 1:
        raise ValueError("Expected traces for exactly one user")

    def turn_key(r):
        return r["run_id"], r["turn_id"]

    def unique_index(items, key):
        result = {}
        for r in items:
            k = key(r)
            if k in result:
                raise ValueError(f"Ambiguous trace key: {k}")
            result[k] = r["payload"]
        return result

    contexts = unique_index(
        (r for r in records if r["event"] == "learning.context"), turn_key
    )
    outputs = unique_index(
        (r for r in records if r["event"] == "learning.extraction.response"), turn_key
    )
    requests = [
        r for r in records if r["event"] == "llm.request"
        and r["payload"].get("purpose") == "semantic_learning"
    ]
    if not requests or len(requests) != len(contexts) or len(requests) != len(outputs):
        raise ValueError("Expected one completed learning inference per turn")
    cases = []
    for r in requests:
        key = turn_key(r)
        p, context, original = r["payload"], contexts[key], outputs[key]
        messages = p["messages"]
        if p["provider"] != "ollama" or len(messages) != 1 or messages[0]["role"] != "user":
            raise ValueError("Unsupported recorded learning request")
        if messages[0]["content"].count(MARKER) != 1:
            raise ValueError("Unexpected learning prompt structure")
        if context["message_id"] != original["message_id"]:
            raise ValueError("Mismatched learning source")
        request = {k: copy.deepcopy(p[k]) for k in ("model", "messages", "options", "think", "keep_alive") if k in p}
        request["stream"] = False
        cases.append({
            "message_id": context["message_id"],
            "message": context["source"]["content"],
            "original": original["raw"],
            "request": request,
        })
    return sorted(cases, key=lambda case: case["message_id"])


def variant_request(case, variant):
    request = copy.deepcopy(case["request"])
    if variant != "A":
        original = request["messages"][0]["content"]
        _, context = original.split(MARKER, 1)
        request["messages"][0]["content"] = INSTRUCTIONS + (TEXT_FORMAT if variant == "B" else JSON_FORMAT) + MARKER + context
    if variant == "C":
        request["format"] = SCHEMA
    return request


def parse_output(raw, variant):
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Empty or invalid response")
    if variant == "C":
        obj = json.loads(raw)
        if not isinstance(obj, dict) or set(obj) != {"observation"}:
            raise ValueError("Unexpected JSON structure")
        value = obj["observation"]
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Invalid observation")
        return value.strip()
    raw = raw.strip()
    if raw.upper().rstrip(".") == "NADA":
        return None
    if len(raw.splitlines()) > 1 and raw.splitlines()[0].strip().upper().rstrip(".") == "NADA":
        raise ValueError("Conflicting response")
    return raw


def run_variant(case, variant):
    request = variant_request(case, variant)
    start = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=180)
    raw = None
    try:
        conn.request("POST", "/api/chat", body=json.dumps(request, ensure_ascii=False).encode(), headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            raise RuntimeError(f"Ollama HTTP {response.status}: {data.decode(errors='replace')[:500]}")
        payload = json.loads(data)
        raw = payload.get("message", {}).get("content")
        if payload.get("done_reason") == "length":
            raise ValueError("Response truncated")
        observation = parse_output(raw, variant)
        return {
            "status": "SKIP" if observation is None else "LEARN",
            "raw": raw, "observation": observation,
            "elapsed_ms": round((time.perf_counter() - start) * 1000),
            "prompt_tokens": payload.get("prompt_eval_count"),
            "output_tokens": payload.get("eval_count"),
        }
    except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
        return {"status": "ERROR", "raw": raw, "error": str(exc), "elapsed_ms": round((time.perf_counter() - start) * 1000)}
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path, default=Path("semantic_learning_comparison.json"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    cases = read_cases(args.trace)
    cases = cases[:args.limit]
    print(f"Cases: {len(cases)}; planned calls: {len(cases) * 3}")
    settings = [{k: v for k, v in c["request"].items() if k != "messages"} for c in cases]
    print("First recorded settings:", json.dumps(settings[0], ensure_ascii=False))
    if args.dry_run:
        return
    if args.output.exists() or args.output.resolve() == args.trace.resolve():
        parser.error("Choose a new output file; existing files are not overwritten")
    result = {
        "planned_cases": len(cases),
        "variants": {"A": "original prompt", "B": "new prompt / text", "C": "new prompt / JSON schema"},
        "results": [],
    }
    # Create once, then append results via atomic replacement after each case.
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    for i, case in enumerate(cases, 1):
        row = {k: case[k] for k in ("message_id", "message", "original")}
        row["settings"] = settings[i - 1]
        row["variants"] = {}
        print(f"[{i}/{len(cases)}] Message #{case['message_id']}", flush=True)
        for variant in ("A", "B", "C"):
            out = run_variant(case, variant)
            row["variants"][variant] = out
            print(f"  {variant}: {out['status']} ({out['elapsed_ms']} ms)", flush=True)
        result["results"].append(row)
        tmp = args.output.with_name(args.output.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        tmp.replace(args.output)
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
