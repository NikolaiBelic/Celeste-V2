"""Read-only retrieval benchmark for the fresh Marcos replay.

Run from apps/core: uv run python experiments/playground_retrieval.py
No conversation generation, semantic learning, or writes to Celeste databases.
Uses stored embeddings from the exported trace; only embeds new queries and
calls the existing query planner on local Ollama. Results stay in experiments/results.
"""
import argparse
import asyncio
import json
import re
import sqlite3
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

CORE = Path(__file__).resolve().parents[1]
RESULTS = CORE / "experiments" / "results"
# Each inner list is a group of alternative source messages supporting one fact.
# Multiple groups must all be covered. IDs refer to the first 20 user turns.
CASES = [
    ("identidad", "¿Con qué nombre me presenté cuando empezamos a hablar?", [[1]]),
    ("identidad", "¿Quién soy y en qué sector trabajo?", [[1], [3]]),
    ("trabajo", "¿Cuántos años llevo ejerciendo mi oficio?", [[3]]),
    ("trabajo", "¿Qué estaba pasando en la oficina últimamente?", [[3]]),
    ("trabajo", "¿Qué rama de mi oficio me entusiasma más?", [[5]]),
    ("trabajo", "¿Qué alternativa profesional me atrae aunque ahora no sea mi prioridad?", [[5,29], [29]]),
    ("trabajo", "¿Qué noticia recibí sobre la continuidad de mi empleo?", [[27]]),
    ("trabajo", "¿Voy a cambiar de sector inmediatamente o buscar algo de lo mío?", [[29]]),
    ("trabajo", "¿Por qué me preocupa mi futuro económico y qué haré profesionalmente?", [[27], [29]]),
    ("pareja", "¿Cómo se llama la persona con la que comparto mi vida?", [[3]]),
    ("pareja", "¿En qué consiste el trabajo de Julia?", [[5,23]]),
    ("pareja", "¿Qué formación nueva compagina mi pareja con su empleo?", [[23]]),
    ("pareja", "¿En qué momento del día pasa consulta Julia y cuándo se forma?", [[23]]),
    ("pareja", "¿Julia abandonó la fisioterapia para estudiar?", [[23]]),
    ("pareja", "¿Qué hacemos juntos normalmente al regresar del trabajo?", [[3]]),
    ("residencia", "¿De dónde veníamos antes de instalarnos en nuestra ciudad actual?", [[7]]),
    ("residencia", "¿Qué motivó nuestro cambio de domicilio y cuánto hace?", [[7]]),
    ("residencia", "¿En qué localidad reside mi pareja conmigo?", [[7]]),
    ("mascota", "¿Qué raza es nuestro compañero de cuatro patas?", [[9]]),
    ("mascota", "¿Cómo es el carácter de Coco?", [[9]]),
    ("mascota", "¿Qué dato sobre los años de Coco rectifiqué?", [[21]]),
    ("mascota", "¿Qué tendrá que celebrar Coco en febrero?", [[21]]),
    ("familia", "¿Qué afición tiene Andrés?", [[15]]),
    ("familia", "¿Cuándo es el cumpleaños de mi hermano?", [[15]]),
    ("familia", "¿Quién de los dos hermanos tiene problemas con los crustáceos?", [[25]]),
    ("familia", "¿Soy yo quien tiene intolerancia al marisco?", [[25]]),
    ("familia", "¿Qué está valorando hacer Elena y ha tomado ya una decisión?", [[33]]),
    ("familia", "¿Qué relación tiene Elena conmigo?", [[33]]),
    ("afición", "¿Qué tema del universo me llama la atención?", [[13]]),
    ("afición", "¿Tengo algún equipo propio para observar las estrellas?", [[13]]),
    ("viaje", "¿Para qué destino estábamos reuniendo dinero?", [[19]]),
    ("viaje", "¿Hemos cancelado definitivamente la escapada asiática o solo cambiado su fecha?", [[35]]),
    ("viaje", "¿En qué año queremos viajar a Japón y qué motivó el aplazamiento?", [[35]]),
    ("viaje", "¿Con quién tenía previsto hacer ese viaje a Japón?", [[19]]),
    ("hipótesis", "¿En qué país soñaría instalarme si el dinero no fuera un problema?", [[37]]),
    ("hipótesis", "¿Es real y próximo mi proyecto de emigrar a Islandia?", [[37]]),
    ("preferencia", "¿Qué estilo de trato te pedí que usaras conmigo?", [[39]]),
    ("cotidiano", "¿Qué plato teníamos previsto comer aquella noche fría?", [[17]]),
    ("compuesta", "¿Cómo se llaman mi perro y mi hermano?", [[9], [15]]),
    ("compuesta", "¿Qué relación hay entre mi empleo y el cambio de fecha del viaje?", [[27], [35]]),
    ("desconocido", "¿En qué universidad estudié arquitectura?", []),
    ("desconocido", "¿Cuál es el apellido de Julia?", []),
    ("desconocido", "¿Cuánto pesa Coco exactamente?", []),
    ("desconocido", "¿En qué calle vivimos?", []),
    ("desconocido", "¿Cuál es mi fecha de nacimiento?", []),
    ("desconocido", "¿Qué marca de telescopio quiero comprar?", []),
    ("desconocido", "¿Cuánto dinero llevamos ahorrado para Japón?", []),
    ("desconocido", "¿Dónde celebra Andrés su cumpleaños?", []),
    ("desconocido", "¿Cómo se llama el gato que adoptó mi madre?", []),
    ("desconocido", "¿Qué salario me ofrecieron en mi nuevo trabajo?", []),
]
STOP = set("a al algo ante aqui como con cual cuales cuando de del desde donde el ella ellas ellos en entre era es esa esas ese eso esta estas este esto fue ha han hay la las le les lo los me mi mis nos o para por que se si sin sobre su sus te tu tus un una unas unos y ya yo quien quienes".split())


def read_export(path):
    text = path.read_text(encoding="utf-8-sig")
    decoder = json.JSONDecoder()
    records = [
        decoder.raw_decode(text, m.end())[0]
        for m in re.finditer(r"(?m)^COMPLETE EVENT RECORD\n\n(?=\{)", text)
    ]
    footer = re.search(r"Events exported: (\d+)\nIntegrity issues: (\d+)\s*$", text)
    if not footer or int(footer[1]) != len(records) or int(footer[2]) != 0:
        raise ValueError("Invalid or incomplete trace export")
    if len({r["user_id"] for r in records}) != 1:
        raise ValueError("Expected one user")
    return records


def snapshot(records):
    # Freeze just before the original recall questions. Include pending learning
    # from turn 20, which the runtime flushes before retrieval in turn 21.
    start = [r for r in records if r["event"] == "turn.started"]
    if len(start) != 30:
        raise ValueError("Expected the 30-turn Marcos replay")
    allowed = {r["turn_id"] for r in start[:20]}
    docs = {"episodic": {}, "semantic": {}}
    vectors = {"episodic": {}, "semantic": {}}
    source_ids = {}
    for r in records:
        if r["turn_id"] not in allowed:
            continue
        p = r["payload"]
        e = r["event"]
        if e == "learning.context":
            for m in [*p["previous_messages"], p["source"]]:
                if m["id"] <= 40:
                    docs["episodic"][m["id"]] = dict(m)
        if e == "learning.persistence.completed" and p["result"]["outcome"] == "LEARNED":
            i = p["result"]["semantic_observations_id"]
            docs["semantic"][i] = {"id": i, "content": p["observation"]}
            source_ids[p["message_id"]] = i
        if e == "embeddings.persistence.completed":
            if p["model"] != "bge-m3" or p["dimensions"] != 1024:
                raise ValueError("Unexpected embedding model")
            vectors[p["source"]][p["entity_id"]] = p["vector"]
    # The assistant reply to message 39 is in the next turn's recent context.
    next_context = next(r["payload"]["messages"] for r in records
                        if r["turn_id"] == start[20]["turn_id"] and r["event"] == "context.recent")
    for m in next_context:
        if m["id"] <= 40:
            docs["episodic"][m["id"]] = dict(m)
    # Some assistant messages may never be indexed by design. They still
    # participate in BM25; vector ranking uses only persisted embeddings.
    if len(docs["episodic"]) != 40 or len(docs["semantic"]) != 18:
        raise ValueError("Expected 40 episodic messages and 18 observations")
    for source in docs:
        if not vectors[source] or not set(vectors[source]).issubset(docs[source]):
            raise ValueError("Missing or orphaned vectors")
    for _, _, groups in CASES:
        if any(m not in source_ids for g in groups for m in g):
            raise ValueError("Benchmark evidence missing in the trace")
    return docs, vectors, source_ids


def normalize(s):
    return "".join(c for c in unicodedata.normalize("NFD", s.casefold())
                   if unicodedata.category(c) != "Mn")


class Corpus:
    def __init__(self, source, docs, vectors):
        self.source = source
        self.docs = docs
        self.ids = list(vectors)
        matrix = np.asarray([vectors[i] for i in self.ids], dtype=np.float64)
        norms = np.linalg.norm(matrix, axis=1)
        if not np.all(np.isfinite(matrix)) or np.any(norms == 0):
            raise ValueError("Invalid stored vectors")
        self.matrix = matrix / norms[:, None]
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE VIRTUAL TABLE mem USING fts5(content, tokenize='unicode61 remove_diacritics 2')")
        self.db.executemany("INSERT INTO mem(rowid,content) VALUES (?,?)",
                            [(i, m["content"]) for i, m in docs.items()])
        self.cap = 150 if source == "episodic" else 15

    def scores(self, embedding):
        v = np.asarray(embedding, dtype=np.float64)
        norm = np.linalg.norm(v)
        if v.shape != (1024,) or not np.all(np.isfinite(v)) or norm == 0:
            raise ValueError("Invalid query vector")
        return dict(zip(self.ids, (self.matrix @ (v / norm)).tolist()))

    def vector_rank(self, scores):
        return sorted(scores, key=lambda i: (scores[i], i), reverse=True)[:self.cap]

    def text_rank(self, query, clean=False):
        terms = list(dict.fromkeys(re.findall(r"[^\W_]+", query.lower())))
        if clean:
            terms = [t for t in terms if normalize(t) not in STOP]
        if not terms:
            return []
        fts = " OR ".join(f'"{t}"' for t in terms)
        return [r[0] for r in self.db.execute(
            "SELECT rowid, bm25(mem) AS score FROM mem WHERE mem MATCH ? ORDER BY score ASC,rowid DESC LIMIT ?",
            (fts, self.cap))]

    def select(self, scores):
        ranked = sorted(scores, key=lambda i: (scores[i], i), reverse=True)
        if self.source == "episodic":
            ranked = sorted(ranked[:50], key=lambda i: scores[i] * (
                .7 if self.docs[i]["content"].strip().startswith("¿")
                and self.docs[i]["content"].strip().endswith("?") else 1
            ), reverse=True)
            selected = []
            seen = set()
            for i in ranked:
                key = (self.docs[i]["role"], self.docs[i]["content"].strip().casefold())
                if key not in seen:
                    selected.append(i)
                    seen.add(key)
            return selected[:5]
        return ranked[:5]


def fusion(vector_rank, text_rank, vw=1, tw=1):
    scores = defaultdict(float)
    for rank, weight in [(vector_rank, vw), (text_rank, tw)]:
        if weight:
            for i, key in enumerate(rank, 1):
                scores[key] += weight / (60 + i)
    return dict(scores)


def evaluate(corpus, query, rewritten, embed, rewrite_embed):
    v_scores = corpus.scores(embed)
    rv_scores = corpus.scores(rewrite_embed)
    v = corpus.vector_rank(v_scores)
    rv = corpus.vector_rank(rv_scores)
    t = corpus.text_rank(query)
    clean = corpus.text_rank(query, True)
    plan = corpus.text_rank(rewritten, True)
    both = corpus.text_rank(query + " " + rewritten, True)
    mixed = corpus.vector_rank({i: max(v_scores[i], rv_scores[i]) for i in v_scores})
    variants = {
        "vector": {i: v_scores[i] for i in v},
        "bm25": fusion([], t),
        "rrf_current": fusion(v, t),
        "rrf_vector_2": fusion(v, t, 2),
        "rrf_vector_4": fusion(v, t, 4),
        "rrf_clean": fusion(v, clean),
        "rrf_clean_vector_2": fusion(v, clean, 2),
        "rrf_plan_text": fusion(v, plan),
        "rrf_combined_text": fusion(v, both),
        "rrf_plan_both": fusion(rv, plan),
        "rrf_combined_both": fusion(mixed, both),
    }
    return {name: corpus.select(score) for name, score in variants.items()}, max(v_scores.values())


def grade(ids, groups):
    hits = [bool(set(ids) & set(g)) for g in groups]
    return {"hit_groups": sum(hits), "total_groups": len(hits), "all_groups": all(hits)}


async def run(records, docs, vectors, source_ids, trace):
    from celeste.memory.retrieval.planner import QueryPlanner
    from celeste.providers import create_provider
    from celeste.embeddings.ollama import OllamaEmbeddingProvider

    first = next(r["payload"] for r in records
                 if r["event"] == "llm.request" and r["payload"].get("purpose") == "query_planning")
    assert first["provider"] == "ollama" and first["model"] == "gemma4:12b"
    provider = create_provider("ollama", model=first["model"], host="http://localhost:11434",
                               think=first["think"], temperature=first["options"]["temperature"],
                               num_ctx=first["options"]["num_ctx"], keep_alive=first["keep_alive"],
                               local_transport=True)
    planner = QueryPlanner(provider)
    embeddings = OllamaEmbeddingProvider(model="bge-m3", host="http://localhost:11434")
    corpora = {s: Corpus(s, docs[s], vectors[s]) for s in docs}
    rows = []
    output = RESULTS / f"retrieval_holdout_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    RESULTS.mkdir(parents=True, exist_ok=True)
    print(f"Output: {output}", flush=True)

    def save():
        totals = defaultdict(lambda: {"hit_groups": 0, "total_groups": 0, "complete_queries": 0, "known_queries": 0})
        for row in rows:
            if not row["gold_source_groups"]:
                continue
            for source, results in row["results"].items():
                for variant, data in results.items():
                    a = totals[f"{source}/{variant}"]
                    g = data["grade"]
                    a["hit_groups"] += g["hit_groups"]
                    a["total_groups"] += g["total_groups"]
                    a["complete_queries"] += int(g["all_groups"])
                    a["known_queries"] += 1
        doc = {"trace": str(trace), "completed": len(rows), "expected": len(CASES),
               "corpus": {s: len(docs[s]) for s in docs},
               "metrics": dict(totals), "cases": rows,
               "notes": "Ranking only, no answer generation. Temporal filtering and context expansion not evaluated. Unknown queries are diagnostic, not counted as recall failures."}
        output.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        for i, (category, query, groups) in enumerate(CASES, 1):
            t0 = time.perf_counter()
            plan = await planner.plan(query)
            plan_ms = (time.perf_counter() - t0) * 1000
            rewritten = plan.query
            t0 = time.perf_counter()
            # Same original and rewritten query vectors reused by both memories.
            vs = await embeddings.embed([query] if query == rewritten else [query, rewritten])
            embed_ms = (time.perf_counter() - t0) * 1000
            row = {"id": i, "category": category, "query": query, "rewritten": rewritten,
                   "gold_source_groups": groups, "plan_ms": plan_ms, "embedding_batch_ms": embed_ms,
                   "results": {}, "max_cosine": {}}
            for source, corpus in corpora.items():
                t0 = time.perf_counter()
                variants, max_cosine = evaluate(corpus, query, rewritten, vs[0], vs[-1])
                expected = groups if source == "episodic" else [[source_ids[m] for m in g] for g in groups]
                row["max_cosine"][source] = max_cosine
                row["results"][source] = {name: {"ids": result, "grade": grade(result, expected) if expected else None}
                                           for name, result in variants.items()}
                row.setdefault("ranking_batch_ms", {})[source] = (time.perf_counter() - t0)*1000
            rows.append(row)
            save()
            print(f"[{i}/{len(CASES)}] {query}", flush=True)
    finally:
        await provider.close()
        await embeddings.client.close()
        for corpus in corpora.values():
            corpus.db.close()
    print("Saved:", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    trace = args.trace
    if trace is None:
        candidates = sorted(RESULTS.glob("marcos_replay_*/cognitive.txt"), key=lambda p:p.stat().st_mtime)
        if not candidates:
            parser.error("No Marcos replay found; supply --trace path/to/cognitive.txt")
        trace = candidates[-1]
    records = read_export(trace)
    docs, vectors, source_ids = snapshot(records)
    print("Using:", trace)
    print("Corpus:", {s: (len(docs[s]), len(vectors[s])) for s in docs})
    print(f"Cases: {len(CASES)} ({sum(bool(g) for _,_,g in CASES)} answerable)")
    if args.dry_run:
        # Validate all ranking variants with a recorded vector as smoke test.
        v = next(iter(vectors["semantic"].values()))
        for s in docs:
            corpus = Corpus(s, docs[s], vectors[s])
            evaluate(corpus, CASES[0][1], CASES[0][1], v, v)
            corpus.db.close()
        return
    asyncio.run(run(records, docs, vectors, source_ids, trace))


if __name__ == "__main__":
    main()
