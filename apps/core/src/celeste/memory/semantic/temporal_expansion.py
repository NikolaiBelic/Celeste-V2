"""One-hop temporal expansion of already selected semantic observations (C1Q)."""
from contextlib import closing
from dataclasses import dataclass
from math import isfinite
import struct

from celeste.diagnostics.context import get_user_trace
from celeste.embeddings.similarity import cosine_similarity, vector_norm
from celeste.memory.semantic.evidence_repository import EvidenceRepository


RELATION_FLOOR = 0.60
QUERY_FLOOR = 0.45
TEMPORAL_TIE_MARGIN = 0.03
BATCH_SIZE = 512


@dataclass(frozen=True)
class TemporalMatch:
    observation_id: int
    seed_id: int
    seed_rank: int
    latest_source: int
    similarity: float
    query_cosine: float


def choose_match(matches: list[TemporalMatch]) -> TemporalMatch | None:
    if not matches:
        return None
    best = max(match.similarity for match in matches)
    return max(
        (match for match in matches if match.similarity >= best - TEMPORAL_TIE_MARGIN),
        key=lambda match: (match.latest_source, match.similarity,
                           -match.seed_rank, -match.observation_id),
    )


def latest_user_evidence(observation: dict) -> int | None:
    return max((e['id'] for e in observation['evidence'] if e['role'] == 'user'), default=None)


class TemporalExpansion:
    def __init__(self, evidence: EvidenceRepository) -> None:
        self.evidence = evidence
        self.database = evidence.database

    @staticmethod
    def _rows(connection, ids, model, dimensions):
        """Fetch only selected seeds and query-qualified candidates, in bounded batches."""
        ids = list(ids)
        for start in range(0, len(ids), BATCH_SIZE):
            batch = ids[start:start+BATCH_SIZE]
            placeholders = ','.join('?' for _ in batch)
            yield from connection.execute(
                f"""
                SELECT o.id, o.content, o.created_at, e.vector,
                    (SELECT MAX(m.id) FROM semantic_evidence AS se
                     JOIN episodic_messages AS m ON m.id = se.episodic_messages_id
                     WHERE se.semantic_observations_id = o.id AND m.role = 'user') AS latest_source
                FROM semantic_observations AS o
                JOIN semantic_embeddings AS e ON e.semantic_observations_id = o.id
                WHERE e.model = ? AND e.dimensions = ? AND o.id IN ({placeholders})
                """,
                (model, dimensions, *batch),
            )

    def expand(self, seeds: list[dict], query_scores: dict[int, float], *,
               model: str, dimensions: int) -> dict | None:
        """Return at most one later related observation; never replace the original seeds."""
        if any(seed.get('users_id') != self.database.user_id for seed in seeds):
            raise ValueError('Memory does not belong to this user')
        seed_ids = {seed['observation_id'] for seed in seeds}
        eligible_ids = sorted(oid for oid, score in query_scores.items()
                              if oid not in seed_ids and isfinite(score) and score >= QUERY_FLOOR)
        ranks = {seed['observation_id']: rank for rank, seed in enumerate(seeds)}
        seed_sources = {seed['observation_id']: latest_user_evidence(seed) for seed in seeds}
        matches = []
        comparisons = 0
        chosen = None
        if seeds and eligible_ids:
            with closing(self.database.connect()) as connection:
                anchor_vectors = {}
                for row in self._rows(connection, seed_ids, model, dimensions):
                    if seed_sources[row['id']] is not None:
                        vector = struct.unpack(f'<{dimensions}f', row['vector'])
                        anchor_vectors[row['id']] = (vector, vector_norm(vector))
                for row in self._rows(connection, eligible_ids, model, dimensions):
                    latest = row['latest_source']
                    if latest is None:
                        continue
                    vec = struct.unpack(f'<{dimensions}f', row['vector'])
                    candidate_matches = []
                    for sid, (anchor, norm) in anchor_vectors.items():
                        if latest <= seed_sources[sid]:
                            continue
                        comparisons += 1
                        similarity = cosine_similarity(anchor, vec, norm_a=norm)
                        if isfinite(similarity) and similarity >= RELATION_FLOOR:
                            candidate_matches.append(TemporalMatch(
                                row['id'], sid, ranks[sid], latest, similarity,
                                query_scores[row['id']],
                            ))
                    if candidate_matches:
                        # One best link per candidate is sufficient: its latest source is identical.
                        match = max(candidate_matches, key=lambda x: (x.similarity, -x.seed_rank))
                        matches.append(match)
                chosen = choose_match(matches)
                if chosen is not None:
                    row = connection.execute(
                        'SELECT id, content, created_at FROM semantic_observations WHERE id = ?',
                        (chosen.observation_id,),
                    ).fetchone()
                    if row is None:
                        chosen = None
                    else:
                        result = {'observation_id': row['id'], 'users_id': self.database.user_id,
                                  'content': row['content'], 'created_at': row['created_at'],
                                  'score': None, 'selection_reason': 'temporal_expansion',
                                  'query_cosine': chosen.query_cosine,
                                  'relation_cosine': chosen.similarity}
        trace = get_user_trace(self.database.user_id)
        if trace is not None:
            trace.emit('retrieval.semantic.temporal_expansion', {
                'policy': 'C1Q', 'relation_floor': RELATION_FLOOR, 'query_floor': QUERY_FLOOR,
                'tie_margin': TEMPORAL_TIE_MARGIN, 'max_extra': 1,
                'seed_ids': [seed['observation_id'] for seed in seeds],
                'query_qualified_count': len(eligible_ids), 'comparisons': comparisons,
                'eligible_count': len(matches),
                'selected': None if chosen is None else {
                    'observation_id': chosen.observation_id, 'seed_id': chosen.seed_id,
                    'latest_source': chosen.latest_source, 'relation_cosine': chosen.similarity,
                    'query_cosine': chosen.query_cosine,
                },
            })
        if chosen is None:
            return None
        result['evidence'] = self.evidence.get_messages(chosen.observation_id)
        return result
