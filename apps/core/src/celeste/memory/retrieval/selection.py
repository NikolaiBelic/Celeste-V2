"""Per-turn retrieval signals and the calibrated semantic selection policy."""
from dataclasses import dataclass, field
from math import sqrt


@dataclass
class EpisodicSelectionSignals:
    vector_scores: dict[int, float] = field(default_factory=dict)
    primary_ranks: dict[int, int] = field(default_factory=dict)


SEMANTIC_CONFIDENCE_FLOOR = 0.55
SEMANTIC_RELATIVE_CONFIDENCE = 0.70
SEMANTIC_EVIDENCE_BOOST = 0.005


def select_semantic_candidates(
    candidates: list[dict],
    vector_scores: dict[int, float],
    episodic: EpisodicSelectionSignals,
    limit: int,
) -> tuple[list[dict], float, list[dict]]:
    """Filter by cosine confidence; rank by RRF plus linked primary evidence.

    Candidates arrive in descending RRF order; ties preserve that order.
    Only user evidence linked to a primary episodic result contributes.
    Missing cosine scores do not masquerade as RRF confidence.
    """
    scored = []
    for candidate in candidates:
        links = [
            evidence['id'] for evidence in candidate['evidence']
            if evidence['role'] == 'user'
            and evidence['id'] in episodic.primary_ranks
        ]
        rank = min((episodic.primary_ranks[i] for i in links), default=None)
        confidence = max(
            vector_scores.get(candidate['observation_id'], -1.0),
            max((episodic.vector_scores.get(i, -1.0) for i in links), default=-1.0),
        )
        score = candidate['score'] + (SEMANTIC_EVIDENCE_BOOST / sqrt(rank) if rank else 0.0)
        scored.append((candidate, confidence, score, rank))

    threshold = max(
        SEMANTIC_CONFIDENCE_FLOOR,
        SEMANTIC_RELATIVE_CONFIDENCE * max((x[1] for x in scored), default=-1.0),
    )
    scored.sort(key=lambda x: x[2], reverse=True)
    selected = [x[0] for x in scored if x[1] >= threshold][:limit]
    decisions = [
        {'observation_id': candidate['observation_id'], 'confidence': confidence,
         'selection_score': score, 'primary_rank': rank}
        for candidate, confidence, score, rank in scored
    ]
    return selected, threshold, decisions
