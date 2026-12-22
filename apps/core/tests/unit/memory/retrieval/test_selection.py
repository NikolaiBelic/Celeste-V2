from celeste.memory.retrieval.selection import (
    EpisodicSelectionSignals, select_semantic_candidates,
)


def candidate(id, score, evidence_id=None, role='user'):
    return {'observation_id': id, 'score': score,
            'evidence': [] if evidence_id is None else [{'id': evidence_id, 'role': role}]}


def test_adaptive_relative_threshold_and_linked_primary_boost():
    rows = [candidate(1, .049, 10), candidate(2, .048, 20), candidate(3, .047), candidate(4, .046, 40)]
    signals = EpisodicSelectionSignals({20: .9, 40: .99}, {20: 1})
    chosen, threshold, decisions = select_semantic_candidates(rows, {1: .8, 2: .4, 3: .6, 4: .5}, signals, 5)
    assert threshold == .7 * .9
    assert [r['observation_id'] for r in chosen] == [2, 1]
    assert decisions[0]['primary_rank'] == 1
    assert decisions[0]['confidence'] == .9


def test_no_relevance_from_old_assistant_or_neighbour_evidence():
    rows = [candidate(1, .049, 10, 'assistant'), candidate(2, .048, 20)]
    signals = EpisodicSelectionSignals({10: .9, 20: .9}, {10: 1})
    chosen, threshold, _ = select_semantic_candidates(rows, {}, signals, 5)
    assert chosen == []
    assert threshold == .55


def test_preserves_rrf_ties_and_limit():
    rows = [candidate(3, .04), candidate(2, .04), candidate(1, .04)]
    chosen, _, _ = select_semantic_candidates(rows, {1: .9, 2: .9, 3: .9}, EpisodicSelectionSignals(), 2)
    assert [r['observation_id'] for r in chosen] == [3, 2]
