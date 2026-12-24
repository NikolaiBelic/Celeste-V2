from uuid import uuid4
from unittest.mock import AsyncMock, Mock

import pytest

from celeste.memory.database import MemoryDatabase
from celeste.memory.episodic.repository import EpisodicRepository
from celeste.memory.semantic.repository import SemanticRepository
from celeste.memory.semantic.embedding_repository import SemanticEmbeddingRepository
from celeste.memory.semantic.evidence_repository import EvidenceRepository
from celeste.memory.semantic.hybrid_search import SemanticHybridSearch
from celeste.memory.semantic.vector_search import SemanticVectorSearch
from celeste.memory.semantic.text_search import SemanticTextSearch
from celeste.memory.semantic.recall import SemanticRecall
from celeste.memory.retrieval.selection import EpisodicSelectionSignals
from celeste.memory.semantic.temporal_expansion import TemporalExpansion, TemporalMatch, choose_match


@pytest.fixture
def setup(tmp_path):
    database = MemoryDatabase(tmp_path / 'memory.db', str(uuid4()))
    database.create()
    return (database, EpisodicRepository(database), SemanticRepository(database),
            SemanticEmbeddingRepository(database), EvidenceRepository(database))


def add(setup, content, vector, *, role='user', evidence=True, model='bge-m3'):
    _, episodic, semantic, index, _ = setup
    ids = [episodic.add_message(role, content)] if evidence else []
    oid = semantic.add_observation(content, ids)
    index.save(oid, model, vector)
    return oid


def seed(setup, oid):
    database, _, semantic, _, evidence = setup
    row = semantic.get_observation(oid)
    return {**row, 'observation_id': oid, 'users_id': database.user_id,
            'evidence': evidence.get_messages(oid)}


def test_temporal_expansion_requires_later_user_evidence_both_cosines_and_same_model(setup):
    older = add(setup, 'Estado muy anterior.', [.5, .8660254])
    original = add(setup, 'Estado inicial.', [.8, .6])
    target = add(setup, 'Cambio posterior.', [.5, .8660254])
    low_query = add(setup, 'Consulta irrelevante.', [.4, .916515])
    unrelated = add(setup, 'Tema distinto.', [.5, -.8660254])
    assistant = add(setup, 'Suposición del asistente.', [.5, .8660254], role='assistant')
    no_evidence = add(setup, 'Sin evidencia.', [.5, .8660254], evidence=False)
    different_model = add(setup, 'Otro modelo.', [.5, .8660254], model='other')
    expander = TemporalExpansion(setup[4])
    scores = {older:.5, original:.8, target:.5, low_query:.4, unrelated:.5,
              assistant:.5, no_evidence:.5, different_model:.5}
    result = expander.expand([seed(setup, original)], scores, model='bge-m3', dimensions=2)
    assert result['observation_id'] == target
    assert result['selection_reason'] == 'temporal_expansion'
    assert result['score'] is None
    assert result['query_cosine'] == .5
    assert result['evidence'][0]['content'] == 'Cambio posterior.'
    assert expander.expand([], scores, model='bge-m3', dimensions=2) is None
    assert expander.expand([seed(setup, original)], {older:.5}, model='bge-m3', dimensions=2) is None


def test_temporal_tie_break_is_local_not_global_recency():
    def match(oid, latest, similarity, rank=0):
        return TemporalMatch(oid, 1, rank, latest, similarity, .5)
    assert choose_match([match(2, 4, .80), match(3, 5, .78), match(4, 99, .70)]).observation_id == 3
    assert choose_match([match(2, 4, .80, 1), match(3, 4, .80, 0)]).observation_id == 3
    assert choose_match([]) is None


def test_temporal_expansion_rejects_foreign_seed(setup):
    original = add(setup, 'Estado inicial.', [.8, .6])
    item = seed(setup, original)
    item['users_id'] = str(uuid4())
    with pytest.raises(ValueError, match='another|belong'):
        TemporalExpansion(setup[4]).expand([item], {}, model='bge-m3', dimensions=2)


@pytest.mark.asyncio
async def test_recall_expands_beyond_hybrid_top_k_without_extra_embedding(setup):
    database, _, _, _, evidence = setup
    original = add(setup, 'Solicitud inicial pendiente.', [.95, .3122499])
    target = add(setup, 'Autorización definitiva de dos días.', [.50, .8660254])
    # All rank above the target in vector search, but have no source evidence.
    for i in range(20):
        add(setup, f'Otro tema {i}.', [.60, .80], evidence=False)
    embeddings = Mock(model='bge-m3', embed=AsyncMock(return_value=[[1.,0.]]))
    search = SemanticHybridSearch(SemanticVectorSearch(database), SemanticTextSearch(database))
    recall = SemanticRecall(embeddings, search, evidence, temporal_expansion=True)
    results = await recall.recall('jornadas', selection_signals=EpisodicSelectionSignals())
    assert [r['observation_id'] for r in results] == [original, target]
    embeddings.embed.assert_awaited_once_with(['jornadas'])
    # The base D selection remains intact, including when expansion fails.
    recall.temporal_expansion.expand = Mock(side_effect=RuntimeError('test failure'))
    results = await recall.recall('jornadas', selection_signals=EpisodicSelectionSignals())
    assert [r['observation_id'] for r in results] == [original]


@pytest.mark.asyncio
async def test_no_expansion_without_base_selection(setup):
    database, _, _, _, evidence = setup
    add(setup, 'Observación débil.', [.5, .8660254])
    embeddings=Mock(model='bge-m3', embed=AsyncMock(return_value=[[1.,0.]]))
    search=SemanticHybridSearch(SemanticVectorSearch(database), SemanticTextSearch(database))
    recall=SemanticRecall(embeddings,search,evidence,temporal_expansion=True)
    assert await recall.recall('jornadas', selection_signals=EpisodicSelectionSignals()) == []
