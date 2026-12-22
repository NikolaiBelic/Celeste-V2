from celeste.memory.retrieval.hybrid_search import HybridSearchBase
from celeste.memory.semantic.vector_search import SemanticVectorSearch
from celeste.memory.semantic.text_search import SemanticTextSearch


class SemanticHybridSearch(HybridSearchBase):

    def __init__(
        self,
        vector_search: SemanticVectorSearch,
        text_search: SemanticTextSearch,
        rank_constant: int = 60,
        *,
        vector_weight: float = 1.0,
        text_weight: float = 1.0,
    ) -> None:

        super().__init__(
            vector_search,
            text_search,
            rank_constant,
            vector_weight=vector_weight,
            text_weight=text_weight,
            result_id_key="observation_id",
            result_label="an observation",
        )