from celeste.memory.retrieval.hybrid_search import HybridSearchBase
from celeste.memory.semantic.vector_search import SemanticVectorSearch
from celeste.memory.semantic.text_search import SemanticTextSearch


class SemanticHybridSearch(HybridSearchBase):

    def __init__(
        self,
        vector_search: SemanticVectorSearch,
        text_search: SemanticTextSearch,
        rank_constant: int = 60,
    ) -> None:

        super().__init__(
            vector_search,
            text_search,
            rank_constant,
            result_id_key="observation_id",
            result_label="an observation",
        )