from celeste.memory.retrieval.hybrid_search import HybridSearchBase
from celeste.memory.episodic.vector_search import VectorSearch
from celeste.memory.episodic.text_search import TextSearch


class HybridSearch(HybridSearchBase):

    def __init__(
        self,
        vector_search: VectorSearch,
        text_search: TextSearch,
        rank_constant: int = 60,
    ) -> None:

        super().__init__(
            vector_search,
            text_search,
            rank_constant,
            result_id_key="message_id",
            result_label="a message",
        )