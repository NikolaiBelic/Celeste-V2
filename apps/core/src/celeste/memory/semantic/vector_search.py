from celeste.memory.database import MemoryDatabase
from celeste.memory.retrieval.source import SearchSource
from celeste.memory.retrieval.vector_search import VectorSearchBase


class SemanticVectorSearch(VectorSearchBase):

    def __init__(
        self,
        database: MemoryDatabase,
    ) -> None:

        super().__init__(
            database,
            SearchSource.SEMANTIC,
        )
