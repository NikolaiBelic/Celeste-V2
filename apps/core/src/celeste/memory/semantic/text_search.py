from celeste.memory.database import MemoryDatabase
from celeste.memory.retrieval.source import SearchSource
from celeste.memory.retrieval.text_search import TextSearchBase


class SemanticTextSearch(TextSearchBase):

    def __init__(
        self,
        database: MemoryDatabase,
    ) -> None:

        super().__init__(
            database,
            SearchSource.SEMANTIC,
        )
