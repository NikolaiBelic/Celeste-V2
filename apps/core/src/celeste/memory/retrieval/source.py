from enum import Enum

from celeste.embeddings.repository import EmbeddingSource


class SearchSource(Enum):

    EPISODIC = (
        EmbeddingSource.EPISODIC,
        "message_id",
        True,
    )

    SEMANTIC = (
        EmbeddingSource.SEMANTIC,
        "observation_id",
        False,
    )

    def __init__(
        self,
        embedding_source: EmbeddingSource,
        id_key: str,
        has_role: bool,
    ) -> None:

        (
            self.table,
            self.embedding_table,
            self.embedding_fk,
            _,
        ) = embedding_source.value

        self.fts_table = f"{self.table}_fts"
        self.id_key = id_key
        self.has_role = has_role
