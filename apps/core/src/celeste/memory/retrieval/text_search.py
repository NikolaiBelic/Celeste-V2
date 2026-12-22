from uuid import uuid4
from celeste.diagnostics.context import get_user_trace

import re
import unicodedata

from contextlib import closing

from celeste.memory.database import MemoryDatabase
from celeste.memory.retrieval.source import SearchSource


# Spanish function words used in the retrieval benchmark. This is a lexical
# filter, not an interpretation of negations or temporal intent.
SPANISH_STOPWORDS = frozenset(
    "a al algo ante aqui como con cual cuales cuando de del desde donde "
    "el ella ellas ellos en entre era es esa esas ese eso esta estas este "
    "esto fue ha han hay la las le les lo los me mi mis nos o para por que "
    "se si sin sobre su sus te tu tus un una unas unos y ya yo quien quienes"
    .split()
)


def _normalize_stopword(term: str) -> str:

    return "".join(
        character
        for character in unicodedata.normalize("NFD", term.casefold())
        if unicodedata.category(character) != "Mn"
    )


class TextSearchBase:

    def __init__(
        self,
        database: MemoryDatabase,
        source: SearchSource,
        *,
        filter_stopwords: bool = False,
    ) -> None:

        if not isinstance(source, SearchSource):
            raise ValueError("Invalid search source")

        self.database = database
        self.source = source
        self.filter_stopwords = filter_stopwords

    def search(
        self,
        query: str,
        limit: int = 5,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[dict]:

        if limit <= 0:
            raise ValueError(
                "Search limit must be positive"
            )

        trace = get_user_trace(
            self.database.user_id
        )

        search_id = str(uuid4()) if trace else None

        terms = re.findall(r"[^\W_]+", query)

        if not terms:

            if trace is not None:

                trace.emit(
                    "retrieval.text.skipped",
                    {
                        "search_id": search_id,
                        "source": self.source.name,
                        "query": query,
                        "reason": "no_search_terms",
                    },
                )

            return []

        terms = list(dict.fromkeys(
            term.lower() for term in terms
        ))

        original_terms = terms

        if self.filter_stopwords:

            terms = [
                term
                for term in original_terms
                if _normalize_stopword(term) not in SPANISH_STOPWORDS
            ]

        if not terms:

            if trace is not None:

                trace.emit(
                    "retrieval.text.skipped",
                    {
                        "search_id": search_id,
                        "source": self.source.name,
                        "query": query,
                        "reason": "only_stopwords",
                        "original_terms": original_terms,
                    },
                )

            return []

        fts_query = " OR ".join(
            f'"{term}"' for term in terms
        )

        if trace is not None:

            trace.emit(
                "retrieval.text.started",
                {
                    "search_id": search_id,
                    "source": self.source.name,
                    "query": query,
                    "terms": terms,
                    "original_terms": original_terms,
                    "filter_stopwords": self.filter_stopwords,
                    "fts_query": fts_query,
                    "limit": limit,
                    "date_from": date_from,
                    "date_to": date_to,
                },
            )

        role_column = "m.role," if self.source.has_role else ""

        sql = f"""
            SELECT
                m.id AS {self.source.id_key},
                {role_column}
                m.content,
                m.created_at,
                bm25({self.source.fts_table}) AS score
            FROM {self.source.fts_table}
            INNER JOIN {self.source.table} AS m
                ON m.id = {self.source.fts_table}.rowid
            WHERE {self.source.fts_table} MATCH ?
        """

        parameters = [fts_query]

        if date_from is not None:

            sql += " AND m.created_at >= ?"

            parameters.append(date_from)

        if date_to is not None:

            sql += " AND m.created_at < ?"

            parameters.append(date_to)

        sql += """
            ORDER BY score ASC, m.id DESC
            LIMIT ?
        """

        parameters.append(limit)

        user_id = self.database.user_id

        with closing(self.database.connect()) as connection:

            rows = connection.execute(
                sql,
                parameters,
            ).fetchall()

        results = [
            {
                **dict(row),
                "users_id": user_id,
            }
            for row in rows
        ]

        if trace is not None:

            trace.emit(
                "retrieval.text.completed",
                {
                    "search_id": search_id,
                    "source": self.source.name,
                    "results": results,
                },
            )

        return results
