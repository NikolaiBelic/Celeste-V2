
import sqlite3

from pathlib import Path
from contextlib import closing


SCHEMA_VERSION = 1

SCHEMA_SQL = """
    BEGIN;

    -- ==========================================
    -- USERS
    -- ==========================================

    CREATE TABLE users (
        id INTEGER PRIMARY KEY,
        display_name TEXT NOT NULL,
        is_admin INTEGER NOT NULL DEFAULT 0
            CHECK (is_admin IN (0, 1)),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );


    -- ==========================================
    -- EPISODIC MEMORY
    -- ==========================================

    CREATE TABLE episodic_messages (
        id INTEGER PRIMARY KEY,
        users_id INTEGER NOT NULL,
        role TEXT NOT NULL
            CHECK (role IN ('user', 'assistant')),
        content TEXT NOT NULL,
        created_at TEXT NOT NULL,

        FOREIGN KEY (users_id)
            REFERENCES users(id)
    );

    CREATE INDEX idx_episodic_messages_users
        ON episodic_messages(users_id, id);


    CREATE TABLE episodic_embeddings (
        episodic_messages_id INTEGER NOT NULL,
        model TEXT NOT NULL,
        dimensions INTEGER NOT NULL
            CHECK (dimensions > 0),
        vector BLOB NOT NULL
            CHECK (length(vector) = dimensions * 4),
        created_at TEXT NOT NULL,

        PRIMARY KEY (episodic_messages_id, model),

        FOREIGN KEY (episodic_messages_id)
            REFERENCES episodic_messages(id)
            ON DELETE CASCADE
    );

    CREATE INDEX idx_episodic_embeddings_model
        ON episodic_embeddings(model);


    CREATE VIRTUAL TABLE episodic_messages_fts
    USING fts5(
        content,
        content='episodic_messages',
        content_rowid='id',
        tokenize='unicode61 remove_diacritics 2'
    );


    CREATE TRIGGER episodic_messages_fts_insert
    AFTER INSERT ON episodic_messages
    BEGIN
        INSERT INTO episodic_messages_fts(
            rowid,
            content
        )
        VALUES (
            new.id,
            new.content
        );
    END;


    CREATE TRIGGER episodic_messages_fts_delete
    AFTER DELETE ON episodic_messages
    BEGIN
        INSERT INTO episodic_messages_fts(
            episodic_messages_fts,
            rowid,
            content
        )
        VALUES (
            'delete',
            old.id,
            old.content
        );
    END;


    CREATE TRIGGER episodic_messages_fts_update
    AFTER UPDATE ON episodic_messages
    BEGIN
        INSERT INTO episodic_messages_fts(
            episodic_messages_fts,
            rowid,
            content
        )
        VALUES (
            'delete',
            old.id,
            old.content
        );

        INSERT INTO episodic_messages_fts(
            rowid,
            content
        )
        VALUES (
            new.id,
            new.content
        );
    END;


    -- ==========================================
    -- SEMANTIC MEMORY
    -- ==========================================

    CREATE TABLE semantic_observations (
        id INTEGER PRIMARY KEY,
        users_id INTEGER NOT NULL,
        content TEXT NOT NULL,
        created_at TEXT NOT NULL,

        FOREIGN KEY (users_id)
            REFERENCES users(id)
    );

    CREATE INDEX idx_semantic_observations_users
        ON semantic_observations(users_id, id);


    CREATE TABLE semantic_embeddings (
        semantic_observations_id INTEGER NOT NULL,
        model TEXT NOT NULL,
        dimensions INTEGER NOT NULL
            CHECK (dimensions > 0),
        vector BLOB NOT NULL
            CHECK (length(vector) = dimensions * 4),
        created_at TEXT NOT NULL,

        PRIMARY KEY (semantic_observations_id, model),

        FOREIGN KEY (semantic_observations_id)
            REFERENCES semantic_observations(id)
            ON DELETE CASCADE
    );

    CREATE INDEX idx_semantic_embeddings_model
        ON semantic_embeddings(model);


    CREATE TABLE semantic_evidence (
        semantic_observations_id INTEGER NOT NULL,
        episodic_messages_id INTEGER NOT NULL,

        PRIMARY KEY (
            semantic_observations_id,
            episodic_messages_id
        ),

        FOREIGN KEY (semantic_observations_id)
            REFERENCES semantic_observations(id)
            ON DELETE CASCADE,

        FOREIGN KEY (episodic_messages_id)
            REFERENCES episodic_messages(id)
            ON DELETE CASCADE
    );

    CREATE INDEX idx_semantic_evidence_messages
        ON semantic_evidence(episodic_messages_id);


    CREATE VIRTUAL TABLE semantic_observations_fts
    USING fts5(
        content,
        content='semantic_observations',
        content_rowid='id',
        tokenize='unicode61 remove_diacritics 2'
    );


    CREATE TRIGGER semantic_observations_fts_insert
    AFTER INSERT ON semantic_observations
    BEGIN
        INSERT INTO semantic_observations_fts(
            rowid,
            content
        )
        VALUES (
            new.id,
            new.content
        );
    END;


    CREATE TRIGGER semantic_observations_fts_delete
    AFTER DELETE ON semantic_observations
    BEGIN
        INSERT INTO semantic_observations_fts(
            semantic_observations_fts,
            rowid,
            content
        )
        VALUES (
            'delete',
            old.id,
            old.content
        );
    END;


    CREATE TRIGGER semantic_observations_fts_update
    AFTER UPDATE ON semantic_observations
    BEGIN
        INSERT INTO semantic_observations_fts(
            semantic_observations_fts,
            rowid,
            content
        )
        VALUES (
            'delete',
            old.id,
            old.content
        );

        INSERT INTO semantic_observations_fts(
            rowid,
            content
        )
        VALUES (
            new.id,
            new.content
        );
    END;


    -- ==========================================
    -- SEMANTIC EVIDENCE INTEGRITY
    -- ==========================================

    CREATE TRIGGER semantic_evidence_validate_insert
    BEFORE INSERT ON semantic_evidence
    WHEN NOT EXISTS (
        SELECT 1
        FROM semantic_observations AS observation
        INNER JOIN episodic_messages AS message
            ON message.users_id = observation.users_id
        WHERE observation.id = new.semantic_observations_id
          AND message.id = new.episodic_messages_id
    )
    BEGIN
        SELECT RAISE(
            ABORT,
            'Invalid semantic evidence ownership'
        );
    END;


    CREATE TRIGGER semantic_evidence_validate_update
    BEFORE UPDATE ON semantic_evidence
    WHEN NOT EXISTS (
        SELECT 1
        FROM semantic_observations AS observation
        INNER JOIN episodic_messages AS message
            ON message.users_id = observation.users_id
        WHERE observation.id = new.semantic_observations_id
          AND message.id = new.episodic_messages_id
    )
    BEGIN
        SELECT RAISE(
            ABORT,
            'Invalid semantic evidence ownership'
        );
    END;


    -- ==========================================
    -- MEMORY OWNERSHIP
    -- ==========================================

    CREATE TRIGGER episodic_messages_prevent_owner_change
    BEFORE UPDATE OF users_id ON episodic_messages
    WHEN old.users_id <> new.users_id
    BEGIN
        SELECT RAISE(
            ABORT,
            'Episodic message ownership cannot be changed'
        );
    END;


    CREATE TRIGGER semantic_observations_prevent_owner_change
    BEFORE UPDATE OF users_id ON semantic_observations
    WHEN old.users_id <> new.users_id
    BEGIN
        SELECT RAISE(
            ABORT,
            'Semantic observation ownership cannot be changed'
        );
    END;


    PRAGMA user_version = 1;

    COMMIT;
"""


REQUIRED_TABLES = frozenset({
    "users",
    "episodic_messages",
    "episodic_embeddings",
    "episodic_messages_fts",
    "semantic_observations",
    "semantic_embeddings",
    "semantic_evidence",
    "semantic_observations_fts",
})


class Database:

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")

        return connection

    def initialize(self) -> None:
        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with closing(self.connect()) as connection:

            version = connection.execute(
                "PRAGMA user_version"
            ).fetchone()[0]

            tables = self._get_tables(connection)

            if version == 0:

                if tables:
                    raise RuntimeError(
                        "Cannot initialize a non-empty "
                        "unversioned database"
                    )

                try:
                    connection.executescript(SCHEMA_SQL)

                except Exception:
                    connection.rollback()
                    raise

                version = connection.execute(
                    "PRAGMA user_version"
                ).fetchone()[0]

                tables = self._get_tables(connection)

            if version != SCHEMA_VERSION:
                raise RuntimeError(
                    f"Unsupported database version: {version}. "
                    f"Expected: {SCHEMA_VERSION}"
                )

            missing_tables = REQUIRED_TABLES - tables

            if missing_tables:
                raise RuntimeError(
                    "Incompatible database schema. "
                    f"Missing tables: "
                    f"{', '.join(sorted(missing_tables))}"
                )

    @staticmethod
    def _get_tables(
        connection: sqlite3.Connection,
    ) -> set[str]:

        rows = connection.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
              AND name NOT LIKE 'sqlite_%'
        """).fetchall()

        return {
            row["name"]
            for row in rows
        }
