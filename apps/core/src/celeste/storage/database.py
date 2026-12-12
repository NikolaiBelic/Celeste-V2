import sqlite3

from pathlib import Path
from contextlib import closing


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

            if version == 0:
                connection.executescript("""
                    BEGIN;

                    CREATE TABLE conversations (
                        id INTEGER PRIMARY KEY,
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE messages (
                        id INTEGER PRIMARY KEY,
                        conversation_id INTEGER NOT NULL,
                        role TEXT NOT NULL
                            CHECK (role IN ('user', 'assistant')),
                        content TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (conversation_id)
                            REFERENCES conversations(id)
                            ON DELETE CASCADE
                    );

                    CREATE INDEX idx_messages_conversation
                        ON messages(conversation_id, id);

                    PRAGMA user_version = 1;

                    COMMIT;
                """)

                version = 1

            if version == 1:
                connection.executescript("""
                    BEGIN;

                    CREATE TABLE message_embeddings (
                        message_id INTEGER NOT NULL,
                        model TEXT NOT NULL,
                        dimensions INTEGER NOT NULL
                            CHECK (dimensions > 0),
                        vector BLOB NOT NULL
                            CHECK (length(vector) = dimensions * 4),
                        created_at TEXT NOT NULL,
                        PRIMARY KEY (message_id, model),
                        FOREIGN KEY (message_id)
                            REFERENCES messages(id)
                            ON DELETE CASCADE
                    );

                    CREATE INDEX idx_message_embeddings_model
                        ON message_embeddings(model);

                    PRAGMA user_version = 2;

                    COMMIT;
                """)

                version = 2

            if version != 2:
                raise RuntimeError(
                    f"Unsupported database version: {version}"
                )