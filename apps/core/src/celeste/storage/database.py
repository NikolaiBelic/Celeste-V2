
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

            if version == 2:
                connection.executescript("""
                    BEGIN;

                    CREATE VIRTUAL TABLE messages_fts
                    USING fts5(
                        content,
                        content='messages',
                        content_rowid='id',
                        tokenize='unicode61 remove_diacritics 2'
                    );

                    CREATE TRIGGER messages_fts_insert
                    AFTER INSERT ON messages
                    BEGIN
                        INSERT INTO messages_fts(rowid, content)
                        VALUES (new.id, new.content);
                    END;

                    CREATE TRIGGER messages_fts_delete
                    AFTER DELETE ON messages
                    BEGIN
                        INSERT INTO messages_fts(
                            messages_fts, rowid, content
                        )
                        VALUES ('delete', old.id, old.content);
                    END;

                    CREATE TRIGGER messages_fts_update
                    AFTER UPDATE ON messages
                    BEGIN
                        INSERT INTO messages_fts(
                            messages_fts, rowid, content
                        )
                        VALUES ('delete', old.id, old.content);

                        INSERT INTO messages_fts(rowid, content)
                        VALUES (new.id, new.content);
                    END;

                    INSERT INTO messages_fts(messages_fts)
                    VALUES ('rebuild');

                    PRAGMA user_version = 3;

                    COMMIT;
                """)

                version = 3

            
            if version == 3:
                connection.executescript("""
                    BEGIN;

                    CREATE TABLE semantic_knowledge (
                        id INTEGER PRIMARY KEY,
                        content TEXT NOT NULL
                            CHECK (length(trim(content)) > 0),
                        status TEXT NOT NULL DEFAULT 'ACTIVE'
                            CHECK (
                                status IN (
                                    'ACTIVE',
                                    'HISTORICAL',
                                    'INVALIDATED',
                                    'COMPLETED'
                                )
                            ),
                        supersedes_id INTEGER,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (supersedes_id)
                            REFERENCES semantic_knowledge(id)
                            ON DELETE RESTRICT,
                        CHECK (
                            supersedes_id IS NULL
                            OR supersedes_id != id
                        )
                    );

                    CREATE INDEX idx_semantic_knowledge_status
                        ON semantic_knowledge(status);

                    CREATE INDEX idx_semantic_knowledge_supersedes
                        ON semantic_knowledge(supersedes_id);

                    CREATE TABLE semantic_evidence (
                        knowledge_id INTEGER NOT NULL,
                        message_id INTEGER NOT NULL,
                        PRIMARY KEY (knowledge_id, message_id),
                        FOREIGN KEY (knowledge_id)
                            REFERENCES semantic_knowledge(id)
                            ON DELETE CASCADE,
                        FOREIGN KEY (message_id)
                            REFERENCES messages(id)
                            ON DELETE RESTRICT
                    );

                    CREATE INDEX idx_semantic_evidence_message
                        ON semantic_evidence(message_id);

                    PRAGMA user_version = 4;

                    COMMIT;
                """)

                version = 4

            
            if version == 4:
                connection.executescript("""
                    BEGIN;

                    CREATE TABLE semantic_proposals (
                        id INTEGER PRIMARY KEY,
                        operation TEXT NOT NULL
                            CHECK (
                                operation IN (
                                    'ADD',
                                    'UPDATE',
                                    'CORRECT',
                                    'COMPLETE',
                                    'DUPLICATE'
                                )
                            ),
                        target_id INTEGER,
                        content TEXT NOT NULL
                            CHECK (length(trim(content)) > 0),
                        status TEXT NOT NULL DEFAULT 'PENDING'
                            CHECK (
                                status IN (
                                    'PENDING',
                                    'APPLIED',
                                    'REJECTED'
                                )
                            ),
                        created_at TEXT NOT NULL,
                        resolved_at TEXT,
                        resolution_reason TEXT,
                        FOREIGN KEY (target_id)
                            REFERENCES semantic_knowledge(id)
                            ON DELETE RESTRICT,
                        CHECK (
                            (operation = 'ADD'
                                AND target_id IS NULL)
                            OR
                            (operation != 'ADD'
                                AND target_id IS NOT NULL)
                        ),
                        CHECK (
                            (status = 'PENDING'
                                AND resolved_at IS NULL)
                            OR
                            (status != 'PENDING'
                                AND resolved_at IS NOT NULL)
                        )
                    );

                    CREATE INDEX idx_semantic_proposals_status
                        ON semantic_proposals(status);

                    CREATE INDEX idx_semantic_proposals_target
                        ON semantic_proposals(target_id);

                    CREATE TABLE semantic_proposal_evidence (
                        proposal_id INTEGER NOT NULL,
                        message_id INTEGER NOT NULL,
                        PRIMARY KEY (proposal_id, message_id),
                        FOREIGN KEY (proposal_id)
                            REFERENCES semantic_proposals(id)
                            ON DELETE CASCADE,
                        FOREIGN KEY (message_id)
                            REFERENCES messages(id)
                            ON DELETE RESTRICT
                    );

                    CREATE INDEX idx_semantic_proposal_evidence_message
                        ON semantic_proposal_evidence(message_id);

                    PRAGMA user_version = 5;

                    COMMIT;
                """)

                version = 5

            if version != 5:
                raise RuntimeError(
                    f"Unsupported database version: {version}"
                )


