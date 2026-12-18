SCHEMA_VERSION = 2

APPLICATION_ID = 0x43454C4D


REQUIRED_TABLES_V1 = frozenset({
    "memory_metadata",
    "episodic_messages",
    "episodic_embeddings",
    "episodic_messages_fts",
    "semantic_observations",
    "semantic_embeddings",
    "semantic_evidence",
    "semantic_observations_fts",
})


SCHEMA_SQL_V1 = """
    -- ==========================================
    -- MEMORY METADATA
    -- ==========================================

    CREATE TABLE memory_metadata (
        id INTEGER PRIMARY KEY
            CHECK (id = 1),

        users_id TEXT NOT NULL,
        created_at TEXT NOT NULL
    );


    CREATE TRIGGER memory_metadata_prevent_owner_change
    BEFORE UPDATE OF users_id ON memory_metadata
    WHEN old.users_id <> new.users_id
    BEGIN
        SELECT RAISE(
            ABORT,
            'Memory ownership cannot be changed'
        );
    END;


    -- ==========================================
    -- EPISODIC MEMORY
    -- ==========================================

    CREATE TABLE episodic_messages (
        id INTEGER PRIMARY KEY,

        role TEXT NOT NULL
            CHECK (role IN ('user', 'assistant')),

        content TEXT NOT NULL,
        created_at TEXT NOT NULL
    );


    CREATE TABLE episodic_embeddings (
        episodic_messages_id INTEGER NOT NULL,
        model TEXT NOT NULL,

        dimensions INTEGER NOT NULL
            CHECK (dimensions > 0),

        vector BLOB NOT NULL
            CHECK (length(vector) = dimensions * 4),

        created_at TEXT NOT NULL,

        PRIMARY KEY (
            episodic_messages_id,
            model
        ),

        FOREIGN KEY (episodic_messages_id)
            REFERENCES episodic_messages(id)
            ON DELETE CASCADE
    );


    CREATE INDEX idx_episodic_embeddings_model
        ON episodic_embeddings(model);


    -- ==========================================
    -- EPISODIC TEXT INDEX
    -- ==========================================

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
        content TEXT NOT NULL,
        created_at TEXT NOT NULL
    );


    CREATE TABLE semantic_embeddings (
        semantic_observations_id INTEGER NOT NULL,
        model TEXT NOT NULL,

        dimensions INTEGER NOT NULL
            CHECK (dimensions > 0),

        vector BLOB NOT NULL
            CHECK (length(vector) = dimensions * 4),

        created_at TEXT NOT NULL,

        PRIMARY KEY (
            semantic_observations_id,
            model
        ),

        FOREIGN KEY (semantic_observations_id)
            REFERENCES semantic_observations(id)
            ON DELETE CASCADE
    );


    CREATE INDEX idx_semantic_embeddings_model
        ON semantic_embeddings(model);


    -- ==========================================
    -- SEMANTIC EVIDENCE
    -- ==========================================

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


    -- ==========================================
    -- SEMANTIC TEXT INDEX
    -- ==========================================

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
"""

MIGRATION_1_TO_2_SQL = """
    CREATE TABLE semantic_learning_results (
        episodic_messages_id INTEGER PRIMARY KEY,
        semantic_observations_id INTEGER UNIQUE,

        outcome TEXT NOT NULL
            CHECK (
                outcome IN ('LEARNED', 'SKIPPED')
            ),

        processed_at TEXT NOT NULL,

        CHECK (
            outcome <> 'SKIPPED'
            OR semantic_observations_id IS NULL
        ),

        FOREIGN KEY (episodic_messages_id)
            REFERENCES episodic_messages(id)
            ON DELETE CASCADE,

        FOREIGN KEY (semantic_observations_id)
            REFERENCES semantic_observations(id)
            ON DELETE SET NULL
    );
"""


REQUIRED_TABLES = REQUIRED_TABLES_V1 | {
    "semantic_learning_results",
}


SCHEMA_SQL = (
    SCHEMA_SQL_V1
    + "\n"
    + MIGRATION_1_TO_2_SQL
)