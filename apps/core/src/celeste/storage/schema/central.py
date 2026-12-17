SCHEMA_VERSION = 1

APPLICATION_ID = 0x43454C43


REQUIRED_TABLES = frozenset({
    "users",
    "user_memory_stores",
})


SCHEMA_SQL = """
    -- ==========================================
    -- USERS
    -- ==========================================

    CREATE TABLE users (
        id TEXT PRIMARY KEY NOT NULL,
        display_name TEXT NOT NULL,

        is_admin INTEGER NOT NULL DEFAULT 0
            CHECK (is_admin IN (0, 1)),

        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );


    -- ==========================================
    -- USER MEMORY STORES
    -- ==========================================

    CREATE TABLE user_memory_stores (
        users_id TEXT PRIMARY KEY NOT NULL,

        status TEXT NOT NULL
            CHECK (
                status IN (
                    'PROVISIONING',
                    'READY',
                    'RECOVERY_REQUIRED',
                    'DELETION_PENDING'
                )
            ),

        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,

        FOREIGN KEY (users_id)
            REFERENCES users(id)
            ON DELETE RESTRICT
    );


    -- ==========================================
    -- IDENTITY IMMUTABILITY
    -- ==========================================

    CREATE TRIGGER users_prevent_id_change
    BEFORE UPDATE OF id ON users
    WHEN old.id <> new.id
    BEGIN
        SELECT RAISE(
            ABORT,
            'User identity cannot be changed'
        );
    END;
"""