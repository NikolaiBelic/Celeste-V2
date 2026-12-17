from celeste.storage.sqlite import SQLiteDatabase
from celeste.storage.schema import central


class CentralDatabase(SQLiteDatabase):

    application_id = central.APPLICATION_ID
    schema_version = central.SCHEMA_VERSION
    schema_sql = central.SCHEMA_SQL
    required_tables = central.REQUIRED_TABLES

    def initialize(self) -> None:

        if self.path.exists():
            self.validate()
        else:
            self._create_schema()