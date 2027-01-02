from code_search.database import Database


class _Cursor:
    def __init__(self, events, row=None, rowcount=0):
        self.events = events
        self.row = row
        self.rowcount = rowcount

    def fetchone(self):
        return self.row


class _Connection:
    def __init__(self, events, row=None):
        self.events = events
        self.row = row
        self.closed = False

    def execute(self, statement, params=None):
        self.events.append(("execute", statement))
        if "pg_attribute" in statement:
            return _Cursor(self.events, row=self.row)
        return _Cursor(self.events, rowcount=1)

    def commit(self):
        self.events.append(("commit",))

    def rollback(self):
        self.events.append(("rollback",))

    def close(self):
        self.closed = True


def _patch_connection(monkeypatch, row):
    events = []
    connection = _Connection(events, row=row)
    monkeypatch.setattr(
        "code_search.database.psycopg.connect",
        lambda *args, **kwargs: connection,
    )
    monkeypatch.setattr(
        "code_search.database.register_vector",
        lambda conn: events.append(("register", conn)),
    )
    return events, connection


def test_reset_embedding_dim_rebuilds_column_and_clears_data(monkeypatch):
    events, connection = _patch_connection(monkeypatch, {"atttypmod": 512})

    result = Database("postgresql://unused", embedding_dim=768, create_hnsw=False).reset_embedding_dim(768)

    assert result["status"] == "rebuilt"
    assert result["previous_dimension"] == 512
    assert result["dimension"] == 768
    assert result["data_cleared"] is True
    statements = "\n".join(event[1] for event in events if event[0] == "execute")
    assert "ALTER TABLE chunks DROP COLUMN embedding" in statements
    assert "ALTER TABLE chunks ADD COLUMN embedding vector(768)" in statements
    assert "DELETE FROM chunks" in statements
    assert "DELETE FROM documents" in statements
    assert "chunks_embedding_hnsw_idx" in statements
    assert connection.closed


def test_reset_embedding_dim_is_a_noop_when_dimensions_match(monkeypatch):
    events, connection = _patch_connection(monkeypatch, {"atttypmod": 768})

    result = Database("postgresql://unused", embedding_dim=768, create_hnsw=False).reset_embedding_dim(768)

    assert result == {"status": "unchanged", "dimension": 768, "data_cleared": False}
    statements = "\n".join(event[1] for event in events if event[0] == "execute")
    assert "DROP COLUMN" not in statements
    assert "DELETE FROM" not in statements
    assert connection.closed
