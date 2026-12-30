from code_search.database import Database


class _Cursor:
    def fetchone(self):
        return {"vector_type": "vector(512)"}


class _Connection:
    def __init__(self, events):
        self.events = events
        self.closed = False

    def execute(self, statement):
        self.events.append(("execute", statement))
        return _Cursor()

    def commit(self):
        self.events.append(("commit",))

    def rollback(self):
        self.events.append(("rollback",))

    def close(self):
        self.closed = True


def test_init_creates_extension_before_registering_vector(monkeypatch):
    events = []
    connection = _Connection(events)
    monkeypatch.setattr(
        "code_search.database.psycopg.connect",
        lambda *args, **kwargs: connection,
    )
    monkeypatch.setattr(
        "code_search.database.register_vector",
        lambda conn: events.append(("register", conn)),
    )

    Database("postgresql://unused", create_hnsw=False).init()

    assert events[0] == ("execute", "CREATE EXTENSION IF NOT EXISTS vector")
    assert events[1] == ("register", connection)
    assert connection.closed
