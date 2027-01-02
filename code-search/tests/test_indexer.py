from code_search.indexer import Indexer
from code_search.models import stable_uuid


class FakeDB:
    def __init__(self):
        self.documents = []
        self.chunks = []

    def insert_documents(self, documents):
        self.documents.extend(documents)

    def insert_chunks(self, chunks, vectors=None):
        self.chunks.extend(chunks)


class FakeStore:
    def __init__(self, db):
        self.db = db
        self.writes = []

    def write(self, chunks, vectors):
        self.db.insert_chunks(chunks)
        self.writes.append((list(chunks), list(vectors)))


class FakeEmbedder:
    def embed(self, texts, *, input_type=None, titles=None):
        assert input_type == "document"
        return [[0.1, 0.2] for _ in texts]


def test_indexer_batches_documents_and_chunks():
    db = FakeDB()
    store = FakeStore(db)
    indexer = Indexer(
        db=db,
        store=store,
        embedder=FakeEmbedder(),
        source_id=stable_uuid("test", "source"),
        source_type="github",
        source_name="owner/repo",
        embed_batch_size=2,
    )
    indexer.add_text("a.c", "int a(void) { return 1; }\n", language="c")
    indexer.add_text("b.c", "int b(void) { return 2; }\n", language="c")
    indexer.close()
    assert len(db.documents) == 2
    assert len(db.chunks) == 2
    assert len(store.writes) == 1
    assert db.documents[0].content is None
    assert db.chunks[0].embedding_text.startswith("Source type: github")
