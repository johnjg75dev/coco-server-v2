from pathlib import Path

from code_search.config import Settings
from code_search.ingestion import IngestionService
from code_search.sources.arxiv import ArxivError, ArxivPaper


class FakeDB:
    def __init__(self):
        self.sources = []
        self.documents = []
        self.chunks = []

    def init(self):
        pass

    def upsert_source(self, **kwargs):
        self.sources.append(kwargs)

    def reset_source(self, source_id):
        pass

    def set_source_status(self, source_id, status):
        pass

    def insert_documents(self, documents):
        self.documents.extend(documents)

    def insert_chunks(self, chunks, vectors=None):
        self.chunks.extend(chunks)


class FakeStore:
    def __init__(self, db):
        self.db = db
        self.writes = []

    def prepare(self):
        pass

    def delete_source(self, source_id):
        pass

    def write(self, chunks, vectors):
        self.db.insert_chunks(chunks)
        self.writes.append((list(chunks), list(vectors)))

    def close(self):
        pass


class FakeEmbedder:
    def embed(self, texts, *, input_type=None, titles=None):
        return [[0.1, 0.2] for _ in texts]

    def close(self):
        pass


def test_arxiv_pdf_failure_falls_back_to_abstract(monkeypatch, tmp_path: Path):
    paper = ArxivPaper(
        versioned_id="1706.03762v2",
        title="Attention Is All You Need",
        abstract="A useful abstract for semantic search.",
        authors=["A. Author"],
    )
    monkeypatch.setattr("code_search.ingestion.fetch_arxiv_papers", lambda **_: [paper])

    def fail_pdf(*_, **__):
        raise ArxivError("scanned PDF")

    monkeypatch.setattr("code_search.ingestion.download_arxiv_pdf", fail_pdf)
    db = FakeDB()
    store = FakeStore(db)
    settings = Settings(
        database_url="unused",
        source_root=tmp_path,
        arxiv_delay=0,
        embedding_dim=2,
    )
    service = IngestionService(settings, db=db, embedder=FakeEmbedder(), store=store)
    try:
        stats = service.ingest_arxiv(paper_ids=["1706.03762"], include_pdf=True)
    finally:
        service.close()
    assert stats["sources"] == 1
    assert stats["files"] == 1
    assert stats["chunks"] >= 1
    assert db.sources[0]["type"] == "arxiv"
    assert db.documents[0].metadata["pdf_status"] == "abstract_fallback"
    assert db.documents[0].metadata["url"] == paper.abs_url
