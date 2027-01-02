from __future__ import annotations

from typing import Any, Sequence

from .config import Settings
from .database import Database
from .embeddings import Embedder, build_embedder
from .vector_store import PostgresVectorStore, QdrantVectorStore, build_vector_store


RRF_K = 60


def merge_results(
    vector_results: Sequence[dict[str, Any]],
    keyword_results: Sequence[dict[str, Any]],
    *,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Fuse ranked vector and keyword legs with Reciprocal Rank Fusion.

    score(chunk) = Σ over legs 1/(RRF_K + rank). RRF needs no cross-leg score
    normalization: raw vector cosines and ts_rank values have incomparable
    scales, and chunks surfaced by both legs must outrank either leg alone.
    Raw per-leg scores are preserved for transparency; ``score`` is the RRF
    value.
    """
    items: dict[str, dict[str, Any]] = {}
    for rank, row in enumerate(vector_results):
        item = items.setdefault(row["chunk_id"], {})
        item.update(row)
        item["vector_score"] = float(row.get("vector_score", 0))
        item["_vector_rank"] = rank + 1
    for rank, row in enumerate(keyword_results):
        item = items.setdefault(row["chunk_id"], {})
        item.update(row)
        item["keyword_score"] = float(row.get("keyword_score", 0))
        item["_keyword_rank"] = rank + 1

    merged: list[dict[str, Any]] = []
    for item in items.values():
        rrf = 0.0
        vector_rank = item.pop("_vector_rank", None)
        keyword_rank = item.pop("_keyword_rank", None)
        if vector_rank is not None:
            rrf += 1.0 / (RRF_K + vector_rank)
        if keyword_rank is not None:
            rrf += 1.0 / (RRF_K + keyword_rank)
        item["score"] = rrf
        merged.append(item)
    merged.sort(
        key=lambda row: (row["score"], row.get("vector_score", 0.0)),
        reverse=True,
    )
    return merged[: max(1, limit)]


class SearchService:
    def __init__(
        self,
        settings: Settings,
        *,
        db: Database | None = None,
        embedder: Embedder | None = None,
        store: PostgresVectorStore | QdrantVectorStore | None = None,
    ) -> None:
        self.settings = settings
        self.db = db or Database(
            settings.database_url,
            embedding_dim=settings.embedding_dim,
            create_hnsw=settings.vector_store == "pgvector",
        )
        self.embedder = embedder or build_embedder(settings)
        self.store = store or build_vector_store(settings, self.db)

    def search(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        limit: int = 10,
        source_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if not query.strip():
            raise ValueError("Search query cannot be empty")
        if mode not in {"vector", "keyword", "hybrid"}:
            raise ValueError("Search mode must be vector, keyword, or hybrid")
        limit = max(1, min(100, limit))
        candidate_limit = min(500, limit * 5)
        vector_results: list[dict[str, Any]] = []
        keyword_results: list[dict[str, Any]] = []
        if mode in {"vector", "hybrid"}:
            vector = self.embedder.embed_query(query)
            vector_results = self.store.search(
                vector, source_id=source_id, limit=candidate_limit
            )
        if mode in {"keyword", "hybrid"}:
            keyword_results = self.db.keyword_search(
                query, source_id=source_id, limit=candidate_limit
            )
        results = merge_results(vector_results, keyword_results, limit=limit)
        # ponytail: RRF (1/(60+rank) ≈ 0.016) only makes sense across two legs.
        # Single-leg modes surface the raw cosine / ts_rank so the UI shows a
        # real similarity; drop this if the UI switches to showing vector_score.
        if mode == "vector":
            for row in results:
                row["score"] = row["vector_score"]
        elif mode == "keyword":
            for row in results:
                row["score"] = row["keyword_score"]
        return results

    def close(self) -> None:
        self.embedder.close()
        self.store.close()
