from __future__ import annotations

from typing import Any, Sequence

from .config import Settings
from .database import Database
from .embeddings import VoyageEmbedder
from .vector_store import PostgresVectorStore, QdrantVectorStore, build_vector_store


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def merge_results(
    vector_results: Sequence[dict[str, Any]],
    keyword_results: Sequence[dict[str, Any]],
    *,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Merge ranked vector and keyword results without duplicate chunks."""
    items: dict[str, dict[str, Any]] = {}
    for rank, row in enumerate(vector_results):
        item = items.setdefault(row["chunk_id"], {})
        item.update(row)
        item["vector_score"] = float(row.get("vector_score", 0))
        item["_vector_rank"] = rank
    max_keyword = max(
        (max(0.0, float(row.get("keyword_score", 0))) for row in keyword_results),
        default=1.0,
    ) or 1.0
    for rank, row in enumerate(keyword_results):
        item = items.setdefault(row["chunk_id"], {})
        item.update(row)
        item["keyword_score"] = float(row.get("keyword_score", 0))
        item["_keyword_rank"] = rank

    merged: list[dict[str, Any]] = []
    for item in items.values():
        vector_score = item.get("vector_score")
        keyword_score = item.get("keyword_score")
        if vector_score is not None and keyword_score is not None:
            keyword_component = _clamp(keyword_score / max_keyword)
            item["score"] = 0.75 * _clamp(vector_score) + 0.25 * keyword_component
        elif vector_score is not None:
            item["score"] = _clamp(vector_score)
        else:
            item["score"] = _clamp(keyword_score / max_keyword if keyword_score is not None else 0)
        item.pop("_vector_rank", None)
        item.pop("_keyword_rank", None)
        merged.append(item)
    merged.sort(
        key=lambda row: (
            row["score"],
            row.get("vector_score", 0),
            row.get("keyword_score", 0),
        ),
        reverse=True,
    )
    return merged[: max(1, limit)]


class SearchService:
    def __init__(
        self,
        settings: Settings,
        *,
        db: Database | None = None,
        embedder: VoyageEmbedder | None = None,
        store: PostgresVectorStore | QdrantVectorStore | None = None,
    ) -> None:
        self.settings = settings
        self.db = db or Database(
            settings.database_url,
            embedding_dim=settings.embedding_dim,
            create_hnsw=settings.vector_store == "pgvector",
        )
        self.embedder = embedder or VoyageEmbedder(
            settings.voyage_api_key,
            model=settings.voyage_model,
            dimension=settings.embedding_dim,
            base_url=settings.voyage_base_url,
            batch_size=settings.embedding_batch_size,
        )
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
        return merge_results(vector_results, keyword_results, limit=limit)

    def close(self) -> None:
        self.embedder.close()
        self.store.close()
