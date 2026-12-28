from __future__ import annotations

import time
from typing import Any, Sequence

from .config import Settings
from .database import Database
from .models import ChunkRecord


class PostgresVectorStore:
    store_type = "pgvector"

    def __init__(self, db: Database) -> None:
        self.db = db

    def prepare(self) -> None:
        # Database.init creates the extension, table, and HNSW index.
        return None

    def delete_source(self, source_id: str) -> None:
        # Postgres rows are removed by Database.reset_source/delete_source.
        return None

    def write(
        self, chunks: Sequence[ChunkRecord], vectors: Sequence[Sequence[float]]
    ) -> None:
        self.db.insert_chunks(chunks, vectors)

    def search(
        self, vector: Sequence[float], *, source_id: str | None, limit: int
    ) -> list[dict[str, Any]]:
        return self.db.vector_search(vector, source_id=source_id, limit=limit)

    def close(self) -> None:
        return None


class QdrantVectorStore:
    store_type = "qdrant"

    def __init__(
        self,
        db: Database,
        *,
        url: str,
        api_key: str = "",
        collection: str = "code_chunks",
        dimension: int = 512,
    ) -> None:
        from qdrant_client import QdrantClient, models

        self.db = db
        self.collection = collection
        self.dimension = dimension
        self.models = models
        self.client = QdrantClient(url=url, api_key=api_key or None, timeout=30)

    def prepare(self) -> None:
        models = self.models
        # Compose can start the app before Qdrant has opened its port. Retry
        # only the initial connection; configuration errors are not hidden.
        last_error: Exception | None = None
        for attempt in range(12):
            try:
                existing = {item.name for item in self.client.get_collections().collections}
                break
            except Exception as exc:  # Qdrant uses several transport exception types.
                last_error = exc
                if attempt == 11:
                    raise
                time.sleep(5)
        else:  # pragma: no cover - the final iteration raises above
            raise last_error or RuntimeError("Qdrant is unavailable")
        if self.collection not in existing:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(
                    size=self.dimension, distance=models.Distance.COSINE
                ),
            )
            return
        info = self.client.get_collection(self.collection)
        vectors = info.config.params.vectors
        if isinstance(vectors, dict):
            # Qdrant normally returns a single VectorParams object for a
            # single-vector collection; handle named configurations too.
            for value in vectors.values():
                if hasattr(value, "size") and value.size != self.dimension:
                    raise ValueError("Qdrant collection has a different vector dimension")
                if isinstance(value, dict) and value.get("size", self.dimension) != self.dimension:
                    raise ValueError("Qdrant collection has a different vector dimension")
        elif hasattr(vectors, "size") and vectors.size != self.dimension:
            raise ValueError(
                f"Qdrant collection has dimension {vectors.size}, expected {self.dimension}"
            )

    def _source_filter(self, source_id: str | None):
        if not source_id:
            return None
        models = self.models
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="source_id", match=models.MatchValue(value=source_id)
                )
            ]
        )

    def delete_source(self, source_id: str) -> None:
        models = self.models
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(filter=self._source_filter(source_id)),
            wait=True,
        )

    def write(
        self, chunks: Sequence[ChunkRecord], vectors: Sequence[Sequence[float]]
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("The number of vectors must match the number of chunks")
        # Keep the canonical text and metadata in Postgres, not duplicated in
        # Qdrant payloads. The chunk ID is the join key.
        self.db.insert_chunks(chunks)
        models = self.models
        points = [
            models.PointStruct(
                id=item.id,
                vector=list(vector),
                payload={
                    "chunk_id": item.id,
                    "source_id": item.source_id,
                    "document_id": item.document_id,
                    "chunk_index": item.chunk_index,
                },
            )
            for item, vector in zip(chunks, vectors)
        ]
        if points:
            self.client.upsert(
                collection_name=self.collection, points=points, wait=True
            )

    def search(
        self, vector: Sequence[float], *, source_id: str | None, limit: int
    ) -> list[dict[str, Any]]:
        response = self.client.query_points(
            collection_name=self.collection,
            query=list(vector),
            query_filter=self._source_filter(source_id),
            limit=max(1, limit),
            with_payload=True,
            with_vectors=False,
        )
        points = response.points
        ids = [str(point.id) for point in points]
        rows = {row["chunk_id"]: row for row in self.db.get_chunks_by_ids(ids)}
        results = []
        for point in points:
            row = rows.get(str(point.id))
            if row is not None:
                row["vector_score"] = float(point.score)
                results.append(row)
        return results

    def close(self) -> None:
        self.client.close()


def build_vector_store(settings: Settings, db: Database):
    if settings.vector_store == "pgvector":
        return PostgresVectorStore(db)
    return QdrantVectorStore(
        db,
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        collection=settings.qdrant_collection,
        dimension=settings.embedding_dim,
    )
