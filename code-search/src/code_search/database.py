from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any, Iterable, Sequence

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .models import ChunkRecord, DocumentRecord


def vector_to_string(vector: Sequence[float]) -> str:
    values = []
    for value in vector:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Embedding vectors must contain only finite numbers")
        values.append(format(number, ".9g"))
    return "[" + ",".join(values) + "]"


class Database:
    def __init__(self, dsn: str, *, embedding_dim: int = 512, create_hnsw: bool = True) -> None:
        if not dsn:
            raise ValueError("DATABASE_URL is required")
        self.dsn = dsn
        self.embedding_dim = embedding_dim
        self.create_hnsw = create_hnsw

    @contextmanager
    def connection(self, *, register_pgvector: bool = True):
        conn = psycopg.connect(self.dsn, row_factory=dict_row)
        try:
            if register_pgvector:
                register_vector(conn)
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init(self) -> None:
        dim = self.embedding_dim
        statements = [
            """
            CREATE TABLE IF NOT EXISTS sources (
                id TEXT PRIMARY KEY,
                type TEXT NOT NULL,
                name TEXT NOT NULL,
                ref TEXT,
                url TEXT,
                status TEXT NOT NULL DEFAULT 'pending',
                metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
                path TEXT NOT NULL,
                title TEXT,
                content TEXT,
                content_hash TEXT NOT NULL,
                content_length INTEGER NOT NULL,
                metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                UNIQUE (source_id, path)
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                source_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                start_line INTEGER,
                end_line INTEGER,
                symbol TEXT,
                embedding vector({dim}),
                search_vector tsvector GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                UNIQUE (document_id, chunk_index)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS ingestion_jobs (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued',
                error TEXT,
                stats JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                started_at TIMESTAMPTZ,
                finished_at TIMESTAMPTZ
            )
            """,
            "CREATE INDEX IF NOT EXISTS documents_source_idx ON documents(source_id)",
            "CREATE INDEX IF NOT EXISTS chunks_source_idx ON chunks(source_id)",
            "CREATE INDEX IF NOT EXISTS chunks_search_idx ON chunks USING GIN(search_vector)",
        ]
        with self.connection(register_pgvector=False) as conn:
            # register_vector() queries pg_type, so create the extension first.
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            register_vector(conn)
            for statement in statements:
                conn.execute(statement)
            if self.create_hnsw:
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
                    ON chunks USING hnsw (embedding vector_cosine_ops)
                    WITH (m = 16, ef_construction = 64)
                    """
                )
            # Do not silently mix vectors with different dimensions in an
            # existing installation. This check is intentionally explicit.
            row = conn.execute(
                """
                SELECT format_type(atttypid, atttypmod) AS vector_type
                FROM pg_attribute
                WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'
                """
            ).fetchone()
            if row and row.get("vector_type") != f"vector({dim})":
                raise ValueError(
                    f"Existing chunks.embedding is {row.get('vector_type')}, "
                    f"but EMBEDDING_DIM={dim}; use a new database or migrate deliberately"
                )

    def health(self) -> bool:
        with self.connection() as conn:
            conn.execute("SELECT 1").fetchone()
        return True

    def upsert_source(
        self,
        *,
        id: str,
        type: str,
        name: str,
        ref: str | None = None,
        url: str | None = None,
        status: str = "pending",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO sources (id, type, name, ref, url, status, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    type = EXCLUDED.type,
                    name = EXCLUDED.name,
                    ref = EXCLUDED.ref,
                    url = EXCLUDED.url,
                    status = EXCLUDED.status,
                    metadata = EXCLUDED.metadata,
                    updated_at = now()
                """,
                (id, type, name, ref, url, status, Jsonb(metadata or {})),
            )

    def set_source_status(self, source_id: str, status: str) -> None:
        with self.connection() as conn:
            conn.execute(
                "UPDATE sources SET status = %s, updated_at = now() WHERE id = %s",
                (status, source_id),
            )

    def reset_source(self, source_id: str) -> None:
        # Keep the sources row so a failed reindex remains visible in the UI.
        with self.connection() as conn:
            conn.execute("DELETE FROM chunks WHERE source_id = %s", (source_id,))
            conn.execute("DELETE FROM documents WHERE source_id = %s", (source_id,))

    def delete_source(self, source_id: str) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM sources WHERE id = %s", (source_id,))

    def insert_documents(self, documents: Iterable[DocumentRecord]) -> None:
        rows = [
            (
                item.id,
                item.source_id,
                item.path,
                item.title,
                item.content,
                item.content_hash,
                item.content_length,
                Jsonb(item.metadata),
            )
            for item in documents
        ]
        if not rows:
            return
        with self.connection() as conn:
            with conn.cursor() as cursor:
                cursor.executemany(
                    """
                    INSERT INTO documents (
                        id, source_id, path, title, content, content_hash,
                        content_length, metadata
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (id) DO UPDATE SET
                        path = EXCLUDED.path,
                        title = EXCLUDED.title,
                        content = EXCLUDED.content,
                        content_hash = EXCLUDED.content_hash,
                        content_length = EXCLUDED.content_length,
                        metadata = EXCLUDED.metadata,
                        updated_at = now()
                    """,
                    rows,
                )

    def insert_chunks(
        self,
        chunks: Iterable[ChunkRecord],
        vectors: Sequence[Sequence[float]] | None = None,
    ) -> None:
        items = list(chunks)
        if vectors is not None and len(vectors) != len(items):
            raise ValueError("The number of vectors must match the number of chunks")
        if not items:
            return
        base_rows = [
            (
                item.id,
                item.document_id,
                item.source_id,
                item.chunk_index,
                item.content,
                item.start_line,
                item.end_line,
                item.symbol,
            )
            for item in items
        ]
        with self.connection() as conn, conn.cursor() as cursor:
            if vectors is None:
                # Qdrant mode has no pgvector value to adapt. Omitting the
                # column is safer than relying on a typed NULL parameter.
                cursor.executemany(
                    """
                    INSERT INTO chunks (
                        id, document_id, source_id, chunk_index, content,
                        start_line, end_line, symbol
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (id) DO UPDATE SET
                        document_id = EXCLUDED.document_id,
                        source_id = EXCLUDED.source_id,
                        chunk_index = EXCLUDED.chunk_index,
                        content = EXCLUDED.content,
                        start_line = EXCLUDED.start_line,
                        end_line = EXCLUDED.end_line,
                        symbol = EXCLUDED.symbol,
                        embedding = NULL
                    """,
                    base_rows,
                )
            else:
                rows = [
                    (*row, vector_to_string(vectors[index]))
                    for index, row in enumerate(base_rows)
                ]
                cursor.executemany(
                    """
                    INSERT INTO chunks (
                        id, document_id, source_id, chunk_index, content,
                        start_line, end_line, symbol, embedding
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                    ON CONFLICT (id) DO UPDATE SET
                        document_id = EXCLUDED.document_id,
                        source_id = EXCLUDED.source_id,
                        chunk_index = EXCLUDED.chunk_index,
                        content = EXCLUDED.content,
                        start_line = EXCLUDED.start_line,
                        end_line = EXCLUDED.end_line,
                        symbol = EXCLUDED.symbol,
                        embedding = EXCLUDED.embedding
                    """,
                    rows,
                )

    @staticmethod
    def _chunk_select() -> str:
        return """
            chunks.id AS chunk_id,
            chunks.document_id,
            chunks.source_id,
            chunks.chunk_index,
            chunks.content,
            chunks.start_line,
            chunks.end_line,
            chunks.symbol,
            documents.path,
            documents.title,
            documents.metadata
        """

    def keyword_search(
        self, query: str, *, source_id: str | None = None, limit: int = 20
    ) -> list[dict[str, Any]]:
        if not query.strip():
            return []
        source_clause = "AND chunks.source_id = %s" if source_id else ""
        params: list[Any] = [query]
        if source_id:
            params.append(source_id)
        params.append(max(1, limit))
        with self.connection() as conn:
            rows = conn.execute(
                f"""
                WITH search_query AS (
                    SELECT websearch_to_tsquery('simple', %s) AS query
                )
                SELECT {self._chunk_select()},
                       ts_rank_cd(chunks.search_vector, search_query.query) AS keyword_score
                FROM chunks
                CROSS JOIN search_query
                JOIN documents ON documents.id = chunks.document_id
                WHERE chunks.search_vector @@ search_query.query
                  {source_clause}
                ORDER BY keyword_score DESC
                LIMIT %s
                """,
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def vector_search(
        self, vector: Sequence[float], *, source_id: str | None = None, limit: int = 20
    ) -> list[dict[str, Any]]:
        source_clause = "AND chunks.source_id = %s" if source_id else ""
        params: list[Any] = [vector_to_string(vector)]
        if source_id:
            params.append(source_id)
        params.append(max(1, limit))
        with self.connection() as conn:
            rows = conn.execute(
                f"""
                WITH query_vector AS (SELECT %s::vector AS value)
                SELECT {self._chunk_select()},
                       1 - (chunks.embedding <=> query_vector.value) AS vector_score
                FROM chunks
                CROSS JOIN query_vector
                JOIN documents ON documents.id = chunks.document_id
                WHERE chunks.embedding IS NOT NULL
                  {source_clause}
                ORDER BY chunks.embedding <=> query_vector.value
                LIMIT %s
                """,
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def get_chunks_by_ids(self, ids: Sequence[str]) -> list[dict[str, Any]]:
        if not ids:
            return []
        with self.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT {self._chunk_select()}
                FROM chunks
                JOIN documents ON documents.id = chunks.document_id
                WHERE chunks.id = ANY(%s::text[])
                """,
                (list(ids),),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_sources(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, type, name, ref, url, status, metadata, created_at, updated_at
                FROM sources ORDER BY updated_at DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def create_job(self, job_id: str, kind: str) -> None:
        with self.connection() as conn:
            conn.execute(
                "INSERT INTO ingestion_jobs (id, kind) VALUES (%s, %s)",
                (job_id, kind),
            )

    def start_job(self, job_id: str) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'running', started_at = now(), finished_at = NULL, error = NULL
                WHERE id = %s
                """,
                (job_id,),
            )

    def finish_job(
        self,
        job_id: str,
        *,
        status: str,
        stats: dict[str, int] | None = None,
        error: str | None = None,
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = %s, stats = %s, error = %s, finished_at = now()
                WHERE id = %s
                """,
                (status, Jsonb(stats or {}), error, job_id),
            )

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE id = %s", (job_id,)
            ).fetchone()
        return dict(row) if row else None
