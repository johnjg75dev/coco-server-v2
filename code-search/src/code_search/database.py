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
                payload JSONB NOT NULL DEFAULT '{}'::jsonb,
                status TEXT NOT NULL DEFAULT 'queued',
                attempts INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 5,
                error TEXT,
                stats JSONB NOT NULL DEFAULT '{}'::jsonb,
                next_attempt_at TIMESTAMPTZ,
                lease_expires_at TIMESTAMPTZ,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                started_at TIMESTAMPTZ,
                finished_at TIMESTAMPTZ
            )
            """,
            # CREATE TABLE IF NOT EXISTS does not migrate an existing job
            # table. These additive alterations keep upgrades non-destructive.
            "ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS payload JSONB NOT NULL DEFAULT '{}'::jsonb",
            "ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS attempts INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS max_attempts INTEGER NOT NULL DEFAULT 5",
            "ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS next_attempt_at TIMESTAMPTZ",
            "ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS lease_expires_at TIMESTAMPTZ",
            "ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT now()",
            "CREATE INDEX IF NOT EXISTS documents_source_idx ON documents(source_id)",
            "CREATE INDEX IF NOT EXISTS chunks_source_idx ON chunks(source_id)",
            "CREATE INDEX IF NOT EXISTS chunks_search_idx ON chunks USING GIN(search_vector)",
            "CREATE INDEX IF NOT EXISTS ingestion_jobs_queue_idx ON ingestion_jobs(status, next_attempt_at, created_at)",
            "CREATE INDEX IF NOT EXISTS ingestion_jobs_lease_idx ON ingestion_jobs(status, lease_expires_at)",
            """
            CREATE TABLE IF NOT EXISTS worker_heartbeats (
                worker_id TEXT PRIMARY KEY,
                hostname TEXT NOT NULL,
                pid INTEGER NOT NULL,
                started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                last_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                current_job_id TEXT,
                jobs_succeeded INTEGER NOT NULL DEFAULT 0,
                jobs_failed INTEGER NOT NULL DEFAULT 0
            )
            """,
            "CREATE INDEX IF NOT EXISTS worker_heartbeats_seen_idx ON worker_heartbeats(last_seen_at)",
            """
            CREATE TABLE IF NOT EXISTS job_events (
                id BIGSERIAL PRIMARY KEY,
                job_id TEXT NOT NULL REFERENCES ingestion_jobs(id) ON DELETE CASCADE,
                level TEXT NOT NULL DEFAULT 'info',
                message TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """,
            "CREATE INDEX IF NOT EXISTS job_events_job_idx ON job_events(job_id, id)",
            """
            CREATE TABLE IF NOT EXISTS users (
                id BIGSERIAL PRIMARY KEY,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                settings JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                expires_at TIMESTAMPTZ NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS sessions_expiry_idx ON sessions(expires_at)",
        ]
        with self.connection(register_pgvector=False) as conn:
            # app and worker can start simultaneously during the first deploy.
            # Serialize schema changes so concurrent IF NOT EXISTS statements
            # cannot race with one another.
            conn.execute("SELECT pg_advisory_xact_lock(734921)")
            # register_vector() inspects pg_type. Create the extension first,
            # then register it before executing any statement that uses vector values.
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

    def create_job(
        self,
        job_id: str,
        kind: str,
        payload: dict[str, Any] | None = None,
        *,
        max_attempts: int = 5,
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO ingestion_jobs (id, kind, payload, max_attempts, next_attempt_at)
                VALUES (%s, %s, %s::jsonb, %s, now())
                ON CONFLICT (id) DO NOTHING
                """,
                (job_id, kind, Jsonb(payload or {}), max(1, max_attempts)),
            )

    def claim_next_job(self, *, lease_seconds: float = 900) -> dict[str, Any] | None:
        """Atomically claim one due job or one abandoned worker lease."""
        with self.connection() as conn:
            row = conn.execute(
                """
                WITH next_job AS (
                    SELECT id
                    FROM ingestion_jobs
                    WHERE (
                        status = 'queued'
                        AND (next_attempt_at IS NULL OR next_attempt_at <= now())
                    ) OR (
                        status = 'running'
                        AND (lease_expires_at IS NULL OR lease_expires_at <= now())
                    )
                    ORDER BY created_at, id
                    FOR UPDATE SKIP LOCKED
                    LIMIT 1
                )
                UPDATE ingestion_jobs AS job
                SET status = 'running',
                    attempts = job.attempts + 1,
                    started_at = COALESCE(job.started_at, now()),
                    finished_at = NULL,
                    error = NULL,
                    lease_expires_at = now() + (%s * interval '1 second'),
                    updated_at = now()
                FROM next_job
                WHERE job.id = next_job.id
                RETURNING job.*
                """,
                (max(1.0, lease_seconds),),
            ).fetchone()
        return dict(row) if row else None

    def heartbeat_job(self, job_id: str, *, lease_seconds: float = 900) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE ingestion_jobs
                SET lease_expires_at = now() + (%s * interval '1 second'), updated_at = now()
                WHERE id = %s AND status = 'running'
                """,
                (max(1.0, lease_seconds), job_id),
            )

    def succeed_job(self, job_id: str, stats: dict[str, int] | None = None) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'succeeded', stats = %s, error = NULL,
                    finished_at = now(), next_attempt_at = NULL,
                    lease_expires_at = NULL, updated_at = now()
                WHERE id = %s AND status = 'running'
                """,
                (Jsonb(stats or {}), job_id),
            )

    def fail_job(
        self,
        job_id: str,
        error: str,
        *,
        retry_delay: float | None = None,
    ) -> None:
        """Mark a job failed, or requeue it with a persistent retry time."""
        with self.connection() as conn:
            if retry_delay is None:
                conn.execute(
                    """
                    UPDATE ingestion_jobs
                    SET status = 'failed', error = %s, finished_at = now(),
                        next_attempt_at = NULL, lease_expires_at = NULL, updated_at = now()
                    WHERE id = %s AND status = 'running'
                    """,
                    (error, job_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE ingestion_jobs
                    SET status = 'queued', error = %s, finished_at = NULL,
                        next_attempt_at = now() + (%s * interval '1 second'),
                        lease_expires_at = NULL, updated_at = now()
                    WHERE id = %s AND status = 'running'
                    """,
                    (error, max(0.0, retry_delay), job_id),
                )

    def retry_job(self, job_id: str) -> dict[str, Any] | None:
        """Manually requeue a permanently failed job with a fresh attempt budget."""
        with self.connection() as conn:
            row = conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'queued', attempts = 0, error = NULL,
                    next_attempt_at = now(), finished_at = NULL,
                    lease_expires_at = NULL, updated_at = now()
                WHERE id = %s AND status = 'failed'
                RETURNING *
                """,
                (job_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_jobs(
        self, *, status: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        with self.connection() as conn:
            if status:
                rows = conn.execute(
                    """
                    SELECT * FROM ingestion_jobs
                    WHERE status = %s ORDER BY created_at DESC LIMIT %s
                    """,
                    (status, max(1, min(1000, limit))),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM ingestion_jobs
                    ORDER BY created_at DESC LIMIT %s
                    """,
                    (max(1, min(1000, limit)),),
                ).fetchall()
        return [dict(row) for row in rows]

    # These two methods remain for callers of the original small job API.
    # New workers use claim_next_job/succeed_job/fail_job instead.
    def start_job(self, job_id: str) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'running', started_at = now(), finished_at = NULL,
                    error = NULL, lease_expires_at = now() + interval '15 minutes',
                    updated_at = now()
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
                SET status = %s, stats = %s, error = %s, finished_at = now(),
                    next_attempt_at = NULL, lease_expires_at = NULL, updated_at = now()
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

    def job_status_counts(self) -> dict[str, int]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT status, count(*) AS count FROM ingestion_jobs GROUP BY status"
            ).fetchall()
        counts = {str(row["status"]): int(row["count"]) for row in rows}
        return {
            status: counts.get(status, 0)
            for status in ("queued", "running", "succeeded", "failed")
        }

    def record_worker_heartbeat(
        self,
        worker_id: str,
        hostname: str,
        pid: int,
        current_job_id: str | None = None,
        *,
        succeeded_delta: int = 0,
        failed_delta: int = 0,
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO worker_heartbeats (
                    worker_id, hostname, pid, current_job_id,
                    jobs_succeeded, jobs_failed
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (worker_id) DO UPDATE SET
                    hostname = EXCLUDED.hostname,
                    pid = EXCLUDED.pid,
                    current_job_id = EXCLUDED.current_job_id,
                    last_seen_at = now(),
                    jobs_succeeded = worker_heartbeats.jobs_succeeded + %s,
                    jobs_failed = worker_heartbeats.jobs_failed + %s
                """,
                (
                    worker_id,
                    hostname,
                    int(pid),
                    current_job_id,
                    max(0, succeeded_delta),
                    max(0, failed_delta),
                    max(0, succeeded_delta),
                    max(0, failed_delta),
                ),
            )

    def list_workers(self, *, limit: int = 100) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM worker_heartbeats
                ORDER BY last_seen_at DESC LIMIT %s
                """,
                (max(1, min(1000, limit)),),
            ).fetchall()
        return [dict(row) for row in rows]

    def latest_worker_heartbeat(self, hostname: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM worker_heartbeats
                WHERE hostname = %s
                ORDER BY last_seen_at DESC LIMIT 1
                """,
                (hostname,),
            ).fetchone()
        return dict(row) if row else None

    def count_users(self) -> int:
        with self.connection() as conn:
            row = conn.execute("SELECT count(*) AS count FROM users").fetchone()
        return int(row["count"])

    def create_user(self, username: str, password_hash: str) -> dict[str, Any]:
        with self.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO users (username, password_hash)
                VALUES (%s, %s)
                RETURNING id, username, settings, created_at
                """,
                (username, password_hash),
            ).fetchone()
        return dict(row)

    def get_user_by_username(self, username: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = %s", (username,)
            ).fetchone()
        return dict(row) if row else None

    def create_session(self, user_id: int, *, ttl_seconds: int) -> tuple[str, Any]:
        from .auth import SESSION_TTL_SECONDS, SESSION_COOKIE, hash_session_token, new_session_token

        token = new_session_token()
        ttl = ttl_seconds or SESSION_TTL_SECONDS
        with self.connection() as conn:
            conn.execute(
                "DELETE FROM sessions WHERE expires_at <= now()"
            )
            row = conn.execute(
                """
                INSERT INTO sessions (token_hash, user_id, expires_at)
                VALUES (%s, %s, now() + (%s * interval '1 second'))
                RETURNING expires_at
                """,
                (hash_session_token(token), user_id, ttl),
            ).fetchone()
        return token, row["expires_at"]

    def get_session_user(self, token: str) -> dict[str, Any] | None:
        from .auth import hash_session_token

        token_hash = hash_session_token(token)
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.username, u.settings, u.created_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = %s AND s.expires_at > now()
                """,
                (token_hash,),
            ).fetchone()
        return dict(row) if row else None

    def delete_session(self, token: str) -> None:
        from .auth import hash_session_token

        with self.connection() as conn:
            conn.execute(
                "DELETE FROM sessions WHERE token_hash = %s",
                (hash_session_token(token),),
            )

    def get_user_settings(self, user_id: int) -> dict[str, Any]:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT settings FROM users WHERE id = %s", (user_id,)
            ).fetchone()
        return dict(row["settings"]) if row and row["settings"] else {}

    def set_user_settings(self, user_id: int, settings: dict[str, Any]) -> None:
        with self.connection() as conn:
            conn.execute(
                "UPDATE users SET settings = %s WHERE id = %s",
                (Jsonb(settings), user_id),
            )

    def reset_embedding_dim(self, dimension: int) -> dict[str, Any]:
        """Retype chunks.embedding to `dimension`. Destructive and explicit.

        Called only via the `reset-embeddings` CLI with an explicit --yes. The
        vector column cannot be retyped in place, so it is dropped and recreated
        as vector(dimension); all rows in chunks and documents are deleted
        because 512-dim vectors cannot be reused for a 768-dim model. The HNSW
        index is recreated for the new column.
        """
        dim = int(dimension)
        if dim <= 0:
            raise ValueError("EMBEDDING_DIM must be a positive integer")
        with self.connection(register_pgvector=False) as conn:
            row = conn.execute(
                """
                SELECT atttypmod FROM pg_attribute
                WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'
                """,
            ).fetchone()
            if row is None:
                raise RuntimeError("chunks.embedding not found; is the schema initialized?")
            current = int(row["atttypmod"])
            if current == dim:
                return {"status": "unchanged", "dimension": dim, "data_cleared": False}
            conn.execute("ALTER TABLE chunks DROP COLUMN embedding")
            conn.execute(f"ALTER TABLE chunks ADD COLUMN embedding vector({dim})")
            chunks_deleted = conn.execute(
                "DELETE FROM chunks"
            ).rowcount
            documents_deleted = conn.execute(
                "DELETE FROM documents"
            ).rowcount
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
                ON chunks USING hnsw (embedding vector_cosine_ops)
                """
            )
            return {
                "status": "rebuilt",
                "previous_dimension": current,
                "dimension": dim,
                "chunks_deleted": chunks_deleted,
                "documents_deleted": documents_deleted,
                "data_cleared": True,
            }

    def delete_worker_heartbeat(self, worker_id: str) -> None:
        with self.connection() as conn:
            conn.execute(
                "DELETE FROM worker_heartbeats WHERE worker_id = %s",
                (worker_id,),
            )

    def log_job_event(self, job_id: str, message: str, *, level: str = "info") -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO job_events (job_id, level, message)
                VALUES (%s, %s, %s)
                """,
                (job_id, level, str(message)[:4000]),
            )

    def list_job_events(self, job_id: str, *, limit: int = 500) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, job_id, level, message, created_at
                FROM job_events
                WHERE job_id = %s
                ORDER BY id
                LIMIT %s
                """,
                (job_id, max(1, min(1000, limit))),
            ).fetchall()
        return [dict(row) for row in rows]
