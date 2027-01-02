from __future__ import annotations

import logging
import os
import threading
from typing import Any, Callable

from .config import Settings
from .database import Database
from .ingestion import IngestionService


logger = logging.getLogger(__name__)


def redact_error(settings: Settings, exc: Exception) -> str:
    """Keep useful error context without returning configured credentials."""
    message = str(exc)[-2000:]
    secrets = [
        settings.api_key,
        settings.voyage_api_key,
        settings.github_token,
        settings.qdrant_api_key,
        os.getenv("POSTGRES_PASSWORD", ""),
        settings.database_url,
    ]
    for secret in secrets:
        if secret:
            message = message.replace(secret, "[redacted]")
    return message


def retry_delay(attempt: int, *, initial: float, maximum: float) -> float:
    """Return exponential backoff for a one-based failed attempt number."""
    if initial <= 0 or maximum <= 0:
        return 0.0
    # Avoid constructing an enormous integer for a corrupt/legacy attempt count.
    exponent = min(max(0, attempt - 1), 30)
    return min(maximum, initial * (2**exponent))


def dispatch_ingestion(service: IngestionService, kind: str, payload: dict[str, Any]) -> dict[str, int]:
    if kind == "github":
        return service.ingest_github(payload["repo"], payload.get("ref", "main"))
    if kind == "aosp":
        return service.ingest_aosp(
            branch=payload.get("branch"),
            projects=payload.get("projects"),
            manifest_url=payload.get("manifest_url"),
            allow_full=payload.get("allow_full"),
        )
    if kind == "website":
        return service.ingest_site(payload["url"], max_pages=payload.get("max_pages"))
    if kind == "arxiv":
        return service.ingest_arxiv(
            paper_ids=payload.get("paper_ids"),
            query=payload.get("query"),
            max_results=payload.get("max_results"),
            include_pdf=payload.get("include_pdf", True),
        )
    raise ValueError(f"Unknown ingestion kind: {kind}")


class _LeaseHeartbeat:
    def __init__(self, db: Database, job_id: str, lease_seconds: float) -> None:
        self.db = db
        self.job_id = job_id
        self.interval = max(1.0, lease_seconds / 3)
        self._stopped = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name=f"job-lease-{job_id}", daemon=True
        )

    def start(self) -> None:
        if hasattr(self.db, "heartbeat_job"):
            self._thread.start()

    def _run(self) -> None:
        while not self._stopped.wait(self.interval):
            try:
                self.db.heartbeat_job(
                    self.job_id, lease_seconds=max(1.0, self.interval * 3)
                )
            except Exception:
                # A transient Postgres error must not kill the ingestion job.
                # The next heartbeat or the lease recovery path will handle it.
                logger.warning("Could not renew lease for job %s", self.job_id, exc_info=True)

    def stop(self) -> None:
        self._stopped.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2)


class JobWorker:
    """A durable, single-worker execution loop backed by Postgres jobs."""

    def __init__(
        self,
        settings: Settings,
        *,
        db: Database | None = None,
        service_factory: Callable[[Settings], IngestionService] = IngestionService,
    ) -> None:
        self.settings = settings
        self.db = db or Database(
            settings.database_url,
            embedding_dim=settings.embedding_dim,
            create_hnsw=settings.vector_store == "pgvector",
        )
        self.service_factory = service_factory
        self._service: IngestionService | None = None
        self._stopped = threading.Event()
        self._db_initialized = False

    def _ensure_db_initialized(self) -> None:
        if not self._db_initialized:
            self.db.init()
            self._db_initialized = True

    def _get_service(self) -> IngestionService:
        if self._service is None:
            # Reuse the service (and therefore the local model) across jobs.
            self._service = self.service_factory(self.settings)
        return self._service

    def run_once(self) -> bool:
        """Claim and execute at most one job; return whether one was claimed."""
        self._ensure_db_initialized()
        job = self.db.claim_next_job(lease_seconds=self.settings.job_lease_seconds)
        if job is None:
            return False
        job_id = str(job["id"])
        kind = str(job["kind"])
        payload = job.get("payload") or {}
        attempts = int(job.get("attempts") or 1)
        max_attempts = int(job.get("max_attempts") or self.settings.job_max_attempts)
        if attempts > max_attempts:
            # claim_next_job also recovers expired running leases. Do not turn
            # an already exhausted lease into one more ingestion attempt.
            try:
                self.db.fail_job(
                    job_id,
                    "maximum ingestion attempts exhausted",
                    retry_delay=None,
                )
            except Exception:
                logger.exception("Could not record exhausted job %s", job_id)
            return True
        heartbeat = _LeaseHeartbeat(
            self.db, job_id, self.settings.job_lease_seconds
        )
        heartbeat.start()
        try:
            service = self._get_service()
            service.initialize()
            stats = dispatch_ingestion(service, kind, payload)
            self.db.succeed_job(job_id, stats)
        except Exception as exc:
            error = redact_error(self.settings, exc)
            delay = (
                None
                if attempts >= max_attempts
                else retry_delay(
                    attempts,
                    initial=self.settings.job_retry_interval,
                    maximum=self.settings.job_max_retry_interval,
                )
            )
            try:
                self.db.fail_job(job_id, error, retry_delay=delay)
            except Exception:
                # Leaving the lease in place is safer than losing the error:
                # another worker can recover the running row after it expires.
                logger.exception("Could not record failure for job %s", job_id)
            else:
                logger.warning(
                    "Job %s attempt %s/%s failed; retry delay=%s seconds: %s",
                    job_id,
                    attempts,
                    max_attempts,
                    delay if delay is not None else "final",
                    error,
                )
        finally:
            heartbeat.stop()
        return True

    def run_forever(self) -> None:
        logger.info(
            "Starting durable job worker (poll=%ss, retry=%ss, max_attempts=%s)",
            self.settings.job_poll_interval,
            self.settings.job_retry_interval,
            self.settings.job_max_attempts,
        )
        while not self._stopped.is_set():
            try:
                if not self.run_once():
                    self._stopped.wait(self.settings.job_poll_interval)
            except Exception:
                # Postgres can be temporarily unavailable during a deployment.
                # Keep the process alive and retry; queued rows remain durable.
                logger.exception("Job worker iteration failed")
                self._stopped.wait(self.settings.job_poll_interval)

    def stop(self) -> None:
        self._stopped.set()

    def close(self) -> None:
        self.stop()
        if self._service is not None:
            self._service.close()
            self._service = None
