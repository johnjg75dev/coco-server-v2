"""Per-job structured log lines, persisted to Postgres.

Jobs run inside the worker process but the ingestion pipeline spans several
layers (worker, service, indexer, crawlers). A context variable carries the
current job ID; any layer can call ``job_log`` without threading the job ID
through its signature. ``job_log`` is a no-op when no job is bound (CLI runs,
tests) or when the database write fails — a logging failure must never kill
a job.
"""

from __future__ import annotations

import logging
from contextvars import ContextVar, Token

logger = logging.getLogger(__name__)

_current_job_id: ContextVar[str | None] = ContextVar("code_search_job_id", default=None)
_database = None  # Set by the worker before it runs a job; see bind/unbind.

MAX_MESSAGE = 4000


def bind(database, job_id: str) -> Token:
    global _database
    _database = database
    return _current_job_id.set(job_id)


def unbind(token: Token) -> None:
    global _database
    _current_job_id.reset(token)
    _database = None


def job_log(message: str, level: str = "info") -> None:
    job_id = _current_job_id.get()
    database = _database
    if not job_id or database is None:
        return
    try:
        database.log_job_event(job_id, str(message)[:MAX_MESSAGE], level=level)
    except Exception:
        logger.warning("Could not persist job event for job %s", job_id, exc_info=True)
