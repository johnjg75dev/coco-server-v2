"""Docker HEALTHCHECK for the durable job worker.

The worker never serves HTTP, so the image's server healthcheck does not
apply to it. This command verifies worker liveness by checking that the
worker's Postgres heartbeat is fresh. It is intentionally quiet and never
prints connection details; exit code 0 means healthy, 1 means unhealthy.
"""

from __future__ import annotations

import socket
import sys
from datetime import datetime, timezone
from typing import Any

from .config import load_settings
from .database import Database


def heartbeat_age_seconds(
    row: dict[str, Any], now: datetime | None = None
) -> float | None:
    last_seen = row.get("last_seen_at") if row else None
    if not isinstance(last_seen, datetime):
        return None
    if last_seen.tzinfo is None:
        last_seen = last_seen.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    return max(0.0, (now - last_seen).total_seconds())


def is_healthy(
    row: dict[str, Any] | None,
    *,
    now: datetime | None,
    stale_after_seconds: float,
) -> bool:
    age = heartbeat_age_seconds(row or {}, now)
    return age is not None and age <= stale_after_seconds


def main() -> int:
    try:
        settings = load_settings()
        db = Database(
            settings.database_url,
            embedding_dim=settings.embedding_dim,
            create_hnsw=settings.vector_store == "pgvector",
        )
        row = db.latest_worker_heartbeat(socket.gethostname())
    except Exception:
        print("worker healthcheck: could not read worker heartbeat", file=sys.stderr)
        return 1
    stale = settings.worker_heartbeat_stale_seconds
    if not is_healthy(row, now=None, stale_after_seconds=stale):
        age = heartbeat_age_seconds(row or {})
        detail = f"age={age:.0f}s" if age is not None else "no heartbeat recorded"
        print(f"worker healthcheck: stale ({detail}, limit={stale:.0f}s)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
