from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import code_search.api as api
import code_search.healthcheck as healthcheck
from code_search.config import Settings
from code_search.worker import JobWorker


class FakeDB:
    def __init__(self, job=None):
        self.job = job
        self.recorded = []
        self.deleted = []

    def init(self):
        pass

    def claim_next_job(self, *, lease_seconds):
        return self.job

    def succeed_job(self, job_id, stats):
        self.job = None

    def fail_job(self, job_id, error, *, retry_delay):
        self.job = None

    def heartbeat_job(self, job_id, *, lease_seconds):
        pass

    def record_worker_heartbeat(
        self,
        worker_id,
        hostname,
        pid,
        current_job_id,
        *,
        succeeded_delta=0,
        failed_delta=0,
    ):
        self.recorded.append(
            {
                "worker_id": worker_id,
                "hostname": hostname,
                "pid": pid,
                "current_job_id": current_job_id,
                "succeeded_delta": succeeded_delta,
                "failed_delta": failed_delta,
            }
        )

    def delete_worker_heartbeat(self, worker_id):
        self.deleted.append(worker_id)


class FakeService:
    def __init__(self, settings):
        self.initialized = False

    def initialize(self):
        self.initialized = True

    def ingest_github(self, repo, ref):
        return {"sources": 1, "files": 2, "chunks": 3, "skipped": 0}

    def close(self):
        pass


def make_settings():
    return Settings(
        database_url="postgresql://unused",
        job_retry_interval=10,
        job_max_retry_interval=40,
        job_max_attempts=3,
        job_lease_seconds=30,
        worker_heartbeat_interval=60.0,
    )


def make_job(attempts=1):
    return {
        "id": "job-1",
        "kind": "github",
        "payload": {"repo": "owner/repo", "ref": "main"},
        "attempts": attempts,
        "max_attempts": 3,
    }


def test_worker_records_claim_counts_and_cleanup():
    db = FakeDB(make_job())
    worker = JobWorker(
        make_settings(), db=db, service_factory=lambda settings: FakeService(settings)
    )

    assert worker.run_once() is True

    claimed = db.recorded[0]
    assert claimed["current_job_id"] == "job-1"
    assert claimed["succeeded_delta"] == 0
    finished = db.recorded[-1]
    assert finished["worker_id"] == claimed["worker_id"]
    assert finished["current_job_id"] is None
    assert finished["succeeded_delta"] == 1
    assert finished["failed_delta"] == 0
    assert worker.worker_id

    worker.close()
    assert db.deleted == [worker.worker_id]


def test_worker_records_failure_counts():
    class FailingService(FakeService):
        def ingest_github(self, repo, ref):
            raise RuntimeError("boom")

    db = FakeDB(make_job())
    worker = JobWorker(
        make_settings(), db=db, service_factory=lambda settings: FailingService(settings)
    )

    assert worker.run_once() is True

    finished = db.recorded[-1]
    assert finished["current_job_id"] is None
    assert finished["failed_delta"] == 1
    assert finished["succeeded_delta"] == 0


def _heartbeat_row(seconds_ago):
    return {"last_seen_at": datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)}


def test_healthcheck_is_healthy_only_with_fresh_heartbeat():
    assert healthcheck.is_healthy(_heartbeat_row(5), now=None, stale_after_seconds=45)
    assert not healthcheck.is_healthy(_heartbeat_row(120), now=None, stale_after_seconds=45)
    assert not healthcheck.is_healthy(None, now=None, stale_after_seconds=45)
    assert healthcheck.heartbeat_age_seconds({}) is None


def test_healthcheck_main_exit_codes(monkeypatch):
    settings = Settings(database_url="postgresql://unused", worker_heartbeat_stale_seconds=45)

    class FakeHealthDB:
        row = None
        error = None

        def __init__(self, *args, **kwargs):
            pass

        def latest_worker_heartbeat(self, hostname):
            if self.error:
                raise self.error
            return self.row

    monkeypatch.setattr(healthcheck, "load_settings", lambda: settings)
    monkeypatch.setattr(healthcheck, "Database", FakeHealthDB)
    monkeypatch.setattr(healthcheck.socket, "gethostname", lambda: "test-host")

    FakeHealthDB.row = _heartbeat_row(5)
    FakeHealthDB.error = None
    assert healthcheck.main() == 0

    FakeHealthDB.row = _heartbeat_row(120)
    assert healthcheck.main() == 1

    FakeHealthDB.row = None
    assert healthcheck.main() == 1

    FakeHealthDB.error = RuntimeError("connection refused")
    assert healthcheck.main() == 1


def test_jobs_summary_returns_counts(monkeypatch):
    class FakeSummaryDB:
        def job_status_counts(self):
            return {"queued": 2, "running": 1, "succeeded": 3, "failed": 4}

    monkeypatch.setattr("code_search.api._database", lambda _: FakeSummaryDB())
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(settings=Settings()))
    )

    assert api.jobs_summary(request) == {
        "queued": 2,
        "running": 1,
        "succeeded": 3,
        "failed": 4,
    }


def test_workers_endpoint_marks_active_and_stale(monkeypatch):
    now = datetime.now(timezone.utc)
    rows = [
        {
            "worker_id": "host-a-1",
            "hostname": "host-a",
            "pid": 11,
            "started_at": now - timedelta(hours=2),
            "last_seen_at": now - timedelta(seconds=3),
            "current_job_id": "job-9",
            "jobs_succeeded": 7,
            "jobs_failed": 1,
        },
        {
            "worker_id": "host-b-1",
            "hostname": "host-b",
            "pid": 22,
            "started_at": now - timedelta(hours=5),
            "last_seen_at": now - timedelta(seconds=3600),
            "current_job_id": None,
            "jobs_succeeded": 1,
            "jobs_failed": 0,
        },
    ]

    class FakeListDB:
        def list_workers(self):
            return rows

    monkeypatch.setattr("code_search.api._database", lambda _: FakeListDB())
    settings = Settings(worker_heartbeat_stale_seconds=45)
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(settings=settings))
    )

    result = api.workers(request)

    assert result["stale_after_seconds"] == 45
    by_id = {worker["worker_id"]: worker for worker in result["workers"]}
    assert by_id["host-a-1"]["status"] == "active"
    assert by_id["host-a-1"]["age_seconds"] is not None
    assert by_id["host-b-1"]["status"] == "stale"
