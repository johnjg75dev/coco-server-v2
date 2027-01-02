from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import code_search.api as api
from code_search import job_log
from code_search.config import Settings
from code_search.worker import JobWorker


class FakeDB:
    def __init__(self, job=None):
        self.job = job
        self.events = []
        self.recorded = []
        self.deleted = []

    def init(self):
        pass

    def claim_next_job(self, *, lease_seconds):
        job, self.job = self.job, None
        return job

    def succeed_job(self, job_id, stats):
        pass

    def fail_job(self, job_id, error, *, retry_delay):
        pass

    def heartbeat_job(self, job_id, *, lease_seconds):
        pass

    def record_worker_heartbeat(
        self, worker_id, hostname, pid, current_job_id, *, succeeded_delta=0, failed_delta=0
    ):
        self.recorded.append(current_job_id)

    def delete_worker_heartbeat(self, worker_id):
        self.deleted.append(worker_id)

    def log_job_event(self, job_id, message, *, level="info"):
        self.events.append((job_id, level, message))

    def list_job_events(self, job_id, *, limit=500):
        return [
            {"id": index + 1, "job_id": jid, "level": level, "message": message,
             "created_at": "2027-01-02T00:00:00+00:00"}
            for index, (jid, level, message) in enumerate(self.events)
            if jid == job_id
        ][:limit]

    def get_job(self, job_id):
        return {"id": job_id} if job_id != "missing" else None


class FakeService:
    def __init__(self, settings, *, error=None):
        self.error = error

    def initialize(self):
        pass

    def ingest_github(self, repo, ref):
        if self.error:
            raise self.error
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


def test_job_log_is_noop_without_binding():
    job_log.job_log("hello from nowhere")


def test_worker_emits_claim_and_success_events():
    db = FakeDB(make_job())
    worker = JobWorker(
        make_settings(), db=db, service_factory=lambda s: FakeService(s)
    )
    assert worker.run_once() is True
    messages = [message for _, _, message in db.events]
    assert any("Job claimed (attempt 1/3): github repo=owner/repo" in m for m in messages)
    assert messages[-1].startswith("Job succeeded: ")
    assert [e[0] for e in db.events] == ["job-1"] * len(db.events)


def test_worker_emits_error_events_on_failure():
    db = FakeDB(make_job())
    worker = JobWorker(
        make_settings(),
        db=db,
        service_factory=lambda s: FakeService(s, error=RuntimeError("boom")),
    )
    assert worker.run_once() is True
    levels = [level for _, level, _ in db.events]
    messages = [message for _, _, message in db.events]
    assert "error" in levels
    assert any("Attempt failed: boom" in m for m in messages)
    assert any("requeued" in m for m in messages)


def test_job_logs_endpoint_returns_events_and_404s_unknown_jobs(monkeypatch):
    db = FakeDB()
    db.events = [("job-9", "info", "Job claimed"), ("job-9", "error", "boom")]
    monkeypatch.setattr("code_search.api._database", lambda _: db)
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(settings=Settings()))
    )

    result = api.job_logs(request, "job-9", limit=10)
    assert [e["message"] for e in result["events"]] == ["Job claimed", "boom"]

    with pytest.raises(HTTPException) as excinfo:
        api.job_logs(request, "missing", limit=10)
    assert excinfo.value.status_code == 404
