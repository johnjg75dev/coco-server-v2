from code_search.config import Settings
from code_search.worker import JobWorker, retry_delay


class FakeDB:
    def __init__(self, job):
        self.job = job
        self.succeeded = []
        self.failed = []
        self.heartbeats = []

    def init(self):
        pass

    def claim_next_job(self, *, lease_seconds):
        return self.job

    def succeed_job(self, job_id, stats):
        self.succeeded.append((job_id, stats))

    def fail_job(self, job_id, error, *, retry_delay):
        self.failed.append((job_id, error, retry_delay))

    def heartbeat_job(self, job_id, *, lease_seconds):
        self.heartbeats.append((job_id, lease_seconds))


class FakeService:
    def __init__(self, settings, *, error=None):
        self.error = error
        self.initialized = False
        self.closed = False

    def initialize(self):
        self.initialized = True

    def ingest_github(self, repo, ref):
        if self.error:
            raise self.error
        return {"sources": 1, "files": 2, "chunks": 3, "skipped": 0}

    def close(self):
        self.closed = True


def settings():
    return Settings(
        database_url="postgresql://unused",
        job_retry_interval=10,
        job_max_retry_interval=40,
        job_max_attempts=3,
        job_lease_seconds=30,
    )


def job(attempts=1):
    return {
        "id": "job-1",
        "kind": "github",
        "payload": {"repo": "owner/repo", "ref": "main"},
        "attempts": attempts,
        "max_attempts": 3,
    }


def test_worker_marks_claimed_job_succeeded():
    db = FakeDB(job())
    service = FakeService(settings())
    worker = JobWorker(settings(), db=db, service_factory=lambda _: service)
    assert worker.run_once() is True
    assert service.initialized
    assert db.succeeded == [("job-1", {"sources": 1, "files": 2, "chunks": 3, "skipped": 0})]
    assert db.failed == []
    worker.close()
    assert service.closed


def test_worker_persists_retry_delay_and_final_failure():
    retry_db = FakeDB(job(attempts=1))
    retry_worker = JobWorker(
        settings(), db=retry_db, service_factory=lambda _: FakeService(settings(), error=RuntimeError("temporary"))
    )
    assert retry_worker.run_once() is True
    assert retry_db.failed[0][2] == 10
    retry_worker.close()

    final_db = FakeDB(job(attempts=3))
    final_worker = JobWorker(
        settings(), db=final_db, service_factory=lambda _: FakeService(settings(), error=RuntimeError("permanent"))
    )
    assert final_worker.run_once() is True
    assert final_db.failed[0][2] is None
    final_worker.close()


def test_worker_does_not_execute_an_over_budget_lease():
    db = FakeDB(job(attempts=4))
    service = FakeService(settings())
    worker = JobWorker(settings(), db=db, service_factory=lambda _: service)

    assert worker.run_once() is True
    assert not service.initialized
    assert db.succeeded == []
    assert db.failed == [("job-1", "maximum ingestion attempts exhausted", None)]
    worker.close()


def test_retry_delay_is_capped():
    assert retry_delay(1, initial=10, maximum=40) == 10
    assert retry_delay(2, initial=10, maximum=40) == 20
    assert retry_delay(3, initial=10, maximum=40) == 40
    assert retry_delay(100, initial=10, maximum=40) == 40
