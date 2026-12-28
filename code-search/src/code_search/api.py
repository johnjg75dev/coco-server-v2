from __future__ import annotations

import hmac
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, model_validator

from .config import Settings, load_settings
from .database import Database
from .embeddings import EmbeddingError
from .ingestion import IngestionService
from .search import SearchService
from .vector_store import build_vector_store


class GithubIngestRequest(BaseModel):
    repo: str
    ref: str = "main"


class AOSPIngestRequest(BaseModel):
    branch: str | None = None
    projects: list[str] | None = None
    manifest_url: str | None = None
    allow_full: bool | None = None


class SiteIngestRequest(BaseModel):
    url: str
    max_pages: int | None = None


class ArxivIngestRequest(BaseModel):
    paper_ids: list[str] | None = Field(default=None, max_length=25)
    query: str | None = None
    max_results: int | None = Field(default=None, ge=1, le=25)
    include_pdf: bool = True

    @model_validator(mode="after")
    def validate_source(self):
        has_ids = bool(self.paper_ids)
        has_query = bool(self.query and self.query.strip())
        if has_ids == has_query:
            raise ValueError("Provide exactly one of paper_ids or query")
        return self


def _database(settings: Settings) -> Database:
    return Database(
        settings.database_url,
        embedding_dim=settings.embedding_dim,
        create_hnsw=settings.vector_store == "pgvector",
    )


def _redacted_error(settings: Settings, exc: Exception) -> str:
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


class JobRunner:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingestion")

    def submit(self, kind: str, payload: dict[str, Any]) -> str:
        job_id = str(uuid.uuid4())
        _database(self.settings).create_job(job_id, kind)
        self.executor.submit(self._run, job_id, kind, payload)
        return job_id

    def _run(self, job_id: str, kind: str, payload: dict[str, Any]) -> None:
        db = _database(self.settings)
        service: IngestionService | None = None
        try:
            db.start_job(job_id)
            service = IngestionService(self.settings)
            service.initialize()
            if kind == "github":
                stats = service.ingest_github(payload["repo"], payload.get("ref", "main"))
            elif kind == "aosp":
                stats = service.ingest_aosp(
                    branch=payload.get("branch"),
                    projects=payload.get("projects"),
                    manifest_url=payload.get("manifest_url"),
                    allow_full=payload.get("allow_full"),
                )
            elif kind == "website":
                stats = service.ingest_site(payload["url"], max_pages=payload.get("max_pages"))
            elif kind == "arxiv":
                stats = service.ingest_arxiv(
                    paper_ids=payload.get("paper_ids"),
                    query=payload.get("query"),
                    max_results=payload.get("max_results"),
                    include_pdf=payload.get("include_pdf", True),
                )
            else:
                raise ValueError(f"Unknown ingestion kind: {kind}")
            db.finish_job(job_id, status="succeeded", stats=stats)
        except Exception as exc:
            try:
                db.finish_job(
                    job_id,
                    status="failed",
                    error=_redacted_error(self.settings, exc),
                )
            except Exception:
                pass
        finally:
            if service is not None:
                service.close()

    def close(self) -> None:
        self.executor.shutdown(wait=False)


def authorize(request: Request) -> None:
    expected = request.app.state.settings.api_key
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="API_KEY is not configured; protected routes are disabled",
        )
    supplied = request.headers.get("X-API-Key", "")
    authorization = request.headers.get("Authorization", "")
    if not supplied and authorization.startswith("Bearer "):
        supplied = authorization[7:]
    if not supplied or not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def _status_url(request: Request, job_id: str) -> str:
    root_path = getattr(request.app.state.settings, "root_path", "") or ""
    return f"{root_path}/api/jobs/{job_id}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    db = _database(settings)
    db.init()
    store = build_vector_store(settings, db)
    try:
        store.prepare()
    finally:
        store.close()
    search = SearchService(settings)
    app.state.settings = settings
    app.state.search = search
    app.state.job_runner = JobRunner(settings)
    try:
        yield
    finally:
        app.state.job_runner.close()
        search.close()


# ROOT_PATH is applied by the code_search.server entrypoint through Uvicorn.
# FastAPI routes stay unprefixed because the reverse proxy strips the public
# prefix before forwarding requests. See deploy/Caddyfile.
app = FastAPI(
    title="Coco Code Search",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health(request: Request):
    try:
        _database(request.app.state.settings).health()
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unavailable",
                "detail": _redacted_error(request.app.state.settings, exc)[-500:],
            },
        )
    return {
        "status": "ok",
        "vector_store": request.app.state.settings.vector_store,
        "embedding_model": request.app.state.settings.voyage_model,
    }


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.post("/api/ingest/github", status_code=202, dependencies=[Depends(authorize)])
def ingest_github(request: Request, body: GithubIngestRequest):
    job_id = request.app.state.job_runner.submit("github", body.model_dump())
    return {"job_id": job_id, "status_url": _status_url(request, job_id)}


@app.post("/api/ingest/aosp", status_code=202, dependencies=[Depends(authorize)])
def ingest_aosp(request: Request, body: AOSPIngestRequest):
    job_id = request.app.state.job_runner.submit("aosp", body.model_dump())
    return {"job_id": job_id, "status_url": _status_url(request, job_id)}


@app.post("/api/ingest/site", status_code=202, dependencies=[Depends(authorize)])
def ingest_site(request: Request, body: SiteIngestRequest):
    job_id = request.app.state.job_runner.submit("website", body.model_dump())
    return {"job_id": job_id, "status_url": _status_url(request, job_id)}


@app.post("/api/ingest/arxiv", status_code=202, dependencies=[Depends(authorize)])
def ingest_arxiv(request: Request, body: ArxivIngestRequest):
    job_id = request.app.state.job_runner.submit("arxiv", body.model_dump())
    return {"job_id": job_id, "status_url": _status_url(request, job_id)}


@app.get("/api/jobs/{job_id}", dependencies=[Depends(authorize)])
def get_job(request: Request, job_id: str):
    job = _database(request.app.state.settings).get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/api/sources", dependencies=[Depends(authorize)])
def sources(request: Request):
    return _database(request.app.state.settings).list_sources()


@app.delete("/api/sources/{source_id}", status_code=204, dependencies=[Depends(authorize)])
def delete_source(request: Request, source_id: str):
    settings = request.app.state.settings
    db = _database(settings)
    store = build_vector_store(settings, db)
    try:
        store.prepare()
        store.delete_source(source_id)
        db.delete_source(source_id)
    finally:
        store.close()
    return None


@app.get("/api/search", dependencies=[Depends(authorize)])
def search(
    request: Request,
    q: str = Query(..., min_length=1),
    mode: str = Query("hybrid", pattern="^(vector|keyword|hybrid)$"),
    limit: int = Query(10, ge=1, le=100),
    source_id: str | None = None,
):
    try:
        results = request.app.state.search.search(
            q, mode=mode, limit=limit, source_id=source_id
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except EmbeddingError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {"query": q, "mode": mode, "results": results}


@app.get("/api/config", dependencies=[Depends(authorize)])
def config(request: Request):
    settings = request.app.state.settings
    return {
        "vector_store": settings.vector_store,
        "embedding_model": settings.voyage_model,
        "embedding_dim": settings.embedding_dim,
        "aosp_branch": settings.aosp_branch,
        "aosp_projects": list(settings.aosp_projects),
    }
