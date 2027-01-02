from __future__ import annotations

import base64
import binascii
import hmac
import io
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, model_validator

from .config import DEFAULT_LOCAL_MODEL, Settings, load_settings
from .database import Database
from .embeddings import EmbeddingError, LocalEmbeddingGemma2, LocalSentenceTransformer
from .model_catalog import DEFAULT_MODEL_DIMENSIONS, catalog_payload, is_model_dimension_supported
from .search import SearchService
from .vector_store import build_vector_store
from .worker import redact_error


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


class OpenAIEmbeddingRequest(BaseModel):
    """OpenAI-compatible request used by Coco Server's embedding client."""

    model: str
    input: str | list[str]
    dimensions: int | None = Field(default=None, gt=0, le=4096)
    encoding_format: str | None = None

    @model_validator(mode="after")
    def validate_input(self):
        inputs = [self.input] if isinstance(self.input, str) else self.input
        if not inputs or any(not isinstance(text, str) or not text.strip() for text in inputs):
            raise ValueError("Provide one or more non-empty text inputs")
        if len(inputs) > 100:
            raise ValueError("A maximum of 100 inputs is allowed per request")
        return self


class EmbeddingRequest(BaseModel):
    """Text and/or a base64 image (a data URL is also accepted)."""

    text: str | None = None
    image: str | None = None
    input_type: Literal["document", "query"] = "document"

    @model_validator(mode="after")
    def validate_input(self):
        if self.text is None and self.image is None:
            raise ValueError("Provide text, image, or both")
        if self.text is not None and not self.text.strip() and self.image is None:
            raise ValueError("Text cannot be empty")
        return self


def _database(settings: Settings) -> Database:
    return Database(
        settings.database_url,
        embedding_dim=settings.embedding_dim,
        create_hnsw=settings.vector_store == "pgvector",
    )


def _redacted_error(settings: Settings, exc: Exception) -> str:
    return redact_error(settings, exc)


class JobRunner:
    """Enqueue jobs durably; execution belongs to the separate worker process."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def submit(self, kind: str, payload: dict[str, Any]) -> str:
        job_id = str(uuid.uuid4())
        _database(self.settings).create_job(
            job_id,
            kind,
            payload,
            max_attempts=self.settings.job_max_attempts,
        )
        return job_id

    def close(self) -> None:
        # Kept for the application lifespan interface. There is no in-memory
        # executor to drain because Postgres owns the queued work.
        return None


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


_local_embedder_lock = threading.Lock()
_local_embedders: dict[tuple[str, int], LocalEmbeddingGemma2] = {}


def _local_embedder(settings: Settings, model: str, dimension: int) -> LocalEmbeddingGemma2:
    key = (model, dimension)
    with _local_embedder_lock:
        embedder = _local_embedders.get(key)
        if embedder is None:
            # Keep memory bounded when a deployment tries several models. The
            # least recently used entry is closed without unloading the model
            # weights from disk; Sentence Transformers will reload them on use.
            if len(_local_embedders) >= 4:
                oldest_key = next(iter(_local_embedders))
                oldest = _local_embedders.pop(oldest_key)
                oldest.close()
            embedder_class = (
                LocalEmbeddingGemma2
                if model == DEFAULT_LOCAL_MODEL
                else LocalSentenceTransformer
            )
            embedder = embedder_class(
                model=model,
                dimension=dimension,
                batch_size=settings.embedding_batch_size,
                cache_dir=settings.embedding_cache_dir,
                device=settings.embedding_device,
                multimodal=settings.embedding_multimodal,
            )
            _local_embedders[key] = embedder
        else:
            # dict preserves insertion order; move a reused entry to the end.
            _local_embedders.pop(key)
            _local_embedders[key] = embedder
        return embedder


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
        with _local_embedder_lock:
            for embedder in _local_embedders.values():
                embedder.close()
            _local_embedders.clear()


# ROOT_PATH is applied by the code_search.server entrypoint through Uvicorn.
# FastAPI routes stay unprefixed because the reverse proxy strips the public
# prefix before forwarding requests.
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
    settings = request.app.state.settings
    return {
        "status": "ok",
        "vector_store": settings.vector_store,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.selected_embedding_model,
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


@app.get("/api/jobs", dependencies=[Depends(authorize)])
def list_jobs(
    request: Request,
    status: str | None = Query(
        None, pattern="^(queued|running|succeeded|failed)$"
    ),
    limit: int = Query(100, ge=1, le=1000),
):
    return _database(request.app.state.settings).list_jobs(status=status, limit=limit)


@app.get("/api/jobs/{job_id}/logs", dependencies=[Depends(authorize)])
def job_logs(request: Request, job_id: str, limit: int = Query(500, ge=1, le=1000)):
    db = _database(request.app.state.settings)
    if db.get_job(job_id) is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"job_id": job_id, "events": db.list_job_events(job_id, limit=limit)}


@app.get("/api/jobs/summary", dependencies=[Depends(authorize)])
def jobs_summary(request: Request):
    return _database(request.app.state.settings).job_status_counts()


@app.get("/api/jobs/{job_id}", dependencies=[Depends(authorize)])
def get_job(request: Request, job_id: str):
    job = _database(request.app.state.settings).get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.post("/api/jobs/{job_id}/retry", dependencies=[Depends(authorize)])
def retry_job(request: Request, job_id: str):
    db = _database(request.app.state.settings)
    job = db.retry_job(job_id)
    if job is not None:
        return job
    if db.get_job(job_id) is None:
        raise HTTPException(status_code=404, detail="Job not found")
    raise HTTPException(status_code=409, detail="Only failed jobs can be retried")


def _worker_view(row: dict[str, Any], *, now: datetime, stale_after: float) -> dict[str, Any]:
    last_seen = row.get("last_seen_at")
    age = None
    if isinstance(last_seen, datetime):
        if last_seen.tzinfo is None:
            last_seen = last_seen.replace(tzinfo=timezone.utc)
        age = max(0.0, (now - last_seen).total_seconds())
    view = dict(row)
    view["age_seconds"] = age
    view["status"] = "active" if (age is not None and age <= stale_after) else "stale"
    return view


@app.get("/api/workers", dependencies=[Depends(authorize)])
def workers(request: Request):
    settings = request.app.state.settings
    stale_after = settings.worker_heartbeat_stale_seconds
    now = datetime.now(timezone.utc)
    rows = _database(settings).list_workers()
    return {
        "stale_after_seconds": stale_after,
        "workers": [
            _worker_view(row, now=now, stale_after=stale_after) for row in rows
        ],
    }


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


def _decode_image(value: str):
    """Decode a bounded base64/data-URL image without writing it to disk."""
    if len(value) > 15 * 1024 * 1024:
        raise ValueError("Image exceeds the 10 MB decoded-size limit")
    if value.startswith("data:"):
        header, separator, value = value.partition(",")
        if not separator or ";base64" not in header:
            raise ValueError("Image data URL must contain base64 data")
    try:
        raw = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Image must be valid base64") from exc
    if not raw:
        raise ValueError("Image cannot be empty")
    if len(raw) > 10 * 1024 * 1024:
        raise ValueError("Image exceeds the 10 MB limit")
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            return image.convert("RGB")
    except Exception as exc:
        raise ValueError(f"Invalid or unsupported image: {str(exc)[-200:]}") from exc


@app.post("/api/embeddings", dependencies=[Depends(authorize)])
def embed(request: Request, body: EmbeddingRequest):
    settings = request.app.state.settings
    embedder = request.app.state.search.embedder
    try:
        if body.image is None:
            vector = embedder.embed([body.text or ""], input_type=body.input_type)[0]
        else:
            if settings.embedding_provider != "local":
                raise HTTPException(
                    status_code=400,
                    detail="Image embeddings require EMBEDDING_PROVIDER=local",
                )
            if not settings.embedding_multimodal:
                raise HTTPException(
                    status_code=400,
                    detail="Image embeddings require LOCAL_EMBEDDING_MULTIMODAL=true",
                )
            image = _decode_image(body.image)
            if hasattr(embedder, "embed_image"):
                vector = embedder.embed_image(image, text=body.text)
            else:
                raise HTTPException(status_code=400, detail="Image embeddings are unavailable")
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except EmbeddingError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {
        "model": settings.selected_embedding_model,
        "dimension": settings.embedding_dim,
        "embedding": vector,
    }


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


@app.post("/v1/embeddings", dependencies=[Depends(authorize)])
def openai_embeddings(request: Request, body: OpenAIEmbeddingRequest):
    """Run a local SentenceTransformer with an OpenAI-compatible response."""
    if body.encoding_format not in {None, "float"}:
        raise HTTPException(status_code=400, detail="Only float embeddings are supported")
    settings = request.app.state.settings
    if settings.embedding_provider != "local":
        raise HTTPException(
            status_code=400,
            detail="OpenAI-compatible embeddings are only available with EMBEDDING_PROVIDER=local",
        )
    dimension = body.dimensions
    if dimension is None:
        # A request may name a different local model from the service's
        # configured default. Use its catalog dimension when one is known;
        # unknown Hub models retain the configured service default.
        dimension = DEFAULT_MODEL_DIMENSIONS.get(body.model, settings.embedding_dim)
    if not is_model_dimension_supported(body.model, dimension):
        raise HTTPException(
            status_code=400,
            detail=f"Model {body.model} does not support {dimension}-dimensional embeddings",
        )
    inputs = [body.input] if isinstance(body.input, str) else body.input
    embedder = _local_embedder(settings, body.model, dimension)
    try:
        vectors = embedder.embed(inputs)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except EmbeddingError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    token_count = sum(len(text.split()) for text in inputs)
    return {
        "object": "list",
        "data": [
            {"object": "embedding", "index": index, "embedding": vector}
            for index, vector in enumerate(vectors)
        ],
        "model": body.model,
        "usage": {"prompt_tokens": token_count, "total_tokens": token_count},
    }


@app.get("/api/embedding-models")
def embedding_models(
    request: Request,
    limit: int = Query(200, ge=1, le=1000),
    online: bool = Query(False),
):
    """List local Sentence Transformers options without loading model weights.

    This metadata endpoint is intentionally public so the Coco Server's
    first-start setup page can display choices before an administrator has
    logged in. It never returns model weights, credentials, or inference data.
    """
    settings = request.app.state.settings
    return catalog_payload(
        limit=limit,
        online=online,
        cache_dir=settings.embedding_cache_dir,
    )


@app.get("/api/config", dependencies=[Depends(authorize)])
def config(request: Request):
    settings = request.app.state.settings
    return {
        "vector_store": settings.vector_store,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.selected_embedding_model,
        "embedding_dim": settings.embedding_dim,
        "job_poll_interval": settings.job_poll_interval,
        "job_retry_interval": settings.job_retry_interval,
        "job_max_attempts": settings.job_max_attempts,
        "aosp_branch": settings.aosp_branch,
        "aosp_projects": list(settings.aosp_projects),
    }
