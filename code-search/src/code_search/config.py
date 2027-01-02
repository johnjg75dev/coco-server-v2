from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .model_catalog import (
    DEFAULT_MODEL_DIMENSIONS,
    EMBEDDINGGEMMA2_DIMENSIONS,
    EMBEDDINGGEMMA2_MODEL_ID,
)


DEFAULT_AOSP_PROJECTS = (
    "platform/frameworks/base",
    "platform/frameworks/native",
    "platform/system/core",
    "platform/system/security",
)
DEFAULT_LOCAL_MODEL = EMBEDDINGGEMMA2_MODEL_ID


def _as_bool(value: str | bool | None, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _as_int(value: str | int | None, default: int) -> int:
    return int(value) if value not in (None, "") else default


def _as_float(value: str | float | None, default: float) -> float:
    return float(value) if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    database_url: str = ""
    api_key: str = ""
    # Public path prefix when the app is served behind a reverse proxy under
    # a sub-path (e.g. "/code-search"). Empty when served at the domain root
    # or on its own subdomain.
    root_path: str = ""
    voyage_api_key: str = ""
    voyage_base_url: str = "https://api.voyageai.com/v1"
    voyage_model: str = "voyage-3.5"
    llamacpp_base_url: str = "http://localhost:8080/v1"
    embedding_provider: str = "local"
    embedding_model: str | None = None
    embedding_cache_dir: str = "/data/models"
    embedding_device: str = "cpu"
    embedding_multimodal: bool = True
    vector_store: str = "pgvector"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "code_chunks"
    embedding_dim: int = 512
    embedding_batch_size: int = 16
    job_poll_interval: float = 2.0
    job_retry_interval: float = 30.0
    job_max_retry_interval: float = 300.0
    job_max_attempts: int = 5
    job_lease_seconds: float = 900.0
    worker_heartbeat_interval: float = 10.0
    worker_heartbeat_stale_seconds: float = 45.0
    source_root: Path = Path("/data/sources")
    cleanup_source: bool = True
    github_token: str = ""
    aosp_manifest_url: str = "https://android.googlesource.com/platform/manifest"
    aosp_branch: str = "android-latest-release"
    aosp_projects: tuple[str, ...] = DEFAULT_AOSP_PROJECTS
    aosp_sync_jobs: int = 2
    aosp_min_free_gb: float = 30
    aosp_allow_full_sync: bool = False
    web_crawl_max_pages: int = 20
    web_crawl_delay: float = 0.5
    web_crawl_timeout: float = 15
    arxiv_max_results: int = 5
    arxiv_max_pdf_bytes: int = 40 * 1024 * 1024
    arxiv_max_pages: int = 200
    arxiv_delay: float = 3.0
    arxiv_timeout: float = 30.0

    @property
    def selected_embedding_model(self) -> str:
        if self.embedding_model:
            return self.embedding_model
        return DEFAULT_LOCAL_MODEL if self.embedding_provider == "local" else self.voyage_model

    @property
    def embedding_dim_supported(self) -> bool:
        # EmbeddingGemma 2 supports MRL truncation at these dimensions. Voyage
        # has a different set of output dimensions; validate at configuration
        # load time so a provider switch cannot silently corrupt an index.
        if self.embedding_provider == "local":
            if self.selected_embedding_model == DEFAULT_LOCAL_MODEL:
                return self.embedding_dim in EMBEDDINGGEMMA2_DIMENSIONS
            # Other Sentence Transformers models have model-specific native
            # dimensions and optional MRL support. The runner validates the
            # actual output instead of rejecting every non-EmbeddingGemma
            # model up front.
            return self.embedding_dim > 0
        if self.embedding_provider == "llamacpp":
            # llama.cpp serves EmbeddingGemma 2's native 768-dim vectors in the
            # Q4_K_M GGUF; it cannot do the MRL truncation the HF runner does.
            return self.embedding_dim == 768
        return self.embedding_dim in {256, 512, 1024, 2048}


def _as_root_path(value: str | None) -> str:
    raw = (value or "").strip()
    if not raw or raw == "/":
        return ""
    if not raw.startswith("/"):
        raw = "/" + raw
    return raw.rstrip("/")


def load_settings() -> Settings:
    raw_projects = os.getenv("AOSP_PROJECTS", ",".join(DEFAULT_AOSP_PROJECTS))
    projects = tuple(
        item.strip()
        for item in raw_projects.replace("\n", ",").split(",")
        if item.strip()
    )
    provider = os.getenv("EMBEDDING_PROVIDER", "local").strip().lower()
    voyage_model = os.getenv("VOYAGE_MODEL", "voyage-3.5")
    default_model = (
        DEFAULT_LOCAL_MODEL if provider in {"local", "llamacpp"} else voyage_model
    )
    embedding_model = os.getenv("EMBEDDING_MODEL") or default_model
    if provider == "llamacpp":
        default_dimension = 768
    else:
        default_dimension = (
            DEFAULT_MODEL_DIMENSIONS.get(embedding_model, 512)
            if provider == "local"
            else 512
        )
    settings = Settings(
        database_url=os.getenv("DATABASE_URL", ""),
        api_key=os.getenv("API_KEY", ""),
        root_path=_as_root_path(os.getenv("ROOT_PATH", "")),
        voyage_api_key=os.getenv("VOYAGE_API_KEY", ""),
        voyage_base_url=os.getenv("VOYAGE_BASE_URL", "https://api.voyageai.com/v1").rstrip("/"),
        voyage_model=voyage_model,
        llamacpp_base_url=os.getenv("LLAMACPP_BASE_URL", "http://localhost:8080/v1").rstrip("/"),
        embedding_provider=provider,
        embedding_model=embedding_model,
        embedding_cache_dir=os.getenv("HF_HOME", "/data/models"),
        embedding_device=os.getenv("EMBEDDING_DEVICE", "cpu").strip().lower(),
        embedding_multimodal=_as_bool(os.getenv("LOCAL_EMBEDDING_MULTIMODAL"), True),
        vector_store=os.getenv("VECTOR_STORE", "pgvector").strip().lower(),
        qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333").rstrip("/"),
        qdrant_api_key=os.getenv("QDRANT_API_KEY", ""),
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "code_chunks"),
        embedding_dim=_as_int(os.getenv("EMBEDDING_DIM"), default_dimension),
        embedding_batch_size=max(1, _as_int(os.getenv("EMBEDDING_BATCH_SIZE"), 16)),
        job_poll_interval=max(0.2, _as_float(os.getenv("JOB_POLL_INTERVAL"), 2.0)),
        job_retry_interval=max(0.0, _as_float(os.getenv("JOB_RETRY_INTERVAL"), 30.0)),
        job_max_retry_interval=max(
            0.0, _as_float(os.getenv("JOB_MAX_RETRY_INTERVAL"), 300.0)
        ),
        job_max_attempts=max(1, min(20, _as_int(os.getenv("JOB_MAX_ATTEMPTS"), 5))),
        job_lease_seconds=max(30.0, _as_float(os.getenv("JOB_LEASE_SECONDS"), 900.0)),
        worker_heartbeat_interval=max(
            1.0, _as_float(os.getenv("WORKER_HEARTBEAT_INTERVAL"), 10.0)
        ),
        worker_heartbeat_stale_seconds=max(
            5.0, _as_float(os.getenv("WORKER_HEARTBEAT_STALE_SECONDS"), 45.0)
        ),
        source_root=Path(os.getenv("SOURCE_ROOT", "/data/sources")),
        cleanup_source=_as_bool(os.getenv("CLEANUP_SOURCE"), True),
        github_token=os.getenv("GITHUB_TOKEN", ""),
        aosp_manifest_url=os.getenv(
            "AOSP_MANIFEST_URL", "https://android.googlesource.com/platform/manifest"
        ),
        aosp_branch=os.getenv("AOSP_BRANCH", "android-latest-release"),
        aosp_projects=projects,
        aosp_sync_jobs=max(1, min(4, _as_int(os.getenv("AOSP_SYNC_JOBS"), 2))),
        aosp_min_free_gb=max(1.0, _as_float(os.getenv("AOSP_MIN_FREE_GB"), 30)),
        aosp_allow_full_sync=_as_bool(os.getenv("AOSP_ALLOW_FULL_SYNC"), False),
        web_crawl_max_pages=max(1, min(1000, _as_int(os.getenv("WEB_CRAWL_MAX_PAGES"), 20))),
        web_crawl_delay=max(0.0, _as_float(os.getenv("WEB_CRAWL_DELAY"), 0.5)),
        web_crawl_timeout=max(1.0, _as_float(os.getenv("WEB_CRAWL_TIMEOUT"), 15)),
        arxiv_max_results=max(1, min(25, _as_int(os.getenv("ARXIV_MAX_RESULTS"), 5))),
        arxiv_max_pdf_bytes=max(
            1024 * 1024,
            min(100 * 1024 * 1024, int(_as_float(os.getenv("ARXIV_MAX_PDF_MB"), 40) * 1024 * 1024)),
        ),
        arxiv_max_pages=max(1, min(1000, _as_int(os.getenv("ARXIV_MAX_PAGES"), 200))),
        arxiv_delay=max(0.0, _as_float(os.getenv("ARXIV_DELAY"), 3.0)),
        arxiv_timeout=max(5.0, _as_float(os.getenv("ARXIV_TIMEOUT"), 30)),
    )
    if settings.embedding_provider not in {"local", "voyage", "llamacpp"}:
        raise ValueError("EMBEDDING_PROVIDER must be either 'local', 'voyage', or 'llamacpp'")
    if settings.vector_store not in {"pgvector", "qdrant"}:
        raise ValueError("VECTOR_STORE must be either 'pgvector' or 'qdrant'")
    if not settings.embedding_dim_supported:
        if settings.embedding_provider == "local":
            if settings.selected_embedding_model == DEFAULT_LOCAL_MODEL:
                raise ValueError("EMBEDDING_DIM must be one of 128, 256, 512, or 768 for local embeddings (EmbeddingGemma 2)")
            raise ValueError("EMBEDDING_DIM must be a positive integer for the selected local model")
        if settings.embedding_provider == "llamacpp":
            raise ValueError("EMBEDDING_DIM must be 768 for the llamacpp provider (EmbeddingGemma 2 native)")
        raise ValueError("EMBEDDING_DIM must be one of 256, 512, 1024, or 2048 for Voyage")
    if settings.embedding_device not in {"auto", "cpu", "cuda"}:
        raise ValueError("EMBEDDING_DEVICE must be auto, cpu, or cuda")
    if settings.job_max_retry_interval < settings.job_retry_interval:
        raise ValueError("JOB_MAX_RETRY_INTERVAL cannot be smaller than JOB_RETRY_INTERVAL")
    return settings
