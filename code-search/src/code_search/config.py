from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


DEFAULT_AOSP_PROJECTS = (
    "platform/frameworks/base",
    "platform/frameworks/native",
    "platform/system/core",
    "platform/system/security",
)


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
    # or on its own subdomain. See deploy/Caddyfile.
    root_path: str = ""
    voyage_api_key: str = ""
    voyage_base_url: str = "https://api.voyageai.com/v1"
    voyage_model: str = "voyage-3.5"
    vector_store: str = "pgvector"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "code_chunks"
    embedding_dim: int = 512
    embedding_batch_size: int = 16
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
    def embedding_dim_supported(self) -> bool:
        # These are the output dimensions supported by the Voyage models used
        # by this starter. Keeping the dimension fixed also keeps pgvector's
        # column type and Qdrant collection configuration in sync.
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
    settings = Settings(
        database_url=os.getenv("DATABASE_URL", ""),
        api_key=os.getenv("API_KEY", ""),
        root_path=_as_root_path(os.getenv("ROOT_PATH", "")),
        voyage_api_key=os.getenv("VOYAGE_API_KEY", ""),
        voyage_base_url=os.getenv("VOYAGE_BASE_URL", "https://api.voyageai.com/v1").rstrip("/"),
        voyage_model=os.getenv("VOYAGE_MODEL", "voyage-3.5"),
        vector_store=os.getenv("VECTOR_STORE", "pgvector").strip().lower(),
        qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333").rstrip("/"),
        qdrant_api_key=os.getenv("QDRANT_API_KEY", ""),
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "code_chunks"),
        embedding_dim=_as_int(os.getenv("EMBEDDING_DIM"), 512),
        embedding_batch_size=max(1, _as_int(os.getenv("EMBEDDING_BATCH_SIZE"), 16)),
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
    if settings.vector_store not in {"pgvector", "qdrant"}:
        raise ValueError("VECTOR_STORE must be either 'pgvector' or 'qdrant'")
    if not settings.embedding_dim_supported:
        raise ValueError("EMBEDDING_DIM must be one of 256, 512, 1024, or 2048")
    return settings
