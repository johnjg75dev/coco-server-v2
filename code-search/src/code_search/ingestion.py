from __future__ import annotations

import logging
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

from .config import Settings
from .database import Database
from .embeddings import Embedder, build_embedder
from .indexer import Indexer
from .job_log import job_log
from .models import IngestionStats, stable_uuid
from .sources.aosp import (
    check_free_disk,
    cleanup_checkout,
    initialize_checkout,
    manifest_projects,
    project_path,
    project_revision,
    resolve_projects,
    sync_project,
)
from .sources.arxiv import (
    ArxivError,
    download_arxiv_pdf,
    extract_pdf_text,
    fetch_arxiv_papers,
)
from .sources.github import download_github_repo, validate_repo
from .sources.website import crawl_site, validate_public_url
from .vector_store import build_vector_store


logger = logging.getLogger(__name__)


class IngestionService:
    def __init__(
        self,
        settings: Settings,
        *,
        db: Database | None = None,
        embedder: Embedder | None = None,
        store=None,
    ) -> None:
        self.settings = settings
        self.db = db or Database(
            settings.database_url,
            embedding_dim=settings.embedding_dim,
            create_hnsw=settings.vector_store == "pgvector",
        )
        self.embedder = embedder or build_embedder(settings)
        self.store = store or build_vector_store(settings, self.db)
        self._initialized = False
        self.stats = IngestionStats()
        self.last_source_ids: list[str] = []

    def initialize(self) -> None:
        if not self._initialized:
            self.db.init()
            self.store.prepare()
            self._initialized = True

    def close(self) -> None:
        self.embedder.close()
        self.store.close()

    def __enter__(self) -> "IngestionService":
        try:
            self.initialize()
            return self
        except Exception:
            self.close()
            raise

    def __exit__(self, *_: object) -> None:
        self.close()

    def _reset_run(self) -> None:
        self.stats = IngestionStats()
        self.last_source_ids = []

    @contextmanager
    def _source_directory(self, prefix: str):
        path = Path(tempfile.mkdtemp(prefix=prefix, dir=Path(self.settings.source_root)))
        try:
            yield path
        finally:
            if self.settings.cleanup_source:
                shutil.rmtree(path, ignore_errors=True)

    def _add_stats(self, stats: IngestionStats) -> None:
        self.stats.sources += stats.sources
        self.stats.files += stats.files
        self.stats.chunks += stats.chunks
        self.stats.skipped += stats.skipped

    def _new_indexer(
        self,
        *,
        source_id: str,
        source_type: str,
        source_name: str,
        source_ref: str | None = None,
        url_for_path=None,
    ) -> Indexer:
        return Indexer(
            db=self.db,
            store=self.store,
            embedder=self.embedder,
            source_id=source_id,
            source_type=source_type,
            source_name=source_name,
            source_ref=source_ref,
            embedding_dim=self.settings.embedding_dim,
            embed_batch_size=self.settings.embedding_batch_size,
            url_for_path=url_for_path,
        )

    def _begin_source(
        self,
        *,
        source_id: str,
        source_type: str,
        name: str,
        ref: str | None,
        url: str | None,
        metadata: dict,
    ) -> None:
        self.last_source_ids.append(source_id)
        self.db.upsert_source(
            id=source_id,
            type=source_type,
            name=name,
            ref=ref,
            url=url,
            status="running",
            metadata=metadata,
        )
        self.store.delete_source(source_id)
        self.db.reset_source(source_id)

    def _fail_source(self, source_id: str | None) -> None:
        if source_id:
            try:
                self.db.set_source_status(source_id, "failed")
                job_log(f"source {source_id} marked failed", level="error")
            except Exception:
                pass

    def ingest_github(self, repo: str, ref: str = "main") -> dict[str, int]:
        self._reset_run()
        self.initialize()
        repo = validate_repo(repo)
        ref = ref.strip()
        if not ref:
            raise ValueError("A GitHub branch, tag, or commit ref is required")
        source_id = stable_uuid("github", repo, ref)
        source_url = f"https://github.com/{repo}"
        self._begin_source(
            source_id=source_id,
            source_type="github",
            name=repo,
            ref=ref,
            url=source_url,
            metadata={"repository": repo, "requested_ref": ref},
        )
        root = Path(self.settings.source_root)
        root.mkdir(parents=True, exist_ok=True)
        try:
            with self._source_directory("github-") as temporary:
                job_log(f"downloading {repo}@{ref} tarball")
                checkout, commit = download_github_repo(
                    repo, ref, temporary, token=self.settings.github_token
                )
                job_log(f"checked out commit {commit}")
                revision = commit or ref
                self.db.upsert_source(
                    id=source_id,
                    type="github",
                    name=repo,
                    ref=revision,
                    url=source_url,
                    status="running",
                    metadata={"repository": repo, "requested_ref": ref, "commit": commit},
                )

                def file_url(path: str) -> str:
                    return (
                        f"https://github.com/{repo}/blob/{quote(revision, safe='')}/"
                        f"{quote(path, safe='/')}"
                    )

                indexer = self._new_indexer(
                    source_id=source_id,
                    source_type="github",
                    source_name=repo,
                    source_ref=revision,
                    url_for_path=file_url,
                )
                stats = indexer.index_directory(
                    checkout, metadata={"repository": repo, "commit": commit}
                )
                job_log(
                    f"indexing complete: {stats.files} files, "
                    f"{stats.chunks} chunks, {stats.skipped} skipped"
                )
                self._add_stats(stats)
                self.db.set_source_status(source_id, "indexed")
                return self.stats.as_dict()
        except Exception:
            self._fail_source(source_id)
            raise

    def ingest_aosp(
        self,
        *,
        branch: str | None = None,
        projects: list[str] | tuple[str, ...] | None = None,
        manifest_url: str | None = None,
        allow_full: bool | None = None,
    ) -> dict[str, int]:
        self._reset_run()
        self.initialize()
        branch = branch or self.settings.aosp_branch
        manifest_url = manifest_url or self.settings.aosp_manifest_url
        requested = list(projects) if projects is not None else list(self.settings.aosp_projects)
        allow_full = self.settings.aosp_allow_full_sync if allow_full is None else allow_full
        root = Path(self.settings.source_root) / "aosp"
        root.mkdir(parents=True, exist_ok=True)
        current_source: str | None = None
        try:
            check_free_disk(root, min(5, self.settings.aosp_min_free_gb))
            initialize_checkout(root, manifest_url=manifest_url, branch=branch)
            available = manifest_projects(root)
            resolved = resolve_projects(requested, available, allow_full=allow_full)
            if not requested and allow_full:
                # A full manifest is deliberately opt-in. Sequential project
                # syncing limits checkout size, but vectors still need room.
                check_free_disk(root, max(350, self.settings.aosp_min_free_gb))
            for project, relative_path in resolved:
                check_free_disk(root, self.settings.aosp_min_free_gb)
                job_log(f"syncing {project}")
                sync_project(root, project, jobs=self.settings.aosp_sync_jobs)
                checkout = project_path(root, relative_path)
                revision = project_revision(root, relative_path)
                source_id = stable_uuid("aosp", project, branch)
                current_source = source_id
                source_url = f"https://android.googlesource.com/{project}"
                self._begin_source(
                    source_id=source_id,
                    source_type="aosp",
                    name=project,
                    ref=revision or branch,
                    url=source_url,
                    metadata={
                        "manifest": manifest_url,
                        "branch": branch,
                        "project": project,
                        "manifest_path": relative_path,
                        "revision": revision,
                    },
                )

                def project_file_url(path: str, *, _project=project, _revision=revision or branch) -> str:
                    return (
                        f"https://android.googlesource.com/{_project}/+/"
                        f"{_revision}/{quote(path, safe='/')}"
                    )

                indexer = self._new_indexer(
                    source_id=source_id,
                    source_type="aosp",
                    source_name=project,
                    source_ref=revision or branch,
                    url_for_path=project_file_url,
                )
                stats = indexer.index_directory(
                    checkout,
                    metadata={
                        "project": project,
                        "manifest_path": relative_path,
                        "branch": branch,
                        "revision": revision,
                    },
                )
                self._add_stats(stats)
                self.db.set_source_status(source_id, "indexed")
                current_source = None
                if self.settings.cleanup_source and checkout != root.resolve():
                    shutil.rmtree(checkout, ignore_errors=True)
            return self.stats.as_dict()
        except Exception:
            self._fail_source(current_source)
            raise
        finally:
            if self.settings.cleanup_source:
                try:
                    cleanup_checkout(root)
                except OSError:
                    # Preserve the original ingestion result/error; a later
                    # operator can remove a leftover checkout manually.
                    pass

    def ingest_site(self, url: str, *, max_pages: int | None = None) -> dict[str, int]:
        self._reset_run()
        self.initialize()
        url = validate_public_url(url)
        source_id = stable_uuid("website", url)
        self._begin_source(
            source_id=source_id,
            source_type="website",
            name=url,
            ref=None,
            url=url,
            metadata={"start_url": url},
        )
        try:
            indexer = self._new_indexer(
                source_id=source_id,
                source_type="website",
                source_name=url,
                url_for_path=lambda path: path,
            )

            def receive(page) -> None:
                indexer.add_text(
                    page.url,
                    page.text,
                    title=page.title,
                    language="html-text",
                    metadata=page.metadata,
                    max_chars=1800,
                    overlap_chars=200,
                )

            crawl_site(
                url,
                max_pages=max_pages or self.settings.web_crawl_max_pages,
                delay=self.settings.web_crawl_delay,
                timeout=self.settings.web_crawl_timeout,
                on_page=receive,
            )
            stats = indexer.close()
            job_log(
                f"crawl complete: {stats.files} pages, "
                f"{stats.chunks} chunks, {stats.skipped} skipped"
            )
            self._add_stats(stats)
            self.db.set_source_status(source_id, "indexed")
            return self.stats.as_dict()
        except Exception:
            self._fail_source(source_id)
            raise

    def ingest_arxiv(
        self,
        *,
        paper_ids: list[str] | tuple[str, ...] | None = None,
        query: str | None = None,
        max_results: int | None = None,
        include_pdf: bool = True,
    ) -> dict[str, int]:
        self._reset_run()
        self.initialize()
        if isinstance(paper_ids, str):
            paper_ids = [paper_ids]
        has_ids = bool(paper_ids)
        has_query = bool(query and query.strip())
        if has_ids == has_query:
            raise ArxivError("Provide exactly one of paper_ids or query")
        max_results = self.settings.arxiv_max_results if max_results is None else max_results
        job_log(f"fetching arXiv papers: {paper_ids or query}")
        papers = fetch_arxiv_papers(
            paper_ids=paper_ids,
            query=query,
            max_results=max_results,
            timeout=self.settings.arxiv_timeout,
        )
        job_log(f"fetched {len(papers)} papers")
        root = Path(self.settings.source_root)
        root.mkdir(parents=True, exist_ok=True)
        current_source: str | None = None
        try:
            with self._source_directory("arxiv-") as temporary:
                for index, paper in enumerate(papers):
                    # Use the version-independent ID so a new version replaces
                    # the previous source rather than creating a duplicate.
                    source_id = stable_uuid("arxiv", paper.canonical_id)
                    current_source = source_id
                    self._begin_source(
                        source_id=source_id,
                        source_type="arxiv",
                        name=paper.title,
                        ref=paper.versioned_id,
                        url=paper.abs_url,
                        metadata=paper.metadata(),
                    )
                    pdf_info: dict = {
                        "pdf_status": "pending" if include_pdf else "not_requested"
                    }
                    text = paper.abstract
                    if include_pdf:
                        pdf_path = temporary / (paper.canonical_id.replace("/", "_") + ".pdf")
                        try:
                            download_arxiv_pdf(
                                paper,
                                pdf_path,
                                max_bytes=self.settings.arxiv_max_pdf_bytes,
                                timeout=self.settings.arxiv_timeout,
                            )
                            text, pages, truncated = extract_pdf_text(
                                pdf_path, max_pages=self.settings.arxiv_max_pages
                            )
                            pdf_info = {
                                "pdf_status": "indexed",
                                "pdf_pages": pages,
                                "pdf_pages_indexed": min(pages, self.settings.arxiv_max_pages),
                                "pdf_truncated": truncated,
                            }
                        except Exception as exc:
                            # Scanned PDFs and temporary download failures should
                            # not discard an otherwise useful abstract.
                            logger.warning(
                                "Using arXiv abstract for %s: %s", paper.versioned_id, exc
                            )
                            pdf_info = {
                                "pdf_status": "abstract_fallback",
                                "pdf_error": str(exc)[-300:],
                            }
                    if not text.strip():
                        raise ArxivError(
                            f"Paper {paper.versioned_id} has neither abstract nor extractable PDF text"
                        )
                    indexer = self._new_indexer(
                        source_id=source_id,
                        source_type="arxiv",
                        source_name=paper.title,
                        source_ref=paper.versioned_id,
                        url_for_path=lambda _path, _paper=paper: _paper.abs_url,
                    )
                    indexer.add_text(
                        paper.canonical_id,
                        text,
                        title=paper.title,
                        language="arxiv-paper",
                        metadata={**paper.metadata(), **pdf_info},
                        max_chars=6000,
                        overlap_chars=500,
                    )
                    stats = indexer.close()
                    self._add_stats(stats)
                    self.db.upsert_source(
                        id=source_id,
                        type="arxiv",
                        name=paper.title,
                        ref=paper.versioned_id,
                        url=paper.abs_url,
                        status="indexed",
                        metadata={**paper.metadata(), **pdf_info},
                    )
                    current_source = None
                    if index < len(papers) - 1 and self.settings.arxiv_delay:
                        time.sleep(self.settings.arxiv_delay)
            return self.stats.as_dict()
        except Exception:
            self._fail_source(current_source)
            raise
