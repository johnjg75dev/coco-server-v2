from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_settings
from .database import Database
from .embeddings import build_embedder
from .ingestion import IngestionService
from .search import SearchService
from .vector_store import build_vector_store
from .worker import JobWorker


def _print(value) -> None:
    print(json.dumps(value, indent=2, default=str))


def _init_db() -> None:
    settings = load_settings()
    db = Database(
        settings.database_url,
        embedding_dim=settings.embedding_dim,
        create_hnsw=settings.vector_store == "pgvector",
    )
    store = build_vector_store(settings, db)
    try:
        db.init()
        store.prepare()
        _print({"status": "initialized", "vector_store": settings.vector_store})
    finally:
        store.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="code-search")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("init-db", help="Create database schema and vector collection")
    reset = subparsers.add_parser(
        "reset-embeddings",
        help="Retype chunks.embedding to EMBEDDING_DIM and clear all indexed rows (requires --yes)",
    )
    reset.add_argument(
        "--yes", action="store_true", help="Confirm deletion of every chunk and document"
    )
    worker_parser = subparsers.add_parser("worker", help="Process durable queued jobs")
    worker_parser.add_argument(
        "--once", action="store_true", help="process at most one due job and exit"
    )

    github = subparsers.add_parser("ingest-github", help="Ingest one GitHub repository")
    github.add_argument("--repo", required=True, help="owner/repository")
    github.add_argument("--ref", default="main", help="branch, tag, or commit")

    aosp = subparsers.add_parser("ingest-aosp", help="Ingest selected AOSP projects")
    aosp.add_argument("--branch", help="manifest branch or tag")
    aosp.add_argument("--manifest-url", help="AOSP manifest URL")
    aosp.add_argument(
        "--projects",
        help="comma-separated manifest project names or checkout paths",
    )
    aosp.add_argument(
        "--projects-file",
        help="file containing one project name or path per line",
    )
    aosp.add_argument(
        "--full",
        action="store_true",
        help="explicitly allow every project in the manifest (requires disk capacity)",
    )

    site = subparsers.add_parser("ingest-site", help="Crawl and ingest a public website")
    site.add_argument("--url", required=True)
    site.add_argument("--max-pages", type=int)

    arxiv = subparsers.add_parser("ingest-arxiv", help="Ingest arXiv papers by ID or query")
    arxiv_source = arxiv.add_mutually_exclusive_group(required=True)
    arxiv_source.add_argument("--ids", help="comma-separated arXiv IDs or abs/PDF URLs")
    arxiv_source.add_argument("--query", help="arXiv keyword query or native query syntax")
    arxiv.add_argument("--max-results", type=int, help="maximum query results (default: 5)")
    arxiv.add_argument(
        "--abstract-only",
        action="store_true",
        help="skip PDF downloads and index only metadata/abstract text",
    )

    search = subparsers.add_parser("search", help="Search indexed chunks")
    search.add_argument("query")
    search.add_argument("--mode", choices=["vector", "keyword", "hybrid"], default="hybrid")
    search.add_argument("--limit", type=int, default=10)
    search.add_argument("--source-id")

    embed = subparsers.add_parser("embed", help="Generate a local text/image embedding")
    embed.add_argument("--text", help="text or caption")
    embed.add_argument("--image", help="path to an image (requires the local provider)")
    embed.add_argument(
        "--input-type", choices=["document", "query"], default="document"
    )

    args = parser.parse_args(argv)
    if args.command == "init-db":
        _init_db()
        return

    if args.command == "reset-embeddings":
        if not args.yes:
            parser.error(
                "reset-embeddings deletes every chunk and document; pass --yes to confirm"
            )
        settings = load_settings()
        db = Database(
            settings.database_url,
            embedding_dim=settings.embedding_dim,
            create_hnsw=settings.vector_store == "pgvector",
        )
        _print(db.reset_embedding_dim(settings.embedding_dim))
        return

    settings = load_settings()
    if args.command == "worker":
        worker = JobWorker(settings)
        try:
            if args.once:
                worker.run_once()
            else:
                worker.run_forever()
        finally:
            worker.close()
        return

    if args.command == "embed":
        if args.text is None and args.image is None:
            parser.error("embed requires --text, --image, or both")
        embedder = build_embedder(settings)
        try:
            if args.image:
                if settings.embedding_provider != "local":
                    raise ValueError("Image embeddings require EMBEDDING_PROVIDER=local")
                if not settings.embedding_multimodal:
                    raise ValueError("Image embeddings require LOCAL_EMBEDDING_MULTIMODAL=true")
                from PIL import Image

                with Image.open(args.image) as source:
                    image = source.convert("RGB")
                vector = embedder.embed_image(image, text=args.text)
            else:
                vector = embedder.embed(
                    [args.text or ""], input_type=args.input_type
                )[0]
            _print(
                {
                    "model": settings.selected_embedding_model,
                    "dimension": settings.embedding_dim,
                    "embedding": vector,
                }
            )
        finally:
            embedder.close()
        return

    if args.command == "ingest-github":
        with IngestionService(settings) as service:
            _print(service.ingest_github(args.repo, args.ref))
    elif args.command == "ingest-aosp":
        projects = None
        if args.projects_file:
            projects = [
                line.strip()
                for line in Path(args.projects_file).read_text().splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ]
        elif args.projects is not None:
            projects = [item.strip() for item in args.projects.split(",") if item.strip()]
        with IngestionService(settings) as service:
            _print(
                service.ingest_aosp(
                    branch=args.branch,
                    projects=projects,
                    manifest_url=args.manifest_url,
                    allow_full=True if args.full else None,
                )
            )
    elif args.command == "ingest-site":
        with IngestionService(settings) as service:
            _print(service.ingest_site(args.url, max_pages=args.max_pages))
    elif args.command == "ingest-arxiv":
        paper_ids = (
            [item.strip() for item in args.ids.split(",") if item.strip()]
            if args.ids
            else None
        )
        with IngestionService(settings) as service:
            _print(
                service.ingest_arxiv(
                    paper_ids=paper_ids,
                    query=args.query,
                    max_results=args.max_results,
                    include_pdf=not args.abstract_only,
                )
            )
    elif args.command == "search":
        service = SearchService(settings)
        try:
            _print(
                service.search(
                    args.query,
                    mode=args.mode,
                    limit=args.limit,
                    source_id=args.source_id,
                )
            )
        finally:
            service.close()


if __name__ == "__main__":
    main()
