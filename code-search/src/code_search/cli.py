from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_settings
from .database import Database
from .ingestion import IngestionService
from .search import SearchService
from .vector_store import build_vector_store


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
        help="skip PDF download and index only metadata/abstract text",
    )

    search = subparsers.add_parser("search", help="Search indexed chunks")
    search.add_argument("query")
    search.add_argument("--mode", choices=["vector", "keyword", "hybrid"], default="hybrid")
    search.add_argument("--limit", type=int, default=10)
    search.add_argument("--source-id")

    args = parser.parse_args(argv)
    if args.command == "init-db":
        _init_db()
        return

    settings = load_settings()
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
