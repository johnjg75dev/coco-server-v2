# Coco Code Search

A self-hosted ingestion and hybrid semantic-search starter for **GitHub repositories, AOSP projects, arXiv papers, and public websites**. It is designed for a small VPS: bounded batches, shallow/source-temporary ingestion, optional source cleanup, and a filtered AOSP default.

## What is included

- **GitHub ingestion** using size-capped repository tarballs, with optional `GITHUB_TOKEN` for private repositories.
- **AOSP ingestion** using Google's official `repo` tool, `--partial-clone`, manifest project resolution, and one-project-at-a-time syncing.
- **arXiv ingestion** by paper ID/URL or keyword/native query, with Atom metadata, PDF text extraction, and abstract fallback for scanned or unreadable PDFs.
- **Website ingestion** for public HTML pages with same-host scoping, robots.txt, redirect checks, private-network blocking, and page/size limits.
- **Voyage embeddings** with document/query modes, bounded batches, retries, and output-dimension validation.
- **PostgreSQL + pgvector** for metadata, full-text keyword search, and vector search. **Qdrant is an optional alternative** for vectors; Postgres remains the metadata/keyword system of record.
- **Hybrid search** (`vector`, `keyword`, or `hybrid`), stable source/document/chunk IDs, source links, line ranges, language, and symbol metadata.
- **Authenticated FastAPI API**, background ingestion jobs, a CLI, and a same-origin browser UI.

## Architecture

```text
GitHub tarball / AOSP repo / arXiv metadata + PDF / public website
                  |
                  v
          text extraction + chunking
                  |
                  v
       Voyage embedding API (hosted)
                  |
          +-------+--------+
          |                |
          v                v
   PostgreSQL            pgvector OR Qdrant
   sources/documents      vectors + metadata join
   chunks + FTS index     (Postgres is still canonical metadata)
          |
          v
   Hybrid search API + browser UI
```

The default embedding configuration is `voyage-3.5` with `EMBEDDING_DIM=512`. Voyage supports 256, 512, 1024, and 2048 output dimensions for the models used here; changing the dimension requires a fresh database/collection or a deliberate migration.

## Capacity and AOSP safety

The supplied environment targets approximately **6 vCPU, 12 GB RAM, 200 GB disk, no GPU**. A full AOSP checkout is not a safe default on that disk. AOSP's [download documentation](https://source.android.com/docs/setup/download) currently recommends about 400 GB free for checkout and building, and its [setup requirements](https://source.android.com/docs/setup/start/requirements) list 64 GB RAM for Android development. This project only indexes source (it does not build Android), but vectors, Postgres indexes, and temporary checkouts still need capacity.

Therefore:

- `AOSP_PROJECTS` defaults to four framework/system projects.
- AOSP projects are synced and indexed sequentially.
- `AOSP_MIN_FREE_GB=30` is checked before each project sync.
- Full-manifest sync is disabled by default. It requires an empty project list plus explicit opt-in through `AOSP_ALLOW_FULL_SYNC=true`, `--full`, or the API's `allow_full` field.
- Full-manifest mode additionally requires at least 350 GiB free and should only be used on a larger disk.
- `CLEANUP_SOURCE=true` removes temporary GitHub/AOSP checkouts and arXiv PDFs after indexing. Set it to `false` only when you have enough disk for debugging.

## Quick start on the VPS

Requirements: Docker Engine with Compose v2, a Voyage API key, and enough disk for the selected sources.

```bash
cd code-search
cp .env.example .env
# Edit .env: replace POSTGRES_PASSWORD, API_KEY, and VOYAGE_API_KEY.
# Use URL-safe characters in POSTGRES_PASSWORD because it is placed in DATABASE_URL.

docker compose up -d --build
docker compose logs -f app
```

The app initializes the schema and vector collection at startup. PostgreSQL and Qdrant are not published to host ports. The app listens on internal port `8000`; it is not published directly to a host port.

When deploying through **Coolify**, add the public domain under **Domains**, select the `app` service, and use internal port `8000`. Coolify configures Traefik routing and HTTPS; no additional Nginx or Caddy reverse-proxy service is needed. Open the configured domain, paste the same `API_KEY` into the UI, and use the ingestion tabs. The UI stores the key only in `sessionStorage` for the current tab.

### Unified repository deployment

From the **repository root**, use the root `.env.example` and `docker-compose.yml` instead. This starts Coco Server, code-search, and Postgres together, with optional Qdrant support and no bundled reverse proxy:

```bash
cp .env.example .env
# Edit the root .env secrets, then:
docker compose up -d --build
```

When using **Coolify with Traefik**, configure these services under **Domains**:

- Coco web UI: service `coco`, internal port `9000`
- Coco API: service `coco`, internal port `2900`
- Code-search: service `code-search`, internal port `8000`

For example, use `find.alphabitlabs.com` for Coco, `api.find.alphabitlabs.com` for its API, and `code.find.alphabitlabs.com` for code-search, or choose your own DNS names. The unified deployment leaves `CODE_SEARCH_ROOT_PATH` empty by default so code-search works at the root of a dedicated subdomain. If you use a `/code-search` path instead, set `CODE_SEARCH_ROOT_PATH=/code-search` and configure Traefik to strip that prefix before forwarding.

From the repository root, use the service name `code-search` for CLI commands, for example:

```bash
docker compose exec code-search code-search init-db
docker compose exec code-search code-search ingest-github --repo your-org/your-repo --ref main
```

### Initialize or inspect from the CLI

```bash
docker compose exec app code-search init-db
docker compose exec app code-search ingest-github --repo your-org/your-repo --ref main
docker compose exec app code-search ingest-site --url https://example.com/docs --max-pages 20
```

For a filtered AOSP run using the defaults in `.env`:

```bash
docker compose exec app code-search ingest-aosp --branch android-latest-release
```

Or specify projects explicitly:

```bash
docker compose exec app code-search ingest-aosp \
  --branch android-latest-release \
  --projects platform/frameworks/base,platform/frameworks/native,platform/system/core,platform/system/security
```

`android-latest-release` is a moving release branch. Use an immutable tag or commit when reproducibility matters. If you change branches, use a fresh `SOURCE_ROOT`/checkout or remove the old AOSP working directory first.

### arXiv papers

Ingest exact papers by bare ID, `arxiv:` ID, abstract URL, or PDF URL (up to 25 per job):

```bash
docker compose exec app code-search ingest-arxiv \
  --ids 1706.03762,hep-th/9901001
```

Search arXiv and ingest the newest matching papers (plain text becomes an `all:"..."` query; native arXiv query syntax is also accepted):

```bash
docker compose exec app code-search ingest-arxiv \
  --query 'cat:cs.AI AND all:"transformer"' --max-results 5
```

Full PDF text is downloaded and indexed by default. If a PDF is scanned, unreadable, too large, or temporarily unavailable, the paper's abstract is indexed instead and its metadata records `pdf_status=abstract_fallback`. There is no OCR pass. Use `--abstract-only` to skip PDF downloads entirely:

```bash
docker compose exec app code-search ingest-arxiv \
  --query "graph networks" --abstract-only
```

arXiv requests are rate-limited politely with `ARXIV_DELAY=3.0` seconds between papers. Defaults and safety limits are configurable in `.env`: `ARXIV_MAX_RESULTS` (maximum 25), `ARXIV_MAX_PDF_MB` (40), `ARXIV_MAX_PAGES` (200), and `ARXIV_TIMEOUT` (30 seconds). Each paper is a separate `arxiv` source keyed by its version-independent ID, so reingesting a newer version replaces the earlier paper.

### Full AOSP is intentionally not the default

To request a full manifest, set all of the following in `.env` **on a suitably large disk**:

```dotenv
AOSP_PROJECTS=
AOSP_ALLOW_FULL_SYNC=true
AOSP_MIN_FREE_GB=350
```

Then recreate the app container and run `code-search ingest-aosp --full`. Do not attempt this on the stated 200 GB VPS. Even with sequential project cleanup, vector and database growth must be monitored.

## Search

From the VPS itself:

```bash
curl -sS -H "X-API-Key: $API_KEY" \
  --get --data-urlencode "q=Android Binder transaction" \
  --data-urlencode "mode=hybrid" \
  --data-urlencode "limit=10" \
  https://<your-domain>/api/search
```

Or use the CLI:

```bash
docker compose exec app code-search search "Android Binder transaction" --mode hybrid --limit 10
docker compose exec app code-search search "ServiceManager" --mode keyword --limit 10
```

Search results contain the chunk text, source/path, line range, score, and (when available) a link to the original GitHub, Android, or arXiv source. Keyword-only search does not call Voyage; vector and hybrid modes do.

## Optional Qdrant mode

Qdrant stores vectors while Postgres stores canonical documents, chunks, metadata, and keyword results. To switch:

1. Set `VECTOR_STORE=qdrant` in `.env` (and optionally `QDRANT_API_KEY`).
2. Start the optional service and rebuild the app:

   ```bash
   docker compose --profile qdrant up -d --build
   docker compose exec app code-search init-db
   ```

3. **Reingest existing sources.** Switching stores does not migrate existing pgvector rows into Qdrant. The Qdrant collection starts empty until new chunks are written.

To return to pgvector, set `VECTOR_STORE=pgvector`, recreate the app without the Qdrant profile, and reingest if the previous pgvector data was removed or its dimension changed.

## HTTP API

All `/api/*` routes except health require `X-API-Key: <API_KEY>` or `Authorization: Bearer <API_KEY>`. In the unified VPS deployment, prefix these routes with `/code-search` (for example, `/code-search/api/search` and `/code-search/health`); standalone deployments use the paths below directly.

- `GET /health`
- `GET /api/config`
- `GET /api/sources`
- `DELETE /api/sources/{source_id}`
- `POST /api/ingest/github` with `{"repo":"owner/repo","ref":"main"}`
- `POST /api/ingest/aosp` with `{"branch":"android-latest-release","projects":["platform/frameworks/base"]}`
- `POST /api/ingest/site` with `{"url":"https://example.com/docs","max_pages":20}`
- `POST /api/ingest/arxiv` with `{"paper_ids":["1706.03762"],"include_pdf":true}` or `{"query":"graph networks","max_results":5,"include_pdf":false}`
- `GET /api/jobs/{job_id}`
- `GET /api/search?q=...&mode=hybrid&limit=10`

FastAPI's OpenAPI documentation is available at `/docs` when the app is running. Ingestion endpoints return `202` with a job ID; long AOSP/arXiv jobs should be polled through the job endpoint.

## Coco Server integration boundary

The public Coco interface already exposes GitHub/GitLab/Gitea and website data-source connectors plus embedding-model configuration, so those can be used for ordinary document ingestion. This starter provides the custom code/AOSP/arXiv pipeline and its own search API/UI.

It **does not automatically write to Coco Server's internal datastores**. A direct Coco integration requires the Coco server source/version, its supported custom-datasource or API mechanism, and credentials. Once that is available, the natural integration point is the OpenAPI search endpoint above or a purpose-built Coco connector; no unsupported endpoint guesses are baked into this project.

## Operations and security

- Keep `API_KEY`, `VOYAGE_API_KEY`, `POSTGRES_PASSWORD`, and `GITHUB_TOKEN` in `.env`, not source code or chat logs.
- Use HTTPS and a reverse proxy for the publicly reachable app. Do not expose Postgres or Qdrant directly.
- Website crawling is intentionally restricted to public HTTP(S) addresses. It does not authenticate to private sites and respects robots.txt.
- arXiv metadata and PDFs are fetched only from arxiv.org hosts. PDF text extraction does not perform OCR; abstract fallback keeps metadata-only or scanned papers searchable.
- Voyage receives the text being embedded. Private repository content therefore leaves the VPS through that hosted API.
- AOSP's unauthenticated download quota can be triggered by shared IPs. AOSP offers authenticated access through its `/a/` manifest flow; configure credentials through Git's credential mechanism rather than embedding them in URLs.
- Back up the `postgres_data` volume before reindexing. Source cleanup is enabled by default, so deleted source checkouts cannot be used to rebuild vectors without downloading them again.
- Reindexing a source replaces its documents/chunks and vector points. It is not yet a delta-based incremental sync.

## Tests

```bash
python -m venv .venv
.venv/bin/pip install -e '.[test]'
.venv/bin/pytest -q
```

The tests cover chunking, file discovery, manifest resolution, embedding response parsing, crawl safeguards, arXiv ID/Atom/PDF handling and abstract fallback, search merging, and batched indexing with fake backends. Docker/Postgres/Qdrant integration still needs to be exercised on the VPS.

## Layout

```text
src/code_search/
  api.py              FastAPI app and background jobs
  server.py           ASGI entrypoint with reverse-proxy root-path support
  cli.py              command-line entry point
  chunking.py         bounded code/text chunking and file discovery
  database.py         Postgres schema and queries
  embeddings.py       Voyage client
  indexer.py          batched document/chunk writer
  ingestion.py        GitHub/AOSP/arXiv/website orchestration
  search.py           hybrid result merging
  vector_store.py     pgvector/Qdrant abstraction
  sources/            source-specific fetchers and safeguards
  sources/arxiv.py    arXiv Atom API, bounded PDF download, and text extraction
  static/index.html   same-origin browser UI
config/aosp-projects.txt
Dockerfile, docker-compose.yml, and .env.example (standalone); the repository root also provides the unified Docker/Compose deployment.
```
