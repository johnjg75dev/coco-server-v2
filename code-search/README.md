# Coco Code Search

A self-hosted ingestion and hybrid semantic-search starter for **GitHub repositories, AOSP projects, arXiv papers, and public websites**. It is designed for a small VPS: bounded batches, shallow/source-temporary ingestion, optional source cleanup, and a filtered AOSP default.

## What is included

- **GitHub ingestion** using size-capped repository tarballs, with optional `GITHUB_TOKEN` for private repositories.
- **AOSP ingestion** using Google's official `repo` tool, `--partial-clone`, manifest project resolution, and one-project-at-a-time syncing.
- **arXiv ingestion** by paper ID/URL or keyword/native query, with Atom metadata, PDF text extraction, and abstract fallback for scanned or unreadable PDFs.
- **Website ingestion** for public HTML pages with same-host scoping, robots.txt, redirect checks, private-network blocking, and page/size limits.
- **Cost-free local multimodal embeddings** using `google/embeddinggemma-2` through Sentence Transformers. Text, images, and combined text/image inputs share a vector space; no hosted embedding API is required.
- **Optional Voyage embeddings** with document/query modes, bounded batches, retries, and output-dimension validation when `EMBEDDING_PROVIDER=voyage`.
- **Durable Postgres-backed job queue** with a separate worker, persistent payloads, atomic claims, lease recovery, configurable polling, and exponential retries. Redis or RabbitMQ is not required.
- **PostgreSQL + pgvector** for metadata, full-text keyword search, and vector search. **Qdrant is an optional alternative** for vectors; Postgres remains the metadata/keyword system of record.
- **Hybrid search** (`vector`, `keyword`, or `hybrid`), stable source/document/chunk IDs, source links, line ranges, language, and symbol metadata.
- **Authenticated FastAPI API**, durable ingestion jobs, a CLI, and a same-origin browser UI.

## Architecture

```text
GitHub tarball / AOSP repo / arXiv metadata + PDF / public website
                  |
                  v
       durable job payload in PostgreSQL
                  |
                  v
          separate code-search worker
                  |
                  v
          text extraction + chunking
                  |
                  v
       local EmbeddingGemma 2 (or optional Voyage)
                  |
                  v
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

The default embedding configuration is local `google/embeddinggemma-2` with
`EMBEDDING_DIM=512`. It uses Sentence Transformers 6.1+, disables the unused
audio tower, and keeps the text and vision encoders in one shared space. The
model has native 768-dimensional output and supports 128, 256, and 512 through
Matryoshka truncation (768 is also valid); 512 is the default to match the
existing pgvector schema. Other schema dimensions, such as 384, are rejected
for this model. CPU inference uses float32. The first vector request downloads the model into `/data/models`;
later requests use the cache and can run with `HF_HUB_OFFLINE=true`.

There is no hosted embedding API charge. The initial model download, VPS
hardware, and electricity are still real costs. Voyage remains available as an
opt-in provider with a paid API key and supports 256, 512, 1024, and 2048
output dimensions for the models used here.

**Changing embedding provider, model, or dimension requires a fresh vector
store or reingestion of every source.** Vectors from different models are not
compatible even when their dimensions happen to match. In particular, existing
Voyage vectors must be reindexed before using local vector or hybrid search.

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

Requirements: Docker Engine with Compose v2 and enough disk for the selected sources and model cache. No Voyage API key is needed for the default local provider.

```bash
cd code-search
cp .env.example .env
# Edit .env: replace POSTGRES_PASSWORD and API_KEY. Keep the default
# EMBEDDING_PROVIDER=llamacpp for cost-free local embeddings.
# Use URL-safe characters in POSTGRES_PASSWORD because it is placed in DATABASE_URL.

docker compose up -d --build
docker compose logs -f app worker
```

Compose starts both the API (`app`) and the durable job executor (`worker`). The app initializes the schema and vector collection at startup; the worker initializes the same schema before claiming jobs. PostgreSQL and Qdrant are not published to host ports. The app listens on internal port `8000`; it is not published directly to a host port.

When deploying through **Coolify**, add the public domain under **Domains**, select the `app` service, and use internal port `8000`. Coolify configures Traefik routing and HTTPS; no additional Nginx or Caddy reverse-proxy service is needed. Open the configured domain, paste the same `API_KEY` into the UI, and use the ingestion tabs. The UI stores the key only in `sessionStorage` for the current tab.

The model is downloaded lazily on the first text, image, or vector request. To prewarm the shared cache before indexing, run:

```bash
docker compose exec worker code-search embed --text "warm up the local model"
```

For offline inference after that download, set `HF_HUB_OFFLINE=true` in `.env` and recreate the services. The model checkpoint is Apache-2.0; review its license and your hardware requirements before deployment.

### Unified repository deployment

From the **repository root**, use the root `.env.example` and `docker-compose.yml` instead. This starts Coco Server, code-search (API and worker), and Postgres together, with optional Qdrant support and no bundled reverse proxy:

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

## Durable job queue

The HTTP ingestion endpoints write a job ID, kind, and payload to the
`ingestion_jobs` Postgres table and return `202`. They no longer run work in an
in-memory thread pool, so an API restart does not discard queued jobs. The
`worker` service executes those rows; Redis and RabbitMQ are optional alternatives,
not additional requirements for this deployment.

- `JOB_POLL_INTERVAL` controls how often an idle worker checks for due work
  (default `2` seconds).
- A failed attempt is requeued with exponential backoff starting at
  `JOB_RETRY_INTERVAL` (default `30` seconds), capped at
  `JOB_MAX_RETRY_INTERVAL` (default `300` seconds). `JOB_MAX_ATTEMPTS` defaults
  to `5`; exhausted jobs become `failed` and remain visible for inspection.
- Workers claim due rows atomically with `FOR UPDATE SKIP LOCKED`. A lease and
  heartbeat prevent a long job from being claimed by another worker, while an
  expired lease is recovered after a crash.
- `GET /api/jobs?status=failed` lists exhausted jobs. `GET /api/jobs/summary`
  returns per-status counts. `POST /api/jobs/{job_id}/retry` manually requeues
  a failed job with a fresh attempt budget.
- The web UI (served at `/`) has **Jobs** and **Workers** tabs: queue counts,
  a filterable job list with expandable errors, one-click retry, and a Logs
  expander showing persisted events (claim, download, indexing milestones,
  embedding batches, completion/failure) streamed into Postgres as the job
  runs — and a live table of worker heartbeats (status, age, current job,
  jobs succeeded/failed counters). Both tabs auto-refresh every 5 seconds.

### Browser login and settings

The UI at `/` uses a browser session instead of an API key. On the very first
visit — while the users table is empty — the page offers one-time setup to
create the admin account (username plus a password of at least 8 characters);
after that it is a normal login screen. Sessions are 7-day httpOnly
SameSite=Lax cookies; session tokens are stored hashed in Postgres; logout
and expiry are enforced server-side. `X-API-Key`/`Authorization: Bearer`
remain supported for scripts and the CLI as a service identity (no per-user
settings). The ⚙ button saves per-user preferences — default search mode,
results limit, and Jobs/Workers auto-refresh and interval — in Postgres, so
they follow you across devices. The UI sends `X-Requested-With: fetch` on
cookie-authenticated writes; the API key path does not require it.

### Worker health checks

The worker never serves HTTP, so liveness is tracked through Postgres
heartbeats instead. Each worker upserts a `worker_heartbeats` row every
`WORKER_HEARTBEAT_INTERVAL` seconds (default `10`). The Compose file wires
`python -m code_search.healthcheck` as the worker's Docker healthcheck: it
exits `0` when this host's heartbeat is fresh (younger than
`WORKER_HEARTBEAT_STALE_SECONDS`, default `45`) and `1` otherwise, so the
container — and the Coolify app status — reflects the worker's actual
liveness. `GET /api/workers` exposes the same data, marking rows `active` or
`stale`; a clean worker shutdown deletes its row, while a crashed worker goes
stale after the threshold.
- For a one-off worker invocation, run `docker compose exec worker
  code-search worker --once` (at most one due job).

Delivery is **at least once**, not exactly once. If a worker dies after writing
results but before acknowledging the job, the job can run again. Source
reindexing replaces that source's documents/chunks and vector points; operators
should still make ingestion idempotent when adding new job types.

The CLI `ingest-*` commands remain synchronous, one-off administrative commands
for debugging. Use the authenticated HTTP ingestion endpoints when you want the
durable queue and retries.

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

Search results contain the chunk text, source/path, line range, score, and (when available) a link to the original GitHub, Android, or arXiv source. Keyword-only search does not call an embedding provider; vector and hybrid modes use the configured embedder.

Hybrid mode fuses the vector and keyword legs with **Reciprocal Rank Fusion**
(`score = Σ 1/(60 + rank)` per leg) instead of blending raw scores. Cosine
similarity and Postgres ts_rank live on different scales, so RRF is what makes
"found by both a semantic match and an exact token match" reliably outrank a
strong single-leg hit. Raw `vector_score` / `keyword_score` are still returned
alongside the fused `score`.

### AST-aware code chunking

Source files are split by their syntax tree (tree-sitter grammars for Python,
Go, JavaScript/TypeScript/TSX, Rust, Java, Kotlin, Swift, Ruby, PHP, C, C++,
C#, and Bash). Each function/class/struct/impl declaration becomes its own
chunk; small non-declaration runs (imports, comments) are packed together;
oversized containers recurse into their children. Chunk symbols are dotted
lineages, e.g. `IngestionService._fail_source` or `BillingService` for a class
block, and line ranges come straight from node positions. Anything that does
not parse, or a language without a grammar, falls back to the line-aware
window splitter (`.md`, `.yaml`, `.json`, `.txt`, crawl pages, arXiv text).

The chunker never splits inside a function unless that function alone exceeds
the budget; then its body is windowed on line boundaries. Re-ingesting a
source after changing the chunker (or switching embedding models) replaces
its chunks with the new ones.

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

## Quantized local embeddings via llama.cpp (recommended)

Set `EMBEDDING_PROVIDER=llamacpp` to run EmbeddingGemma 2 in Q4_K_M GGUF
through the `embeddings` sidecar service (`ghcr.io/ggml-org/llama.cpp:server`,
`--embeddings`, port 8080 internal). The sidecar downloads the ~180 MB GGUF on
first start into the `embeddings_models` volume. The code-search image does
not install torch/sentence-transformers in this mode, and the GGUF serves
native 768-dimensional vectors. `LLAMACPP_API_KEY` is not required; point
`LLAMACPP_BASE_URL` elsewhere to use your own llama.cpp/ollama embeddings
server. Switching providers changes the vector dimension — run
`code-search reset-embeddings --yes` once (it drops and recreates
`chunks.embedding` as `vector(768)` and deletes every chunk/document; search
data must be re-indexed afterwards).

Task instruction prefixes follow the EmbeddingGemma 2 model card exactly:
queries are embedded with `task: search result | query: ` and corpus chunks
with `title: {title} | text: ` (titles default to the file path; `title: none`
when absent). The HF in-process runner and the llama.cpp sidecar apply the
same strings; the Voyage provider applies its own server-side prefixes. Index
documents and query with the matching method, or retrieval quality drops.

## Local multimodal embeddings

The `local` provider runs entirely in the application/worker containers and
requires the `[local]` extra (torch + sentence-transformers). Text ingestion
and vector search use the model's `Document` and `SearchQuery` prompts. The
authenticated embedding endpoint also accepts an image or a combined
text/image input:

```bash
curl -sS -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  --data '{"text":"a diagram of the Android binder IPC"}' \
  http://<vps-address>:8000/api/embeddings
```

For an image, send base64 (a `data:image/...;base64,...` URL also works) in the
`image` field. Supplying both `text` and `image` creates one composed multimodal
vector. Images are limited to 10 MB and are not written to disk. The endpoint
returns the model, dimension, and vector; it does not persist the image. Existing
source ingestion indexes text chunks; image vectors can be used by a client for
cross-modal retrieval.

The CLI provides the same local text/image capability without the HTTP API:

```bash
docker compose exec worker code-search embed --text "binder transaction"
docker compose exec worker code-search embed --image /data/sources/example.png --text "binder diagram"
```

Set `LOCAL_EMBEDDING_MULTIMODAL=false` only for a text-only deployment; that
also unloads the vision tower. Image requests require the multimodal setting.
On a CPU-only VPS, start with one worker and a modest `EMBEDDING_BATCH_SIZE`;
each API/worker process has its own in-memory model copy, although they share
the persistent model cache.

## HTTP API

All `/api/*` routes except health and the public metadata catalog require `X-API-Key: <API_KEY>`, `Authorization: Bearer <API_KEY>`, or a valid session cookie from `POST /api/auth/login`. The OpenAI-compatible `/v1/embeddings` route also accepts those credentials. In the unified VPS deployment, prefix these routes with `/code-search` (for example, `/code-search/api/search` and `/code-search/health`) when `CODE_SEARCH_ROOT_PATH=/code-search`; standalone deployments use the paths below directly.

- `GET /health`
- `GET /api/auth/status` (whether first-time setup is required)
- `POST /api/auth/setup` (one-time admin account creation; 403 once done)
- `POST /api/auth/login` (sets the session cookie) and `POST /api/auth/logout`
- `GET /api/auth/me` (current identity; works with session cookie or API key)
- `GET /api/settings`, `PUT /api/settings` (per-user saved preferences)
- `GET /api/config`
- `GET /api/embedding-models` (public metadata; optional bounded `limit` and `online` refresh)
- `POST /v1/embeddings` (OpenAI-compatible local text embeddings with `model`, `input`, and optional `dimensions`)
- `GET /api/sources`
- `DELETE /api/sources/{source_id}`
- `POST /api/ingest/github` with `{"repo":"owner/repo","ref":"main"}`
- `POST /api/ingest/aosp` with `{"branch":"android-latest-release","projects":["platform/frameworks/base"]}`
- `POST /api/ingest/site` with `{"url":"https://example.com/docs","max_pages":20}`
- `POST /api/ingest/arxiv` with `{"paper_ids":["1706.03762"],"include_pdf":true}` or `{"query":"graph networks","max_results":5,"include_pdf":false}`
- `GET /api/jobs` and `GET /api/jobs/{job_id}`
- `GET /api/jobs/summary` (per-status counts)
- `GET /api/workers` (heartbeats with active/stale status)
- `GET /api/jobs/{job_id}/logs` (persisted stage/error events per job)
- `POST /api/jobs/{job_id}/retry`
- `POST /api/embeddings` with `text`, `image` (base64), or both
- `GET /api/search?q=...&mode=hybrid&limit=10`

FastAPI's OpenAPI documentation is available at `/docs` when the app is running. Ingestion endpoints return `202` with a job ID; long AOSP/arXiv jobs should be polled through the job endpoint.

## Coco Server integration boundary

The main Coco Server first-start page can list this service's Sentence Transformers catalog and save a local provider/default embedding model. Run this service with `EMBEDDING_PROVIDER=local` for that integration; `/v1/embeddings` rejects requests when Voyage is selected. Set `COCO_CODE_SEARCH_URL` to the service's reachable internal URL and `COCO_CODE_SEARCH_API_KEY` to the same `API_KEY` used here. The public catalog returns metadata only; provider credentials and this service's internal connection details stay private.

Changing the embedding model or vector dimension changes the vector field used by Coco Server semantic/hybrid search. Reindex existing documents before using those modes with the new model; changing only the vector field does not make existing vectors compatible.

This starter still provides the custom code/AOSP/arXiv pipeline and its own search API/UI. It **does not automatically write to Coco Server's internal datastores**. Ordinary Coco document ingestion and code-search ingestion remain separate unless a supported connector or API integration is configured.

## Operations and security

- Keep `API_KEY`, `POSTGRES_PASSWORD`, and `GITHUB_TOKEN` in `.env`, not source code or chat logs. `VOYAGE_API_KEY` is only needed when explicitly using the Voyage provider.
- Use HTTPS and a reverse proxy for the publicly reachable app. Do not expose Postgres or Qdrant directly.
- Website crawling is intentionally restricted to public HTTP(S) addresses. It does not authenticate to private sites and respects robots.txt.
- arXiv metadata and PDFs are fetched only from arxiv.org hosts. PDF text extraction does not perform OCR; abstract fallback keeps metadata-only or scanned papers searchable.
- With the default local provider, text and image inference stays inside the containers; only the initial model download needs external network access. With `EMBEDDING_PROVIDER=voyage`, text being embedded leaves the VPS through that hosted API.
- Back up `postgres_data` along with the application data: it contains both indexed vectors and durable job payloads/retry state.
- AOSP's unauthenticated download quota can be triggered by shared IPs. AOSP offers authenticated access through its `/a/` manifest flow; configure credentials through Git's credential mechanism rather than embedding them in URLs.
- Back up the `postgres_data` volume before reindexing. Source cleanup is enabled by default, so deleted source checkouts cannot be used to rebuild vectors without downloading them again.
- Reindexing a source replaces its documents/chunks and vector points. It is not yet a delta-based incremental sync.

## Tests

```bash
python -m venv .venv
.venv/bin/pip install -e '.[test]'
.venv/bin/pytest -q
```

The tests cover chunking, file discovery, manifest resolution, Voyage and local embedding response parsing, text/image model inputs, queue retry behavior, pgvector initialization order, crawl safeguards, arXiv ID/Atom/PDF handling and abstract fallback, search merging, and batched indexing with fake backends. Docker/Postgres/Qdrant and a real model download still need to be exercised on the VPS.

## Layout

```text
src/code_search/
  api.py              FastAPI app and durable job enqueue endpoints
  server.py           ASGI entrypoint with reverse-proxy root-path support
  cli.py              command-line entry point, worker, and embedding commands
  chunking.py         bounded code/text chunking and file discovery
  database.py         Postgres schema, vector queries, and atomic job queue
  embeddings.py       local EmbeddingGemma 2 and optional Voyage clients
  worker.py           leased worker loop, retries, and stale-job recovery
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
