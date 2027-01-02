# Coco AI Server - **Co**nnect & **Co**llaborate

Coco Server is a core component of the **Coco AI project**. To explore more about Coco AI, visit: [https://coco.rs/](https://coco.rs/).

As the **heart of Unified Collaboration**, Coco Server forms the backbone of your connected workspace, seamlessly integrating and managing enterprise applications, data, and workflows.

### Key Features

- **Unified Search**: Instantly locate anything across Google Workspace, Dropbox, Confluence, GitHub, and more.
- **Enhanced Collaboration**: Empower team communication and innovation with centralized, easily accessible knowledge.
- **Gen-AI Insights**: Harness AI to unlock your team’s unique expertise, delivering actionable insights and smarter decisions.
- **Effortless Integration**: Built for simple setup, enterprise-grade security, and unmatched scalability.
- **Easy to embedding**: Easily embedding the Coco AI capacities into your website within 1 minute.

### Architecture

Coco AI is designed for extensibility.

![Coco Server Architecture](https://docs.infinilabs.com/coco-server/main/img/coco-server-architecture.png)

## Docker deployment on a VPS

The repository root includes a Compose stack for the existing Coco Server and the new **code-search** service. Coco Server keeps its Go/Easysearch runtime; code-search is built from `code-search/` and uses Postgres with pgvector (Qdrant is optional). No additional Nginx or Caddy reverse proxy is required when using Coolify with Traefik.

The Compose file uses the Coco all-in-one image documented in [the installation guide](docs/content.en/docs/getting-started/install.md), so Coco and Easysearch remain compatible. Set `COCO_IMAGE` in `.env` to use your own Coco image if you build Coco separately. The code-search image is built from this repository by the root `Dockerfile`.

### 1. DNS and secrets

Point the DNS A/AAAA records for your public hostnames at the VPS and allow inbound ports 80 and 443 for Traefik. Then create the local secrets file:

```bash
cp .env.example .env
# Edit .env: replace POSTGRES_PASSWORD, API_KEY, and VOYAGE_API_KEY.
# Use URL-safe characters in POSTGRES_PASSWORD because it is used in DATABASE_URL.
```

Do not commit `.env`. If you leave `EASYSEARCH_INITIAL_ADMIN_PASSWORD` empty, retrieve Coco's generated initial admin password from the Coco container logs.

### 2. Start the stack

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f coco code-search
```

This Compose file does not publish host ports. Coco listens on internal ports `9000` (web) and `2900` (API), and code-search listens on internal port `8000`. Postgres and Qdrant remain private.

In **Coolify → Domains**, add the public services and select the corresponding Compose service and internal port:

| Public service | Compose service | Internal port | Example hostname |
| --- | --- | --- | --- |
| Coco web UI | `coco` | `9000` | `https://find.alphabitlabs.com/` |
| Coco API | `coco` | `2900` | `https://api.find.alphabitlabs.com/` |
| Code search | `code-search` | `8000` | `https://code.find.alphabitlabs.com/` |

Use your own DNS hostnames. Code-search uses an empty `ROOT_PATH` by default so it works at the root of a dedicated subdomain. If you instead want it under `/code-search` on the main domain, set `CODE_SEARCH_ROOT_PATH=/code-search` and configure Traefik to strip that prefix before forwarding.

Open the code-search URL and enter the same `API_KEY` from `.env`. Its browser UI stores that key only in `sessionStorage` for the current tab. The code-search service does **not** automatically write to Coco Server's internal datastores; the two search systems remain separate.

For the optional Qdrant vector store, set `VECTOR_STORE=qdrant` and start the profile:

```bash
docker compose --profile qdrant up -d --build
```

Persistent data is stored in the `coco_data`, `coco_config`, `coco_logs`, `postgres_data`, and `code_search_data` volumes. Back up the Postgres and Coco data volumes before reindexing or upgrading.

### Standalone code-search

The service can still be run on its own from its directory:

```bash
cd code-search
cp .env.example .env
docker compose up -d --build
```

The standalone deployment also uses internal port `8000` without publishing a host port. Use Coolify's Domains settings or your existing Traefik configuration to route to the `app` service on port `8000`.

### Management Console

Coco AI is designed for ease of use.

![Coco Server Home](https://docs.infinilabs.com/coco-server/main/img/home.png)

For more details on Coco Server, visit: 

- [Coco App Documentation](https://docs.infinilabs.com/coco-app/main/)
- [Coco Server Documentation](https://docs.infinilabs.com/coco-server/main/)
- [DeepWiki Coco App](https://deepwiki.com/infinilabs/coco-app)
- [DeepWiki Coco Server](https://deepwiki.com/infinilabs/coco-server)

## First-start model setup

The first-start page combines administrator account creation with language,
vision, and embedding model selection. It includes the built-in providers and a
local **Sentence Transformers** provider. Selections are saved as model
providers and default-model references; model sections can be left empty and
configured later.

To enable local embeddings, run the service in `code-search/` with
`EMBEDDING_PROVIDER=local` (the default), and set these variables in the Coco
Server environment:

```dotenv
# Use the service DNS name when Coco Server runs in another container.
COCO_CODE_SEARCH_URL=http://127.0.0.1:8000
# Must match API_KEY in the code-search service.
COCO_CODE_SEARCH_API_KEY=replace-with-a-long-random-api-key
```

`COCO_CODE_SEARCH_URL` may include the `/v1` suffix. The setup catalog is public
metadata only; stored provider credentials and the local service's internal
address are never returned by that endpoint. When available, the catalog makes
a bounded Hub refresh in addition to cached and offline Sentence Transformers
models.

The first local inference request downloads the selected model into the
service's model cache. Real model inference requires the local Python
dependencies and sufficient disk/memory; it is not performed by the setup page.
EmbeddingGemma 2 supports 128, 256, 512, and native 768-dimensional outputs;
other schema sizes are rejected for that model. Changing an embedding model or
its vector dimension changes the vector field
used by semantic and hybrid search. Reindex existing documents before relying
on those search modes with the new model.

## Community

Feel free to join the Discord server to discuss anything related to this project:

👉 [Join the INFINI Community on Discord](https://discord.gg/4tKTMkkvVX)

## Contributors

<a href="https://github.com/infinilabs/coco-server/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=infinilabs/coco-server" />
</a>

## License

Coco Server is a truly open-source project, licensed under the [GNU Affero General Public License v3.0](https://opensource.org/licenses/AGPL-3.0).

Unlike restrictive licenses, Coco Server grants you full freedom to:
- Host it anywhere – No restrictions on self-hosting or cloud deployment.
- Run multi-tenant services – No need for special permission to serve multiple customers.
- Modify and rebrand freely – Customize the UI, change logos, and adapt it to your needs, in full compliance with AGPL-3.0.
- Use it for any purpose – Personal, commercial, or enterprise use, all without additional licensing requirements.

For those who need enterprise-grade support, we also offer a commercially supported version.
For more details, refer to our [license information](./LICENSE).
