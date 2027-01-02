# syntax=docker/dockerfile:1
# Build the code-search service from the repository root. Coco Server itself
# uses the documented all-in-one image configured in docker-compose.yml.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install Google's Android Repo launcher because Debian does not package it.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl git gnupg \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL https://raw.githubusercontent.com/GerritCodeReview/git-repo/c3060840ef53b2eedffe54efaf1861e83e62bea0/repo -o /usr/local/bin/repo \
    && chmod 0755 /usr/local/bin/repo

WORKDIR /app
COPY code-search/ ./
# The image talks to a llama.cpp --embeddings sidecar for vectors
# (EMBEDDING_PROVIDER=llamacpp), so it installs without the heavy [local]
# (in-process model) extras. Set EMBEDDING_PROVIDER=local and install
# '.[local]' explicitly if you want the in-process runner instead.
RUN pip install --no-cache-dir .

ENV PYTHONPATH=/app/src \
    HF_HOME=/data/models \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1
CMD ["python", "-m", "code_search.server"]
