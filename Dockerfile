# syntax=docker/dockerfile:1
# Build the code-search service from the repository root. Coco Server itself
# uses the documented all-in-one image configured in docker-compose.yml.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# repo is Debian's Android Repo launcher; git is required by Repo itself.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git repo ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY code-search/ ./
RUN pip install --no-cache-dir .

ENV PYTHONPATH=/app/src
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1
CMD ["python", "-m", "code_search.server"]
