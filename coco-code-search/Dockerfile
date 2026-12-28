FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# repo is Debian's Android Repo launcher; git is required by Repo itself.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git repo ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY . .

ENV PYTHONPATH=/app/src
EXPOSE 8000
CMD ["uvicorn", "code_search.api:app", "--host", "0.0.0.0", "--port", "8000"]
