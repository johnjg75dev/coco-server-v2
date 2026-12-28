from __future__ import annotations

import time
from typing import Iterable, Sequence

import httpx


class EmbeddingError(RuntimeError):
    pass


def _batches(items: Sequence[str], size: int) -> Iterable[Sequence[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


class VoyageEmbedder:
    """Small Voyage HTTP client with bounded batches and retry handling."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "voyage-3.5",
        dimension: int = 512,
        base_url: str = "https://api.voyageai.com/v1",
        batch_size: int = 16,
        timeout: float = 60,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.dimension = dimension
        self.base_url = base_url.rstrip("/")
        self.batch_size = max(1, batch_size)
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "VoyageEmbedder":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @staticmethod
    def _error_body(response: httpx.Response) -> str:
        # Response bodies can contain request details. Keep errors useful but
        # bounded; the caller also redacts configured secrets before logging.
        return response.text[:500].replace("\n", " ")

    def _post(self, texts: Sequence[str], input_type: str | None) -> list[list[float]]:
        if not self.api_key:
            raise EmbeddingError("VOYAGE_API_KEY is required for document and query embeddings")
        body = {
            "input": list(texts),
            "model": self.model,
            "input_type": input_type,
            "output_dimension": self.dimension,
            "truncation": True,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        last_error = "unknown error"
        for attempt in range(4):
            try:
                response = self._client.post(
                    f"{self.base_url}/embeddings", json=body, headers=headers
                )
            except httpx.RequestError as exc:
                last_error = str(exc)
                if attempt < 3:
                    time.sleep(min(2**attempt, 4))
                    continue
                raise EmbeddingError(f"Voyage request failed: {last_error}") from exc

            if response.status_code in {429, 500, 502, 503, 504} and attempt < 3:
                retry_after = response.headers.get("Retry-After")
                try:
                    delay = float(retry_after) if retry_after else min(2**attempt, 4)
                except ValueError:
                    delay = min(2**attempt, 4)
                time.sleep(min(max(delay, 0), 30))
                continue
            if response.status_code >= 400:
                raise EmbeddingError(
                    f"Voyage API returned {response.status_code}: {self._error_body(response)}"
                )
            try:
                payload = response.json()
            except ValueError as exc:
                raise EmbeddingError("Voyage returned a non-JSON response") from exc
            return self._parse_response(payload, len(texts))
        raise EmbeddingError(f"Voyage request failed after retries: {last_error}")

    def _parse_response(self, payload: object, expected: int) -> list[list[float]]:
        if not isinstance(payload, dict):
            raise EmbeddingError("Voyage response was not an object")
        raw: object = payload.get("data", payload.get("embeddings"))
        if not isinstance(raw, list):
            raise EmbeddingError("Voyage response did not contain embeddings")
        if raw and isinstance(raw[0], dict):
            raw = sorted(raw, key=lambda item: item.get("index", 0))
            raw = [item.get("embedding") for item in raw]
        if len(raw) != expected:
            raise EmbeddingError(
                f"Voyage returned {len(raw)} embeddings for {expected} inputs"
            )
        vectors: list[list[float]] = []
        for vector in raw:
            if not isinstance(vector, list) or len(vector) != self.dimension:
                actual = len(vector) if isinstance(vector, list) else "unknown"
                raise EmbeddingError(
                    f"Expected {self.dimension}-dimensional embeddings, got {actual}"
                )
            try:
                vectors.append([float(value) for value in vector])
            except (TypeError, ValueError) as exc:
                raise EmbeddingError("Voyage returned a non-numeric embedding") from exc
        return vectors

    def embed(self, texts: Sequence[str], *, input_type: str | None = None) -> list[list[float]]:
        if not texts:
            return []
        if input_type not in {None, "document", "query"}:
            raise ValueError("input_type must be document, query, or None")
        vectors: list[list[float]] = []
        for batch in _batches(texts, self.batch_size):
            vectors.extend(self._post(batch, input_type))
        return vectors

    def embed_query(self, query: str) -> list[float]:
        return self.embed([query], input_type="query")[0]
