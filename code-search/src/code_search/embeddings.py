from __future__ import annotations

import math
import threading
import time
from typing import Any, Iterable, Protocol, Sequence

import httpx


class EmbeddingError(RuntimeError):
    pass


class Embedder(Protocol):
    """The small interface used by ingestion and search."""

    def embed(
        self,
        texts: Sequence[str],
        *,
        input_type: str | None = None,
        titles: Sequence[str | None] | None = None,
    ) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...

    def close(self) -> None: ...


def _batches(items: Sequence[str], size: int) -> Iterable[Sequence[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _gemma_prompts(
    texts: Sequence[str], input_type: str | None, titles: Sequence[str | None] | None
) -> list[str]:
    """Apply EmbeddingGemma 2's task instruction prefixes for text inputs.

    Prefixes are required for the asymmetric retrieval setup (documents are
    indexed with a title prefix, queries with the task prefix). Formatting
    lives here — not in the model's Sentence Transformers config — so the HF
    in-process runner and the llama.cpp sidecar produce identical prompts.
    """
    if input_type == "query":
        return ["task: search result | query: " + text for text in texts]
    if input_type == "document":
        with_titles = titles is not None and len(titles) == len(texts)
        out = []
        for index, text in enumerate(texts):
            title = titles[index] if with_titles else None
            title = " ".join(str(title or "").split())[:200] or "none"
            out.append(f"title: {title} | text: {text}")
        return out
    return list(texts)


class VoyageEmbedder:
    """Small Voyage HTTP client with bounded batches and retry handling."""

    prompt_mode = "server"  # Voyage applies retrieval prefixes server-side.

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
        return self._request_with_retry(body, headers, len(texts))

    def _request_with_retry(
        self, body: dict, headers: dict, expected: int
    ) -> list[list[float]]:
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
                raise EmbeddingError(f"Embeddings request failed: {last_error}") from exc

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
                    f"Embeddings API returned {response.status_code}: {self._error_body(response)}"
                )
            try:
                payload = response.json()
            except ValueError as exc:
                raise EmbeddingError("Embeddings API returned a non-JSON response") from exc
            return self._parse_response(payload, expected)
        raise EmbeddingError(f"Embeddings request failed after retries: {last_error}")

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

    def embed(
        self,
        texts: Sequence[str],
        *,
        input_type: str | None = None,
        titles: Sequence[str | None] | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []
        if input_type not in {None, "document", "query"}:
            raise ValueError("input_type must be document, query, or None")
        if getattr(self, "prompt_mode", "server") == "gemma":
            texts = _gemma_prompts(list(texts), input_type, titles)
        vectors: list[list[float]] = []
        for batch in _batches(texts, self.batch_size):
            vectors.extend(self._post(batch, input_type))
        return vectors

    def embed_query(self, query: str) -> list[float]:
        return self.embed([query], input_type="query")[0]


class LlamaCppEmbedder(VoyageEmbedder):
    """OpenAI-compatible /embeddings client for a llama.cpp ``--embeddings`` server.

    llama-server serves EmbeddingGemma 2's native 768-dim vectors in the
    Q4_K_M GGUF, needs no API key, and returns the plain OpenAI shape, so the
    payload is minimal. Use this for a local quantized runner; use ``local``
    for the in-process Sentence Transformers runner and ``voyage`` for the
    hosted Voyage API.
    """

    def __init__(
        self,
        *,
        model: str = "embeddinggemma-2",
        dimension: int = 768,
        base_url: str = "http://localhost:8080/v1",
        batch_size: int = 16,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        # llama-server does not check credentials; pass any placeholder.
        super().__init__(
            "llamacpp",
            model=model,
            dimension=dimension,
            base_url=base_url,
            batch_size=batch_size,
            timeout=timeout,
            transport=transport,
        )

    prompt_mode = "gemma"

    def _post(self, texts: Sequence[str], input_type: str | None) -> list[list[float]]:
        body = {"input": list(texts), "model": self.model}
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        return self._request_with_retry(body, headers, len(texts))


class LocalEmbeddingGemma2:
    """Lazy, CPU/GPU-capable local EmbeddingGemma 2 embedder.

    Sentence Transformers and PyTorch are imported only when the first vector
    is requested. This keeps API startup and keyword-only search independent
    of a model download. The audio tower is disabled by default; text and
    vision remain in one shared embedding space.
    """

    prompt_mode = "gemma"

    def __init__(
        self,
        *,
        model: str = "google/embeddinggemma-2",
        dimension: int = 512,
        batch_size: int = 16,
        cache_dir: str | None = "/data/models",
        device: str = "cpu",
        multimodal: bool = True,
        model_loader: Any = None,
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.model_id = model
        self.dimension = dimension
        self.batch_size = max(1, batch_size)
        self.cache_dir = cache_dir
        self.device = device
        self.multimodal = multimodal
        self._model_loader = model_loader
        self._model: Any = None
        self._load_lock = threading.Lock()

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is not None:
                return self._model
            if self._model_loader is not None:
                self._model = self._model_loader()
                return self._model
            try:
                import torch
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise EmbeddingError(
                    "Local embeddings require the 'local' dependencies. "
                    "Install coco-code-search[local] or use the supplied Docker image."
                ) from exc

            device = self.device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cpu":
                # EmbeddingGemma 2 activations are not safe in float16. The
                # model card recommends float32 on CPUs without native bf16.
                dtype = torch.float32
            elif torch.cuda.is_bf16_supported():
                dtype = torch.bfloat16
            else:
                dtype = torch.float32
            config_kwargs = {"audio_config": None}
            if not self.multimodal:
                config_kwargs["vision_config"] = None
            kwargs: dict[str, Any] = {
                "device": device,
                "config_kwargs": config_kwargs,
                "model_kwargs": {"dtype": dtype},
                "truncate_dim": self.dimension,
            }
            if self.cache_dir:
                kwargs["cache_folder"] = self.cache_dir
            try:
                self._model = SentenceTransformer(self.model_id, **kwargs)
            except TypeError as exc:
                # Transformers 4.x used torch_dtype rather than dtype. Keep a
                # useful fallback for installations outside the supplied image.
                if "dtype" not in str(exc):
                    raise
                kwargs["model_kwargs"] = {"torch_dtype": dtype}
                self._model = SentenceTransformer(self.model_id, **kwargs)
            if hasattr(self._model, "eval"):
                self._model.eval()
            return self._model

    @staticmethod
    def _as_python(value: Any) -> Any:
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "tolist"):
            value = value.tolist()
        return value

    def _vectors(self, raw: Any, expected: int) -> list[list[float]]:
        raw = self._as_python(raw)
        if not isinstance(raw, (list, tuple)):
            raise EmbeddingError("Local model did not return embeddings")
        raw = list(raw)
        if expected == 1 and (not raw or not isinstance(raw[0], (list, tuple))):
            raw = [raw]
        if len(raw) != expected:
            raise EmbeddingError(
                f"Local model returned {len(raw)} embeddings for {expected} inputs"
            )
        vectors: list[list[float]] = []
        for vector in raw:
            vector = self._as_python(vector)
            if not isinstance(vector, (list, tuple)) or len(vector) != self.dimension:
                actual = len(vector) if isinstance(vector, (list, tuple)) else "unknown"
                raise EmbeddingError(
                    f"Expected {self.dimension}-dimensional embeddings, got {actual}"
                )
            try:
                values = [float(value) for value in vector]
            except (TypeError, ValueError) as exc:
                raise EmbeddingError("Local model returned a non-numeric embedding") from exc
            if not all(math.isfinite(value) for value in values):
                raise EmbeddingError("Local model returned a non-finite embedding")
            vectors.append(values)
        return vectors

    def _encode(self, inputs: Any, *, expected: int, prompt_name: str | None = None) -> list[list[float]]:
        model = self._load_model()
        kwargs: dict[str, Any] = {
            "batch_size": self.batch_size,
            "truncate_dim": self.dimension,
            "normalize_embeddings": True,
            "convert_to_numpy": True,
        }
        if prompt_name:
            kwargs["prompt_name"] = prompt_name
        try:
            raw = model.encode(inputs, **kwargs)
        except Exception as exc:
            message = str(exc)[-500:].replace("\n", " ")
            raise EmbeddingError(f"Local embedding failed: {message}") from exc
        return self._vectors(raw, expected)

    def embed(
        self,
        texts: Sequence[str],
        *,
        input_type: str | None = None,
        titles: Sequence[str | None] | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []
        if input_type not in {None, "document", "query"}:
            raise ValueError("input_type must be document, query, or None")
        if any(not isinstance(text, str) for text in texts):
            raise ValueError("Text embeddings require string inputs")
        if getattr(self, "prompt_mode", "gemma") == "gemma":
            return self._encode(
                _gemma_prompts(list(texts), input_type, titles),
                expected=len(texts),
            )
        if getattr(self, "prompt_mode", "gemma") == "aliases":
            # Generic Sentence Transformers models advertise lowercase prompt
            # names (query/document); pass the canonical names and let the
            # runner resolve the advertised aliases, or none at all.
            prompt_name = {"document": "Document", "query": "SearchQuery"}.get(input_type)
            return self._encode(list(texts), expected=len(texts), prompt_name=prompt_name)
        return self._encode(list(texts), expected=len(texts))

    def embed_query(self, query: str) -> list[float]:
        return self.embed([query], input_type="query")[0]

    def embed_image(self, image: Any, *, text: str | None = None) -> list[float]:
        """Embed a PIL image, optionally composed with a text caption."""
        payload: dict[str, Any] = {"image": image}
        if text is not None:
            payload["text"] = text
        return self._encode(payload, expected=1)[0]

    def embed_multimodal(self, inputs: Sequence[dict[str, Any]]) -> list[list[float]]:
        """Embed image/text dictionaries without applying a text prompt."""
        if not inputs:
            return []
        return [self._encode(item, expected=1)[0] for item in inputs]

    def close(self) -> None:
        with self._load_lock:
            self._model = None


class LocalSentenceTransformer(LocalEmbeddingGemma2):
    """Lazy SentenceTransformer runner for arbitrary dense embedding models.

    EmbeddingGemma 2 keeps its specialized multimodal defaults above. Other
    Sentence Transformers models use the same local cache/device path but do
    not assume EmbeddingGemma's audio tower or prompt names.
    """

    prompt_mode = "aliases"

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is not None:
                return self._model
            if self._model_loader is not None:
                self._model = self._model_loader()
                return self._model
            try:
                import torch
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise EmbeddingError(
                    "Local embeddings require the 'local' dependencies. "
                    "Install coco-code-search[local] or use the supplied Docker image."
                ) from exc

            device = self.device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cpu":
                dtype = torch.float32
            elif torch.cuda.is_bf16_supported():
                dtype = torch.bfloat16
            else:
                dtype = torch.float32

            is_embeddinggemma = "embeddinggemma" in self.model_id.lower()
            config_kwargs: dict[str, Any] = {}
            if is_embeddinggemma:
                config_kwargs["audio_config"] = None
                if not self.multimodal:
                    config_kwargs["vision_config"] = None
            kwargs: dict[str, Any] = {
                "device": device,
                "config_kwargs": config_kwargs,
                "model_kwargs": {"dtype": dtype},
            }
            if self.cache_dir:
                kwargs["cache_folder"] = self.cache_dir
            try:
                self._model = SentenceTransformer(self.model_id, **kwargs)
            except TypeError as exc:
                if "dtype" not in str(exc):
                    raise
                kwargs["model_kwargs"] = {"torch_dtype": dtype}
                self._model = SentenceTransformer(self.model_id, **kwargs)
            if hasattr(self._model, "eval"):
                self._model.eval()
            return self._model

    def _encode(self, inputs: Any, *, expected: int, prompt_name: str | None = None) -> list[list[float]]:
        model = self._load_model()
        kwargs: dict[str, Any] = {
            "batch_size": self.batch_size,
            "normalize_embeddings": True,
            "convert_to_numpy": True,
        }
        prompts = getattr(model, "prompts", None) or {}
        # Only use a prompt when the model explicitly advertises it. Generic
        # Sentence Transformers models commonly use lowercase query/document
        # names rather than EmbeddingGemma's capitalized prompt names.
        if prompt_name and prompts:
            candidates = [prompt_name]
            if prompt_name == "Document":
                candidates.extend(["document", "passage", "corpus"])
            elif prompt_name == "SearchQuery":
                candidates.append("query")
            for candidate in candidates:
                if candidate in prompts:
                    kwargs["prompt_name"] = candidate
                    break

        native_dimension = None
        if hasattr(model, "get_sentence_embedding_dimension"):
            native_dimension = model.get_sentence_embedding_dimension()
        if native_dimension is None or native_dimension != self.dimension:
            kwargs["truncate_dim"] = self.dimension

        attempts = [kwargs]
        fallback = dict(kwargs)
        fallback.pop("prompt_name", None)
        fallback.pop("truncate_dim", None)
        if fallback != kwargs:
            attempts.append(fallback)

        last_error: Exception | None = None
        for index, attempt in enumerate(attempts):
            try:
                raw = model.encode(inputs, **attempt)
            except TypeError as exc:
                # Only an unsupported optional argument is safe to retry with
                # a smaller kwargs set. Do not repeat inference after an
                # unrelated model or input error.
                last_error = exc
                if index == 0 and fallback != kwargs:
                    continue
                break
            except Exception as exc:
                last_error = exc
                break
            # Dimension and response-shape errors are already useful; retrying
            # them with different kwargs would hide the actual problem.
            return self._vectors(raw, expected)
        message = str(last_error)[-500:].replace("\n", " ") if last_error else "unknown error"
        raise EmbeddingError(f"Local embedding failed: {message}") from last_error


def build_embedder(settings: Any) -> Embedder:
    """Build the configured provider without loading a local model eagerly."""
    if settings.embedding_provider == "local":
        embedder_class = (
            LocalEmbeddingGemma2
            if settings.selected_embedding_model == "google/embeddinggemma-2"
            else LocalSentenceTransformer
        )
        return embedder_class(
            model=settings.selected_embedding_model,
            dimension=settings.embedding_dim,
            batch_size=settings.embedding_batch_size,
            cache_dir=settings.embedding_cache_dir,
            device=settings.embedding_device,
            multimodal=settings.embedding_multimodal,
        )
    if settings.embedding_provider == "llamacpp":
        return LlamaCppEmbedder(
            model=settings.selected_embedding_model,
            dimension=settings.embedding_dim,
            base_url=settings.llamacpp_base_url,
            batch_size=settings.embedding_batch_size,
        )
    if settings.embedding_provider == "voyage":
        return VoyageEmbedder(
            settings.voyage_api_key,
            model=settings.selected_embedding_model,
            dimension=settings.embedding_dim,
            base_url=settings.voyage_base_url,
            batch_size=settings.embedding_batch_size,
        )
    raise ValueError(f"Unsupported embedding provider: {settings.embedding_provider}")
