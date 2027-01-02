import base64
import io
from types import SimpleNamespace

import pytest

import code_search.api as api
from code_search.api import EmbeddingRequest, JobRunner, OpenAIEmbeddingRequest, _decode_image, openai_embeddings
from code_search.config import DEFAULT_LOCAL_MODEL, Settings


def test_embedding_request_requires_text_or_image():
    with pytest.raises(ValueError):
        EmbeddingRequest()


def test_decode_image_accepts_base64_data_url():
    pytest.importorskip("PIL")
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (2, 3), "white").save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    image = _decode_image("data:image/png;base64," + encoded)
    assert image.size == (2, 3)
    assert image.mode == "RGB"


def test_openai_embedding_endpoint_uses_selected_local_model(monkeypatch):
    calls = []

    class FakeEmbedder:
        def embed(self, inputs):
            calls.append(inputs)
            return [[0.1, 0.2] for _ in inputs]

    monkeypatch.setattr("code_search.api._local_embedder", lambda settings, model, dimension: FakeEmbedder())
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(settings=Settings(embedding_dim=2)))
    )
    body = OpenAIEmbeddingRequest(model="sentence-transformers/all-MiniLM-L6-v2", input=["one", "two"])

    result = openai_embeddings(request, body)

    assert calls == [["one", "two"]]
    assert result["model"] == body.model
    assert [item["index"] for item in result["data"]] == [0, 1]
    assert result["data"][0]["embedding"] == [0.1, 0.2]


def test_job_runner_persists_payload_and_retry_budget(monkeypatch):
    calls = []

    class FakeDB:
        def create_job(self, job_id, kind, payload, *, max_attempts):
            calls.append((job_id, kind, payload, max_attempts))

    monkeypatch.setattr("code_search.api._database", lambda _: FakeDB())
    settings = Settings(job_max_attempts=7)
    job_id = JobRunner(settings).submit("github", {"repo": "owner/repo"})
    assert calls == [(job_id, "github", {"repo": "owner/repo"}, 7)]


def test_openai_embedding_endpoint_forwards_requested_dimension(monkeypatch):
    calls = []

    class FakeEmbedder:
        def embed(self, inputs):
            return [[0.1] * 384 for _ in inputs]

    def fake_local_embedder(settings, model, dimension):
        calls.append((model, dimension))
        return FakeEmbedder()

    monkeypatch.setattr(api, "_local_embedder", fake_local_embedder)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(settings=Settings(embedding_dim=512))))
    body = OpenAIEmbeddingRequest(
        model="sentence-transformers/all-MiniLM-L6-v2",
        input="hello",
        dimensions=384,
    )

    result = openai_embeddings(request, body)

    assert calls == [(body.model, 384)]
    assert len(result["data"][0]["embedding"]) == 384


def test_openai_embedding_endpoint_uses_requested_model_catalog_default(monkeypatch):
    calls = []

    class FakeEmbedder:
        def embed(self, inputs):
            return [[0.1] * 384 for _ in inputs]

    def fake_local_embedder(settings, model, dimension):
        calls.append((model, dimension))
        return FakeEmbedder()

    monkeypatch.setattr(api, "_local_embedder", fake_local_embedder)
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(settings=Settings(embedding_dim=512)))
    )
    body = OpenAIEmbeddingRequest(
        model="sentence-transformers/all-MiniLM-L6-v2",
        input="hello",
    )

    result = openai_embeddings(request, body)

    assert calls == [(body.model, 384)]
    assert len(result["data"][0]["embedding"]) == 384


def test_openai_embedding_endpoint_rejects_non_local_provider(monkeypatch):
    def unexpected_local_embedder(*args):
        raise AssertionError("local embedder must not be constructed for Voyage")

    monkeypatch.setattr(api, "_local_embedder", unexpected_local_embedder)
    request = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(settings=Settings(embedding_provider="voyage"))
        )
    )
    body = OpenAIEmbeddingRequest(model="voyage-3.5", input="hello")

    with pytest.raises(api.HTTPException) as exc_info:
        openai_embeddings(request, body)

    assert exc_info.value.status_code == 400
    assert "EMBEDDING_PROVIDER=local" in exc_info.value.detail


def test_openai_embedding_endpoint_rejects_unsupported_gemma_dimension(monkeypatch):
    def unexpected_local_embedder(*args):
        raise AssertionError("invalid dimensions must be rejected before model loading")

    monkeypatch.setattr(api, "_local_embedder", unexpected_local_embedder)
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(settings=Settings()))
    )
    body = OpenAIEmbeddingRequest(
        model=DEFAULT_LOCAL_MODEL,
        input="hello",
        dimensions=384,
    )

    with pytest.raises(api.HTTPException) as exc_info:
        openai_embeddings(request, body)

    assert exc_info.value.status_code == 400
    assert "does not support 384-dimensional" in exc_info.value.detail


def test_embedding_catalog_uses_configured_cache_directory(monkeypatch):
    calls = []

    def fake_catalog_payload(**kwargs):
        calls.append(kwargs)
        return {"models": []}

    monkeypatch.setattr(api, "catalog_payload", fake_catalog_payload)
    request = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(
                settings=Settings(embedding_cache_dir="/tmp/custom-model-cache")
            )
        )
    )

    result = api.embedding_models(request, limit=25, online=True)

    assert result == {"models": []}
    assert calls == [
        {
            "limit": 25,
            "online": True,
            "cache_dir": "/tmp/custom-model-cache",
        }
    ]


def test_local_embedder_uses_embeddinggemma_specialized_runner(monkeypatch):
    class FakeGemma:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeSentenceTransformer:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(api, "_local_embedders", {})
    monkeypatch.setattr(api, "LocalEmbeddingGemma2", FakeGemma)
    monkeypatch.setattr(api, "LocalSentenceTransformer", FakeSentenceTransformer)

    result = api._local_embedder(Settings(), DEFAULT_LOCAL_MODEL, 512)

    assert isinstance(result, FakeGemma)
    assert result.kwargs["model"] == DEFAULT_LOCAL_MODEL
    assert result.kwargs["dimension"] == 512
