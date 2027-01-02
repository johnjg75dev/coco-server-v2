import json

import httpx
import pytest

from code_search.embeddings import EmbeddingError, LocalEmbeddingGemma2, LocalSentenceTransformer, VoyageEmbedder


def test_voyage_response_is_sorted_and_validated():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/embeddings"
        body = json.loads(request.content)
        assert body["input_type"] == "document"
        assert body["output_dimension"] == 2
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.2, 0.3]},
                    {"index": 0, "embedding": [0.1, 0.4]},
                ]
            },
        )

    embedder = VoyageEmbedder(
        "test-key",
        dimension=2,
        transport=httpx.MockTransport(handler),
    )
    vectors = embedder.embed(["first", "second"], input_type="document")
    assert vectors == [[0.1, 0.4], [0.2, 0.3]]
    embedder.close()


def test_missing_api_key_is_an_explicit_error():
    embedder = VoyageEmbedder("", dimension=2, transport=httpx.MockTransport(lambda _: httpx.Response(200)))
    with pytest.raises(EmbeddingError, match="VOYAGE_API_KEY"):
        embedder.embed(["text"], input_type="query")
    embedder.close()


class _FakeLocalModel:
    def __init__(self):
        self.calls = []

    def encode(self, inputs, **kwargs):
        self.calls.append((inputs, kwargs))
        if isinstance(inputs, dict):
            return [0.1, 0.2]
        return [[0.1, 0.2] for _ in inputs]


def test_local_model_supports_text_prompts_and_image_inputs():
    model = _FakeLocalModel()
    embedder = LocalEmbeddingGemma2(
        dimension=2,
        model_loader=lambda: model,
    )
    assert embedder.embed(["document"], input_type="document") == [[0.1, 0.2]]
    text_call = model.calls[-1]
    assert text_call[1]["prompt_name"] == "Document"
    assert text_call[1]["truncate_dim"] == 2
    assert text_call[1]["normalize_embeddings"] is True

    image = object()
    assert embedder.embed_image(image, text="a caption") == [0.1, 0.2]
    image_call = model.calls[-1]
    assert image_call[0]["image"] is image
    assert image_call[0]["text"] == "a caption"
    assert "prompt_name" not in image_call[1]
    embedder.close()


def test_local_model_rejects_wrong_dimension():
    class BadModel:
        def encode(self, inputs, **kwargs):
            return [[0.1]]

    embedder = LocalEmbeddingGemma2(dimension=2, model_loader=lambda: BadModel())
    with pytest.raises(EmbeddingError, match="Expected 2-dimensional"):
        embedder.embed(["text"])
    embedder.close()


def test_generic_sentence_transformer_does_not_assume_gemma_prompts():
    class GenericModel:
        prompts = {}

        def __init__(self):
            self.calls = []

        def get_sentence_embedding_dimension(self):
            return 2

        def encode(self, inputs, **kwargs):
            self.calls.append(kwargs)
            if "prompt_name" in kwargs:
                raise ValueError("unknown prompt")
            return [[0.1, 0.2] for _ in inputs]

    model = GenericModel()
    embedder = LocalSentenceTransformer(dimension=2, model_loader=lambda: model)

    assert embedder.embed(["text"], input_type="document") == [[0.1, 0.2]]
    assert "prompt_name" not in model.calls[-1]
    embedder.close()


def test_generic_sentence_transformer_uses_advertised_prompt_aliases():
    class PromptModel:
        prompts = {"query": "query: ", "document": "document: "}

        def __init__(self):
            self.calls = []

        def get_sentence_embedding_dimension(self):
            return 2

        def encode(self, inputs, **kwargs):
            self.calls.append(kwargs)
            return [[0.1, 0.2] for _ in inputs]

    model = PromptModel()
    embedder = LocalSentenceTransformer(dimension=2, model_loader=lambda: model)

    embedder.embed_query("hello")
    assert model.calls[-1]["prompt_name"] == "query"
    embedder.embed(["document"], input_type="document")
    assert model.calls[-1]["prompt_name"] == "document"
    embedder.close()


def test_generic_sentence_transformer_does_not_retry_model_errors():
    class FailingModel:
        def __init__(self):
            self.calls = 0

        def get_sentence_embedding_dimension(self):
            return 2

        def encode(self, inputs, **kwargs):
            self.calls += 1
            raise RuntimeError("model failed")

    model = FailingModel()
    embedder = LocalSentenceTransformer(dimension=2, model_loader=lambda: model)

    with pytest.raises(EmbeddingError, match="model failed"):
        embedder.embed(["text"])

    assert model.calls == 1
    embedder.close()


def test_generic_sentence_transformer_validates_native_dimension():
    class GenericModel:
        def get_sentence_embedding_dimension(self):
            return 3

        def encode(self, inputs, **kwargs):
            return [[0.1, 0.2, 0.3] for _ in inputs]

    embedder = LocalSentenceTransformer(dimension=2, model_loader=lambda: GenericModel())
    with pytest.raises(EmbeddingError, match="Expected 2-dimensional"):
        embedder.embed(["text"])
    embedder.close()
