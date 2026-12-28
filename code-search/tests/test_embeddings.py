import json

import httpx
import pytest

from code_search.embeddings import EmbeddingError, VoyageEmbedder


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
