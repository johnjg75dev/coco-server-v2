from code_search.config import Settings
from code_search.search import SearchService, merge_results


def test_merge_deduplicates_and_combines_scores():
    vector = [{"chunk_id": "a", "vector_score": 0.8, "content": "vector"}]
    keyword = [
        {"chunk_id": "a", "keyword_score": 4.0, "content": "keyword"},
        {"chunk_id": "b", "keyword_score": 2.0, "content": "other"},
    ]
    results = merge_results(vector, keyword, limit=10)
    assert len(results) == 2
    assert results[0]["chunk_id"] == "a"
    assert results[0]["score"] > results[1]["score"]
    assert results[0]["content"] == "keyword"


def test_vector_only_results_keep_raw_score_and_rrf():
    import pytest

    results = merge_results([{"chunk_id": "a", "vector_score": 1.4}], [], limit=1)
    assert results[0]["vector_score"] == 1.4
    assert results[0]["score"] == pytest.approx(1 / 61)


def test_chunks_in_both_legs_outrank_single_leg():
    vector = [
        {"chunk_id": "vec-only", "vector_score": 0.99},
        {"chunk_id": "both", "vector_score": 0.5},
    ]
    keyword = [{"chunk_id": "both", "keyword_score": 10.0}]
    results = merge_results(vector, keyword, limit=10)
    assert results[0]["chunk_id"] == "both"
    assert results[0]["score"] > results[1]["score"]


def test_search_service_constructs_default_store(monkeypatch):
    marker = object()
    monkeypatch.setattr("code_search.search.build_vector_store", lambda *_: marker)

    class Embedder:
        pass

    service = SearchService(
        Settings(database_url="postgresql://unused"), db=object(), embedder=Embedder()
    )
    assert service.store is marker
