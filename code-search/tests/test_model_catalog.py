from types import SimpleNamespace

from code_search.model_catalog import (
    DEFAULT_SENTENCE_TRANSFORMERS_MODELS,
    catalog_payload,
    list_sentence_transformers_models,
)


def test_offline_catalog_has_local_sentence_transformers_defaults(tmp_path):
    models = list_sentence_transformers_models(cache_dir=tmp_path)

    assert [model["id"] for model in models[: len(DEFAULT_SENTENCE_TRANSFORMERS_MODELS)]] == list(
        DEFAULT_SENTENCE_TRANSFORMERS_MODELS
    )
    assert all(model["local"] for model in models)
    assert all(model["type"] == "embedding" for model in models)
    dimensions = {model["id"]: model.get("dimension") for model in models}
    assert dimensions["sentence-transformers/all-MiniLM-L6-v2"] == 384
    assert dimensions["sentence-transformers/all-mpnet-base-v2"] == 768
    assert dimensions["google/embeddinggemma-2"] == 512


def test_cached_catalog_uses_hub_metadata_without_loading_weights(monkeypatch, tmp_path):
    cached = SimpleNamespace(
        repos=[
            SimpleNamespace(repo_type="model", repo_id="org/cached-dense", tags=["sentence-transformers", "feature-extraction"]),
            SimpleNamespace(repo_type="model", repo_id="org/reranker", tags=["sentence-transformers", "cross-encoder"]),
            SimpleNamespace(repo_type="dataset", repo_id="org/not-a-model", tags=["sentence-transformers"]),
        ]
    )
    monkeypatch.setitem(__import__("sys").modules, "huggingface_hub", SimpleNamespace(scan_cache_dir=lambda _: cached))

    models = list_sentence_transformers_models(cache_dir=tmp_path)

    assert "org/cached-dense" in {model["id"] for model in models}
    assert "org/reranker" not in {model["id"] for model in models}
    assert "org/not-a-model" not in {model["id"] for model in models}


def test_online_catalog_combines_dense_hub_models_and_keeps_fallbacks(monkeypatch, tmp_path):
    def list_models(**kwargs):
        assert kwargs["filter"] == "sentence-transformers"
        if kwargs["pipeline_tag"] == "feature-extraction":
            return [
                SimpleNamespace(model_id="org/new-dense", tags=["sentence-transformers", "feature-extraction"]),
                SimpleNamespace(model_id="org/new-reranker", tags=["sentence-transformers", "text-ranking"]),
            ]
        return [SimpleNamespace(model_id="org/new-similarity", tags=["sentence-transformers", "sentence-similarity"])]

    monkeypatch.setitem(
        __import__("sys").modules,
        "huggingface_hub",
        SimpleNamespace(scan_cache_dir=lambda _: SimpleNamespace(repos=[]), list_models=list_models),
    )

    models = list_sentence_transformers_models(online=True, cache_dir=tmp_path)
    ids = {model["id"] for model in models}

    assert "org/new-dense" in ids
    assert "org/new-similarity" in ids
    assert "org/new-reranker" not in ids
    assert set(DEFAULT_SENTENCE_TRANSFORMERS_MODELS).issubset(ids)
    assert catalog_payload(online=True, cache_dir=tmp_path)["provider"]["local"] is True
