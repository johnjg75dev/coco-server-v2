import pytest

from code_search.config import Settings, _as_root_path, load_settings


def test_local_embedding_is_the_cost_free_default(monkeypatch):
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("EMBEDDING_DIM", raising=False)
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    settings = load_settings()
    assert settings.embedding_provider == "local"
    assert settings.embedding_model == "google/embeddinggemma-2"
    assert settings.embedding_dim == 512
    assert settings.voyage_api_key == ""


def test_provider_specific_dimensions_are_validated(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("EMBEDDING_DIM", "1024")
    with pytest.raises(ValueError, match="local embeddings"):
        load_settings()

    monkeypatch.setenv("EMBEDDING_PROVIDER", "voyage")
    monkeypatch.setenv("EMBEDDING_MODEL", "")
    monkeypatch.setenv("EMBEDDING_DIM", "1024")
    settings = load_settings()
    assert settings.embedding_dim == 1024
    assert settings.embedding_model == "voyage-3.5"


def test_embeddinggemma_rejects_unsupported_truncation_dimension(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("EMBEDDING_MODEL", "google/embeddinggemma-2")
    monkeypatch.setenv("EMBEDDING_DIM", "384")

    with pytest.raises(ValueError, match="128, 256, 512, or 768"):
        load_settings()


def test_local_model_default_dimension_follows_catalog(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    monkeypatch.delenv("EMBEDDING_DIM", raising=False)

    settings = load_settings()

    assert settings.embedding_dim == 384


def test_empty_dimension_env_uses_selected_model_default(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    monkeypatch.setenv("EMBEDDING_DIM", "")

    settings = load_settings()

    assert settings.embedding_dim == 384


def test_other_sentence_transformers_models_allow_model_specific_dimensions(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    monkeypatch.setenv("EMBEDDING_DIM", "384")

    settings = load_settings()

    assert settings.selected_embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.embedding_dim_supported


def test_direct_voyage_settings_keep_the_voyage_default():
    settings = Settings(embedding_provider="voyage", voyage_model="voyage-custom")
    assert settings.selected_embedding_model == "voyage-custom"


def test_root_path_is_normalized_for_reverse_proxy():
    assert _as_root_path(None) == ""
    assert _as_root_path("") == ""
    assert _as_root_path("/") == ""
    assert _as_root_path("code-search/") == "/code-search"
    assert _as_root_path("/code-search/") == "/code-search"


def test_load_settings_reads_root_path(monkeypatch):
    monkeypatch.setenv("ROOT_PATH", "/code-search/")
    assert load_settings().root_path == "/code-search"


def test_load_settings_defaults_to_domain_root(monkeypatch):
    monkeypatch.delenv("ROOT_PATH", raising=False)
    assert load_settings().root_path == ""


def test_server_entrypoint_uses_normalized_root_path(monkeypatch):
    from code_search import server

    monkeypatch.setenv("ROOT_PATH", "code-search/")
    captured = {}

    def fake_run(app, **kwargs):
        captured["app"] = app
        captured.update(kwargs)

    monkeypatch.setattr(server, "run", fake_run)
    server.main()
    assert captured["app"] == "code_search.api:app"
    assert captured["root_path"] == "/code-search"
    assert captured["host"] == "0.0.0.0"
    assert captured["port"] == 8000


def test_llamacpp_is_supported_with_native_768_dim(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "llamacpp")
    monkeypatch.delenv("EMBEDDING_DIM", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    settings = load_settings()
    assert settings.embedding_provider == "llamacpp"
    assert settings.embedding_dim == 768
    assert settings.selected_embedding_model == "google/embeddinggemma-2"


def test_llamacpp_requires_exact_768_dimension(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "llamacpp")
    monkeypatch.setenv("EMBEDDING_DIM", "512")
    with pytest.raises(ValueError, match="768"):
        load_settings()


def test_unknown_provider_is_rejected(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "ollama")
    with pytest.raises(ValueError, match="'local', 'voyage', or 'llamacpp'"):
        load_settings()
