from code_search.config import _as_root_path, load_settings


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
