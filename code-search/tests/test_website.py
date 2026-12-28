import pytest

from code_search.sources.website import WebsiteError, parse_html, validate_public_url


def test_private_addresses_are_blocked():
    with pytest.raises(WebsiteError):
        validate_public_url("http://127.0.0.1/admin")
    with pytest.raises(WebsiteError):
        validate_public_url("http://localhost:8000")


def test_public_literal_address_is_accepted():
    assert validate_public_url("https://8.8.8.8/docs") == "https://8.8.8.8/docs"


def test_html_parser_keeps_main_text_and_same_host_links():
    title, text, links = parse_html(
        b"<html><head><title>Docs</title><script>bad()</script></head>"
        b"<body><main><h1>Android</h1><p>Framework guide</p>"
        b"<a href='/next'>Next</a><a href='https://other.example/x'>Other</a>"
        b"</main></body></html>",
        "https://8.8.8.8/start",
    )
    assert title == "Docs"
    assert "Android" in text and "Framework guide" in text
    assert "bad()" not in text
    assert links == ["https://8.8.8.8/next"]
