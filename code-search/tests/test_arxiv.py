from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from code_search.api import ArxivIngestRequest
from code_search.sources.arxiv import (
    ArxivError,
    ArxivPaper,
    download_arxiv_pdf,
    extract_pdf_text,
    fetch_arxiv_papers,
    normalize_arxiv_id,
    parse_arxiv_feed,
)


FEED = b"""<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns='http://www.w3.org/2005/Atom' xmlns:arxiv='http://arxiv.org/schemas/atom'>
  <entry>
    <id>http://arxiv.org/abs/1706.03762v2</id>
    <updated>2024-01-02T00:00:00Z</updated>
    <published>2017-06-12T00:00:00Z</published>
    <title>Attention Is All You Need</title>
    <summary>  A paper about transformers.  </summary>
    <author><name>Ashish Vaswani</name></author>
    <author><name>Noam Shazeer</name></author>
    <category term='cs.CL'/>
    <arxiv:primary_category term='cs.CL'/>
    <arxiv:doi>10.48550/arXiv.1706.03762</arxiv:doi>
  </entry>
</feed>
"""


def test_normalize_arxiv_ids_and_urls():
    assert normalize_arxiv_id("1706.03762") == "1706.03762"
    assert normalize_arxiv_id("arxiv:1706.03762v2") == "1706.03762v2"
    assert normalize_arxiv_id("https://arxiv.org/abs/1706.03762v2") == "1706.03762v2"
    assert normalize_arxiv_id("https://arxiv.org/pdf/hep-th/9901001.pdf") == "hep-th/9901001"
    with pytest.raises(ArxivError):
        normalize_arxiv_id("not-an-arxiv-id")


def test_parse_atom_metadata():
    paper = parse_arxiv_feed(FEED)[0]
    assert paper.versioned_id == "1706.03762v2"
    assert paper.canonical_id == "1706.03762"
    assert paper.title == "Attention Is All You Need"
    assert paper.abstract == "A paper about transformers."
    assert paper.authors == ["Ashish Vaswani", "Noam Shazeer"]
    assert paper.primary_category == "cs.CL"
    assert paper.doi == "10.48550/arXiv.1706.03762"
    assert paper.abs_url == "https://arxiv.org/abs/1706.03762v2"
    assert paper.metadata()["arxiv_id"] == "1706.03762"


def test_query_fetch_uses_arxiv_api_and_parses_response():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "export.arxiv.org"
        assert request.url.path == "/api/query"
        assert request.url.params["search_query"] == 'all:"graph networks"'
        assert request.url.params["max_results"] == "1"
        return httpx.Response(200, content=FEED)

    papers = fetch_arxiv_papers(
        query="graph networks", max_results=1, transport=httpx.MockTransport(handler)
    )
    assert len(papers) == 1
    assert papers[0].canonical_id == "1706.03762"


def test_pdf_download_checks_pdf_signature(tmp_path: Path):
    paper = ArxivPaper(versioned_id="1706.03762v2", title="Title", abstract="Abstract")

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"%PDF-test")

    destination = tmp_path / "paper.pdf"
    download_arxiv_pdf(
        paper, destination, transport=httpx.MockTransport(handler)
    )
    assert destination.read_bytes() == b"%PDF-test"


def test_pdf_extraction_honors_page_limit(monkeypatch, tmp_path: Path):
    class Page:
        def __init__(self, text):
            self.text = text

        def extract_text(self):
            return self.text

    class Reader:
        def __init__(self, _):
            self.pages = [Page("first page text " * 5), Page("second page text")]

    monkeypatch.setattr("code_search.sources.arxiv.PdfReader", Reader)
    path = tmp_path / "paper.pdf"
    path.write_bytes(b"%PDF-test")
    text, pages, truncated = extract_pdf_text(path, max_pages=1)
    assert text == ("first page text " * 5).strip()
    assert pages == 2
    assert truncated is True


def test_arxiv_api_requires_exactly_one_input_mode():
    with pytest.raises(ValidationError):
        ArxivIngestRequest()
    with pytest.raises(ValidationError):
        ArxivIngestRequest(paper_ids=["1706.03762"], query="transformers")
    request = ArxivIngestRequest(paper_ids=["1706.03762"], include_pdf=False)
    assert request.include_pdf is False
