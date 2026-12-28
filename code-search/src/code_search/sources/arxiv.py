from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote, urlencode, urljoin, urlsplit

import httpx
from pypdf import PdfReader


ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_HOSTS = {"arxiv.org", "www.arxiv.org", "export.arxiv.org"}
_NEW_ID_RE = re.compile(r"^\d{4}\.\d{4,5}(?:v\d+)?$")
_OLD_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9.-]*/\d{7}(?:v\d+)?$")


class ArxivError(RuntimeError):
    pass


@dataclass
class ArxivPaper:
    versioned_id: str
    title: str
    abstract: str
    authors: list[str] = field(default_factory=list)
    published: str | None = None
    updated: str | None = None
    categories: list[str] = field(default_factory=list)
    primary_category: str | None = None
    doi: str | None = None
    journal_ref: str | None = None
    comment: str | None = None

    @property
    def canonical_id(self) -> str:
        return re.sub(r"v\d+$", "", self.versioned_id)

    @property
    def abs_url(self) -> str:
        return f"https://arxiv.org/abs/{quote(self.versioned_id, safe='/')}"

    @property
    def pdf_url(self) -> str:
        return f"https://arxiv.org/pdf/{quote(self.versioned_id, safe='/')}"

    def metadata(self) -> dict:
        return {
            "arxiv_id": self.canonical_id,
            "version": self.versioned_id,
            "authors": self.authors,
            "categories": self.categories,
            "primary_category": self.primary_category,
            "published": self.published,
            "updated": self.updated,
            "doi": self.doi,
            "journal_ref": self.journal_ref,
            "comment": self.comment,
            "abstract": self.abstract,
            "abs_url": self.abs_url,
            "pdf_url": self.pdf_url,
        }


def normalize_arxiv_id(value: str) -> str:
    """Accept a bare ID, arxiv:ID, abs URL, or PDF URL."""
    value = value.strip()
    if not value:
        raise ArxivError("arXiv paper ID cannot be empty")
    value = re.sub(
        r"^https?://(?:(?:www\.)?arxiv\.org|export\.arxiv\.org)/(?:abs|pdf)/",
        "",
        value,
        flags=re.IGNORECASE,
    )
    value = value.split("?", 1)[0].split("#", 1)[0]
    value = re.sub(r"^arxiv:", "", value, flags=re.IGNORECASE)
    if value.lower().endswith(".pdf"):
        value = value[:-4]
    value = value.strip("/")
    if not (_NEW_ID_RE.fullmatch(value) or _OLD_ID_RE.fullmatch(value)):
        raise ArxivError(f"Invalid arXiv paper ID: {value!r}")
    return value


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child(element: ET.Element, name: str) -> ET.Element | None:
    return next((child for child in element if _local_name(child.tag) == name), None)


def _child_text(element: ET.Element, name: str) -> str | None:
    child = _child(element, name)
    if child is None or child.text is None:
        return None
    return " ".join(child.text.split())


def parse_arxiv_feed(content: bytes) -> list[ArxivPaper]:
    try:
        root = ET.fromstring(content)
    except ET.ParseError as exc:
        raise ArxivError(f"Could not parse arXiv API response: {exc}") from exc
    papers: list[ArxivPaper] = []
    for entry in (element for element in root.iter() if _local_name(element.tag) == "entry"):
        try:
            entry_id = _child_text(entry, "id")
            if not entry_id:
                continue
            versioned_id = normalize_arxiv_id(entry_id)
            title = _child_text(entry, "title") or versioned_id
            abstract = _child_text(entry, "summary") or ""
            authors = []
            for author in (child for child in entry if _local_name(child.tag) == "author"):
                name = _child_text(author, "name")
                if name:
                    authors.append(name)
            categories = [
                child.attrib["term"]
                for child in entry
                if _local_name(child.tag) == "category" and child.attrib.get("term")
            ]
            primary = _child(entry, "primary_category")
            papers.append(
                ArxivPaper(
                    versioned_id=versioned_id,
                    title=title,
                    abstract=abstract,
                    authors=authors,
                    published=_child_text(entry, "published"),
                    updated=_child_text(entry, "updated"),
                    categories=categories,
                    primary_category=primary.attrib.get("term") if primary is not None else None,
                    doi=_child_text(entry, "doi"),
                    journal_ref=_child_text(entry, "journal_ref"),
                    comment=_child_text(entry, "comment"),
                )
            )
        except ArxivError:
            # Ignore a malformed entry while retaining other valid results.
            continue
    if not papers:
        raise ArxivError("The arXiv API returned no usable papers")
    return papers


def _arxiv_query(query: str) -> str:
    query = query.strip()
    if not query:
        raise ArxivError("An arXiv search query is required")
    if re.match(r"^(ti|au|abs|co|jr|cat|all)\s*:", query, re.IGNORECASE):
        # Callers can supply native arXiv query syntax.
        return query
    escaped = query.replace("\\", "\\\\").replace('"', '\\"')
    return f'all:"{escaped}"'


def _validate_arxiv_url(url: str) -> None:
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname not in ARXIV_HOSTS
        or parsed.username
        or parsed.password
    ):
        raise ArxivError("arXiv requests are restricted to HTTPS arxiv.org hosts")


def _request_once(client: httpx.Client, url: str, max_bytes: int) -> bytes:
    current = url
    for _ in range(6):
        _validate_arxiv_url(current)
        with client.stream(
            "GET", current, headers={"Accept": "*/*"}, follow_redirects=False
        ) as response:
            if response.status_code in {301, 302, 303, 307, 308}:
                location = response.headers.get("location")
                if not location:
                    raise ArxivError("arXiv redirect had no location")
                current = urljoin(current, location)
                continue
            response.raise_for_status()
            content = bytearray()
            for block in response.iter_bytes():
                content.extend(block)
                if len(content) > max_bytes:
                    raise ArxivError("arXiv response exceeds the configured size limit")
            return bytes(content)
    raise ArxivError("Too many redirects while requesting arXiv")


def _request_bytes(client: httpx.Client, url: str, max_bytes: int) -> bytes:
    for attempt in range(3):
        try:
            return _request_once(client, url, max_bytes)
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status in {429, 500, 502, 503, 504} and attempt < 2:
                time.sleep(min(2**attempt, 4))
                continue
            raise ArxivError(f"arXiv returned HTTP {status}") from exc
        except httpx.RequestError as exc:
            if attempt < 2:
                time.sleep(min(2**attempt, 4))
                continue
            raise ArxivError(f"Could not reach arXiv: {exc}") from exc
    raise ArxivError("arXiv request failed after retries")


def fetch_arxiv_papers(
    *,
    paper_ids: list[str] | tuple[str, ...] | None = None,
    query: str | None = None,
    max_results: int = 5,
    timeout: float = 30,
    transport: httpx.BaseTransport | None = None,
) -> list[ArxivPaper]:
    has_ids = bool(paper_ids)
    has_query = bool(query and query.strip())
    if has_ids == has_query:
        raise ArxivError("Provide exactly one of paper_ids or query")
    max_results = max(1, min(25, max_results))
    if paper_ids:
        ids = list(dict.fromkeys(normalize_arxiv_id(item) for item in paper_ids))
        if len(ids) > 25:
            raise ArxivError("Ingest at most 25 arXiv papers per job")
        params = {"id_list": ",".join(ids), "max_results": str(len(ids))}
    else:
        params = {
            "search_query": _arxiv_query(query or ""),
            "start": "0",
            "max_results": str(max_results),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
    url = ARXIV_API_URL + "?" + urlencode(params)
    with httpx.Client(timeout=timeout, trust_env=False, transport=transport) as client:
        content = _request_bytes(client, url, 10 * 1024 * 1024)
    return parse_arxiv_feed(content)


def download_arxiv_pdf(
    paper: ArxivPaper,
    destination: str | Path,
    *,
    max_bytes: int = 40 * 1024 * 1024,
    timeout: float = 60,
    transport: httpx.BaseTransport | None = None,
) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=timeout, trust_env=False, transport=transport) as client:
        content = _request_bytes(client, paper.pdf_url, max_bytes)
    if not content.startswith(b"%PDF"):
        raise ArxivError(f"arXiv PDF for {paper.versioned_id} was not a PDF")
    destination.write_bytes(content)
    return destination


def extract_pdf_text(path: str | Path, *, max_pages: int = 200) -> tuple[str, int, bool]:
    """Return text, total page count, and whether pages were truncated."""
    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise ArxivError(f"Could not read PDF: {exc}") from exc
    page_count = len(reader.pages)
    if page_count == 0:
        raise ArxivError("PDF contains no pages")
    max_pages = max(1, max_pages)
    pages_to_read = min(page_count, max_pages)
    parts: list[str] = []
    for index in range(pages_to_read):
        try:
            text = reader.pages[index].extract_text() or ""
        except Exception:
            continue
        if text.strip():
            parts.append(text.strip())
    text = "\n\n".join(parts)
    if len(text.strip()) < 50:
        raise ArxivError("PDF has no extractable text (it may be scanned)")
    return text, page_count, page_count > max_pages
