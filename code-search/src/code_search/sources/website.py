from __future__ import annotations

import ipaddress
import socket
import time
import urllib.robotparser
from dataclasses import dataclass
from typing import Callable
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx
from bs4 import BeautifulSoup

from ..job_log import job_log
from ..models import PageRecord


class WebsiteError(RuntimeError):
    pass


@dataclass
class WebResponse:
    status_code: int
    headers: httpx.Headers
    content: bytes
    url: str

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")


def _address_is_public(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    return bool(ip.is_global and not ip.is_private and not ip.is_loopback and not ip.is_link_local)


def validate_public_url(url: str) -> str:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise WebsiteError("Only absolute HTTP(S) URLs are supported")
    if parsed.username or parsed.password:
        raise WebsiteError("URLs containing credentials are not supported")
    host = parsed.hostname
    if host == "localhost" or host.endswith(".localhost"):
        raise WebsiteError("Localhost websites are not crawlable")
    try:
        ipaddress.ip_address(host)
        addresses = [host]
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
            addresses = [info[4][0] for info in infos]
        except socket.gaierror as exc:
            raise WebsiteError(f"Could not resolve website host: {host}") from exc
    if not addresses or any(not _address_is_public(address) for address in addresses):
        raise WebsiteError("Private, loopback, link-local, and non-public addresses are blocked")
    path = parsed.path or "/"
    return urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, ""))


class SafeWebClient:
    def __init__(self, *, timeout: float = 15, max_bytes: int = 2 * 1024 * 1024) -> None:
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.client = httpx.Client(
            timeout=timeout,
            follow_redirects=False,
            trust_env=False,
            headers={"User-Agent": "CocoCodeSearch/0.1 (+public-web-indexer)"},
        )

    def close(self) -> None:
        self.client.close()

    def get(self, url: str) -> WebResponse:
        current = validate_public_url(url)
        for _ in range(6):
            # httpx 0.28 removed send(..., stream=True); client.stream() is the
            # supported streaming context manager.
            with self.client.stream("GET", current) as response:
                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("location")
                    if not location:
                        raise WebsiteError("Website redirect had no location")
                    current = validate_public_url(urljoin(current, location))
                    continue
                response.raise_for_status()
                content = bytearray()
                for block in response.iter_bytes():
                    content.extend(block)
                    if len(content) > self.max_bytes:
                        raise WebsiteError("Web page exceeds the configured response size limit")
                return WebResponse(response.status_code, response.headers, bytes(content), current)
        raise WebsiteError("Too many website redirects")


def _same_host(url: str, host: str) -> bool:
    parsed = urlsplit(url)
    return parsed.scheme in {"http", "https"} and (parsed.hostname or "").lower() == host.lower()


def parse_html(content: bytes, url: str) -> tuple[str, str, list[str]]:
    soup = BeautifulSoup(content, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else url
    for element in soup(["script", "style", "noscript", "svg"]):
        element.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    text = root.get_text("\n", strip=True)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    text = "\n".join(lines)
    host = urlsplit(url).hostname or ""
    links: list[str] = []
    for anchor in soup.find_all("a", href=True):
        absolute = urljoin(url, anchor["href"]).split("#", 1)[0]
        if _same_host(absolute, host):
            links.append(absolute)
    return title, text, links


def crawl_site(
    start_url: str,
    *,
    max_pages: int = 20,
    delay: float = 0.5,
    timeout: float = 15,
    on_page: Callable[[PageRecord], None] | None = None,
) -> list[PageRecord]:
    """Crawl a same-host public website, optionally streaming pages to a callback."""
    start_url = validate_public_url(start_url)
    client = SafeWebClient(timeout=timeout)
    collected: list[PageRecord] = []
    try:
        robots = urllib.robotparser.RobotFileParser()
        try:
            robots_response = client.get(urljoin(start_url, "/robots.txt"))
            if robots_response.status_code == 200:
                robots.parse(robots_response.text.splitlines())
            else:
                robots.allow_all = True
        except (httpx.HTTPError, WebsiteError):
            robots.allow_all = True
        job_log(f"crawling {start_url} (max {max_pages} pages)")

        queue = [start_url]
        seen: set[str] = set()
        fetched = 0
        while queue and fetched < max_pages:
            url = queue.pop(0)
            if url in seen:
                continue
            seen.add(url)
            if not robots.can_fetch("CocoCodeSearch/0.1", url):
                continue
            try:
                response = client.get(url)
            except (httpx.HTTPError, WebsiteError):
                if fetched == 0:
                    raise
                continue
            content_type = response.headers.get("content-type", "")
            if "html" not in content_type.lower():
                continue
            try:
                title, text, links = parse_html(response.content, response.url)
            except Exception:
                continue
            if not text.strip():
                continue
            fetched += 1
            page = PageRecord(
                url=response.url,
                title=title,
                text=text,
                metadata={"source_type": "website", "url": response.url},
            )
            if on_page is not None:
                on_page(page)
            else:
                collected.append(page)
            if delay:
                time.sleep(delay)
            for link in links:
                if link not in seen and len(queue) < max_pages * 3:
                    queue.append(link)
        if fetched == 0:
            raise WebsiteError("No readable HTML pages were crawled")
        return collected
    finally:
        client.close()
