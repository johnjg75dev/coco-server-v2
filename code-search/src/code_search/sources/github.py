from __future__ import annotations

import re
import shutil
from pathlib import Path
from urllib.parse import quote, urljoin, urlparse

import httpx


_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_REDIRECT_HOSTS = {"api.github.com", "codeload.github.com", "github.com"}


def validate_repo(repo: str) -> str:
    repo = repo.strip()
    if repo.endswith(".git"):
        repo = repo[:-4]
    if not _REPO_RE.match(repo) or any(part in {"", ".", ".."} for part in repo.split("/")):
        raise ValueError("GitHub repository must have the form owner/repository")
    return repo


def _headers(token: str, *, authenticated: bool = True) -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "coco-code-search/0.1",
    }
    if authenticated and token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def resolve_commit(
    client: httpx.Client, repo: str, ref: str, token: str
) -> str | None:
    """Best-effort commit resolution for source links; ingestion can continue."""
    try:
        response = client.get(
            f"https://api.github.com/repos/{repo}/commits/{quote(ref, safe='')}",
            headers=_headers(token),
            timeout=20,
        )
        if response.status_code == 200:
            payload = response.json()
            if isinstance(payload, dict):
                sha = payload.get("sha")
                return sha if isinstance(sha, str) else None
    except (httpx.HTTPError, ValueError):
        pass
    return None


def _safe_extract(archive: Path, destination: Path, max_bytes: int) -> None:
    """Extract regular files only, with traversal and expansion limits."""
    import tarfile

    destination = destination.resolve()
    total = 0
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                # In particular, do not materialize symlinks or hard links.
                continue
            target = (destination / member.name).resolve()
            try:
                target.relative_to(destination)
            except ValueError as exc:
                raise ValueError("Archive contains an unsafe path") from exc
            total += max(0, member.size)
            if total > max_bytes:
                raise ValueError("Archive expands beyond the configured size limit")
            if shutil.disk_usage(destination).free < member.size + 1024 * 1024:
                raise OSError("Not enough disk space to extract GitHub archive")
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            if source is None:
                continue
            with source, target.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)


def download_github_repo(
    repo: str,
    ref: str,
    destination: str | Path,
    *,
    token: str = "",
    timeout: float = 120,
    max_archive_bytes: int = 2 * 1024**3,
    max_extracted_bytes: int = 4 * 1024**3,
) -> tuple[Path, str | None]:
    """Download and extract one GitHub repository into a temporary directory."""
    repo = validate_repo(repo)
    if not ref.strip():
        raise ValueError("A GitHub branch, tag, or commit ref is required")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "repository.tar.gz"
    extracted = destination / "extracted"
    extracted.mkdir(parents=True, exist_ok=True)

    with httpx.Client(timeout=timeout) as client:
        commit = resolve_commit(client, repo, ref, token)
        current_url = (
            f"https://api.github.com/repos/{repo}/tarball/{quote(ref, safe='')}"
        )
        authenticated = True
        for _ in range(6):
            parsed = urlparse(current_url)
            if parsed.scheme != "https" or parsed.hostname not in _REDIRECT_HOSTS:
                raise ValueError("GitHub tarball redirected to an unexpected host")
            with client.stream(
                "GET",
                current_url,
                headers=_headers(token, authenticated=authenticated),
                follow_redirects=False,
            ) as response:
                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("location")
                    if not location:
                        raise ValueError("GitHub tarball redirect had no location")
                    current_url = urljoin(current_url, location)
                    authenticated = urlparse(current_url).hostname == "api.github.com"
                    continue
                response.raise_for_status()
                content_length = response.headers.get("content-length")
                if content_length and int(content_length) > max_archive_bytes:
                    raise ValueError("GitHub archive exceeds the configured download limit")
                total = 0
                with archive.open("wb") as output:
                    for block in response.iter_bytes():
                        total += len(block)
                        if total > max_archive_bytes:
                            raise ValueError("GitHub archive exceeds the configured download limit")
                        output.write(block)
                break
        else:
            raise ValueError("Too many redirects while downloading GitHub archive")

    _safe_extract(archive, extracted, max_extracted_bytes)
    archive.unlink(missing_ok=True)
    children = [item for item in extracted.iterdir() if item.is_dir()]
    if len(children) == 1 and len(list(extracted.iterdir())) == 1:
        return children[0], commit
    return extracted, commit
