from __future__ import annotations

import os
import shutil
import signal
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


class AOSPError(RuntimeError):
    pass


def _run(command: list[str], cwd: Path) -> str:
    """Run repo without retaining its potentially huge output in RAM."""
    try:
        with tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as log:
            process = subprocess.Popen(
                command,
                cwd=cwd,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            )
            try:
                returncode = process.wait(timeout=3600)
            except subprocess.TimeoutExpired as exc:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                raise AOSPError(f"Command timed out: {' '.join(command[:2])}") from exc
            log.seek(0, os.SEEK_END)
            size = log.tell()
            log.seek(max(0, size - 65536))
            output = log.read()
        if returncode:
            raise AOSPError(
                f"Command failed ({' '.join(command[:2])}): {output[-4000:]}"
            )
        return output
    except FileNotFoundError as exc:
        raise AOSPError(f"Required executable is missing: {command[0]}") from exc


def initialize_checkout(
    root: str | Path, *, manifest_url: str, branch: str
) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if not (root / ".repo").exists():
        _run(
            [
                "repo",
                "init",
                "--partial-clone",
                "--no-use-superproject",
                "-b",
                branch,
                "-u",
                manifest_url,
            ],
            root,
        )
    return root


def _read_manifest(path: Path, projects: dict[str, str], seen: set[Path]) -> None:
    path = path.resolve()
    if path in seen:
        return
    seen.add(path)
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as exc:
        raise AOSPError(f"Could not read AOSP manifest {path.name}: {exc}") from exc
    for element in root:
        if element.tag == "include":
            name = element.attrib.get("name")
            if name:
                _read_manifest(path.parent / name, projects, seen)
        elif element.tag == "remove-project":
            name = element.attrib.get("name")
            if name:
                projects.pop(name, None)
        elif element.tag == "project":
            name = element.attrib.get("name")
            if name:
                projects[name] = element.attrib.get("path", name)


def manifest_projects(root: str | Path) -> dict[str, str]:
    """Return manifest project name -> checkout path, following includes."""
    root = Path(root)
    manifest = root / ".repo" / "manifests" / "default.xml"
    if not manifest.exists():
        raise AOSPError("AOSP manifest was not initialized; run repo init first")
    projects: dict[str, str] = {}
    _read_manifest(manifest, projects, set())
    if not projects:
        raise AOSPError("The AOSP manifest contains no projects")
    return projects


def resolve_projects(
    requested: list[str] | tuple[str, ...],
    available: dict[str, str],
    *,
    allow_full: bool = False,
) -> list[tuple[str, str]]:
    if not requested:
        if not allow_full:
            raise AOSPError(
                "No AOSP projects selected. Provide AOSP_PROJECTS or an explicit project "
                "list; full AOSP sync is disabled by default for disk safety."
            )
        return list(available.items())
    resolved: list[tuple[str, str]] = []
    seen: set[str] = set()
    for item in requested:
        name = item if item in available else None
        if name is None:
            name = next((key for key, path in available.items() if path == item), None)
        if name is None:
            examples = ", ".join(list(available)[:5])
            raise AOSPError(f"AOSP project {item!r} is not in this manifest; examples: {examples}")
        if name not in seen:
            resolved.append((name, available[name]))
            seen.add(name)
    return resolved


def check_free_disk(root: str | Path, minimum_gb: float) -> float:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(root).free / (1024**3)
    if free_gb < minimum_gb:
        raise AOSPError(
            f"Only {free_gb:.1f} GiB free at {root}; at least {minimum_gb:.1f} GiB "
            "is required before syncing another AOSP project"
        )
    return free_gb


def sync_project(root: str | Path, project: str, *, jobs: int = 2) -> None:
    _run(["repo", "sync", "-c", "-j", str(max(1, jobs)), project], Path(root))


def project_path(root: str | Path, relative_path: str) -> Path:
    root = Path(root).resolve()
    candidate = (root / relative_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise AOSPError("Manifest project path escapes the AOSP checkout") from exc
    if not candidate.exists():
        raise AOSPError(f"AOSP project was synced but not found at {relative_path}")
    return candidate


def project_revision(root: str | Path, relative_path: str) -> str | None:
    path = project_path(root, relative_path)
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=30,
        )
        return result.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


def cleanup_checkout(root: str | Path) -> None:
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
