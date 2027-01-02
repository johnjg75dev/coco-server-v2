from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .models import IngestionStats

logger = logging.getLogger(__name__)


CODE_EXTENSIONS = {
    ".aidl", ".asm", ".bash", ".bp", ".c", ".cc", ".cfg", ".conf", ".cpp",
    ".cs", ".cmake", ".cxx", ".fish", ".go", ".h", ".hh", ".hpp", ".hxx",
    ".ini", ".java", ".js", ".json", ".jsx", ".kt", ".kts", ".m", ".mk",
    ".mm", ".php", ".proto", ".py", ".pyi", ".rb", ".rs", ".sh", ".s",
    ".swift", ".toml", ".ts", ".tsx", ".txt", ".xml", ".yaml", ".yml",
    ".gradle", ".md",
}

EXCLUDED_DIRS = {
    ".git", ".repo", ".svn", ".hg", ".venv", "__pycache__", "node_modules",
    "out", "build", "dist", ".next", ".turbo", "target", "vendor/bundle",
}

LANGUAGE_BY_EXTENSION = {
    ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp",
    ".hpp": "cpp", ".hh": "cpp", ".hxx": "cpp", ".java": "java",
    ".kt": "kotlin", ".kts": "kotlin", ".py": "python", ".pyi": "python",
    ".rs": "rust", ".go": "go", ".js": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "typescript", ".php": "php", ".rb": "ruby",
    ".swift": "swift", ".cs": "csharp", ".proto": "protobuf", ".aidl": "aidl",
    ".xml": "xml", ".json": "json", ".yaml": "yaml", ".yml": "yaml",
    ".md": "markdown", ".sh": "shell", ".bash": "shell", ".mk": "make",
    ".bp": "soong", ".gradle": "groovy",
}

# This is deliberately conservative. It is used to prefer useful boundaries,
# not to parse or validate the source language.
DECLARATION_RE = re.compile(
    r"^\s*(?:(?:export|public|private|protected|internal|static|final|abstract|"
    r"async|inline|constexpr|virtual|extern|template|friend|sealed|open)\s+)*"
    r"(def|function|class|struct|enum|interface|namespace|fn|func|method|impl|trait|"
    r"module|package)\s+([A-Za-z_][A-Za-z0-9_:.~-]*)",
    re.MULTILINE,
)


@dataclass(frozen=True)
class TextChunk:
    content: str
    start_line: int
    end_line: int
    symbol: str | None


def language_for_path(path: str | Path) -> str:
    return LANGUAGE_BY_EXTENSION.get(Path(path).suffix.lower(), "text")


def _symbol_at(declarations: list[tuple[int, str]], position: int) -> str | None:
    symbol = None
    for offset, name in declarations:
        if offset > position:
            break
        symbol = name
    return symbol


def chunk_text(
    text: str,
    *,
    max_chars: int = 6000,
    overlap_chars: int = 500,
    language: str | None = None,
) -> list[TextChunk]:
    """Split text into bounded chunks.

    Source code is chunked at tree-sitter grammar boundaries (see
    ast_chunking.py) with dotted symbol lineages; anything else — or any
    parse failure — falls back to line-aware windows, preferring blank lines
    and newlines near the size limit.
    """
    if language:
        from .ast_chunking import chunk_code

        try:
            chunks = chunk_code(text, language, max_chars=max_chars)
        except Exception:
            logger.warning(
                "AST chunking failed for language %s; falling back to line windows",
                language, exc_info=True,
            )
            chunks = None
        if chunks:
            return chunks
    if max_chars < 200:
        raise ValueError("max_chars must be at least 200")
    if overlap_chars < 0 or overlap_chars >= max_chars // 2:
        raise ValueError("overlap_chars must be non-negative and less than half max_chars")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        return []

    declarations = [(match.start(), match.group(2)) for match in DECLARATION_RE.finditer(text)]
    if len(text) <= max_chars:
        return [TextChunk(text, 1, max(1, text.count("\n") + 1), _symbol_at(declarations, 0))]

    chunks: list[TextChunk] = []
    start = 0
    length = len(text)
    while start < length:
        hard_end = min(start + max_chars, length)
        end = hard_end
        if hard_end < length:
            # Prefer a blank line, then any newline, in the latter half of the
            # window. This avoids tiny chunks when a single line is very long.
            lower = start + max_chars // 2
            blank = text.rfind("\n\n", lower, hard_end)
            newline = text.rfind("\n", lower, hard_end)
            if blank != -1:
                end = blank + 2
            elif newline != -1:
                end = newline + 1
            else:
                # A single very long line is split at the hard limit rather
                # than allowing an unbounded chunk.
                end = hard_end

        if end <= start:
            end = hard_end
        content = text[start:end]
        start_line = text.count("\n", 0, start) + 1
        end_line = start_line + content.count("\n")
        chunks.append(
            TextChunk(
                content=content,
                start_line=start_line,
                end_line=end_line,
                symbol=_symbol_at(declarations, start),
            )
        )
        if end >= length:
            break

        next_start = max(start + 1, end - overlap_chars)
        # Start the overlap on a line boundary when possible.
        line_start = text.find("\n", next_start)
        if line_start != -1 and line_start < end:
            next_start = line_start + 1
        if next_start <= start:
            next_start = end
        start = next_start

    return chunks


def iter_text_files(
    root: str | Path,
    *,
    extensions: set[str] | None = None,
    max_file_bytes: int = 1_000_000,
    stats: IngestionStats | None = None,
) -> Iterator[tuple[Path, str]]:
    """Yield text-like files without following symlinks or entering build dirs."""
    root_path = Path(root)
    allowed = extensions or CODE_EXTENSIONS
    for directory, dirnames, filenames in os.walk(root_path, followlinks=False):
        dirnames[:] = sorted(
            name for name in dirnames if name not in EXCLUDED_DIRS
        )
        for filename in sorted(filenames):
            path = Path(directory) / filename
            if path.suffix.lower() not in allowed:
                continue
            if path.is_symlink():
                if stats is not None:
                    stats.skipped += 1
                continue
            try:
                if path.stat().st_size > max_file_bytes:
                    if stats is not None:
                        stats.skipped += 1
                    continue
                with path.open("rb") as handle:
                    sample = handle.read(8192)
                if b"\x00" in sample:
                    if stats is not None:
                        stats.skipped += 1
                    continue
            except (OSError, ValueError):
                if stats is not None:
                    stats.skipped += 1
                continue
            try:
                relative = path.relative_to(root_path).as_posix()
            except ValueError:
                continue
            yield path, relative


def read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")
