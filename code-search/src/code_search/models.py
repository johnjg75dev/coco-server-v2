from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


def stable_uuid(*parts: object) -> str:
    """Return a stable UUID suitable for both Postgres text IDs and Qdrant."""
    key = "coco-code-search:" + ":".join(str(part) for part in parts)
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


@dataclass
class DocumentRecord:
    id: str
    source_id: str
    path: str
    title: str | None
    content: str | None
    content_hash: str
    content_length: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChunkRecord:
    id: str
    document_id: str
    source_id: str
    chunk_index: int
    content: str
    start_line: int
    end_line: int
    symbol: str | None = None
    embedding_text: str = ""
    title: str | None = None


@dataclass
class PageRecord:
    url: str
    title: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class IngestionStats:
    sources: int = 0
    files: int = 0
    chunks: int = 0
    skipped: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "sources": self.sources,
            "files": self.files,
            "chunks": self.chunks,
            "skipped": self.skipped,
        }
