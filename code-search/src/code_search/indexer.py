from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable

from .chunking import (
    CODE_EXTENSIONS,
    chunk_text,
    iter_text_files,
    language_for_path,
    read_text_file,
)
from .database import Database
from .embeddings import Embedder
from .job_log import job_log
from .models import ChunkRecord, DocumentRecord, IngestionStats, stable_uuid
from .vector_store import PostgresVectorStore, QdrantVectorStore


class Indexer:
    """Convert files/pages into documents and embedded chunks in bounded batches."""

    def __init__(
        self,
        *,
        db: Database,
        store: PostgresVectorStore | QdrantVectorStore,
        embedder: Embedder,
        source_id: str,
        source_type: str,
        source_name: str,
        source_ref: str | None = None,
        embedding_dim: int = 512,
        embed_batch_size: int = 16,
        url_for_path: Callable[[str], str] | None = None,
    ) -> None:
        self.db = db
        self.store = store
        self.embedder = embedder
        self.source_id = source_id
        self.source_type = source_type
        self.source_name = source_name
        self.source_ref = source_ref
        self.embedding_dim = embedding_dim
        self.embed_batch_size = max(1, embed_batch_size)
        self.url_for_path = url_for_path
        self.stats = IngestionStats(sources=1)
        self._documents: dict[str, DocumentRecord] = {}
        self._chunks: list[ChunkRecord] = []

    def _embedding_text(
        self, path: str, language: str, symbol: str | None, content: str
    ) -> str:
        header = [
            f"Source type: {self.source_type}",
            f"Source: {self.source_name}",
            f"Path or URL: {path}",
            f"Language: {language}",
        ]
        if self.source_ref:
            header.append(f"Revision: {self.source_ref}")
        if symbol:
            header.append(f"Symbol: {symbol}")
        return "\n".join(header) + "\n\n" + content

    def add_text(
        self,
        path: str,
        text: str,
        *,
        title: str | None = None,
        language: str | None = None,
        metadata: dict | None = None,
        max_chars: int = 6000,
        overlap_chars: int = 500,
        store_document_content: bool = False,
    ) -> None:
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        language = language or language_for_path(path)
        chunks = chunk_text(
            normalized, max_chars=max_chars, overlap_chars=overlap_chars,
            language=language,
        )
        if not chunks:
            self.stats.skipped += 1
            return
        document_id = stable_uuid(self.source_id, path)
        metadata = dict(metadata or {})
        metadata.update(
            {
                "source_type": self.source_type,
                "source_name": self.source_name,
                "language": language,
            }
        )
        if self.source_ref:
            metadata["ref"] = self.source_ref
        if self.url_for_path is not None:
            metadata["url"] = self.url_for_path(path)
        encoded = normalized.encode("utf-8")
        document = DocumentRecord(
            id=document_id,
            source_id=self.source_id,
            path=path,
            title=title or path,
            content=normalized if store_document_content else None,
            content_hash=hashlib.sha256(encoded).hexdigest(),
            content_length=len(encoded),
            metadata=metadata,
        )
        self._documents[document_id] = document
        for index, chunk in enumerate(chunks):
            chunk_id = stable_uuid(document_id, index)
            self._chunks.append(
                ChunkRecord(
                    id=chunk_id,
                    document_id=document_id,
                    source_id=self.source_id,
                    chunk_index=index,
                    content=chunk.content,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    symbol=chunk.symbol,
                    embedding_text=self._embedding_text(
                        path, language, chunk.symbol, chunk.content
                    ),
                    title=title or path,
                )
            )
        self.stats.files += 1
        if self.stats.files % 25 == 0:
            job_log(f"indexed {self.stats.files} files so far")
        if len(self._chunks) >= self.embed_batch_size:
            self.flush()

    def add_file(
        self,
        root: str | Path,
        path: Path,
        relative_path: str,
        *,
        metadata: dict | None = None,
    ) -> None:
        try:
            text = read_text_file(path)
        except (OSError, UnicodeError):
            self.stats.skipped += 1
            return
        if "\x00" in text:
            self.stats.skipped += 1
            return
        self.add_text(
            relative_path,
            text,
            language=language_for_path(relative_path),
            metadata=metadata,
        )

    def index_directory(
        self,
        root: str | Path,
        *,
        metadata: dict | None = None,
        extensions: set[str] | None = None,
        max_file_bytes: int = 1_000_000,
    ) -> IngestionStats:
        for path, relative in iter_text_files(
            root,
            extensions=extensions or CODE_EXTENSIONS,
            max_file_bytes=max_file_bytes,
            stats=self.stats,
        ):
            self.add_file(root, path, relative, metadata=metadata)
        self.flush()
        return self.stats

    def flush(self) -> None:
        if not self._chunks:
            self._documents.clear()
            return
        # Documents are inserted before their chunks to satisfy the foreign key.
        self.db.insert_documents(self._documents.values())
        job_log(
            f"inserted {len(self._documents)} documents for source {self.source_name}"
        )
        chunks = list(self._chunks)
        for start in range(0, len(chunks), self.embed_batch_size):
            batch = chunks[start : start + self.embed_batch_size]
            vectors = self.embedder.embed(
                [item.embedding_text for item in batch],
                input_type="document",
                titles=[item.title for item in batch],
            )
            self.store.write(batch, vectors)
            self.stats.chunks += len(batch)
            job_log(
                f"embedded and stored {len(batch)} chunks "
                f"({self.stats.chunks} total)"
            )
        self._documents.clear()
        self._chunks.clear()

    def close(self) -> IngestionStats:
        self.flush()
        return self.stats
