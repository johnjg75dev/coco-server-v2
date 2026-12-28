from pathlib import Path

from code_search.chunking import chunk_text, iter_text_files
from code_search.models import IngestionStats


def test_small_file_is_one_chunk_with_lines():
    chunks = chunk_text("class Example {}\n", max_chars=6000, overlap_chars=500)
    assert len(chunks) == 1
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 2
    assert chunks[0].symbol == "Example"


def test_long_input_is_bounded_and_has_overlap():
    text = "\n\n".join(f"def function_{i}:\n    return {i}" for i in range(80))
    chunks = chunk_text(text, max_chars=500, overlap_chars=100)
    assert len(chunks) > 1
    assert all(len(chunk.content) <= 500 for chunk in chunks)
    assert chunks[0].start_line == 1
    assert chunks[-1].end_line >= chunks[0].end_line


def test_long_single_line_is_not_allowed_to_exceed_limit():
    chunks = chunk_text("x" * 1000, max_chars=300, overlap_chars=50)
    assert all(len(chunk.content) <= 300 for chunk in chunks)
    assert "".join(chunk.content for chunk in chunks).count("x") >= 1000


def test_file_discovery_skips_binary_and_symlinks(tmp_path: Path):
    (tmp_path / "good.c").write_text("int main(void) { return 0; }")
    (tmp_path / "binary.c").write_bytes(b"abc\x00def")
    (tmp_path / "notes.txt").write_text("notes")
    (tmp_path / "link.c").symlink_to(tmp_path / "good.c")
    stats = IngestionStats()
    files = list(iter_text_files(tmp_path, stats=stats))
    assert [relative for _, relative in files] == ["good.c", "notes.txt"]
    assert stats.skipped == 2
