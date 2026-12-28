import io
import tarfile
from pathlib import Path

import pytest

from code_search.sources.github import _safe_extract, validate_repo


def test_repo_validation():
    assert validate_repo("owner/repo.git") == "owner/repo"
    with pytest.raises(ValueError):
        validate_repo("not-a-repo")


def test_archive_extraction_rejects_parent_paths(tmp_path: Path):
    archive = tmp_path / "bad.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        data = b"escape"
        member = tarfile.TarInfo("../escape.txt")
        member.size = len(data)
        tar.addfile(member, io.BytesIO(data))
    destination = tmp_path / "extract"
    destination.mkdir()
    with pytest.raises(ValueError, match="unsafe path"):
        _safe_extract(archive, destination, 1000)
    assert not (tmp_path / "escape.txt").exists()
