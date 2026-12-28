from pathlib import Path

import pytest

from code_search.sources.aosp import AOSPError, manifest_projects, resolve_projects


def test_manifest_includes_and_project_resolution(tmp_path: Path):
    manifests = tmp_path / ".repo" / "manifests"
    manifests.mkdir(parents=True)
    (manifests / "default.xml").write_text(
        "<manifest><include name='extra.xml'/><project name='platform/frameworks/base' path='frameworks/base'/></manifest>"
    )
    (manifests / "extra.xml").write_text(
        "<manifest><project name='platform/system/core' path='system/core'/></manifest>"
    )
    available = manifest_projects(tmp_path)
    assert available["platform/system/core"] == "system/core"
    assert resolve_projects(["system/core"], available) == [
        ("platform/system/core", "system/core")
    ]
    with pytest.raises(AOSPError, match="No AOSP projects selected"):
        resolve_projects([], available, allow_full=False)
    assert len(resolve_projects([], available, allow_full=True)) == 2
