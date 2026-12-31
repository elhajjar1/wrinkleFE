"""The warning-as-error documentation build must catch broken MyST links."""

import subprocess
import sys
from pathlib import Path

import pytest


def test_missing_markdown_page_and_heading_fail_the_build(tmp_path):
    pytest.importorskip("sphinx")
    pytest.importorskip("myst_parser")
    docs = Path(__file__).resolve().parents[1] / "docs"
    source = tmp_path / "source"
    source.mkdir()
    (source / "index.md").write_text(
        "# Overview\n\n[Page](missing-page.md) and [heading](index.md#missing-heading).\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable, "-m", "sphinx", "-W", "--keep-going", "-q",
            "-b", "dummy", "-c", str(docs), str(source), str(tmp_path / "build"),
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "missing-page" in result.stderr
    assert "missing-heading" in result.stderr
