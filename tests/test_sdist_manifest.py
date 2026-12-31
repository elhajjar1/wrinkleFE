"""The source distribution ships what its tests import.

``MANIFEST.in`` promises a tarball that can be tested on its own, and
left out ``app.py``, ``streamlit_viz.py``, ``usage_tracking.py`` and
``scripts/``: ``pytest`` stopped at collection (issue #611).  The
``build`` job in ``ci.yml`` runs the fast tests from the unpacked sdist;
this test names the missing file without building one.
"""

from __future__ import annotations

import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_IMPORT = re.compile(r"^\s*(?:import|from)\s+(\w+)", re.M)


def _manifest() -> tuple[set[str], set[str]]:
    """The files ``MANIFEST.in`` includes and the folders it grafts."""
    files: set[str] = set()
    folders: set[str] = set()
    for line in (_REPO_ROOT / "MANIFEST.in").read_text().splitlines():
        command, *patterns = line.split() or [""]
        if command == "include":
            files.update(patterns)
        elif command == "graft":
            folders.update(patterns)
    return files, folders


def test_the_sdist_ships_every_repository_module_the_tests_import():
    files, folders = _manifest()
    imported = set()
    for test in (_REPO_ROOT / "tests").rglob("*.py"):
        imported.update(_IMPORT.findall(test.read_text(encoding="utf-8")))
    modules = {
        path.relative_to(_REPO_ROOT)
        for name in imported
        for folder in (".", "scripts", "validation")
        if (path := _REPO_ROOT / folder / f"{name}.py").exists()
    }
    assert Path("app.py") in modules  # the scan sees the root modules
    missing = sorted(
        str(module) for module in modules
        if str(module) not in files and module.parts[0] not in folders
    )
    assert missing == []
