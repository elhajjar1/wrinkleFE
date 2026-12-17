#!/usr/bin/env python3
"""Print pip constraints that pin the runtime dependencies to their floors.

``pyproject.toml`` declares each runtime dependency as ``name>=floor``.
CI installs the newest versions, so nothing would notice if the code came
to need something newer than a declared floor.  This script turns the
floors into exact pins::

    python scripts/min_constraints.py > min-constraints.txt
    pip install -e ".[streamlit,dev]" -c min-constraints.txt

The ``test-min-deps`` CI job runs the fast suite on that install, on the
oldest supported Python, so the floors in ``pyproject.toml`` stay true
(issue #507).  Only ``[project].dependencies`` is pinned: the optional
extras keep resolving to current versions.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"

_DEPENDENCIES = re.compile(r"^dependencies\s*=\s*\[(.*?)^\]", re.M | re.S)
_REQUIREMENT = re.compile(r'"([A-Za-z0-9_.-]+)\s*>=\s*([0-9][0-9A-Za-z.]*)[^"]*"')


def runtime_floors(text: str) -> dict[str, str]:
    """``{name: floor}`` for each ``name>=floor`` in ``[project].dependencies``.

    Parsed with a regular expression rather than ``tomllib``, which the
    oldest supported Python (3.10) does not have.
    """
    block = _DEPENDENCIES.search(text)
    if block is None:
        raise ValueError("no [project].dependencies list found in pyproject.toml")
    floors = dict(_REQUIREMENT.findall(block.group(1)))
    declared = re.findall(r'"([^"]+)"', block.group(1))
    if len(floors) != len(declared):
        raise ValueError(
            "every runtime dependency must be declared as 'name>=floor'; "
            f"got {declared}"
        )
    return floors


def main() -> int:
    for name, floor in runtime_floors(PYPROJECT.read_text()).items():
        print(f"{name}=={floor}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
