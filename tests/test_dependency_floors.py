"""The declared dependency floors are consistent and machine-readable.

``pyproject.toml`` said numpy>=1.24, scipy>=1.10 and matplotlib>=3.7 while
CI only ever installed the newest versions.  Those floors were not true:
the iterative solver calls ``cg(rtol=...)``, which needs SciPy 1.12, and
the app uses ``np.trapezoid``, which needs NumPy 2.0 (issue #507).

The floors are now exercised by the ``test-min-deps`` CI job, which pins
them with ``scripts/min_constraints.py``.  These tests cover that script
and its use in the workflow.  ``tests/test_requirements_consistency.py``
already checks that ``requirements.txt`` never asks for less than
``pyproject.toml``.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "min_constraints.py"
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"

# The script and the workflow are not shipped in the sdist.
pytestmark = pytest.mark.skipif(
    not (SCRIPT.exists() and WORKFLOW.exists()),
    reason="needs a repository checkout (scripts/ and .github/)",
)


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("min_constraints", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def floors(script) -> dict[str, str]:
    return script.runtime_floors((ROOT / "pyproject.toml").read_text())


def test_every_runtime_dependency_has_a_floor(floors):
    assert set(floors) == {"numpy", "scipy", "matplotlib"}
    for floor in floors.values():
        assert re.fullmatch(r"\d+(\.\d+)*", floor), floor


def test_floors_cover_what_the_code_needs(floors):
    """``cg(rtol=...)`` arrived in SciPy 1.12, ``np.trapezoid`` in NumPy 2.0."""
    assert _version(floors["scipy"]) >= (1, 12)
    assert _version(floors["numpy"]) >= (2, 0)


def test_script_prints_one_exact_pin_per_dependency(floors):
    out = subprocess.run(
        [sys.executable, str(SCRIPT)], capture_output=True, text=True, check=True
    ).stdout
    assert out.splitlines() == [f"{name}=={floor}" for name, floor in floors.items()]


def test_a_dependency_without_a_floor_is_refused(script):
    with pytest.raises(ValueError, match="name>=floor"):
        script.runtime_floors('dependencies = [\n    "numpy>=2.1",\n    "scipy",\n]\n')
    with pytest.raises(ValueError, match="no \\[project\\].dependencies"):
        script.runtime_floors("[project]\nname = 'x'\n")


def test_ci_job_uses_the_script():
    workflow = WORKFLOW.read_text()
    assert "test-min-deps:" in workflow
    assert "python scripts/min_constraints.py > min-constraints.txt" in workflow
    assert "-c min-constraints.txt" in workflow
