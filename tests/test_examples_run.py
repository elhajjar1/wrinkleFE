"""Every script in ``examples/`` runs.

The examples are the first code a new user copies, and nothing ran them:
an API change could break one without a test noticing.  Each is run here
as a user would run it, in an empty working directory, and has to exit
cleanly.

One of them is also read: ``15_cure_residual_stress.py`` described a
signed effect on the matrix while printing the laminate-wide maximum,
which rises under both load signs.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import wrinklefe

_REPO_ROOT = Path(__file__).resolve().parent.parent
_EXAMPLES = sorted((_REPO_ROOT / "examples").glob("*.py"))

pytestmark = pytest.mark.slow


def _run(script: Path, cwd: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    # The package under test, whether or not it is installed.
    src = str(Path(wrinklefe.__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (src, env.get("PYTHONPATH", "")) if p
    )
    return subprocess.run(
        [sys.executable, str(script)],
        cwd=cwd, env=env, capture_output=True, text=True, timeout=900,
        check=False,
    )


def test_there_are_examples_to_run():
    assert len(_EXAMPLES) >= 17


@pytest.mark.parametrize("script", _EXAMPLES, ids=[p.stem for p in _EXAMPLES])
def test_the_example_runs(script, tmp_path):
    result = _run(script, tmp_path)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "Traceback" not in result.stderr
    assert result.stdout.strip(), "the example printed nothing"


def test_every_example_is_listed_in_the_examples_readme():
    readme = (_REPO_ROOT / "examples" / "README.md").read_text()
    missing = [p.name for p in _EXAMPLES if p.name not in readme]
    assert missing == []


def _changes(output: str, heading: str) -> dict[str, float]:
    """The ``change`` column of the table printed under ``heading``."""
    block = output[output.index(heading):]
    out: dict[str, float] = {}
    for label in ("compression", "tension"):
        match = re.search(rf"^\s+{label}\s.*?([+-]\d+\.\d+)%\s*$", block, re.M)
        assert match, (heading, label)
        out[label] = float(match.group(1))
    return out


def test_the_cure_example_shows_what_it_says(tmp_path):
    """Its text says the residual relieves the matrix in compression and
    loads it in tension.  That is the 90 degree plies; the laminate-wide
    maximum rises under both, and the example now prints the two apart."""
    script = _REPO_ROOT / "examples" / "15_cure_residual_stress.py"
    result = _run(script, tmp_path)
    assert result.returncode == 0, result.stderr[-2000:]

    matrix = _changes(result.stdout, "failure index in the 90 deg plies")
    assert matrix["compression"] < -10.0
    assert matrix["tension"] > 10.0

    laminate = _changes(result.stdout, "maximum failure index, whole laminate")
    assert laminate["compression"] > 0.0
    assert laminate["tension"] > 10.0
