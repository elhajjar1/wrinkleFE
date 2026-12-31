"""Every script in ``examples/`` runs.

The examples are the first code a new user copies, and nothing ran them:
an API change could break one without a test noticing.  Each is run here
as a user would run it, in an empty working directory, and has to exit
cleanly.

Four of them are also read, because each said one thing and printed
another: ``15_cure_residual_stress.py`` described a signed effect on the
matrix while printing the laminate-wide maximum, which rises under both
load signs; ``04_czm_delamination.py`` promised interface damage and
reported none; ``07_mesh_convergence.py`` promised a mesh that still
needed refining and reported a converged one;
``08_multi_wrinkle_czm_linkup.py`` promised a converged solve and drew
its conclusion from one that had stopped early.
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


def test_the_delamination_example_damages_the_interface(tmp_path):
    """It promised "non-zero max interface damage" and printed 0.0000:
    damage starts at about 2.75 % strain on its coupon and it applied
    2.5 %."""
    script = _REPO_ROOT / "examples" / "04_czm_delamination.py"
    result = _run(script, tmp_path)
    assert result.returncode == 0, result.stderr[-2000:]
    match = re.search(r"^Max interface damage:\s+([0-9.]+)", result.stdout, re.M)
    assert match, result.stdout[-600:]
    assert 0.1 < float(match.group(1)) < 1.0
    assert "Converged:            True" in result.stdout
    assert "Damage onset:" in result.stdout


def test_the_convergence_example_recommends_a_mesh(tmp_path):
    """Its docstring said the study would ask for more refinement; it
    recommends the coarsest level, and now says so."""
    script = _REPO_ROOT / "examples" / "07_mesh_convergence.py"
    result = _run(script, tmp_path)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "Recommended level:" in result.stdout
    assert re.search(r"^Use nx=\d+, ny=\d+, nz_per_ply=\d+", result.stdout, re.M)
    assert "recommends the coarsest" in script.read_text()


def test_the_linkup_example_concludes_from_a_converged_solve(tmp_path):
    """It promised ``converged=True``; the solve stopped at 87.5 % of the
    load and the link-up line was printed all the same."""
    script = _REPO_ROOT / "examples" / "08_multi_wrinkle_czm_linkup.py"
    result = _run(script, tmp_path)
    assert result.returncode == 0, result.stderr[-2000:]
    assert re.search(r"^Converged:\s+True$", result.stdout, re.M)
    assert "Stopped early" not in result.stdout
    assert "=> crest-to-crest link-up" in result.stdout

    # At the 3 % it used to apply the solve still stops early: no conclusion.
    source = script.read_text()
    assert source.count("applied_strain=0.025,") == 1
    overloaded = tmp_path / script.name
    overloaded.write_text(
        source.replace("applied_strain=0.025,", "applied_strain=0.03,")
    )
    result = _run(overloaded, tmp_path)
    assert result.returncode == 0, result.stderr[-2000:]
    assert re.search(r"^Converged:\s+False$", result.stdout, re.M)
    assert "=> no conclusion" in result.stdout
    assert "link-up: damage bridges" not in result.stdout
