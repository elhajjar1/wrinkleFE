"""The Python snippets in the README and the getting-started page run.

Nothing executed them.  Running them found two that could not be used as
written: the progressive-damage snippet, headed "UD compression", never
set a layup and so analysed the default quasi-isotropic laminate, which
did not finish in twenty minutes; and the ``run_sweep`` snippet ran 27 FE
solves whose results it discarded.

Each file's blocks run in order in one interpreter and one namespace, as
a reader would paste them, in an empty working directory.  A block that
is a fragment by design (it uses names the reader is expected to have) is
listed in ``_FRAGMENTS``; anything else has to run.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import wrinklefe

_REPO_ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.slow

#: Blocks that are not meant to run on their own, by a line they contain.
_FRAGMENTS = {
    "README.md": [
        # Shows the plotting call; ``nodes``, ``elements`` and
        # ``stress_per_elem`` are the reader's own arrays.
        "fig = stress_contour_figure(nodes, elements, stress_per_elem)",
    ],
    "docs/getting_started.md": [],
}

#: No block may take longer than this (seconds).  The slowest today is the
#: progressive-damage snippet, at about 10 s.
_BLOCK_LIMIT = 120.0

_RUNNER = r"""
import json, os, sys, time, warnings, logging
warnings.simplefilter("ignore")
logging.disable(logging.CRITICAL)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.show = lambda *a, **k: None
try:
    import plotly.graph_objects as go
    go.Figure.show = lambda self, *a, **k: None
except Exception:
    pass
blocks = json.load(open(sys.argv[1]))
namespace = {"__name__": "__snippet__"}
report = []
for line, code in blocks:
    start = time.perf_counter()
    try:
        exec(compile(code, f"<snippet at line {line}>", "exec"), namespace)
        status = "ok"
    except BaseException as exc:
        status = f"{type(exc).__name__}: {exc}"
    report.append([line, status, round(time.perf_counter() - start, 2)])
json.dump(report, open(sys.argv[2], "w"))
"""


def _blocks(relative: str) -> list[tuple[int, str]]:
    text = (_REPO_ROOT / relative).read_text()
    found = []
    for match in re.finditer(r"```python\n(.*?)```", text, re.S):
        code = match.group(1)
        if any(marker in code for marker in _FRAGMENTS[relative]):
            continue
        found.append((text.count("\n", 0, match.start()) + 1, code))
    return found


def _run(relative: str, tmp_path: Path) -> list[list]:
    blocks_file = tmp_path / "blocks.json"
    report_file = tmp_path / "report.json"
    blocks_file.write_text(json.dumps(_blocks(relative)))
    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    src = str(Path(wrinklefe.__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (src, env.get("PYTHONPATH", "")) if p
    )
    work = tmp_path / "work"
    work.mkdir()
    result = subprocess.run(
        [sys.executable, "-c", _RUNNER, str(blocks_file), str(report_file)],
        cwd=work, env=env, capture_output=True, text=True, timeout=1500,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    return json.loads(report_file.read_text())


@pytest.mark.parametrize("relative", sorted(_FRAGMENTS))
def test_every_snippet_runs(relative, tmp_path):
    report = _run(relative, tmp_path)
    assert report, f"no Python blocks found in {relative}"
    failures = [
        f"{relative}:{line}: {status}"
        for line, status, _ in report if status != "ok"
    ]
    assert failures == []
    slow = [
        f"{relative}:{line}: {seconds} s"
        for line, _, seconds in report if seconds > _BLOCK_LIMIT
    ]
    assert slow == []


def test_the_fragment_list_is_not_stale():
    """A fragment that is no longer in its file should leave this list."""
    for relative, markers in _FRAGMENTS.items():
        text = (_REPO_ROOT / relative).read_text()
        for marker in markers:
            assert marker in text, (relative, marker)


def test_the_readme_has_the_snippets_this_test_was_written_for():
    blocks = dict(_blocks("README.md"))
    code = "\n".join(blocks.values())
    assert len(blocks) >= 15
    # The two that could not be used as written.
    assert "enable_progressive_damage=True" in code
    assert "run_sweep({" in code


def test_the_progressive_snippet_is_the_laminate_its_heading_names():
    """Headed "UD compression", it has to set a unidirectional layup: the
    default is a 24-ply quasi-isotropic laminate."""
    (code,) = [
        c for c in dict(_blocks("README.md")).values()
        if "enable_progressive_damage=True" in c
    ]
    assert "angles=[0.0] * 12" in code
