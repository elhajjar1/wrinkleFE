"""Every module can be the first wrinklefe import.

``import wrinklefe.elements.hex8`` used to fail in a fresh interpreter:
the element imported ``wrinklefe.core`` for materials, ``wrinklefe.core``
imported the mesh, and the mesh imported a Jacobian helper back from the
half-initialised element module.  Nothing in the suite saw it, because by
the time any test ran something else had imported ``wrinklefe.core``
first.  The documentation build did, on the runs where it happened to
import the element module first.

A circular import only shows when the cycle is entered from the wrong
side, so each module is imported here with no other wrinklefe module
loaded.  That runs in a child interpreter: unloading the package inside
the test process would hand later tests a second copy of every class.
"""

from __future__ import annotations

import json
import subprocess
import sys

_IMPORT_EACH_MODULE_FIRST = r"""
import importlib, json, pkgutil, sys, warnings

warnings.simplefilter("ignore")
import wrinklefe

names = sorted(
    m.name for m in pkgutil.walk_packages(wrinklefe.__path__, "wrinklefe.")
)
failures = {}
for name in names:
    for loaded in [
        k for k in sys.modules if k == "wrinklefe" or k.startswith("wrinklefe.")
    ]:
        del sys.modules[loaded]
    try:
        importlib.import_module(name)
    except ImportError as exc:
        # A missing optional dependency (pyvista, plotly, ...) is not a
        # cycle: only an import that fails inside wrinklefe itself counts.
        missing = getattr(exc, "name", None) or ""
        if missing.split(".")[0] == "wrinklefe" or "partially initialized" in str(exc):
            failures[name] = str(exc)
print(json.dumps({"modules": names, "failures": failures}))
"""


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def test_the_hex8_element_can_be_the_first_import():
    """The case a user meets: ``from wrinklefe.elements.hex8 import
    Hex8Element`` at the top of a script."""
    done = _run(
        "from wrinklefe.elements.hex8 import Hex8Element; "
        "print(Hex8Element.__name__)"
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "Hex8Element"


def test_every_module_can_be_the_first_import():
    done = _run(_IMPORT_EACH_MODULE_FIRST)
    assert done.returncode == 0, done.stderr[-2000:]
    report = json.loads(done.stdout.strip().splitlines()[-1])
    # Guard the guard: the walk must really have covered the package.
    assert len(report["modules"]) > 50
    assert "wrinklefe.elements.hex8" in report["modules"]
    assert "wrinklefe.core.mesh" in report["modules"]
    assert report["failures"] == {}


def test_the_hex8_geometry_module_imports_nothing_from_the_package():
    """It is the one module both the element and the mesh may load
    first, so it must not reach back into wrinklefe."""
    done = _run(
        "import sys; import wrinklefe.elements._hex8_geometry; "
        "print(sorted(m for m in sys.modules if m.startswith('wrinklefe')))"
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == str(
        ["wrinklefe", "wrinklefe.elements", "wrinklefe.elements._hex8_geometry"]
    )
