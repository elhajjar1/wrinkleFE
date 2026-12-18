"""Two classes are in the API reference but used by no analysis path.

``ArcLengthSolver`` and ``ContinuumDamage`` are labelled experimental so
that a reader of the reference does not take them for part of the
validated pipeline (issue #513).  The label is a claim about the code, so
it is tested: it must be there, and it must still be true.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import wrinklefe
from wrinklefe.failure.progressive import ContinuumDamage, PlyDiscount
from wrinklefe.solver import arclength
from wrinklefe.solver.arclength import ArcLengthSolver

_SRC = Path(wrinklefe.__file__).parent
_HOME = {
    "ArcLengthSolver": _SRC / "solver" / "arclength.py",
    "ContinuumDamage": _SRC / "failure" / "progressive.py",
}


@pytest.mark.parametrize("labelled", [ArcLengthSolver, ContinuumDamage, arclength])
def test_the_docstring_says_experimental(labelled):
    doc = labelled.__doc__ or ""
    assert "**Experimental.**" in doc
    assert "analysis path" in doc


def test_the_model_the_solver_does_use_is_not_labelled():
    assert "Experimental" not in (PlyDiscount.__doc__ or "")


@pytest.mark.parametrize("name", sorted(_HOME))
def test_no_other_module_uses_it(name):
    """If this fails, something now depends on the class: wire it in
    properly, validate it, and take the experimental label off."""
    users = []
    for path in sorted(_SRC.rglob("*.py")):
        if path == _HOME[name]:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == name:
                users.append(f"{path.relative_to(_SRC)}:{node.lineno}")
            elif isinstance(node, ast.alias) and node.name == name:
                users.append(f"{path.relative_to(_SRC)}:{node.lineno}")
            elif isinstance(node, ast.Attribute) and node.attr == name:
                users.append(f"{path.relative_to(_SRC)}:{node.lineno}")
    assert users == []
