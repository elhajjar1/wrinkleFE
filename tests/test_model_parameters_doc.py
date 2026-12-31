"""``docs/model_parameters.md`` lists every constant of the analytical
models that is not read from the material card, in one place.

Each table row names the Python expression that holds the value in the
code (the **Code** column). These tests evaluate every expression and
check it against the **Value** column, so the page cannot drift from the
code, and they check that the constants a reader would look for are all
on the page.
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest

_PAGE = Path(__file__).resolve().parents[1] / "docs" / "model_parameters.md"


def _rows() -> list[tuple[str, str, str]]:
    """``(parameter, value, code)`` for every table row with a Code entry."""
    rows = []
    for line in _PAGE.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 6 or cells[0] in ("Parameter", "---"):
            continue
        if not cells[3].startswith("`"):
            continue
        rows.append((cells[0], cells[2], cells[3].strip("`")))
    return rows


def _evaluate(expr: str):
    """Evaluate ``package.module.NAME[...]`` or a call on it."""
    head = re.match(r"[A-Za-z_][\w.]*", expr).group(0)
    parts = head.split(".")
    for i in range(len(parts), 0, -1):
        try:
            module = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        namespace = {parts[i - 1]: module} if i == 1 else {}
        target = module
        for name in parts[i:]:
            target = getattr(target, name)
        rest = expr[len(head):]
        namespace["_t"] = target
        return eval("_t" + rest, namespace)  # noqa: S307 - our own page
    raise ImportError(expr)


def _number(value: str) -> float:
    return float(re.match(r"-?\d+(\.\d+)?", value).group(0))


ROWS = _rows()


def test_the_page_has_the_parameters():
    assert len(ROWS) >= 20


@pytest.mark.parametrize("name, value, code", ROWS, ids=[r[0] for r in ROWS])
def test_each_documented_value_is_the_code_value(name, value, code):
    assert float(_evaluate(code)) == pytest.approx(_number(value), abs=1e-12)


@pytest.mark.parametrize("constant", [
    "wrinklefe.analysis._GAMMA_Y_UD",
    "wrinklefe.analysis._ALPHA_CONF",
    "wrinklefe.analysis._BETA_BLOCK",
    "wrinklefe.analysis._GAMMA_Y_FLOOR",
    "wrinklefe.analysis._UD_DOMINATED_FRACTION",
    "wrinklefe.analysis._UD_BLEND_START",
    "wrinklefe.analysis._UD_BLEND_END",
    "wrinklefe.core.wrinkle.CLOSED_FORM_WINDOW_WAVELENGTHS",
    "wrinklefe.analysis._GIIC_REF",
    "wrinklefe.analysis._SIGMA33_RATIO_LIMIT",
    "wrinklefe.core.eccentricity.ECCENTRICITY_REGIME_THRESHOLD",
    "wrinklefe.core.eccentricity.WHOLE_THICKNESS_SURFACE_FRACTION",
    "wrinklefe.core.eccentricity.HUMP_BOUND_HEIGHT",
    "wrinklefe.core.margins.COVERAGE",
    "wrinklefe.core.margins.SIGMA_FLOOR",
    "wrinklefe.core.margins.MIN_CASES",
    "wrinklefe.core.margins.N_COMPONENTS",
])
def test_every_model_constant_is_on_the_page(constant):
    assert any(code == constant for _n, _v, code in ROWS), constant


def test_every_penetration_preset_parameter_is_on_the_page():
    from wrinklefe.core import penetration_gate as pg

    for preset in ("GATE_LI2024_MOULDED", "GATE_LI2025_VACBAG"):
        params = getattr(pg, preset)
        fields = ["gamma_Y", "dt0", "p"]
        if params.position_q is not None:
            fields.append("position_q")
        for field in fields:
            code = f"wrinklefe.core.penetration_gate.{preset}.{field}"
            assert any(c == code for _n, _v, c in ROWS), code


def test_the_reference_toughness_is_the_one_the_tension_model_uses():
    """It was a local variable inside the tension model; it is now the
    module constant the page documents, and the model reads it."""
    import inspect

    from wrinklefe.analysis import _analytical_path

    source = inspect.getsource(_analytical_path)
    assert "8.0 * mat.G12 * _GIIC_REF / (np.pi * t_eff)" in source
    assert "_GIIc_typical" not in source
