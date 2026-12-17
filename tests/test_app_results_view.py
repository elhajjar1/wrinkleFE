"""The Analyze tab's results display (issue #510).

One run's results were 600 lines inline under ``with tab_analyze:``.  They
are now ``_render_results`` and the functions it calls, and the numbers on
the *Before / after* card come from ``_before_after``.  This module covers:

1. ``_before_after`` as a plain function.
2. ``AppTest`` runs on the analytical path that pin what the tab shows
   before a run, after one, and once an input has changed since.
3. That the page script only calls the two entry points.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

# ``app.py`` lives at the repo root, not under ``src/``.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

pytest.importorskip("streamlit", reason="Streamlit not installed.")
pytest.importorskip(
    "streamlit.testing.v1", reason="Streamlit testing API not available."
)

pytestmark = pytest.mark.viz

_RUN_BUTTON = "Run analysis"
_CFG = {"material_tuple": (("name", "IM7/8552"), ("E1", 171420.0))}


def _app_path() -> str:
    return str(_REPO_ROOT / "app.py")


@pytest.fixture(scope="module")
def app_module():
    import app as app_module  # noqa: WPS433 — test-time import.

    return app_module


# ----------------------------------------------------------------------
# 1. The numbers on the Before / after card
# ----------------------------------------------------------------------

class TestBeforeAfter:
    def test_pristine_strength_is_the_wrinkled_over_the_knockdown(
        self, app_module
    ):
        card = app_module._before_after(
            {"analytical_knockdown": 0.6, "analytical_strength_MPa": 900.0},
            _CFG,
        )
        assert card["wrinkled_strength_MPa"] == 900.0
        assert card["pristine_strength_MPa"] == pytest.approx(1500.0)
        assert card["strength_loss_pct"] == pytest.approx(40.0)

    def test_an_analytical_run_has_no_wrinkled_stiffness(self, app_module):
        card = app_module._before_after(
            {"analytical_knockdown": 0.6, "analytical_strength_MPa": 900.0},
            _CFG,
        )
        assert card["pristine_modulus_GPa"] == pytest.approx(171.42)
        assert card["wrinkled_modulus_GPa"] is None
        assert card["stiffness_loss_pct"] is None

    def test_an_fe_run_scales_the_modulus_by_its_retention(self, app_module):
        card = app_module._before_after(
            {"analytical_knockdown": 0.6, "analytical_strength_MPa": 900.0,
             "fe": {"modulus_retention": 0.95}},
            _CFG,
        )
        assert card["wrinkled_modulus_GPa"] == pytest.approx(171.42 * 0.95)
        assert card["stiffness_loss_pct"] == pytest.approx(5.0)

    def test_no_material_modulus_means_no_stiffness_at_all(self, app_module):
        """Without E1 there is nothing to scale, FE run or not."""
        card = app_module._before_after(
            {"analytical_knockdown": 0.6, "analytical_strength_MPa": 900.0,
             "fe": {"modulus_retention": 0.95}},
            {},
        )
        assert card["pristine_modulus_GPa"] is None
        assert card["wrinkled_modulus_GPa"] is None
        assert card["stiffness_loss_pct"] is None

    def test_a_zero_knockdown_does_not_divide(self, app_module):
        card = app_module._before_after(
            {"analytical_knockdown": 0.0, "analytical_strength_MPa": 0.0},
            _CFG,
        )
        assert card["pristine_strength_MPa"] is None
        assert card["strength_loss_pct"] == pytest.approx(100.0)

    def test_a_gain_is_a_negative_loss(self, app_module):
        """The card turns its arrow upward on a negative loss."""
        card = app_module._before_after(
            {"analytical_knockdown": 1.02, "analytical_strength_MPa": 1530.0,
             "fe": {"modulus_retention": 1.01}},
            _CFG,
        )
        assert card["strength_loss_pct"] == pytest.approx(-2.0)
        assert card["stiffness_loss_pct"] == pytest.approx(-1.0)

    def test_results_without_the_keys_read_as_no_knockdown(self, app_module):
        card = app_module._before_after({}, _CFG)
        assert card["strength_loss_pct"] == 0.0
        assert card["wrinkled_strength_MPa"] == 0.0
        assert card["pristine_strength_MPa"] == 0.0


# ----------------------------------------------------------------------
# 2. What the tab shows
# ----------------------------------------------------------------------

def _fresh_app(timeout: float = 600.0):
    """An AppTest past the acknowledgement gate, on the analytical path."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(_app_path(), default_timeout=timeout)
    at.session_state["_wf_acknowledged"] = True
    at.run()
    return at


def _click(at, label: str) -> None:
    for button in at.button:
        if button.label == label:
            button.click()
            return
    raise AssertionError(
        f"button {label!r} not found; have {[b.label for b in at.button]}"
    )


def _texts(at, kind: str) -> list[str]:
    return [str(el.value) for el in getattr(at, kind)]


_RESULT_SECTIONS = [
    "Before / after this wrinkle",
    "Analytical predictions",
    "Full text summary",
]


class TestResultsView:
    def test_before_a_run_it_says_there_are_no_results(self):
        at = _fresh_app()
        assert not at.exception, [str(e.value) for e in at.exception]
        assert any(
            text.startswith("**No results yet**")
            for text in _texts(at, "markdown")
        )
        assert not set(_texts(at, "subheader")) & set(_RESULT_SECTIONS)

    def test_a_run_shows_each_section_in_order(self):
        at = _fresh_app()
        _click(at, _RUN_BUTTON)
        at.run()
        assert not at.exception, [str(e.value) for e in at.exception]
        shown = [s for s in _texts(at, "subheader") if s in _RESULT_SECTIONS]
        assert shown == _RESULT_SECTIONS
        assert not any(
            text.startswith("**No results yet**")
            for text in _texts(at, "markdown")
        )

    def test_an_analytical_run_says_why_there_is_no_fe_section(self):
        at = _fresh_app()
        _click(at, _RUN_BUTTON)
        at.run()
        assert "FE solution" not in _texts(at, "subheader")
        assert any(
            text.startswith("FE outputs are hidden")
            for text in _texts(at, "info")
        )

    def test_the_card_reports_the_strength_loss_from_the_results(
        self, app_module
    ):
        at = _fresh_app()
        _click(at, _RUN_BUTTON)
        at.run()
        card = app_module._before_after(
            at.session_state["results"],
            dict(at.session_state["cfg_payload"]),
        )
        loss = abs(card["strength_loss_pct"])
        assert 0.0 < loss < 100.0
        assert any(
            text.startswith(f"This wrinkle costs you **{loss:.0f} %** ")
            for text in _texts(at, "caption")
        )
        assert (
            f"Strength · **{card['pristine_strength_MPa']:,.0f} MPa**"
            in _texts(at, "markdown")
        )

    def test_changing_an_input_marks_the_results_as_stale(self):
        at = _fresh_app()
        _click(at, _RUN_BUTTON)
        at.run()
        assert not any(
            "Inputs have changed since this run" in text
            for text in _texts(at, "warning")
        )
        for number in at.number_input:
            if number.key == "sb_amplitude":
                number.set_value(float(number.value) * 0.5)
        at.run()
        assert not at.exception, [str(e.value) for e in at.exception]
        assert any(
            "Inputs have changed since this run" in text
            for text in _texts(at, "warning")
        )


# ----------------------------------------------------------------------
# 3. The page script only calls the entry points
# ----------------------------------------------------------------------

def _is_bare_call(statements: list[ast.stmt], name: str) -> bool:
    if len(statements) != 1 or not isinstance(statements[0], ast.Expr):
        return False
    call = statements[0].value
    return (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == name
    )


def test_the_analyze_tab_hands_results_to_one_function():
    """Code under ``with tab_analyze:`` can only be reached by a full app
    run.  The results display stays behind ``_render_results``; new result
    sections belong in a function it calls."""
    tree = ast.parse(Path(_app_path()).read_text())
    (tab,) = [
        node for node in tree.body
        if isinstance(node, ast.With)
        and any(
            isinstance(item.context_expr, ast.Name)
            and item.context_expr.id == "tab_analyze"
            for item in node.items
        )
    ]
    (branch,) = [
        node for node in tab.body
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "'results' not in st.session_state"
    ]
    assert _is_bare_call(branch.body, "_render_no_results")
    assert _is_bare_call(branch.orelse, "_render_results")
