"""The Analyze tab (issue #510).

The tab was 800 lines inline under ``with tab_analyze:``.  The live preview
is now ``_render_preview`` and one run's results are ``_render_results``;
the preview's figures and the numbers on the *Before / after* card come
from plain functions.  This module covers:

1. Those functions: ``_before_after``, ``_graded_amplitude_fractions`` and
   the three figure builders.
2. ``AppTest`` runs on the analytical path that pin what the tab shows
   before a run, after one, and once an input has changed since.
3. That the page script only calls the entry points.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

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
_CFG = {
    "material_tuple": (("name", "IM7/8552"), ("E1", 171420.0)),
    # Unidirectional, so the laminate's modulus is the ply's.
    "angles_tuple": (0.0,) * 8, "ply_thickness": 0.183,
}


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

    @pytest.mark.parametrize("stiffness_loss, text", [
        (1.2, "and **1.2 %** of stiffness."),
        (0.0, "and **0.0 %** of stiffness."),
        # Not a gain anybody can see.
        (-0.04, "and **0.0 %** of stiffness."),
        (-0.1, "and adds **0.1 %** to the stiffness."),
    ])
    def test_a_gain_is_not_a_cost(self, app_module, stiffness_loss, text):
        """Issue #608: a stiffness 0.1 % up read "costs you 0.1 %"."""
        sentence = app_module._wrinkle_cost(39.4, stiffness_loss)
        assert sentence.startswith(
            f"This wrinkle costs you **39 %** of strength {text}")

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


class TestGradedAmplitudeFractions:
    def test_full_at_the_mid_plane_and_the_floor_at_the_surfaces(
        self, app_module
    ):
        np.testing.assert_allclose(
            app_module._graded_amplitude_fractions(5, 0.2),
            [0.2, 0.6, 1.0, 0.6, 0.2],
        )

    def test_an_even_stack_has_no_ply_on_the_mid_plane(self, app_module):
        np.testing.assert_allclose(
            app_module._graded_amplitude_fractions(4, 0.1),
            [0.1, 0.7, 0.7, 0.1],
        )

    def test_a_floor_of_one_is_the_uniform_morphology(self, app_module):
        np.testing.assert_allclose(
            app_module._graded_amplitude_fractions(6, 1.0), np.ones(6)
        )

    def test_a_floor_of_zero_leaves_the_surfaces_flat(self, app_module):
        fractions = app_module._graded_amplitude_fractions(7, 0.0)
        assert fractions[0] == fractions[-1] == 0.0
        assert fractions[3] == 1.0

    def test_a_single_ply_carries_the_full_amplitude(self, app_module):
        np.testing.assert_allclose(
            app_module._graded_amplitude_fractions(1, 0.3), [1.0]
        )

    def test_an_empty_stack_gives_no_fractions(self, app_module):
        assert app_module._graded_amplitude_fractions(0, 0.3).shape == (0,)


@pytest.fixture
def close_figures():
    yield
    plt.close("all")


@pytest.mark.usefixtures("close_figures")
class TestPreviewFigures:
    def test_graded_figure_draws_the_fractions_top_ply_first(self, app_module):
        fig = app_module._graded_amplitude_figure(5, 0.2)
        (ax,) = fig.axes
        np.testing.assert_allclose(
            [bar.get_width() for bar in ax.patches],
            [0.2, 0.6, 1.0, 0.6, 0.2],
        )
        assert ax.yaxis_inverted()
        assert ax.get_xlabel() == "Amplitude fraction"

    def test_layup_figure_has_one_labelled_band_per_ply(self, app_module):
        fig = app_module._layup_stack_figure([0.0, 45.0, -45.0, 90.0])
        (ax,) = fig.axes
        assert len(ax.patches) == 4
        assert [t.get_text() for t in ax.texts] == [
            "+0°", "+45°", "-45°", "+90°"
        ]
        assert ax.yaxis_inverted()

    def test_layup_figure_colours_by_angle_modulo_180(self, app_module):
        """+45 and -135 are the same fibre direction; +45 and -45 are not."""
        fig = app_module._layup_stack_figure([45.0, -135.0, -45.0])
        (ax,) = fig.axes
        same, also_same, other = [bar.get_facecolor() for bar in ax.patches]
        assert same == also_same
        assert same != other

    def test_layup_figure_grows_with_the_stack(self, app_module):
        short = app_module._layup_stack_figure([0.0] * 4)
        tall = app_module._layup_stack_figure([0.0] * 48)
        assert tall.get_figheight() > short.get_figheight()

    def test_profile_figure_plots_height_over_angle(self, app_module):
        from wrinklefe.core.wrinkle import GaussianSinusoidal

        profile = GaussianSinusoidal(amplitude=0.4, wavelength=16.0, width=12.0)
        fig = app_module._midsurface_profile_figure(profile, 12.0)
        ax_z, ax_theta = fig.axes
        x, z = ax_z.lines[0].get_data()
        assert x[0] == pytest.approx(-36.0) and x[-1] == pytest.approx(36.0)
        assert np.max(z) == pytest.approx(0.4, rel=1e-3)
        theta = ax_theta.lines[0].get_ydata()
        theta_max = np.degrees(profile.max_angle())
        assert np.max(np.abs(theta)) == pytest.approx(theta_max, rel=1e-2)
        # The two dashed guides sit at plus and minus the peak angle.
        guides = sorted(line.get_ydata()[0] for line in ax_theta.lines[1:])
        assert guides == pytest.approx([-theta_max, theta_max])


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


class TestPreview:
    def test_the_preview_draws_the_section_and_the_profile(self):
        at = _fresh_app()
        assert not at.exception, [str(e.value) for e in at.exception]
        assert "Wrinkle & laminate preview" in [e.label for e in at.expander]
        subheaders = _texts(at, "subheader")
        assert "Through-thickness cross-section" in subheaders
        assert "Wrinkle mid-surface profile" in subheaders
        assert any("Numerical θ_max = " in c for c in _texts(at, "caption"))

    def test_a_layup_that_does_not_parse_is_reported_not_raised(self):
        at = _fresh_app()
        (layup,) = [f for f in at.text_area if f.key == "sb_layup"]
        layup.set_value("not a layup")
        at.run()
        assert not at.exception, [str(e.value) for e in at.exception]
        assert any(
            text.startswith("Could not parse layup: ")
            for text in _texts(at, "warning")
        )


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

    def test_the_page_promises_only_the_criterion_that_runs(self):
        """Issue #608: it listed four criteria; an FE run evaluates one."""
        from wrinklefe.failure.evaluator import FailureEvaluator

        evaluated = FailureEvaluator.default_criteria().criteria
        assert [c.name for c in evaluated] == ["larc05"]
        at = _fresh_app()
        at.toggle(key="expert_mode").set_value(True)
        at.run()
        page = " ".join(_texts(at, "markdown"))
        assert "LaRC05 criterion" in page
        assert not any(name in page for name in ("Tsai-Wu", "Hashin", "Puck"))
        help_text = at.checkbox(key="sb_analytical_only").help
        assert "LaRC05" in help_text and "multi-criterion" not in help_text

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
            f"0° ply strength · **{card['pristine_strength_MPa']:,.0f} MPa**"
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


def test_the_analyze_tab_builds_no_figure_in_the_page_script():
    """The preview is the first thing in the tab and is one call; no plot
    is assembled inline, where it could not be tested."""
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
    assert _is_bare_call(tab.body[:1], "_render_preview")
    assert not any(
        isinstance(node, ast.Name) and node.id == "plt"
        for node in ast.walk(tab)
    )
