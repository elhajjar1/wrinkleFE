"""AppTest coverage for issue #374 items 2: Reset clears rendered results,
and a prominent staleness banner appears when the live sidebar inputs no
longer match the configuration the displayed results were computed from.

These drive the real Streamlit script (analytical-only so the run is fast)
via ``AppTest`` and skip when Streamlit is not installed (it is under CI).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

pytest.importorskip("streamlit", reason="Streamlit not installed.")

import matplotlib  # noqa: E402

pytestmark = pytest.mark.viz

matplotlib.use("Agg")

_STALE_MARKER = "Inputs have changed since this run"


def _app_path() -> str:
    return str(_REPO_ROOT / "app.py")


def _click(at, label: str) -> None:
    for b in at.button:
        if b.label == label:
            b.click()
            return
    raise AssertionError(f"button {label!r} not found; have {[b.label for b in at.button]}")


def _seed_analytical_run(at) -> None:
    """Run the app once via the sidebar Run button. The default (non-expert)
    path is analytical-only, so the run is fast and needs no FE solve."""
    _click(at, "Run analysis")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert "results" in at.session_state


def test_run_then_change_input_shows_staleness_warning():
    """After a run, editing a sidebar value must surface the staleness
    banner over the (now previous-config) results."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(_app_path(), default_timeout=60)
    at.run()
    _seed_analytical_run(at)

    # Immediately after the run the live inputs match — no staleness banner.
    assert not any(_STALE_MARKER in w.value for w in at.warning), (
        "staleness banner shown when inputs are unchanged"
    )

    # Change a geometry input without re-running the analysis.
    at.number_input(key="sb_amplitude").set_value(0.55)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]

    assert "results" in at.session_state  # results still present…
    assert any(_STALE_MARKER in w.value for w in at.warning), (
        "expected the staleness banner after editing a sidebar input; "
        f"warnings were {[w.value for w in at.warning]}"
    )


def test_reset_clears_rendered_results():
    """Clicking Reset must drop the results so the Analyze tab returns to
    its empty 'No results yet' state instead of rendering the old run."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(_app_path(), default_timeout=60)
    at.run()
    _seed_analytical_run(at)

    _click(at, "↻ Reset to defaults")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]

    assert "results" not in at.session_state
    assert "cfg_payload" not in at.session_state
    markdown_blob = " ".join(m.value for m in at.markdown)
    assert "No results yet" in markdown_blob


# ----------------------------------------------------------------------
# Issue #606: inputs that make no payload, and the one-click demo
# ----------------------------------------------------------------------

def _fresh():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(_app_path(), default_timeout=60)
    at.run()
    return at


def test_a_layup_that_does_not_parse_marks_every_result_as_stale():
    """The page went on showing the old results with nothing to say so."""
    at = _fresh()
    for label in ("Run analysis", "Find acceptable limit",
                  "Compare morphologies"):
        _click(at, label)
        at.run()
    markers = [_STALE_MARKER, "Inputs have changed since this search",
               "Inputs have changed since this comparison"]
    shown = " ".join(w.value for w in at.warning)
    assert not any(marker in shown for marker in markers)
    assert not at.error

    at.text_area(key="sb_layup").set_value("[0/45")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    shown = " ".join(w.value for w in at.warning)
    assert all(marker in shown for marker in markers)
    # Said next to the box, not only in the collapsed preview.
    assert any("Could not parse layup" in e.value for e in at.error)


def test_the_demo_is_a_run_of_the_untouched_sidebar():
    """Its stored inputs lacked keys that a run has, so a fresh demo was
    out of date at once and a limit found after it was not attached to the
    NCR summary."""
    at = _fresh()
    _click(at, "▶ Try a demo analysis")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    demo = at.session_state["cfg_payload"]
    assert not any(_STALE_MARKER in w.value for w in at.warning)
    _click(at, "Run analysis")
    at.run()
    assert at.session_state["cfg_payload"] == demo


def test_the_demo_does_not_take_the_sidebars_inputs():
    import dataclasses

    import app as app_module

    untouched = app_module._sidebar
    moved = dataclasses.replace(
        untouched, material_dict={}, manufacturing_process="press",
        ply_thickness=0.25, layup_str="[0/45", amplitude=0.1, wavelength=9.0,
        width=5.0, morphology="graded", decay_floor=0.5,
        amplitude_profile="linear", amplitude_profile_decay_length=2.0,
        amplitude_profile_axis="y", transverse_mode="elliptical",
        transverse_span=9.0, transverse_width=2.0, transverse_threaded=True,
        enable_surface_pockets=True, surface_pocket_side="both",
        surface_transition_plies=5, loading="tension", applied_strain_pct=0.3,
        delta_T=-100.0, analytical_only=False, nx=8, ny=8, nz_per_ply=2,
        enable_czm=True)
    assert app_module._demo_payload(moved) == app_module._live_cfg_payload(
        untouched)
