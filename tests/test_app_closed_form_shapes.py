"""The rod, dent, hump and strip shapes in the app."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

pytest.importorskip("streamlit", reason="Streamlit not installed.")

import app as app_module  # noqa: E402
from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis  # noqa: E402
from wrinklefe.core.layup import parse_layup  # noqa: E402
from wrinklefe.core.material import MaterialLibrary  # noqa: E402
from wrinklefe.core.morphology import CLOSED_FORM_SHAPES  # noqa: E402

pytestmark = pytest.mark.viz

_SHAPES = {
    "rod": {"decay_floor": 0.25},
    "dent": {"wrinkled_face": "bottom"},
    "hump": {},
    "strip": {"loading": "tension", "strip_plies_above": 6,
              "decay_floor": 0.8},
}


def _config(shape: str, **overrides) -> AnalysisConfig:
    settings: dict = {
        "morphology": shape, "amplitude": 0.38, "wavelength": 11.0,
        "angles": parse_layup("[45/0/-45/90/45/0/-45/0/45/0]s"),
        "ply_thickness": 0.19,
        "material": MaterialLibrary().get("T800_WANG2021"),
        "analytical_only": True, **_SHAPES[shape],
    }
    settings.update(overrides)
    return AnalysisConfig(**settings)


def _open(config: AnalysisConfig):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(_REPO_ROOT / "app.py"), default_timeout=90)
    at.session_state["_pending_config"] = config
    return _run(at)


def _run(at):
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def _click(at, label: str):
    next(b for b in at.button if b.label == label).click()
    return _run(at)


def _captions(at) -> str:
    return " ".join(c.value for c in at.caption)


@pytest.mark.parametrize("shape", CLOSED_FORM_SHAPES)
def test_a_shape_is_loaded_shown_and_run(shape):
    """Loaded from a file, every setting reaches the sidebar and the run,
    and the result is the library's. *Analytical only* is left off, as it
    is by default: there is no FE model to run."""
    config = _config(shape, analytical_only=False)
    at = _open(config)
    # Nothing is reported as not taken over from the file.
    assert not [w.value for w in at.warning]
    assert not [e.value for e in at.error]
    assert "No cross-section is drawn" in " ".join(i.value for i in at.info)
    assert f"{config.envelope_width:g} mm" in _captions(at)
    assert not [w for w in at.number_input if w.key == "sb_width"]
    assert at.number_input(key="sb_nx").disabled

    _click(at, "Run analysis")
    payload = dict(at.session_state["cfg_payload"])
    assert payload["analytical_only"] is True
    assert payload["width"] == config.envelope_width
    results = at.session_state["results"]
    expected = WrinkleAnalysis(config).run(analytical_only=True)
    assert results["analytical_knockdown"] == pytest.approx(
        expected.analytical_knockdown, rel=1e-12)
    assert results["governing_bound"] == expected.governing_bound
    assert results["fe"] is None
    assert "This shape has no FE model" in _captions(at)
    # Nothing tells the user to switch on what does not exist.
    said = _captions(at) + " ".join(i.value for i in at.info)
    assert "Expert mode" not in said
    assert "Analytical only" not in said


def test_the_dent_shows_the_bound_that_governs():
    at = _click(_open(_config("dent")), "Run analysis")
    assert at.session_state["results"]["analytical_knockdown"] == (
        pytest.approx(0.675))
    assert "the bending bound governs" in _captions(at)
    assert any("26 measured cases" in w.value for w in at.warning)


def test_no_eccentricity_is_shown_for_a_strip():
    """It is not computed, and 0.000 would read as a result."""
    at = _click(_open(_config("strip")), "Run analysis")
    results = at.session_state["results"]
    assert results["load_path_eccentricity_ratio"] is None
    assert "Load-path eccentricity" not in _captions(at)
    _, engineering = app_module._summary_inputs(
        dict(at.session_state["cfg_payload"]), results)
    assert engineering["load_path_eccentricity_ratio"] is None
    at = _click(_open(_config("dent")), "Run analysis")
    assert "Load-path eccentricity" in _captions(at)


def test_the_modulus_caption_states_its_limit():
    at = _click(_open(_config("hump")), "Run analysis")
    assert "does not count the changed thickness" in _captions(at)
    at.selectbox(key="sb_morphology").set_value("uniform")
    at.checkbox(key="sb_analytical_only").set_value(True)
    _run(at)
    _click(at, "Run analysis")
    assert "**stiffness** knockdown" in _captions(at)
    assert "does not count the changed thickness" not in _captions(at)


def test_a_strip_in_compression_is_named_and_refused():
    at = _open(_config("strip"))
    at.radio(key="sb_loading").set_value("compression")
    _run(at)
    assert any("tension knockdown only" in w.value for w in at.warning)
    _click(at, "Run analysis")
    assert any("tension knockdown only" in e.value for e in at.error)


@pytest.mark.parametrize("czm, transverse", [
    (True, "uniform"), (False, "gaussian_decay"), (True, "gaussian_decay"),
])
def test_features_of_the_fe_model_do_not_travel_with_a_shape(czm, transverse):
    """Nor does the page say that they start an FE solve."""
    at = _open(_config("dent"))
    at.checkbox(key="sb_enable_czm").set_value(czm)
    at.selectbox(key="sb_transverse_mode").set_value(transverse)
    _run(at)
    said = _captions(at) + " ".join(w.value for w in at.warning)
    assert "No FE solve is run for it" in said
    for wrong in ("forces the full FE path", "switches the search to",
                  "full FE path", "cannot combine", "FE solve on"):
        assert wrong not in said, wrong
    _click(at, "Run analysis")
    payload = dict(at.session_state["cfg_payload"])
    assert payload["analytical_only"] is True
    assert not {"enable_czm", "transverse_mode"} & set(payload)
    assert at.session_state["results"]["analytical_knockdown"] == (
        pytest.approx(0.675))


def test_the_transverse_mode_still_forces_the_fe_path_of_a_wave():
    at = _open(_config("dent"))
    at.selectbox(key="sb_morphology").set_value("uniform")
    at.selectbox(key="sb_transverse_mode").set_value("gaussian_decay")
    _run(at)
    said = _captions(at) + " ".join(w.value for w in at.warning)
    assert "forces the full FE path" in said
    assert "runs on the **full FE path**" in said


def test_the_settings_of_the_other_morphologies_are_kept():
    """The envelope box is not drawn for a dent, and keeps its value."""
    at = _open(_config("dent", width=30.0))
    at.selectbox(key="sb_morphology").set_value("uniform")
    _run(at)
    assert at.number_input(key="sb_width").value == 30.0
    at.selectbox(key="sb_morphology").set_value("dent")
    _run(at)
    assert at.selectbox(key="sb_wrinkled_face").value == "bottom"


def test_the_acceptable_limit_of_a_dent():
    at = _open(_config("dent"))
    _click(at, "Find acceptable limit")
    result = at.session_state["goalseek_result"]
    assert result.status == "converged"
    assert result.analytical_only
    # (1 - d)^2 / (1 + 2 d) = 0.85 at a depth of d = 0.0410 of 3.8 mm.
    assert result.critical_value == pytest.approx(0.0410 * 3.8, rel=2e-3)


def test_the_quick_estimate_names_the_shape():
    at = _open(_config("rod", wrinkled_face="bottom"))
    at.toggle(key="expert_mode").set_value(False)
    _run(at)
    shown = " ".join(i.value for i in at.info if "still in use" in i.value)
    for text in ("morphology rod", "decay floor 0.25", "wrinkled face bottom"):
        assert text in shown
    assert "envelope width" not in shown
    _click(at, "Run analysis")
    assert at.session_state["results"]["analytical_knockdown"] == (
        pytest.approx(WrinkleAnalysis(_config(
            "rod", wrinkled_face="bottom")).run().analytical_knockdown))


def test_the_comparison_keeps_the_morphologies_of_one_geometry():
    """Their amplitude is a half height; that of a bump is a full one."""
    assert not set(app_module.COMPARABLE_MORPHOLOGIES) & set(
        CLOSED_FORM_SHAPES)
    assert set(app_module.MORPHOLOGIES) == (
        set(app_module.COMPARABLE_MORPHOLOGIES) | set(CLOSED_FORM_SHAPES))
    at = _open(_config("dent"))
    assert at.multiselect(key="sb_compare_morphologies").options == (
        app_module.COMPARABLE_MORPHOLOGIES)


@pytest.mark.parametrize("expert", [True, False])
def test_a_comparison_does_not_reuse_the_sizes_of_a_bump(expert):
    """The sidebar's amplitude is the full height of the rod. Read as the
    half height of a wave it would describe a wrinkle twice as high."""
    at = _open(_config("rod"))
    at.toggle(key="expert_mode").set_value(expert)
    _run(at)
    assert "Not available for a *rod*" in _captions(at)
    _click(at, "Compare morphologies")
    assert any("do not mean the same" in e.value for e in at.error)
    assert "morph_comparison" not in at.session_state
    # With a wave in the sidebar it runs.
    if expert:
        at.selectbox(key="sb_morphology").set_value("uniform")
        at.checkbox(key="sb_analytical_only").set_value(True)
        _run(at)
        assert "Not available" not in _captions(at)
        _click(at, "Compare morphologies")
        assert set(at.session_state["morph_comparison"]) == {
            "stack", "convex", "concave"}


@pytest.mark.parametrize("shape", CLOSED_FORM_SHAPES)
def test_each_shape_has_its_own_sketch(shape):
    def sketch(name, **kw):
        return app_module._morphology_schematic(
            name, amplitude=0.5, wavelength=10.0, width=5.0, **kw)

    drawn = sketch(shape)
    assert drawn != sketch(shape, wrinkled_face="bottom")
    others = [sketch(name) for name in CLOSED_FORM_SHAPES if name != shape]
    assert drawn not in others


def test_the_summary_document_carries_the_shape():
    at = _click(_open(_config("rod")), "Run analysis")
    cfg = dict(at.session_state["cfg_payload"])
    defect, _ = app_module._summary_inputs(cfg, at.session_state["results"])
    assert defect["morphology"] == "rod"
    # The envelope that was used, not the hidden 12 mm default.
    assert defect["width_mm"] == 5.5
