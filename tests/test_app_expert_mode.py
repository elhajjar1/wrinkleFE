"""Switching Expert mode off hides settings, it does not reset them (#603).

The simplified sidebar used to put the defaults in place of an envelope
width, a morphology, a ply thickness, a cure temperature and a custom
material, without a word, and the entries were gone when Expert mode came
back.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

pytest.importorskip("streamlit", reason="Streamlit not installed.")

import app as app_module  # noqa: E402

pytestmark = pytest.mark.viz

_IN_USE = "Set in Expert mode and still in use"


def _run(at):
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def _expert_app():
    """The app in Expert mode, on the analytical path."""
    from streamlit.testing.v1 import AppTest

    at = _run(AppTest.from_file(str(_REPO_ROOT / "app.py"), default_timeout=90))
    _switch(at, True)
    at.checkbox(key="sb_analytical_only").set_value(True)
    return _run(at)


def _switch(at, on: bool) -> None:
    at.toggle(key="expert_mode").set_value(on)
    _run(at)


def _click(at, label: str) -> None:
    next(b for b in at.button if b.label == label).click()
    _run(at)


def _in_use(at) -> str:
    return " ".join(i.value for i in at.info if _IN_USE in i.value)


def test_the_settings_stay_in_use_and_are_listed():
    at = _expert_app()
    at.number_input(key="sb_width").set_value(30.0)
    at.selectbox(key="sb_morphology").set_value("concave")
    at.number_input(key="sb_ply_thickness").set_value(0.25)
    at.number_input(key="sb_delta_T").set_value(-155.0)
    _run(at)
    _click(at, "Run analysis")
    payload = at.session_state["cfg_payload"]
    assert _in_use(at) == ""

    _switch(at, False)
    shown = _in_use(at)
    for text in ("envelope width 30 mm", "morphology concave",
                 "ply thickness 0.25 mm", "ΔT from cure -155 °C"):
        assert text in shown
    assert "decay floor" not in shown  # concave has none
    assert not any("Inputs have changed" in w.value for w in at.warning)
    _click(at, "Run analysis")
    assert at.session_state["cfg_payload"] == payload

    _switch(at, True)
    assert at.number_input(key="sb_width").value == 30.0
    assert at.selectbox(key="sb_morphology").value == "concave"
    assert at.number_input(key="sb_ply_thickness").value == 0.25
    assert at.number_input(key="sb_delta_T").value == -155.0


def test_a_custom_material_stays():
    at = _expert_app()
    at.selectbox(key="sb_material").set_value(app_module.CUSTOM_MATERIAL_LABEL)
    _run(at)
    at.number_input(key="custom_Xc").set_value(600.0)
    at.text_input(key="sb_custom_name").set_value("MyTape")
    _run(at)
    _switch(at, False)
    assert "material MyTape" in _in_use(at)
    _click(at, "Run analysis")
    material = dict(dict(at.session_state["cfg_payload"])["material_tuple"])
    assert material["Xc"] == 600.0
    assert material["name"] == "MyTape"
    _switch(at, True)
    assert at.number_input(key="custom_Xc").value == 600.0


def test_the_fe_settings_wait_for_expert_mode():
    """The quick estimate runs no FE solve, so they are not in use, and a
    plain rerun in between does not lose them."""
    at = _expert_app()
    at.checkbox(key="sb_analytical_only").set_value(False)
    _run(at)
    at.number_input(key="sb_nx").set_value(12)
    at.selectbox(key="sb_transverse_mode").set_value("elliptical")
    _run(at)
    _switch(at, False)
    assert _in_use(at) == ""
    _run(at)
    _switch(at, True)
    assert at.number_input(key="sb_nx").value == 12
    assert at.selectbox(key="sb_transverse_mode").value == "elliptical"
    assert at.checkbox(key="sb_analytical_only").value is False


def test_reset_clears_the_hidden_settings():
    at = _expert_app()
    at.number_input(key="sb_width").set_value(30.0)
    _run(at)
    _switch(at, False)
    assert "envelope width" in _in_use(at)
    _click(at, "↻ Reset to defaults")
    assert _in_use(at) == ""
    _click(at, "Run analysis")
    assert dict(at.session_state["cfg_payload"])["width"] == (
        app_module.DEFAULT_WIDTH)


def test_the_list_of_widgets_the_simple_sidebar_draws_is_right():
    """A widget missing from it would be written to while it is drawn; one
    listed by mistake would lose its value when it is hidden."""
    from streamlit.testing.v1 import AppTest

    at = _run(AppTest.from_file(str(_REPO_ROOT / "app.py"), default_timeout=90))
    kinds = ("toggle", "selectbox", "text_area", "text_input", "checkbox",
             "number_input", "radio", "slider", "multiselect")
    drawn = {w.key for kind in kinds for w in at.get(kind) if w.key}
    assert drawn & set(app_module.DEFAULTS) == set(
        app_module._DRAWN_WITHOUT_EXPERT)
    assert set(app_module._USED_WITHOUT_EXPERT) <= (
        set(app_module.DEFAULTS) - app_module._DRAWN_WITHOUT_EXPERT)
