"""What the NCR summary and the app say about the inputs of an analysis,
and about results that cannot be used as they are (issues #586, #600, #601
and #604)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from dataclasses import fields, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis, WrinkleSpec
from wrinklefe.core.laminate import LoadState
from wrinklefe.core.material import MaterialLibrary
from wrinklefe.core.morphology import graded_floor_warning
from wrinklefe.io._analysis_inputs import _LABELS, _STATED, describe_inputs
from wrinklefe.io.export import (
    CRITICAL_LIMIT_SCOPE,
    LOAD_CASE_SCOPE,
    build_analysis_summary,
    export_summary,
    recommend_disposition,
    render_summary_markdown,
    render_summary_pdf,
)

_ROOT = Path(__file__).resolve().parent.parent
QI = [0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]


def _summary(**kwargs) -> dict:
    return build_analysis_summary(
        defect={"amplitude_mm": 0.2, "loading": "compression", "layup": QI},
        engineering={"analytical_knockdown": 0.6, "damage_index": 0.2,
                     **kwargs.pop("engineering", {})},
        **kwargs)


def _settings(config, *, finite_elements=False) -> dict[str, str]:
    block = describe_inputs(config, finite_elements=finite_elements)
    json.dumps(block)
    return {item["name"]: item["value"] for item in block["settings"]}


# --- #600: the settings -----------------------------------------------

def test_every_configuration_field_is_stated_or_labelled():
    names = {f.name for f in fields(AnalysisConfig)}
    assert names == set(_LABELS) | _STATED
    assert not set(_LABELS) & _STATED


@pytest.mark.parametrize("morphology", ["stack", "graded", "uniform"])
def test_a_default_run_lists_no_setting(morphology):
    config = AnalysisConfig(
        angles=QI, amplitude=0.2, wavelength=20.0, morphology=morphology)
    assert _settings(config) == {"analytical_only": "closed form only"}


def test_a_tool_flat_run_lists_no_derived_setting():
    config = AnalysisConfig(morphology="tool_flat", amplitude=0.1)
    assert _settings(config) == {"analytical_only": "closed form only"}


def test_the_two_runs_of_the_issue_differ():
    base = AnalysisConfig(angles=QI, morphology="graded", amplitude=0.2, nx=12)
    other = replace(base, decay_floor=1.0, delta_T=-155.0)
    first, second = (_settings(c, finite_elements=True) for c in (base, other))
    assert first == {
        "analytical_only": "closed form and finite elements",
        "applied_strain": "-1 %", "mesh": "12 × 4 × 1"}
    assert second == {**first, "decay_floor": "1", "delta_T": "-155 °C"}


def test_a_setting_that_does_nothing_is_left_out():
    config = AnalysisConfig(
        angles=QI, amplitude=0.1, decay_floor=0.5,  # not a graded wrinkle
        amplitude_profile_decay_length=5.0, czm_GIc=0.3,
        progressive_n_increments=9)
    assert set(_settings(config)) == {"analytical_only"}


def test_other_settings_in_use_are_listed():
    config = AnalysisConfig(
        angles=QI, amplitude=0.1, amplitude_profile="gaussian",
        amplitude_profile_decay_length=5.0, enable_czm=True, czm_GIc=0.3,
        domain_length=60.0, load_state=None)
    found = _settings(config, finite_elements=True)
    assert found["amplitude_profile"] == "gaussian"
    assert found["amplitude_profile_decay_length"] == "5 mm"
    assert found["enable_czm"] == "on"
    assert found["czm_GIc"] == "0.3 N/mm"
    assert found["domain_length"] == "60 mm"


def test_a_load_state_and_a_wrinkle_list_are_written_out():
    config = AnalysisConfig(
        angles=QI, morphology="graded", load_state=LoadState(Nx=-500.0),
        wrinkles=[WrinkleSpec(amplitude=0.1, wavelength=16.0, width=12.0,
                              ply_interface=k) for k in (1, 5)])
    found = _settings(config, finite_elements=True)
    assert "Nx -500" in found["load_state"]
    assert "applied_strain" not in found
    assert found["wrinkles"].count("amplitude 0.1") == 2
    assert "ply_interface 5" in found["wrinkles"]


def test_the_properties_of_a_material_that_is_not_a_library_one():
    preset = MaterialLibrary().get("IM7_8552")
    assert "material" not in _settings(AnalysisConfig(material=preset))
    edited = _settings(AnalysisConfig(material=replace(preset, Xc=600.0)))
    assert "Xc 600" in edited["material"]


def test_the_summary_prints_them_and_keeps_the_configuration():
    config = AnalysisConfig(angles=QI, morphology="graded", decay_floor=0.5)
    summary = json.loads(json.dumps(_summary(config=config)))
    assert AnalysisConfig.from_dict(
        summary["analysis_inputs"]["config"]).decay_floor == 0.5
    text = render_summary_markdown(summary)
    assert "- Decay floor (amplitude kept at the surfaces): 0.5" in text
    assert "- Every other setting in use: the default" in text


def test_a_summary_without_a_configuration_has_no_such_list():
    summary = _summary()
    assert summary["analysis_inputs"] is None
    assert "Analysis settings" not in render_summary_markdown(summary)
    del summary["analysis_inputs"]  # one written by an earlier version
    del summary["engineering_analysis"]["warnings"]
    assert "Analytical knockdown" in render_summary_markdown(summary)


def test_the_warnings_come_before_the_numbers():
    text = render_summary_markdown(_summary(
        warnings=["Mesh too coarse for this wrinkle: use nx >= 33."]))
    warning = text.index("> **Mesh too coarse for this wrinkle:** use nx")
    assert warning < text.index("- Analytical knockdown")


# --- #601: a graded wave through the whole thickness ------------------

def test_the_graded_warning():
    assert "uniform" in graded_floor_warning("graded", 1.0, "compression")
    assert graded_floor_warning("graded", 0.5, "compression") is None
    assert graded_floor_warning("graded", 1.0, "tension") is None
    assert graded_floor_warning("uniform", 1.0, "compression") is None
    result = WrinkleAnalysis(AnalysisConfig(
        morphology="graded", decay_floor=1.0)).run(analytical_only=True)
    assert result.validity_warnings() == [
        "Graded wrinkle through the whole thickness: "
        + result.graded_warning()]
    assert "WARNING (graded wrinkle)" in result.summary()


# --- #604: an undefined strength retention ----------------------------

@pytest.fixture(scope="module")
def cured_out():
    return WrinkleAnalysis(AnalysisConfig(
        angles=QI, amplitude=0.2, nx=12, ny=2, delta_T=-600.0)).run()


def test_an_undefined_retention_is_explained(cured_out):
    (why,) = cured_out.retention_warnings()
    assert "-600" in why and "undefined, not zero" in why
    titles = [w.split(":")[0] for w in cured_out.validity_warnings()]
    assert titles == [
        "Mesh too coarse for this wrinkle", "Strength retention undefined"]
    text = cured_out.summary()
    assert "larc05 undefined" in text
    assert "WARNING (mesh too coarse)" in text


def test_the_summary_does_not_call_it_zero(cured_out):
    fe = {"retention_factors": cured_out.retention_factors,
          "retention_degenerate": ["larc05"]}
    summary = _summary(engineering={"fe": fe})
    block = summary["engineering_analysis"]["finite_element"]
    assert block["min_strength_retention"] is None
    assert "- Min strength retention: undefined, not zero" in (
        render_summary_markdown(summary))

    fe["retention_factors"] = {"larc05": 0.0, "tau13": 0.8}
    summary = _summary(engineering={"fe": fe})
    assert "- Min strength retention: 0.8 (undefined for larc05)" in (
        render_summary_markdown(summary))


# --- #586: what somebody typed ----------------------------------------

NOTE = "Rework quote $450, scrap cost $1200. Allowable margin 2**3 percent."


def _pdf_text(monkeypatch, summary) -> str:
    """The text drawn on the pages, in order."""
    from matplotlib.figure import Figure

    drawn = []
    original = Figure.text

    def text(self, x, y, s, *args, **kwargs):
        artist = original(self, x, y, s, *args, **kwargs)
        assert artist.get_parse_math() is False
        drawn.append(s)
        return artist

    monkeypatch.setattr(Figure, "text", text)
    assert render_summary_pdf(summary).startswith(b"%PDF")
    return re.sub(r"\s+", " ", " ".join(drawn))


def test_the_pdf_keeps_typed_text(monkeypatch):
    summary = _summary(
        notes=NOTE + "\n# 3 plies\n\n- _see_ drawing",
        reference="NCR__7 **A**", prepared_by="_R. Stress_")
    text = _pdf_text(monkeypatch, summary)
    for typed in (NOTE, "# 3 plies", "- _see_ drawing",
                  "Reference: NCR__7 **A**", "Prepared by: _R. Stress_"):
        assert typed in text, typed
    # Its own markers are still formatting.
    assert "**Severity" not in text and "Severity:" in text


# --- the load cases a summary speaks for -------------------------------

def test_every_summary_names_the_load_cases_it_covers(monkeypatch, tmp_path):
    summary = _summary()
    path = tmp_path / "ncr.json"
    export_summary(summary, path, fmt="json")
    assert json.loads(path.read_text())["load_case_scope"] == LOAD_CASE_SCOPE
    text = render_summary_markdown(summary)
    assert text.count(LOAD_CASE_SCOPE) == 1
    # With the disposition, ahead of the severity it qualifies.
    assert (text.index("## 5. Recommended disposition")
            < text.index(LOAD_CASE_SCOPE) < text.index("**Severity:**"))
    assert LOAD_CASE_SCOPE in _pdf_text(monkeypatch, summary)


def test_the_scope_names_what_is_not_assessed():
    for words in ("in-plane compression or tension", "short-beam", "bending",
                  "porosity", "does not clear a wrinkle"):
        assert words in LOAD_CASE_SCOPE, words


def test_a_summary_from_before_the_scope_still_renders(monkeypatch):
    summary = _summary()
    del summary["load_case_scope"]
    assert LOAD_CASE_SCOPE in render_summary_markdown(summary)
    assert LOAD_CASE_SCOPE in _pdf_text(monkeypatch, summary)


def test_an_acceptance_limit_is_for_the_analysed_load_only():
    summary = _summary(critical_limit={"parameter": "amplitude"})
    assert CRITICAL_LIMIT_SCOPE in summary["critical_limit"]["note"]
    assert CRITICAL_LIMIT_SCOPE in render_summary_markdown(summary)


def test_the_rationale_compares_only_the_loads_covered():
    rationale = recommend_disposition(0.8, 0.1, loading="compression")[
        "rationale"]
    assert "of the in-plane loads this tool covers" in rationale
    assert "least tolerant" not in rationale


@pytest.mark.skipif(shutil.which("pdftotext") is None, reason="no pdftotext")
def test_the_note_reads_back_from_the_file(tmp_path):
    path = tmp_path / "ncr.pdf"
    path.write_bytes(render_summary_pdf(_summary(notes=NOTE)))
    text = subprocess.run(
        ["pdftotext", str(path), "-"], capture_output=True, text=True,
        check=True).stdout
    assert NOTE in re.sub(r"\s+", " ", text)


# --- the app ----------------------------------------------------------

def _app(**state):
    pytest.importorskip("streamlit", reason="Streamlit not installed.")
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(_ROOT / "app.py"), default_timeout=120)
    at.session_state["expert_mode"] = True
    for key, value in state.items():
        at.session_state[key] = value
    return at.run()


def _click(at, label):
    next(b for b in at.button if b.label == label).click()
    at.run()
    assert not at.exception
    return at


def _metric(at, label):
    return next(m.value for m in at.metric if m.label.startswith(label))


@pytest.mark.viz
def test_the_app_warns_of_a_graded_wave_and_puts_it_in_the_summary():
    at = _app(sb_morphology="graded", sb_decay_floor=1.0,
              sb_analytical_only=True)
    assert any("averaged over the wrinkle" in w.value for w in at.warning)
    _click(at, "Run analysis")
    assert any(w.value.startswith("**Graded wrinkle through the whole")
               for w in at.warning)
    next(t for t in at.text_area if t.label.startswith("Engineering notes")
         ).set_value(NOTE)
    _click(at, "Generate analysis summary")
    preview = next(m.value for m in at.markdown
                   if "Wrinkle Analysis Validation Summary" in m.value)
    assert "> **Graded wrinkle through the whole thickness:**" in preview
    assert "Decay floor (amplitude kept at the surfaces): 1" in preview
    # Escaped, or the preview typesets it as mathematics.
    assert r"\$450, scrap cost \$1200" in preview


@pytest.mark.viz
def test_the_app_does_not_show_an_undefined_retention_as_zero():
    at = _app(sb_layup="[0/45/-45/90]s", sb_amplitude=0.2, sb_nx=12, sb_ny=4,
              sb_delta_T=-600.0, sb_analytical_only=False)
    _click(at, "Run analysis")
    assert _metric(at, "Strength retention") == "undefined"
    assert any(w.value.startswith("**Strength retention undefined:**")
               for w in at.warning)
    _click(at, "Generate analysis summary")
    preview = next(m.value for m in at.markdown
                   if "Wrinkle Analysis Validation Summary" in m.value)
    assert "Min strength retention: undefined, not zero" in preview
    assert "> **Mesh too coarse for this wrinkle:**" in preview
    assert "stress-free state: -600 °C" in preview


@pytest.mark.viz
def test_the_app_refuses_an_fe_run_with_no_load():
    at = _app(sb_layup="[0/45/-45/90]s", sb_amplitude=0.2,
              sb_strain_mag_pct=0.0, sb_analytical_only=False)
    _click(at, "Run analysis")
    assert any("applied strain is 0 %" in e.value for e in at.error)
    assert not any(m.label.startswith("Strength retention") for m in at.metric)


def test_the_retention_table_and_csv_leave_an_undefined_one_empty():
    pytest.importorskip("streamlit", reason="Streamlit not installed.")
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    import app

    csv_text = app._retention_csv({
        "retention_factors": {"larc05": 0.0, "tau13": 0.8},
        "retention_degenerate": ["larc05"]})
    rows = [line.split(",")[:2] for line in csv_text.split()[1:]]
    assert rows == [["larc05", ""], ["tau13", "0.8"]]
    assert np.isclose(float(rows[1][1]), 0.8)
