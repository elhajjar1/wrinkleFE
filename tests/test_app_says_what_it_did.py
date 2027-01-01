"""The public app: loaded cases, shared links, and the usage log (1.5.1).

Each test failed on 1.5.0. A loaded case could lose settings without a
word, a short link could describe 60,000 plies, a link's error text was
rendered as Markdown, and an email was logged next to the analyses.
"""

from __future__ import annotations

import base64
import json
import sys
import zlib
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

pytest.importorskip("streamlit", reason="Streamlit not installed.")

import app as app_module  # noqa: E402
import usage_tracking  # noqa: E402
from wrinklefe.analysis import (  # noqa: E402
    AnalysisConfig,
    WrinkleAnalysis,
    WrinkleSpec,
)
from wrinklefe.core.laminate import LoadState  # noqa: E402
from wrinklefe.core.layup import MAX_PLIES, parse_layup  # noqa: E402
from wrinklefe.core.material import (  # noqa: E402
    MaterialLibrary,
    OrthotropicMaterial,
)
from wrinklefe.io.permalink import (  # noqa: E402
    PERMALINK_VERSION,
    PermalinkError,
    decode_config,
    encode_config,
)

pytestmark = pytest.mark.viz

QI8 = [0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]


def _open(config):
    """The app after *config* has been loaded into its sidebar."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(_REPO_ROOT / "app.py"), default_timeout=90)
    at.session_state["_pending_config"] = config
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def _pack(text: str) -> str:
    packed = zlib.compress(text.encode(), 9)
    return base64.urlsafe_b64encode(packed).decode().rstrip("=")


# ----------------------------------------------------------------------
# Loaded cases
# ----------------------------------------------------------------------

@pytest.mark.parametrize("config, named", [
    (AnalysisConfig(analytical_only=True, wrinkles=[
        WrinkleSpec(amplitude=0.2, wavelength=16.0, width=12.0,
                    ply_interface=11)]), "wrinkles: "),
    (AnalysisConfig(amplitude=6.0, wavelength=80.0, width=60.0,
                    analytical_only=True), "amplitude: 6.0 in the file, 5.0"),
    (AnalysisConfig(kink_band_quadratic_coeff=2.0, analytical_only=True),
     "kink_band_quadratic_coeff: 2.0"),
    (AnalysisConfig(load_state=LoadState(Nx=-300.0, Ny=20.0)),
     "load_state: "),
])
def test_a_setting_the_app_cannot_take_is_named(config, named):
    at = _open(config)
    assert any("not the case you opened" in e.value for e in at.error)
    assert named in " ".join(t.value for t in at.text)
    assert not any("Config loaded" in s.value for s in at.success)
    # It stays while the visitor works with the case, until a reset.
    at.run()
    assert any("not the case you opened" in e.value for e in at.error)


@pytest.mark.parametrize("config", [
    AnalysisConfig(analytical_only=True),
    AnalysisConfig(angles=QI8, morphology="graded", decay_floor=0.2,
                   loading="tension", analytical_only=True),
    AnalysisConfig(angles=[0.0] * 8, amplitude=0.12, wavelength=17.3,
                   width=11.0, delta_T=-150.0, nx=16),
    AnalysisConfig(angles=QI8, amplitude=0.1, enable_czm=True, nx=16),
    AnalysisConfig(morphology="tool_flat", amplitude=0.2),
    AnalysisConfig(material=MaterialLibrary().get("T300_914")
                   if "T300_914" in MaterialLibrary().list_names()
                   else None, analytical_only=True),
])
def test_a_case_the_app_can_take_raises_no_alarm(config):
    at = _open(config)
    assert "_config_not_loaded" not in at.session_state, (
        at.session_state["_config_not_loaded"])


def _renamed_material(name):
    fields = MaterialLibrary().get("IM7_8552").to_dict()
    return OrthotropicMaterial.from_dict({**fields, "name": name, "Xc": 900.0})


@pytest.mark.parametrize("config", [
    AnalysisConfig(material=_renamed_material("My (tape) #1 [v2]"),
                   analytical_only=True),
    AnalysisConfig(nx=12, ny=6, nz_per_ply=2, analytical_only=True),
    AnalysisConfig(amplitude_profile_decay_length=5.0,
                   amplitude_profile_axis="y", analytical_only=True),
    AnalysisConfig(decay_floor=0.3, analytical_only=True),
], ids=["material name", "mesh of an analytical run",
        "length of a constant profile", "decay floor of a stack"])
def test_a_difference_that_changes_no_result_raises_no_alarm(config):
    """Issue #607: "its results will differ", where they would not."""
    at = _open(config)
    assert not at.error, [t.value for t in at.text]
    ours = AnalysisConfig.from_dict(
        json.loads(at.session_state["_effective_config_json"]))
    assert ours.to_dict() != config.to_dict()
    assert (
        WrinkleAnalysis(ours).run().analytical_knockdown
        == WrinkleAnalysis(config).run().analytical_knockdown)


@pytest.mark.parametrize("loaded, effective, named", [
    # The same fields, where the run reads them.
    (AnalysisConfig(nx=12), AnalysisConfig(), "nx: 12"),
    (AnalysisConfig(nx=12, analytical_only=True), AnalysisConfig(), "nx: 12"),
    (AnalysisConfig(amplitude_profile="linear",
                    amplitude_profile_decay_length=5.0),
     AnalysisConfig(amplitude_profile="linear"),
     "amplitude_profile_decay_length: 5.0"),
    (AnalysisConfig(morphology="graded", decay_floor=0.3),
     AnalysisConfig(morphology="graded"), "decay_floor: 0.3"),
    (AnalysisConfig(material=_renamed_material("tape")),
     AnalysisConfig(), "material: some properties differ"),
])
def test_the_same_setting_is_named_where_it_counts(loaded, effective, named):
    assert named in " ".join(
        app_module._settings_not_loaded(loaded, effective))


def test_the_interface_properties_follow_the_material():
    state: dict = {}
    first = {"sb_czm_GIc": 0.28, "sb_czm_GIIc": 0.79}
    second = {"sb_czm_GIc": 0.10, "sb_czm_GIIc": 0.40}
    app_module._follow_material(state, first)
    assert "sb_czm_GIc" not in state  # the widget default applies
    state["sb_czm_GIc"] = 0.5
    app_module._follow_material(state, first)
    assert state["sb_czm_GIc"] == 0.5  # the user's edit survives a rerun
    app_module._follow_material(state, second)
    assert state["sb_czm_GIc"] == 0.10


# ----------------------------------------------------------------------
# Links and layups
# ----------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "[0_300/90_300]_100", "[0]_99999999999", "0_1001", "[0_501]s",
    ", ".join(["0"] * 1001),
])
def test_a_layup_is_refused_before_it_is_expanded(text):
    with pytest.raises(ValueError, match="more than 1000 plies"):
        parse_layup(text)


def test_the_largest_layup_is_accepted():
    assert len(parse_layup(f"[0]_{MAX_PLIES}")) == MAX_PLIES
    assert len(parse_layup(f"[0_{MAX_PLIES // 2}]s")) == MAX_PLIES


def test_a_short_link_cannot_describe_a_huge_laminate():
    payload = encode_config(AnalysisConfig(angles=[0.0] * 60_000))
    assert len(payload) < 1000
    with pytest.raises(PermalinkError, match="more than 1000 plies"):
        decode_config(payload)
    with pytest.raises(ValueError, match="more than 1000 plies"):
        app_module._parse_uploaded_config(
            "case.json", json.dumps({"angles": [0.0] * 1001}))


@pytest.mark.parametrize("payload", [
    _pack("[" * 100_000),
    _pack(json.dumps({"v": PERMALINK_VERSION, "cfg": {"material": 5}})),
    _pack(json.dumps({"v": PERMALINK_VERSION, "cfg": {"wrinkles": [3]}})),
    _pack(json.dumps({"v": PERMALINK_VERSION, "cfg": {"load_state": "x"}})),
    _pack(json.dumps({"v": PERMALINK_VERSION, "cfg": {"nx": 1e400}})),
])
def test_every_bad_link_is_a_permalink_error(payload):
    with pytest.raises(PermalinkError):
        decode_config(payload)


def test_a_link_cannot_put_markdown_on_the_page(monkeypatch):
    hostile = "![x](https://example.com/a.png) [click](https://example.com)"
    payload = _pack(json.dumps(
        {"v": PERMALINK_VERSION, "cfg": {"morphology": hostile}}))
    _config, _warnings, error = app_module._consume_permalink(
        {app_module.PERMALINK_PARAM: payload}, {})
    assert hostile in error  # why the message may not be rendered
    source = (_REPO_ROOT / "app.py").read_text(encoding="utf-8")
    uses = [line.strip() for line in source.splitlines()
            if "{_permalink_error" in line]
    assert uses and all(line.startswith("st.text(") for line in uses)


def test_a_material_name_cannot_carry_markdown():
    assert app_module._plain_name("IM7_8552 (55 %)") == "IM7_8552 55 %"
    assert app_module._plain_name("[x](https://e.com)<b>") == "xhttps//e.comb"
    assert app_module._plain_name("](") == "custom"


# ----------------------------------------------------------------------
# What the results call things
# ----------------------------------------------------------------------

def test_the_card_shows_the_laminates_own_stiffness():
    """It showed the 0-degree ply's E1, 171 GPa, for a QI laminate."""
    from wrinklefe.core.laminate import Laminate

    material = MaterialLibrary().get("IM7_8552")
    card = app_module._before_after(
        {"analytical_knockdown": 0.8, "analytical_strength_MPa": 960.0,
         "analytical_strength_basis": "0-degree ply",
         "fe": {"modulus_retention": 0.9}},
        {"material_tuple": tuple(material.to_dict().items()),
         "angles_tuple": tuple(QI8), "ply_thickness": 0.183},
    )
    expected = Laminate.from_angles(QI8, material, 0.183).Ex / 1000.0
    assert card["pristine_modulus_GPa"] == pytest.approx(expected)
    assert card["wrinkled_modulus_GPa"] == pytest.approx(0.9 * expected)
    assert card["strength_basis"] == "0-degree ply"


@pytest.mark.parametrize("layup, label", [
    ("[0]_8", "Predicted strength"), ("[0/45/-45/90]s", "0° ply strength"),
])
def test_the_strength_metric_says_whose_it_is(layup, label):
    at = _open(AnalysisConfig(angles=parse_layup(layup), analytical_only=True))
    next(b for b in at.button if "Run analysis" in b.label).click()
    at.run()
    assert not at.exception
    assert label in {m.label for m in at.metric}


@pytest.mark.parametrize("layup, morphology, nz_per_ply, inverts", [
    ("[0/45/-45/90]_3s", "stack", 4, False),
    ("[0/90]s", "graded", 1, True),
])
def test_the_mesh_warning_is_about_this_laminate(
    layup, morphology, nz_per_ply, inverts,
):
    """Issue #598: it was the other way round, for any number of plies."""
    at = _open(AnalysisConfig(
        angles=parse_layup(layup), morphology=morphology, nx=12, ny=2,
        nz_per_ply=nz_per_ply))
    assert inverts is any("mesh will invert" in e.value for e in at.error)
    run = next(b for b in at.button if "Run analysis" in b.label)
    assert run.disabled is inverts


def test_a_layup_without_a_0_degree_ply_shows_the_scope_warning():
    """Issue #573: it read "costs you 0 % of strength" and 1200 MPa."""
    at = _open(AnalysisConfig(
        angles=parse_layup("[90]_8"), amplitude=0.6, wavelength=10.0,
        width=8.0, analytical_only=True))
    next(b for b in at.button if "Run analysis" in b.label).click()
    at.run()
    assert not at.exception
    assert any("Layup outside the scope" in w.value for w in at.warning)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Predicted strength"] == "none"
    assert "0° ply strength" not in metrics
    assert not any("costs you" in c.value for c in at.caption)


def test_the_comparison_and_the_limit_of_such_a_layup_say_so_too():
    """The table had a 0-degree ply strength, the limit had no warning."""
    at = _open(AnalysisConfig(
        angles=parse_layup("[45/-45]_2s"), morphology="uniform",
        amplitude=0.3, wavelength=10.0, width=8.0, analytical_only=True))
    for label in ("Compare morphologies", "Find acceptable limit"):
        next(b for b in at.button if b.label == label).click()
        at.run()
        assert not at.exception
    assert at.session_state["goalseek_result"].status == "converged"
    scope = [w for w in at.warning if "Layup outside the scope" in w.value]
    assert len(scope) == 2
    table = next(d.value for d in at.dataframe if "knockdown" in d.value)
    assert not any("strength" in column for column in table.columns)


def test_a_structured_export_of_any_configuration():
    """It crashed after the run for a gate, wrinkles or a load state."""
    from wrinklefe.core.penetration_gate import GATE_LI2024_MOULDED
    from wrinklefe.io.results import results_to_dict

    for fields in (
        dict(angles=[0.0] * 12, morphology="uniform",
             penetration_gate=GATE_LI2024_MOULDED),
        dict(wrinkles=[WrinkleSpec(amplitude=0.2, wavelength=16.0,
                                   width=12.0, ply_interface=11)]),
        dict(resin_pocket_material=MaterialLibrary().get("EPOXY_S6C10")),
    ):
        result = WrinkleAnalysis(
            AnalysisConfig(analytical_only=True, **fields)).run()
        document = json.loads(json.dumps(results_to_dict(result)))
        assert document["config"]["analytical_only"] is True


def test_the_page_says_the_analytical_knockdown_has_no_profile():
    """Issue #602: a gaussian and a constant profile gave the same number,
    under a drawing of the tapered wrinkle."""
    def notes(at):
        return [w.value for w in at.warning
                if "Amplitude profile in the analytical model" in w.value]

    def click(at, label):
        next(b for b in at.button if b.label == label).click()
        at.run()
        assert not at.exception, [str(e.value) for e in at.exception]

    knockdown = {}
    for shape in ("constant", "gaussian"):
        at = _open(AnalysisConfig(
            analytical_only=True, amplitude_profile=shape,
            amplitude_profile_decay_length=(
                None if shape == "constant" else 1.0)))
        tapered = shape == "gaussian"
        assert any("does not show the taper" in c.value
                   for c in at.caption) is tapered
        click(at, "Run analysis")
        results = at.session_state["results"]
        knockdown[shape] = results["analytical_knockdown"]
        assert len(notes(at)) == tapered
        assert ("shapes the FE mesh only" in results["summary"]) is tapered
        # So are the acceptable limit and the morphology comparison.
        click(at, "Find acceptable limit")
        assert len(notes(at)) == 2 * tapered
        click(at, "Compare morphologies")
        assert len(notes(at)) == 3 * tapered
    assert knockdown["gaussian"] == knockdown["constant"]


def test_the_bending_bound_does_not_see_the_profile_either():
    """The load path is furthest off at the crest, which a taper leaves at
    the full amplitude, so no analytical knockdown moves."""
    constant, tapered = (
        WrinkleAnalysis(AnalysisConfig(
            morphology="uniform", amplitude=0.8, width=40.0,
            amplitude_profile=shape,
            amplitude_profile_decay_length=1.0, analytical_only=True)).run()
        for shape in ("constant", "gaussian"))
    assert constant.governing_bound == "bending"
    assert tapered.kink_band_knockdown == constant.kink_band_knockdown
    assert tapered.governing_bound == "bending"
    assert tapered.analytical_knockdown == pytest.approx(
        constant.analytical_knockdown, rel=1e-12)
    note = app_module._constant_amplitude_note("gaussian")
    assert "does not show the taper" in note
    assert app_module._constant_amplitude_note("constant") is None


# ----------------------------------------------------------------------
# Usage log
# ----------------------------------------------------------------------

class _Tab:
    def __init__(self, title, book):
        self.title, self.spreadsheet, self.rows = title, book, []

    def append_row(self, row, value_input_option=None):
        self.rows.append(list(row))

    def row_values(self, number):
        return self.rows[number - 1] if len(self.rows) >= number else []


class _Book:
    def __init__(self):
        self.tabs = [_Tab("Sheet1", self)]

    def worksheets(self):
        return list(self.tabs)

    def worksheet(self, title):
        return next(t for t in self.tabs if t.title == title)

    def add_worksheet(self, title, rows, cols):
        self.tabs.append(_Tab(title, self))
        return self.tabs[-1]


def test_the_usage_log_holds_no_email(monkeypatch):
    """The app collects no email: nothing is written beside the usage rows,
    and the signup row does not lead to the runs."""
    book = _Book()
    monkeypatch.setattr(usage_tracking, "_worksheet", lambda: book.tabs[0])
    usage_tracking.log_event("signup", anonymous=True)
    usage_tracking.log_event("run", props={"morphology": "stack"})

    assert [tab.title for tab in book.tabs] == ["Sheet1"]
    signup, run = book.tabs[0].rows
    # The third column is the "email" column of sheets made before 22 December 2026.
    assert signup[2] == "" and run[2] == ""
    assert signup[3] == ""
    assert run[3]
    assert "@" not in json.dumps(book.tabs[0].rows)


def test_an_emails_tab_left_by_an_earlier_version_is_not_touched(monkeypatch):
    book = _Book()
    old = book.add_worksheet("emails", 100, 2)
    old.rows = [["date_utc", "email"], ["2026-12-01", "old@example.com"]]
    monkeypatch.setattr(usage_tracking, "_worksheet", lambda: book.tabs[0])
    usage_tracking.log_event("signup", anonymous=True)
    usage_tracking.log_event("run", props={"morphology": "stack"})
    assert old.rows == [["date_utc", "email"], ["2026-12-01", "old@example.com"]]
    assert not hasattr(usage_tracking, "log_email")


def test_the_gate_signs_up_without_the_session():
    import inspect

    source = inspect.getsource(usage_tracking.render_gate)
    assert 'log_event("signup", anonymous=True)' in source


@pytest.mark.parametrize("nx, warns", [(12, True), (124, False)])
def test_elements_too_long_for_a_thin_part_are_reported(nx, warns):
    """A 60 mm wave in 1.46 mm: the analysis logs it, which no visitor
    sees."""
    from wrinklefe.core.mesh import bending_mesh_warning

    config = AnalysisConfig(
        amplitude=0.5, wavelength=60.0, width=60.0, morphology="uniform",
        angles=QI8, nx=nx, ny=4)
    text = bending_mesh_warning(nx, config.domain_length, 8 * 0.183)
    assert (text is not None) is warns
    if not warns:
        return
    at = _open(config)
    for button in at.button:
        if button.label == "Run analysis":
            button.click()
            break
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    if at.session_state["results"].get("fe") is None:
        pytest.fail("the case ran without the FE")
    assert any(text in w.value for w in at.warning), [
        w.value for w in at.warning]
