"""The eccentric-column bending bound on whole-thickness waves (issue #452).

On a compression analysis of a wave whose outer surfaces both follow the
load path (a whole-thickness wave), the analytical knockdown is
``min(kink-band, (t_c/t_0) / (1 + 6 e/t_c))`` at any eccentricity. A
``tool_flat`` trough is not covered and keeps the FE advice; the rod, dent
and hump shapes are, and have their own tests
(``tests/test_closed_form_shapes.py``). These tests pin the formula, the
two-sided test, the governing bound wherever a result is reported, the
validation numbers the docs quote, and that tension is untouched.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest

import wrinklefe.core.eccentricity as eccentricity
from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis, WrinkleSpec
from wrinklefe.core.eccentricity import (
    BENDING_BOUND_BELOW_FLAG_CAVEAT,
    BENDING_BOUND_CAVEAT,
    BENDING_REGIME_CAVEAT,
    ECCENTRICITY_REGIME_THRESHOLD,
    WHOLE_THICKNESS_SURFACE_FRACTION,
    LoadPathEccentricity,
    bending_caveat,
    bending_knockdown,
    bending_regime,
    load_path_eccentricity,
)
from wrinklefe.core.material import MaterialLibrary
from wrinklefe.io.export import build_analysis_summary, render_summary_markdown
from wrinklefe.io.results import SCHEMA_VERSION, results_to_dict

_ROOT = Path(__file__).resolve().parents[1]
_QI = [0, 45, -45, 90] * 5
_QI = _QI + _QI[::-1]


def _config(amplitude=1.19, wavelength=27.9, morphology="uniform",
            loading="compression", angles=None, ply_thickness=0.131, **kw):
    """Thor (2021) quasi-isotropic IM7/8552 by default (Dataset J, J-QI-1)."""
    return AnalysisConfig(
        amplitude=amplitude, wavelength=wavelength, width=wavelength,
        morphology=morphology, loading=loading,
        material=MaterialLibrary().get("IM7_8552"),
        angles=_QI if angles is None else angles,
        ply_thickness=ply_thickness, analytical_only=True, **kw,
    )


def _run(cfg):
    return WrinkleAnalysis(cfg).run(analytical_only=True)


def _measure(res):
    cfg = res.config
    return load_path_eccentricity(res.laminate, res.wrinkle_config,
                                  cfg.domain_length, cfg.domain_width)


def _ledger():
    return json.loads(
        (_ROOT / "tests" / "test_validation" / "ledger.json").read_text())


def _ledger_case(prefix, name, *, fe=False, **overrides):
    sys.path.insert(0, str(_ROOT / "scripts"))
    from validate import case_config

    ds = next(d for d in _ledger()["datasets"] if d["name"].startswith(prefix))
    case = next(c for c in ds["cases"] if c["case"] == name)
    cfg = case_config(ds, case, fe=fe)
    if overrides:
        kw = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)}
        kw.update(overrides)
        cfg = type(cfg)(**kw)
    return cfg, case


# ----------------------------------------------------------------------
# The bound
# ----------------------------------------------------------------------


def _ecc(e, t_c=4.0, t_0=4.0, top=None, bottom=None):
    return LoadPathEccentricity(
        e_mm=e, ratio=e / t_0, thickness_mm=t_0, x_mm=0.0,
        section_thickness_mm=t_c,
        top_surface_offset_mm=e if top is None else top,
        bottom_surface_offset_mm=e if bottom is None else bottom,
    )


def test_bound_is_the_eccentric_column_formula():
    assert bending_knockdown(_ecc(0.5)) == pytest.approx(1.0 / (1.0 + 0.75))
    # A thinned section loses area as well as section modulus.
    assert bending_knockdown(_ecc(0.5, t_c=3.0)) == pytest.approx(
        (3.0 / 4.0) / (1.0 + 6.0 * 0.5 / 3.0))


def test_bound_is_one_without_an_offset():
    assert bending_knockdown(_ecc(0.0)) == 1.0


def test_bound_falls_monotonically_with_the_offset():
    values = [bending_knockdown(_ecc(e)) for e in (0.1, 0.4, 0.8, 1.6)]
    assert values == sorted(values, reverse=True)


def test_bound_matches_the_validation_study_prototype():
    """The study that motivated the bound (#439) used the same formula."""
    sys.path.insert(0, str(_ROOT / "validation"))
    sys.path.insert(0, str(_ROOT / "scripts"))
    import bending_mode_study

    geom = {"e": 0.7, "t_c": 3.1, "t_0": 3.4}
    assert bending_knockdown(_ecc(0.7, t_c=3.1, t_0=3.4)) == pytest.approx(
        bending_mode_study.kd_bend(geom))


# ----------------------------------------------------------------------
# Both surfaces wavy: the whole-thickness test
# ----------------------------------------------------------------------


@pytest.mark.parametrize("top, bottom, expected", [
    (1.0, 1.0, True),           # whole-thickness wave
    (0.5, 0.5, True),           # exactly at the fraction
    (0.49, 1.51, False),        # one surface lags
    (0.0, 2.0, False),          # one-sided trough
    (-1.0, 3.0, False),         # surfaces move apart: a bulge
])
def test_whole_thickness_needs_both_surfaces_with_the_load_path(
        top, bottom, expected):
    assert WHOLE_THICKNESS_SURFACE_FRACTION == 0.5
    assert _ecc(1.0, top=top, bottom=bottom).whole_thickness is expected


def test_no_offset_is_never_whole_thickness():
    assert not _ecc(0.0, top=0.0, bottom=0.0).whole_thickness


def test_uniform_wave_moves_both_surfaces_with_the_load_path():
    ecc = _measure(_run(_config()))
    assert ecc.top_surface_offset_mm == pytest.approx(ecc.e_mm, rel=1e-6)
    assert ecc.bottom_surface_offset_mm == pytest.approx(ecc.e_mm, rel=1e-6)
    assert ecc.whole_thickness


@pytest.mark.parametrize("side, moving", [("top", "bottom"),
                                          ("bottom", "top")])
def test_one_sided_trough_is_not_whole_thickness(side, moving):
    """A face pinned flat by the tool does not follow the load path."""
    res = _run(_config(morphology="tool_flat", surface_pocket_side=side,
                       surface_transition_plies=14,
                       enable_surface_resin_pockets=False))
    ecc = _measure(res)
    assert ecc.ratio >= ECCENTRICITY_REGIME_THRESHOLD
    pinned = (ecc.top_surface_offset_mm if side == "top"
              else ecc.bottom_surface_offset_mm)
    free = (ecc.top_surface_offset_mm if moving == "top"
            else ecc.bottom_surface_offset_mm)
    assert abs(pinned) < 1e-9
    assert free == pytest.approx(2.0 * ecc.e_mm, rel=0.3)
    assert not ecc.whole_thickness
    assert res.bending_dominated and not res.whole_thickness_wave


@pytest.mark.parametrize("morphology", ["graded", "stack", "convex",
                                        "concave"])
def test_flat_surface_morphologies_are_not_whole_thickness(morphology):
    res = _run(_config(morphology=morphology))
    assert not res.whole_thickness_wave
    assert not res.bending_bound_applied


def test_multi_wrinkle_layout_with_flat_surfaces_is_not_whole_thickness():
    specs = [WrinkleSpec(amplitude=1.19, wavelength=27.9, width=27.9,
                         ply_interface=k) for k in (10, 25)]
    res = _run(_config(morphology="stack", wrinkles=specs))
    assert not res.whole_thickness_wave
    assert res.analytical_knockdown == res.kink_band_knockdown


def test_graded_wave_with_wavy_surfaces_is_whole_thickness():
    """``decay_floor`` keeps the surfaces wavy: once that moves the load
    path past the threshold, the section bends like any other
    whole-thickness wave. ``decay_floor=1`` is the uniform wave."""
    res = _run(_config(morphology="graded", decay_floor=1.0))
    assert res.whole_thickness_wave and res.bending_bound_applied
    assert res.bending_knockdown == pytest.approx(
        _run(_config()).bending_knockdown, rel=1e-9)


# ----------------------------------------------------------------------
# Applying the bound and reporting which one governed
# ----------------------------------------------------------------------


def test_thor_wave_1_is_governed_by_bending():
    res = _run(_config())
    ecc = _measure(res)
    assert res.bending_dominated and res.whole_thickness_wave
    assert res.bending_bound_applied
    assert res.governing_bound == "bending"
    assert res.kink_band_knockdown == pytest.approx(0.5416, abs=5e-4)
    assert res.bending_knockdown == pytest.approx(bending_knockdown(ecc))
    assert res.analytical_knockdown == res.bending_knockdown
    assert res.analytical_strength_MPa == pytest.approx(
        res.config.material.Xc * res.bending_knockdown)


def test_kink_band_governs_when_it_is_lower():
    """Thor's UD wave 1: same geometry, so the same bound, but the
    angle-only kink-band is already far lower and stays."""
    res = _run(_config(angles=[0] * 40))
    assert res.bending_bound_applied
    assert res.governing_bound == "kink_band"
    assert res.bending_knockdown > res.kink_band_knockdown
    assert res.analytical_knockdown == res.kink_band_knockdown


def test_below_the_threshold_the_bound_is_compared_and_does_not_govern():
    """Thor's wave 2 (J-QI-2): the bound is compared since issue #565,
    and the kink-band value is the lower of the two."""
    res = _run(_config(amplitude=0.29, wavelength=14.5))
    assert res.load_path_eccentricity_ratio < ECCENTRICITY_REGIME_THRESHOLD
    assert res.whole_thickness_wave and not res.bending_dominated
    assert res.bending_bound_applied
    assert res.bending_knockdown == pytest.approx(
        1.0 / (1.0 + 6.0 * 0.29 / 5.24))
    assert res.kink_band_knockdown == pytest.approx(0.6365, abs=5e-4)
    assert res.governing_bound == "kink_band"
    assert res.analytical_knockdown == res.kink_band_knockdown
    assert bending_caveat(res.bending_dominated, res.bending_bound_applied,
                          res.governing_bound) is None


def test_one_sided_trough_keeps_the_kink_band_and_the_warning():
    """Shi (2025), Dataset H, on the one-sided ``tool_flat`` geometry of
    its finite-element recipe (issue #461): bending-dominated, but not a
    whole-thickness wave, so the bound is not applied. The closed form
    scores the same coupon as a ``dent``, which takes the bound."""
    cfg, _ = _ledger_case("shi_2025_md", "H-MD-30", fe=True)
    assert cfg.morphology == "tool_flat"
    res = _run(cfg)
    assert res.bending_dominated and not res.whole_thickness_wave
    assert not res.bending_bound_applied
    assert res.governing_bound == "kink_band"
    assert res.analytical_knockdown == res.kink_band_knockdown
    summary = res.summary()
    assert "WARNING (bending-dominated):" in summary
    assert "bending bound applied" not in summary


def test_the_bound_applies_to_the_gate_value_too():
    """With a penetration gate the compression knockdown is the gate's;
    the bound is a separate failure mode and caps it the same way."""
    from wrinklefe.core.penetration_gate import GATE_LI2024_MOULDED

    res = _run(_config(angles=[0] * 40, penetration_gate=GATE_LI2024_MOULDED))
    assert res.bending_bound_applied
    assert res.analytical_knockdown == pytest.approx(
        min(res.kink_band_knockdown, res.bending_knockdown))


# ----------------------------------------------------------------------
# Properties: the lower of the two at every eccentricity (issue #565),
# nothing in tension
# ----------------------------------------------------------------------


def _without_bound(monkeypatch):
    """Make the bound absurdly low, so any path that reaches it shows."""
    monkeypatch.setattr(eccentricity, "bending_knockdown", lambda ecc: 0.0)


@pytest.mark.parametrize("amplitude, governing", [
    (0.05, "kink_band"), (0.15, "kink_band"), (0.25, "kink_band"),
    (0.45, "bending"),
])
def test_the_lower_of_the_two_below_the_threshold(amplitude, governing):
    """Whole-thickness waves up to just under e/t = 0.10 (Thor QI,
    t = 5.24 mm): the bound is compared on each, and governs the last."""
    res = _run(_config(amplitude=amplitude))
    assert res.load_path_eccentricity_ratio < ECCENTRICITY_REGIME_THRESHOLD
    assert not res.bending_dominated
    assert res.bending_bound_applied
    assert res.analytical_knockdown == pytest.approx(
        min(res.kink_band_knockdown, res.bending_knockdown))
    assert res.governing_bound == governing


def test_the_bound_is_reached_on_either_side_of_the_threshold(monkeypatch):
    _without_bound(monkeypatch)
    below = _run(_config(amplitude=0.45))
    above = _run(_config(amplitude=0.6))
    assert below.load_path_eccentricity_ratio < ECCENTRICITY_REGIME_THRESHOLD
    assert above.load_path_eccentricity_ratio >= ECCENTRICITY_REGIME_THRESHOLD
    assert below.analytical_knockdown == 0.0
    assert above.analytical_knockdown == 0.0


def test_the_knockdown_has_no_step_at_the_threshold():
    """Issue #565: 5 microns of amplitude took 16 points of strength off
    this wave where e/t passed 0.10. The flag still switches there; the
    knockdown no longer does."""
    def run(amplitude):
        return WrinkleAnalysis(AnalysisConfig(
            amplitude=amplitude, morphology="uniform", wavelength=60.0,
            width=45.0, analytical_only=True)).run()

    # t = 24 * 0.183 = 4.392 mm, so the flag switches at A = 0.4392 mm.
    below, above = run(0.437), run(0.442)
    assert not below.bending_dominated and above.bending_dominated
    for res, amplitude in ((below, 0.437), (above, 0.442)):
        assert res.governing_bound == "bending"
        assert res.analytical_knockdown == pytest.approx(
            1.0 / (1.0 + 6.0 * amplitude / 4.392))
    scan = [float(run(0.40 + 0.005 * i).analytical_knockdown)
            for i in range(15)]
    steps = [a - b for a, b in zip(scan, scan[1:], strict=False)]
    assert all(0.0 < step < 0.005 for step in steps), steps


def test_a_bound_governed_result_below_the_threshold_says_so():
    """It carries its own warning, with the errors measured on such cases,
    and takes the bending regime's validation margin (issue #565)."""
    from wrinklefe.core.margins import margin_for_results

    res = _run(_config(amplitude=0.45))
    assert not res.bending_dominated and res.governing_bound == "bending"
    caveat = bending_caveat(res.bending_dominated, res.bending_bound_applied,
                            res.governing_bound)
    assert caveat == BENDING_BOUND_BELOW_FLAG_CAVEAT
    assert "26 measured cases" in caveat and "screening value" in caveat
    text = res.summary()
    assert "bending bound governs" in text
    assert "".join(caveat.split())[:60] in "".join(text.split())
    assert margin_for_results(res).regime.bending_dominated
    kink_governed = _run(_config(amplitude=0.25))
    assert not margin_for_results(kink_governed).regime.bending_dominated

    summary = _ncr(bending_dominated=False, bending_bound_applied=True,
                   governing_bound="bending",
                   bending_knockdown=res.bending_knockdown,
                   kink_band_knockdown=res.kink_band_knockdown)
    assert summary["engineering_analysis"]["bending_regime_caveat"] == caveat
    markdown = render_summary_markdown(summary)
    assert "**Bending bound governs:**" in markdown
    assert "**Bending-dominated:**" not in markdown
    assert summary["engineering_analysis"]["validation_margin"]["regime"][
        "bending_dominated"] is True
    kink = _ncr(bending_dominated=False, bending_bound_applied=True,
                governing_bound="kink_band", bending_knockdown=0.73,
                kink_band_knockdown=0.62)
    assert kink["engineering_analysis"]["bending_regime_caveat"] is None
    assert kink["engineering_analysis"]["validation_margin"]["regime"][
        "bending_dominated"] is False
    assert "Bending bound governs" not in render_summary_markdown(kink)


def test_the_bound_below_the_flag_on_the_ledger():
    """The bound is compared at any eccentricity, and the flag at e/t =
    0.10 is for reporting. On the whole-thickness waves of the ledger it
    never sets a prediction below the flag; on the small bumps at one face
    it often does (24 wrinkles over a rod, 2 dents)."""
    sys.path.insert(0, str(_ROOT / "scripts"))
    from validate import governing_result

    waves = 0
    bumps = {"rod": 0, "dent": 0, "hump": 0}
    for ds in _ledger()["datasets"]:
        if ds["loading"] != "compression":
            continue
        for case in ds["cases"]:
            res = governing_result(ds, case)
            if res.bending_dominated:
                continue
            assert res.load_path_eccentricity_ratio < (
                ECCENTRICITY_REGIME_THRESHOLD)
            if res.whole_thickness_wave:
                waves += 1
                assert res.governing_bound == "kink_band", case["case"]
            elif res.governing_bound == "bending":
                bumps[res.config.morphology] += 1
    assert waves == 10
    assert bumps == {"rod": 24, "dent": 2, "hump": 0}


def test_tension_is_untouched(monkeypatch):
    """An axial pull straightens the wave; the bound is compression only."""
    reference = _run(_config(loading="tension"))
    _without_bound(monkeypatch)
    res = _run(_config(loading="tension"))
    assert res.load_path_eccentricity_ratio >= ECCENTRICITY_REGIME_THRESHOLD
    assert res.whole_thickness_wave
    assert not res.bending_dominated and not res.bending_bound_applied
    assert res.analytical_knockdown == reference.analytical_knockdown
    assert res.governing_bound is None
    assert res.kink_band_knockdown is None
    assert res.bending_knockdown is None


# ----------------------------------------------------------------------
# The validation numbers the docs and the caveat quote
# ----------------------------------------------------------------------


def _err(pred, meas):
    return (pred - meas) / meas * 100.0


def test_thor_wave_1_is_the_worst_unsafe_wave_the_bound_governs():
    """Thor (2021), quasi-isotropic, wave 1: 237.9 MPa of 686.4 MPa on a
    5.1 mm laminate. ``tests/test_validation/test_closed_form_cases.py``
    checks the ranges the two caveats quote against all the cases."""
    res = _run(_config(ply_thickness=5.1 / 40))
    meas = 237.9 / 686.4
    assert _err(res.kink_band_knockdown, meas) == pytest.approx(56.3, abs=0.05)
    assert _err(res.analytical_knockdown, meas) == pytest.approx(20.2, abs=0.05)
    assert "20% unsafe" in BENDING_BOUND_CAVEAT


def test_the_bound_halves_the_unsafe_misses_on_the_ledger():
    """Every compression case of the closed-form set: 22 are more than 20%
    unsafe on the kink band alone and 10 with the bound. On the four
    deepest wrinkles over a rod (Dataset A, 22 to 27% of the thickness)
    the kink band alone is 89 to 104% unsafe and the bound -8 to +18%."""
    sys.path.insert(0, str(_ROOT / "scripts"))
    from validate import governing_result

    kink, final, deep = [], [], []
    for ds in _ledger()["datasets"]:
        if ds["loading"] != "compression" or ds["name"].startswith(
                ("li_", "hsiao", "krishnappa")):
            continue
        for case in ds["cases"]:
            res = governing_result(ds, case)
            meas = float(case["measured_kd"])
            kink.append(_err(res.kink_band_knockdown, meas))
            final.append(_err(res.analytical_knockdown, meas))
            if ds["name"].startswith("elhajjar") and res.bending_dominated:
                deep.append((kink[-1], final[-1]))
    assert len(final) == 52
    assert sum(e > 20.0 for e in kink) == 22
    assert sum(e > 20.0 for e in final) == 10
    assert len(deep) == 4
    assert min(k for k, _ in deep) == pytest.approx(88.7, abs=0.1)
    assert max(k for k, _ in deep) == pytest.approx(104.1, abs=0.1)
    assert min(b for _, b in deep) == pytest.approx(-8.0, abs=0.1)
    assert max(b for _, b in deep) == pytest.approx(17.5, abs=0.1)


# ----------------------------------------------------------------------
# Where the governing bound must reach
# ----------------------------------------------------------------------


def test_summary_names_the_governing_bound_and_the_applied_caveat():
    applied = _run(_config()).summary()
    assert "Governing bound:        bending (kink-band 0.5416" in applied
    assert "WARNING (bending-dominated, bending bound applied)" in applied
    mild = _run(_config(amplitude=0.29, wavelength=14.5)).summary()
    assert "Governing bound:        kink_band" in mild
    assert "WARNING" not in mild
    assert "Governing bound" not in _run(_config(loading="tension")).summary()


def test_results_json_carries_the_bound():
    assert tuple(int(x) for x in SCHEMA_VERSION.split(".")) >= (1, 5)
    data = results_to_dict(_run(_config()))
    analytical = data["analytical"]
    assert analytical["whole_thickness_wave"] is True
    assert analytical["bending_bound_applied"] is True
    assert analytical["governing_bound"] == "bending"
    assert analytical["analytical_knockdown"] == analytical["bending_knockdown"]
    assert analytical["kink_band_knockdown"] == pytest.approx(0.5416, abs=5e-4)
    tension = results_to_dict(_run(_config(loading="tension")))["analytical"]
    assert tension["governing_bound"] is None
    assert tension["bending_knockdown"] is None
    assert tension["kink_band_knockdown"] is None
    json.dumps(data)


def test_caveat_choice():
    assert bending_caveat(False, False) is None
    assert bending_caveat(False, True) is None
    assert bending_caveat(False, True, "kink_band") is None
    assert bending_caveat(False, True, "bending") == (
        BENDING_BOUND_BELOW_FLAG_CAVEAT)
    assert bending_caveat(True, True, "bending") == BENDING_BOUND_CAVEAT
    assert bending_regime(True, "kink_band") and bending_regime(False, "bending")
    assert not bending_regime(False, "kink_band")
    assert not bending_regime(False, None)
    assert bending_caveat(True, False) == BENDING_REGIME_CAVEAT
    assert bending_caveat(True, True) == BENDING_BOUND_CAVEAT
    assert "not applied" in BENDING_REGIME_CAVEAT
    assert "Prefer FE" in BENDING_REGIME_CAVEAT


_DEFECT = {
    "amplitude_mm": 1.19, "wavelength_mm": 27.9, "width_mm": 27.9,
    "morphology": "uniform", "loading": "compression",
    "ply_thickness_mm": 0.131, "n_plies": 40, "layup": _QI,
    "material_name": "IM7_8552",
}


def _ncr(**extra):
    eng = {"analytical_knockdown": 0.399, "damage_index": 0.3,
           "analytical_strength_MPa": 479.0,
           "load_path_eccentricity_ratio": 0.251, **extra}
    return build_analysis_summary(defect=dict(_DEFECT), engineering=eng)


def test_ncr_summary_reports_the_applied_bound():
    summary = _ncr(bending_dominated=True, bending_bound_applied=True,
                   governing_bound="bending", bending_knockdown=0.399,
                   kink_band_knockdown=0.5416)
    ea = summary["engineering_analysis"]
    assert ea["bending_bound_applied"] is True
    assert ea["governing_bound"] == "bending"
    assert ea["bending_regime_caveat"] == BENDING_BOUND_CAVEAT
    assert any("Eccentric-column bending bound" in c and "bending." in c
               for c in summary["criteria_cited"])
    md = render_summary_markdown(summary)
    assert ("- Governing bound: bending (kink-band 0.5416, eccentric-column "
            "bending 0.399)") in md
    assert f"> **Bending-dominated:** {BENDING_BOUND_CAVEAT}" in md


def test_ncr_summary_without_the_bound_keeps_the_fe_advice():
    one_sided = _ncr(bending_dominated=True, governing_bound="kink_band")
    ea = one_sided["engineering_analysis"]
    assert ea["bending_regime_caveat"] == BENDING_REGIME_CAVEAT
    assert ea["bending_knockdown"] is None
    assert not any("Eccentric-column" in c
                   for c in one_sided["criteria_cited"])
    md = render_summary_markdown(one_sided)
    assert "- Governing bound: kink_band\n" in md
    legacy = _ncr()
    assert legacy["engineering_analysis"]["governing_bound"] is None
    assert "Governing bound" not in render_summary_markdown(legacy)


@pytest.mark.viz
def test_app_result_dict_carries_the_bound():
    pytest.importorskip("streamlit", reason="Streamlit not installed.")
    sys.path.insert(0, str(_ROOT))
    import app

    material = MaterialLibrary().get("IM7_8552").to_dict()
    payload = tuple({
        "amplitude": 1.19, "wavelength": 27.9, "width": 27.9,
        "morphology": "uniform", "decay_floor": 0.0,
        "amplitude_profile": "constant",
        "amplitude_profile_decay_length": 5.0,
        "amplitude_profile_axis": "x", "loading": "compression",
        "ply_thickness": 0.131, "angles_tuple": tuple(float(a) for a in _QI),
        "applied_strain": -0.01,
        "material_tuple": tuple(sorted(material.items())),
        "analytical_only": True,
    }.items())
    result = app._run_analysis(payload)
    assert result["bending_bound_applied"] is True
    assert result["governing_bound"] == "bending"
    assert result["analytical_knockdown"] == pytest.approx(
        result["bending_knockdown"])
    assert result["kink_band_knockdown"] == pytest.approx(0.5416, abs=5e-4)
