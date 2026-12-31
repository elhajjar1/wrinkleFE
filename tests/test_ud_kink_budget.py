"""UD kink-band strain budget anchored to the material card (issue #451).

A unidirectional or near-unidirectional laminate takes the kink-band
strain budget ``g = S12 / Xc`` on the peak-angle compression path, so its
knockdown is Budiansky-Fleck with intrinsic misalignment,
``KD_BF = g / (g + theta_eff)``, instead of the layup confinement model's
``gamma_Y_eff`` (0.032 for pure UD, floored at 0.016). These tests pin
the classification, the budget, where it applies and where it does not.

Since issue #569 the budget is not switched on at 75 % 0-deg plies. It
is blended in from 40 % to 87.5 %, and the layup model's block penalty
fades out over the same range. The last section pins the blend: the
one-ply steps of the issue are gone, and every validation layup keeps
the budget it had.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from wrinklefe.analysis import (
    _GAMMA_Y_FLOOR,
    _GAMMA_Y_UD,
    _UD_BLEND_END,
    _UD_BLEND_START,
    _UD_DOMINATED_FRACTION,
    AnalysisConfig,
    WrinkleAnalysis,
    _effective_gamma_Y,
    _is_ud_dominated,
    _layup_gamma_Y,
    _peak_angle_gamma_Y,
    _ud_blend_weight,
    _ud_kink_strain_budget,
    _zero_ply_fraction,
)
from wrinklefe.core.layup import parse_layup
from wrinklefe.core.material import MaterialLibrary

_ROOT = Path(__file__).resolve().parents[1]
_LEDGER = json.loads(
    (_ROOT / "tests" / "test_validation" / "ledger.json").read_text())
_ML = MaterialLibrary()

#: The multidirectional layups of the validation set (Datasets A/B, C, D
#: from validation/plot_all_validation.py; H-MD, I, J-QI, M-MD from the
#: ledger). None may be classified UD-dominated: their results must stay
#: bit-for-bit what the confinement model gave.
_ELHAJJAR = [0, 45, 90, -45, 0, 45, -45, 0]
_MUKHO = [45, 45, 90, 90, -45, -45, 0, 0] * 3
_WANG = [45, 0, -45, 90, 45, 0, -45, 0, 45, 0]
_MD_LAYUPS = {
    "A/B Elhajjar": _ELHAJJAR + _ELHAJJAR[::-1],
    "C Mukhopadhyay": _MUKHO + _MUKHO[::-1],
    "D Wang": _WANG + _WANG[::-1],
    **{d["name"]: parse_layup(d["layup"]) for d in _LEDGER["datasets"]
       if d["name"].startswith(("shi_2025_md", "calvo_2023", "thor_2021_qi",
                                "elhajjar_shams_2016_md"))},
}


def _config(angles, *, morphology="uniform", loading="compression",
            material="IM7_8552", **kw):
    return AnalysisConfig(
        amplitude=0.29, wavelength=14.5, width=14.5, morphology=morphology,
        loading=loading, material=_ML.get(material), angles=list(angles),
        ply_thickness=0.131, analytical_only=True, **kw,
    )


def _run(cfg):
    return WrinkleAnalysis(cfg).run(analytical_only=True)


# ----------------------------------------------------------------------
# Classification
# ----------------------------------------------------------------------

def test_zero_ply_fraction():
    assert _zero_ply_fraction([0.0] * 8) == 1.0
    assert _zero_ply_fraction([0, 45, -45, 90]) == 0.25
    assert _zero_ply_fraction([]) == 0.0
    # 0 and 180 deg are the same fibre direction; +/-5 deg counts as 0.
    assert _zero_ply_fraction([180, -180, 5, -5, 90]) == pytest.approx(0.8)
    assert _zero_ply_fraction([6, 90]) == 0.0


def test_threshold_is_three_quarters_of_the_plies():
    assert _UD_DOMINATED_FRACTION == 0.75
    assert _is_ud_dominated([0, 0, 0, 90])          # exactly 75 %
    assert not _is_ud_dominated([0, 0, 90, 90])     # 50 %
    assert not _is_ud_dominated([0] * 74 + [90] * 26)
    assert _is_ud_dominated([0] * 75 + [90] * 25)
    assert not _is_ud_dominated([])


def test_pure_and_near_ud_laminates_are_ud_dominated():
    assert _is_ud_dominated([0.0] * 40)
    # Pilato (2022): 16 of 18 sub-plies at 0 deg (woven 0/90 pairs).
    pilato = next(d for d in _LEDGER["datasets"]
                  if d["name"].startswith("pilato_2022"))
    angles = parse_layup(pilato["layup"])
    assert _zero_ply_fraction(angles) == pytest.approx(16 / 18)
    assert _is_ud_dominated(angles)


@pytest.mark.parametrize("name", sorted(_MD_LAYUPS))
def test_no_multidirectional_validation_layup_is_ud_dominated(name):
    angles = _MD_LAYUPS[name]
    assert _zero_ply_fraction(angles) <= 0.40
    assert not _is_ud_dominated(angles)


# ----------------------------------------------------------------------
# The budget
# ----------------------------------------------------------------------

@pytest.mark.parametrize("card", ["IM7_8552", "UD_CFRP_PILATO2022",
                                  "YC300_LY5052", "IM6G_3501_6",
                                  "T700_SHI2025", "T700GC_2510_AGATE"])
def test_budget_is_s12_over_xc(card):
    mat = _ML.get(card)
    assert _ud_kink_strain_budget(mat) == mat.S12 / mat.Xc


def test_budget_values_quoted_in_the_docs():
    assert _ud_kink_strain_budget(_ML.get("IM7_8552")) == pytest.approx(
        0.0769, abs=5e-5)
    assert _ud_kink_strain_budget(
        _ML.get("UD_CFRP_PILATO2022")) == pytest.approx(0.1021, abs=5e-5)
    # The range over the cards of the validation set.
    budgets = {ds["material"]: _ud_kink_strain_budget(_ML.get(ds["material"]))
               for ds in _LEDGER["datasets"]}
    low, high = (pick(budgets, key=budgets.get) for pick in (min, max))
    assert (low, high) == ("T800_WANG2021", "T700GC_2510_AGATE")
    assert budgets[low] == pytest.approx(0.0694, abs=5e-5)
    assert budgets[high] == pytest.approx(0.1071, abs=5e-5)


# ----------------------------------------------------------------------
# Where it applies: the peak-angle (non-graded) path
# ----------------------------------------------------------------------

def test_ud_peak_angle_knockdown_is_g_over_g_plus_theta():
    cfg = _config([0.0] * 40)
    res = _run(cfg)
    g = cfg.material.S12 / cfg.material.Xc
    assert res.gamma_Y_eff == g
    theta = res.effective_angle_rad
    assert theta == pytest.approx(math.atan(2 * math.pi * 0.29 / 14.5))
    # f_0 = 1 for pure UD.
    assert res.analytical_knockdown == pytest.approx(g / (g + theta),
                                                     rel=1e-12)


def test_near_ud_keeps_the_clt_weighting():
    """Above 87.5 % 0-deg plies the budget is ``g`` itself. At 75 %,
    where ``g`` used to switch on, it is now part layup model and part
    ``g`` (issue #569). The CLT weighting applies to either."""
    # 14 of 16 plies at 0 deg: the budget is g, exactly.
    angles = [0, 0, 0, 0, 0, 0, 0, 90] * 2
    cfg = _config(angles)
    res = _run(cfg)
    mat = cfg.material
    g = mat.S12 / mat.Xc
    f_0 = 14 * mat.E1 / (14 * mat.E1 + 2 * mat.E2)
    kd_bf = g / (g + res.effective_angle_rad)
    assert res.gamma_Y_eff == g
    assert res.analytical_knockdown == pytest.approx(
        f_0 * kd_bf + (1.0 - f_0), rel=1e-12)

    # 12 of 16: the weight of g is (0.75 - 0.40) / (0.875 - 0.40), and
    # the layup model gives blocks of three 0.032 + 0.05 / 3 - 0.02.
    angles = [0, 0, 0, 90] * 4
    cfg = _config(angles)
    res = _run(cfg)
    layup = 0.032 + 0.05 / 3.0 - 0.02
    assert _layup_gamma_Y(angles) == pytest.approx(layup, rel=1e-12)
    w = 0.35 / 0.475
    budget = (1.0 - w) * layup + w * g
    assert budget == pytest.approx(0.0642, abs=5e-5)
    assert res.gamma_Y_eff == pytest.approx(budget, rel=1e-12)
    f_0 = 12 * mat.E1 / (12 * mat.E1 + 4 * mat.E2)
    kd_bf = budget / (budget + res.effective_angle_rad)
    assert res.analytical_knockdown == pytest.approx(
        f_0 * kd_bf + (1.0 - f_0), rel=1e-12)


def test_budget_follows_the_material_card():
    """Same geometry and layup: the card with the larger S12/Xc keeps
    more strength (the layup model gave both the same 0.032)."""
    lo = _run(_config([0.0] * 40, material="IM6G_3501_6"))      # 0.043
    hi = _run(_config([0.0] * 40, material="UD_CFRP_PILATO2022"))  # 0.102
    assert lo.gamma_Y_eff < hi.gamma_Y_eff
    assert lo.analytical_knockdown < hi.analytical_knockdown


def test_argon_fleck_quadratic_still_applies_on_top():
    """A user-set c_AF composes with g: KD = 1 / (1 + r + c_AF r^2),
    r = theta_eff / g. The default c_AF = 0 is the plain g / (g + theta)."""
    cfg = _config([0.0] * 40, kink_band_quadratic_coeff=0.5)
    res = _run(cfg)
    r = res.effective_angle_rad / (cfg.material.S12 / cfg.material.Xc)
    assert res.analytical_knockdown == pytest.approx(
        1.0 / (1.0 + r + 0.5 * r * r), rel=1e-12)
    assert res.analytical_knockdown < _run(
        _config([0.0] * 40)).analytical_knockdown


def test_ud_budget_is_less_conservative_than_the_layup_model():
    """The cards in the validation set all have S12/Xc above the layup
    model's UD value, so the knockdown rises on every one of them."""
    res = _run(_config([0.0] * 40))
    theta = res.effective_angle_rad
    assert res.gamma_Y_eff > _GAMMA_Y_UD
    assert res.analytical_knockdown > 1.0 / (1.0 + theta / _GAMMA_Y_UD)


def test_tension_does_not_take_the_ud_budget():
    """Tension no longer floors at the compression knockdown (issue #454),
    so the UD budget reaches only the compression result. The tension run
    reports the layup model's value and its knockdown is free to sit
    below the compression one; tests/test_tension_knockdown.py checks
    that the budget cannot move a tension result."""
    angles = [0.0] * 40
    comp = _run(_config(angles))
    tens = _run(_config(angles, loading="tension"))
    assert comp.gamma_Y_eff == _ud_kink_strain_budget(comp.config.material)
    assert tens.gamma_Y_eff == _effective_gamma_Y(angles)


# ----------------------------------------------------------------------
# Where it does not apply
# ----------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(_MD_LAYUPS))
def test_multidirectional_layups_keep_the_confinement_model(name):
    angles = _MD_LAYUPS[name]
    res = _run(_config(angles))
    assert res.gamma_Y_eff == _effective_gamma_Y(angles)


@pytest.mark.parametrize("loading", ["compression", "tension"])
def test_graded_path_keeps_the_confinement_model(loading):
    """The graded profile-proportional path keeps gamma_Y_eff: its budget
    is calibrated jointly with the profile average, and when the budget
    changed g there would have pushed Dataset H (Shi, UD, then scored as
    graded; tool_flat since issue #461) and Dataset M's UD tension floor
    further unsafe."""
    res = _run(_config([0.0] * 40, morphology="graded", loading=loading))
    assert res.gamma_Y_eff == _GAMMA_Y_UD


def test_penetration_gate_path_is_untouched():
    from wrinklefe.core.penetration_gate import GATE_LI2024_MOULDED

    res = _run(_config([0.0] * 40, penetration_gate=GATE_LI2024_MOULDED))
    assert res.gamma_Y_eff == GATE_LI2024_MOULDED.gamma_Y


# ----------------------------------------------------------------------
# The blend between the layup model and the UD budget (issue #569)
# ----------------------------------------------------------------------

def _issue_run(angles, morphology):
    """The issue's own reproduction: every other setting at its default."""
    return WrinkleAnalysis(AnalysisConfig(
        angles=list(angles), morphology=morphology, analytical_only=True,
    )).run()


def _two_blocks(n_zero, n_plies=20):
    """The issue's 20-ply family: the 0-deg plies in two outer blocks
    around the 90-deg plies ("14 of 20" is ``[0_7/90_6/0_7]``)."""
    return ([0.0] * ((n_zero + 1) // 2) + [90.0] * (n_plies - n_zero)
            + [0.0] * (n_zero // 2))


def test_the_blend_range_is_the_gap_in_the_validation_layups():
    """The two ends are not fitted. They are the highest 0-deg share of
    a multidirectional validation layup and 7 of 8 plies, just short of
    the lowest near-UD one (Pilato, 16 of 18)."""
    assert (_UD_BLEND_START, _UD_BLEND_END) == (0.40, 0.875)
    shares = sorted(
        _zero_ply_fraction(parse_layup(d["layup"]))
        for d in _LEDGER["datasets"]
    )
    below = [f for f in shares if f < 0.5]
    above = [f for f in shares if f >= 0.5]
    assert max(below) == _UD_BLEND_START
    assert min(above) == pytest.approx(16 / 18)
    assert _UD_BLEND_END < min(above)


def test_blend_weight():
    assert _ud_blend_weight([0, 45, -45, 90]) == 0.0
    assert _ud_blend_weight([0] * 8 + [90] * 12) == 0.0      # 40 %
    assert _ud_blend_weight([0] * 7 + [90]) == 1.0           # 87.5 %
    assert _ud_blend_weight([0] * 16 + [90] * 2) == 1.0      # Pilato's share
    assert _ud_blend_weight([0.0] * 8) == 1.0
    assert _ud_blend_weight([]) == 0.0
    assert _ud_blend_weight([0] * 51 + [90] * 29) == pytest.approx(0.5)
    # It rises with the share of 0-deg plies, and one ply in 40 moves it
    # by no more than its slope allows: there is no step left in it.
    weights = [_ud_blend_weight([0] * n + [90] * (40 - n)) for n in range(41)]
    assert weights == sorted(weights)
    steps = [b - a for a, b in zip(weights, weights[1:], strict=False)]
    assert max(steps) <= (1 / 40) / (_UD_BLEND_END - _UD_BLEND_START) + 1e-12


@pytest.mark.parametrize(
    "dataset", _LEDGER["datasets"], ids=lambda d: d["name"])
def test_blend_returns_the_old_budget_on_every_validation_dataset(dataset):
    """Bit for bit, on the path each dataset is scored on. The old rules
    are written out here: the layup model on the graded path and in
    tension, and on the peak-angle path ``S12 / Xc`` from 75 % 0-deg
    plies, the layup model below."""
    angles = parse_layup(dataset["layup"])
    material = _ML.get(dataset["material"])
    share = _zero_ply_fraction(angles)
    assert _ud_blend_weight(angles) in (0.0, 1.0)
    peak_angle = (dataset["morphology"] != "graded"
                  and dataset["loading"] == "compression")
    if peak_angle:
        old = (material.S12 / material.Xc if share >= 0.75
               else _layup_gamma_Y(angles))
        assert _peak_angle_gamma_Y(angles, material) == old
    else:
        assert _effective_gamma_Y(angles) == _layup_gamma_Y(angles)
    # ... and the analysis reports that budget.
    case = dataset["cases"][0]
    res = _run(AnalysisConfig(
        amplitude=case["amplitude_p2p_mm"] / 2.0,
        wavelength=case["wavelength_mm"], width=case["wavelength_mm"],
        morphology="uniform" if peak_angle else "graded",
        loading=dataset["loading"], material=material, angles=angles,
        ply_thickness=dataset["ply_thickness_mm"], analytical_only=True,
    ))
    assert res.gamma_Y_eff == (
        old if peak_angle else _layup_gamma_Y(angles))


@pytest.mark.parametrize("n_zero", range(1, 9))
def test_up_to_forty_percent_the_layup_model_is_untouched(n_zero):
    """The range the multidirectional validation layups cover. Its own
    block penalty is steep there (up to 0.12 of knockdown for one ply in
    this family) and stays as calibrated."""
    angles = _two_blocks(n_zero)
    material = _ML.get("IM7_8552")
    assert _effective_gamma_Y(angles) == _layup_gamma_Y(angles)
    assert _peak_angle_gamma_Y(angles, material) == _layup_gamma_Y(angles)


def test_one_off_axis_ply_no_longer_halves_the_ud_budget():
    """The issue's first example. ``[0_7/90]`` sat on the 0.016 floor
    and kept 0.4436 of the strength, against 0.5622 for ``[0]_8`` (0.5615
    with the average taken over 6001 points)."""
    ud = _issue_run([0.0] * 8, "graded")
    near = _issue_run([0.0] * 7 + [90.0], "graded")
    assert ud.gamma_Y_eff == _GAMMA_Y_UD
    assert near.gamma_Y_eff == _GAMMA_Y_UD
    assert _layup_gamma_Y([0.0] * 7 + [90.0]) == _GAMMA_Y_FLOOR
    assert float(ud.analytical_knockdown) == pytest.approx(0.5615, abs=5e-5)
    assert float(near.analytical_knockdown) == pytest.approx(
        0.5648, abs=5e-5)
    assert abs(float(near.analytical_knockdown)
               - float(ud.analytical_knockdown)) < 0.005


def test_the_step_at_three_quarters_of_the_plies_is_gone():
    """The issue's second example. 14 of 20 plies at 0 deg kept 0.1207
    and 15 of 20 kept 0.3614: the retention tripled with one ply."""
    below = _issue_run(_two_blocks(14), "stack")
    above = _issue_run(_two_blocks(15), "stack")
    assert below.gamma_Y_eff == pytest.approx(0.0545, abs=5e-5)
    assert above.gamma_Y_eff == pytest.approx(0.0609, abs=5e-5)
    assert float(below.analytical_knockdown) == pytest.approx(
        0.2923, abs=5e-5)
    assert float(above.analytical_knockdown) == pytest.approx(
        0.3112, abs=5e-5)
    assert abs(float(above.analytical_knockdown)
               - float(below.analytical_knockdown)) < 0.02


@pytest.mark.parametrize("morphology, bound", [
    ("stack", 0.025),     # largest now 0.0216; it was 0.2407
    ("uniform", 0.025),
    ("graded", 0.012),    # largest now 0.0095; it was 0.1214
])
def test_no_one_ply_step_is_left_across_the_blend(morphology, bound):
    """From 8 to 20 of 20 plies at 0 deg, which spans the blend and both
    old thresholds, one ply never moves the knockdown by more than
    *bound*. The largest one-ply change used to be ten times that: at 14
    to 15 plies on the peak-angle path, at 19 to 20 on the graded one."""
    knockdowns = [
        float(_issue_run(_two_blocks(n), morphology).analytical_knockdown)
        for n in range(8, 21)
    ]
    steps = [abs(b - a) for a, b in
             zip(knockdowns, knockdowns[1:], strict=False)]
    assert max(steps) < bound
