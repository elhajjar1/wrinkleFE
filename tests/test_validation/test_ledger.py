"""Validation-ledger regression harness (issue #254, deliverable 1).

Recomputes every case in ``ledger.json`` and asserts the analytical
knockdown matches the pinned baseline within the ledger's tolerance —
the committed, reproducible harness whose absence forced the revert of
the graded-decay fix (commit ``00584b4``). Also tests that
``decay_floor`` acts alike in tension and compression (#254).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis

_HERE = Path(__file__).resolve().parent
_LEDGER = json.loads((_HERE / "ledger.json").read_text())

_spec = importlib.util.spec_from_file_location(
    "validate", _HERE.parents[1] / "scripts" / "validate.py"
)
validate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(validate)


def _all_cases():
    for dataset in _LEDGER["datasets"]:
        for case in dataset["cases"]:
            yield pytest.param(
                dataset, case, id=f"{dataset['name']}-{case['case']}"
            )


def _modulus_cases():
    for dataset in _LEDGER["datasets"]:
        for case in dataset["cases"]:
            if "expected_analytical_modulus_kd" in case:
                yield pytest.param(
                    dataset, case, id=f"{dataset['name']}-{case['case']}"
                )


@pytest.mark.parametrize(("dataset", "case"), list(_all_cases()))
def test_case_matches_pinned_baseline(dataset, case):
    predicted = validate.run_case(dataset, case)
    pinned = case["expected_analytical_kd"]
    tol = _LEDGER["rel_tolerance"]
    assert predicted == pytest.approx(pinned, rel=tol), (
        f"{case['case']} analytical KD drifted from the pinned baseline "
        f"({predicted} vs {pinned}). If intentional, re-pin via "
        f"'python scripts/validate.py --update' and explain the move."
    )
    # The pins are rounded to six decimals, so a pin taken from this code
    # is within half a unit of the last one. The relative tolerance above
    # is what scripts/validate.py allows.
    assert predicted == pytest.approx(pinned, abs=1e-6), case["case"]


@pytest.mark.parametrize(("dataset", "case"), list(_modulus_cases()))
def test_modulus_matches_pinned_baseline(dataset, case):
    """Pin the closed-form CLT modulus knockdown (#324) for the UD datasets.

    A deliberate change to ``_profile_modulus_knockdown`` (or the recipe
    that feeds it) moves ``analytical_modulus_knockdown`` and is caught
    here, the stiffness counterpart of the strength guard above (#326).
    """
    _strength, predicted = validate.run_case_both(dataset, case)
    pinned = case["expected_analytical_modulus_kd"]
    tol = _LEDGER["rel_tolerance"]
    assert predicted == pytest.approx(pinned, rel=tol), (
        f"{case['case']} analytical MODULUS KD drifted from the pinned "
        f"baseline ({predicted} vs {pinned}). If intentional, re-pin via "
        f"'python scripts/validate.py --update' and explain the move."
    )
    # The UD modulus path must produce a genuine sub-unity knockdown
    # (a multidirectional layup would silently collapse it to 1.0).
    assert 0.0 < predicted <= 1.0


def test_validate_script_passes():
    """The one-command harness exits 0 from a clean checkout."""
    assert validate.main([]) == 0


# --------------------------------------------------------------------------- #
# The ledger and the typed-in cases agree
# --------------------------------------------------------------------------- #


def _by_case() -> dict[str, tuple[dict, dict]]:
    return {c["case"]: (d, c) for d in _LEDGER["datasets"] for c in d["cases"]}


def test_the_ledger_holds_the_closed_form_cases():
    """``closed_form_cases.json`` types in the same coupons without the
    ledger's recipe layer. Both must describe the same wrinkle, the same
    measurement and the same prediction."""
    cases = json.loads((_HERE / "closed_form_cases.json").read_text())["cases"]
    ledger = _by_case()
    assert len(cases) == 100
    for typed in cases:
        dataset, case = ledger[typed["case"]]
        cfg = validate.case_configs(dataset, case)[0]
        assert cfg.morphology == typed["morphology"], typed["case"]
        assert cfg.loading == typed["loading"]
        assert cfg.amplitude == pytest.approx(typed["amplitude_mm"], rel=1e-12)
        assert cfg.wavelength == pytest.approx(
            typed["wavelength_mm"], rel=1e-12)
        assert cfg.ply_thickness == pytest.approx(
            typed["ply_thickness_mm"], abs=5e-7)
        assert cfg.material.name == typed["material"]
        assert case["measured_kd"] == typed["measured_kd"], typed["case"]
        assert case["expected_analytical_kd"] == pytest.approx(
            typed["predicted_kd"], abs=1e-6), typed["case"]


def test_the_cases_outside_that_set_are_the_documented_ones():
    typed = {c["case"] for c in json.loads(
        (_HERE / "closed_form_cases.json").read_text())["cases"]}
    outside: dict[str, int] = {}
    for dataset, case in _by_case().values():
        if case["case"] not in typed:
            key = dataset["name"].split("_")[0]
            outside[key] = outside.get(key, 0) + 1
    # Li (2025) is scored by the gate; Krishnappa & Gururaja is quarantined.
    assert outside == {"li": 6, "krishnappa": 18}


def test_the_parity_chart_reads_the_ledger():
    """Every ledger series of the parity chart scores the ledger's cases
    with the ledger's recipes (the FE and gate series aside)."""
    sys.path.insert(0, str(_HERE.parents[1] / "validation"))
    import plot_all_validation as pav

    for label, prefix in pav._LEDGER_SERIES.items():
        if not pav.is_headline(label):
            continue
        dataset = next(d for d in _LEDGER["datasets"]
                       if d["name"].startswith(prefix))
        pairs = pav.DATASETS[label][0]()
        assert [m for m, _ in pairs] == [
            c["measured_kd"] for c in dataset["cases"]], label
        assert [p for _, p in pairs] == pytest.approx(
            [c["expected_analytical_kd"] for c in dataset["cases"]],
            abs=1e-6), label


def test_a_coupon_with_several_strips_takes_the_lowest_prediction():
    dataset, case = _by_case()["I-B5"]
    configs = validate.case_configs(dataset, case)
    assert [(c.strip_plies_above, c.decay_floor) for c in configs] == [
        (2, 0.84), (7, 0.94), (13, 0.83)]
    each = [WrinkleAnalysis(c).run(analytical_only=True).analytical_knockdown
            for c in configs]
    assert [round(k, 4) for k in each] == [0.9586, 0.8729, 0.8071]
    assert validate.run_case(dataset, case) == min(each)
    with pytest.raises(ValueError, match="3 stations"):
        validate.case_config(dataset, case)


def test_the_fe_recipe_replaces_the_closed_form_shape():
    """``fe=True`` builds a configuration the finite elements can mesh, and
    the case's ``fe_recipe`` wins over the dataset's."""
    from wrinklefe.core.morphology import CLOSED_FORM_SHAPES

    for dataset, case in _by_case().values():
        if dataset["name"].startswith("elhajjar_2025"):
            assert "fe_recipe" not in dataset  # no mesh is set up for these
            continue
        cfg = validate.case_config(dataset, case, fe=True)
        assert cfg.morphology not in CLOSED_FORM_SHAPES, case["case"]
    dataset, case = _by_case()["D-DENT-2"]
    fe = validate.case_config(dataset, case, fe=True)
    assert (fe.morphology, fe.wavelength, fe.width) == ("concave", 24.0, 18.0)
    closed = validate.case_config(dataset, case)
    assert (closed.morphology, closed.wavelength) == ("dent", 11.0)
    dataset, case = _by_case()["I-B5"]
    assert len(validate.case_config(dataset, case, fe=True).wrinkles) == 7


def test_every_dataset_says_where_its_values_come_from():
    """A paper with a DOI (or journal, volume and pages), and a note on the
    table, figure or text each measured value was read from."""
    for dataset in _LEDGER["datasets"]:
        assert any(ch.isdigit() for ch in dataset["reference"])
        notes = " ".join(str(dataset.get(k, "")) for k in (
            "data_note", "baseline_note", "geometry_note", "modulus_source",
            "width_convention", "status"))
        notes += " ".join(c.get("note", "") for c in dataset["cases"])
        assert any(word in notes for word in ("Table", "Fig.", "Sec.",
                                              "VALIDATION.md")), (
            dataset["name"])


def test_dataset_c_tension_follows_the_paper():
    """Mukhopadhyay, Jones & Hallett (2015), tension: strengths over the
    pristine 750.0 MPa, and heights that follow from the mean peak angles
    and one wavelength, h = lambda tan(angle) / pi. The delamination onsets
    are those of the two severer levels, on the same wrinkles."""
    import math

    sys.path.insert(0, str(_HERE.parents[1] / "validation"))
    import plot_all_validation as pav

    dataset, _ = _by_case()["C-TENS-1"]
    assert dataset["pristine_strength_MPa"] == 750.0
    assert [(c["peak_angle_deg"], c["measured_strength_MPa"])
            for c in dataset["cases"]] == [
        (4.9, 717.6), (8.8, 648.6), (12.1, 580.2)]
    modes = []
    for case in dataset["cases"]:
        assert case["wavelength_mm"] == 11.7
        assert case["measured_kd"] == pytest.approx(
            case["measured_strength_MPa"] / 750.0, abs=5e-7)
        assert case["amplitude_p2p_mm"] == pytest.approx(
            11.7 * math.tan(math.radians(case["peak_angle_deg"])) / math.pi,
            abs=2e-6)
        result = validate.governing_result(dataset, case)
        modes.append(result.tension_mechanisms["mode"].split()[0])
    # In the ply with the full angle: out of plane on the mildest wrinkle,
    # matrix cracking on the others.
    assert modes == ["OOP", "matrix", "matrix"]

    points = pav.c_onset_points()
    assert [case["case"] for case, _, _ in points] == ["C-TENS-2", "C-TENS-3"]
    assert [kd for _, kd, _ in points] == pytest.approx(
        [529.6 / 750.0, 379.6 / 750.0])
    # The cap just below the full-angle ultimate sets both estimates; the
    # mode I energy criterion alone is higher (VALIDATION.md, Dataset C).
    for (case, _, cfg), capped, energy in zip(
            points, (0.669, 0.593), (0.752, 0.654), strict=True):
        assert 2.0 * cfg.amplitude == case["amplitude_p2p_mm"]
        result = WrinkleAnalysis(cfg).run()
        mechanisms = result.tension_mechanisms
        assert result.analytical_onset_knockdown == pytest.approx(
            0.999 * mechanisms["kd_lam"], rel=1e-9)
        assert result.analytical_onset_knockdown == pytest.approx(
            capped, abs=5e-4)
        block = 4 * cfg.ply_thickness  # the 0-degree plies at mid-thickness
        sigma33 = (cfg.material.Xt * block * cfg.amplitude
                   * (2.0 * math.pi / cfg.wavelength) ** 2)
        factor = 1.0 / math.sqrt(sigma33 ** 2 * math.pi * block
                                 / (2.0 * cfg.material.E3 * cfg.material.GIc))
        f_0 = mechanisms["f_0"]
        assert f_0 * factor + 1.0 - f_0 == pytest.approx(energy, abs=5e-4)


def test_the_counts_the_docs_quote_are_the_ledger_ones():
    """Datasets and cases of the ledger, in the validation record and the
    README. The letter G is retired and no dataset may take it."""
    root = _HERE.parents[1]
    datasets = _LEDGER["datasets"]
    n, cases = len(datasets), sum(len(d["cases"]) for d in datasets)
    assert (n, cases) == (16, 124)
    record = (root / "docs" / "internal" / "VALIDATION.md").read_text()
    assert " ".join(record.split()).count(
        f"{n} ledger datasets, {cases} cases") == 2
    readme = " ".join((root / "README.md").read_text().split())
    assert f"{cases} cases in {n} entries" in readme
    assert not any("Dataset G" in d["status"] for d in datasets)


def test_the_carbon_moduli_are_missed_as_documented():
    """The figure of the measured moduli holds glass laminates only. On the
    carbon ones the ledger has, the shipped closed form is 42 and 45 % too
    high on Thor's long wave (docs/internal/VALIDATION.md, "Stiffness /
    modulus validation")."""
    errors = {
        case["case"]: round(100.0 * (case["expected_analytical_modulus_kd"]
                                     / case["measured_kd_modulus"] - 1.0), 1)
        for dataset, case in _by_case().values()
        if "measured_kd_modulus" in case
        and not dataset["material"].startswith("AC318")}
    assert errors == {"I-B5": -5.6, "J-QI-1": 44.9, "J-QI-2": -12.6,
                      "J-UD-1": 42.5, "J-UD-2": 7.5, "J-UD-T1": 15.6}

    # It follows the envelope, one wavelength by assumption.
    dataset, case = _by_case()["J-UD-1"]
    repeating = validate.governing_result(dataset, {**case, "width_mm": 1e6})
    assert repeating.analytical_modulus_knockdown == pytest.approx(
        0.502, abs=5e-4)
    assert repeating.analytical_knockdown == pytest.approx(
        case["expected_analytical_kd"], abs=1e-6)


def _rod_and_strip_wrinkles() -> list[tuple[str, float, float]]:
    """(group, height, length) of the wrinkles behind the length estimate:
    the six rod-made sizes of Dataset M and Dataset L's 18 strip-made ones,
    in one group for each strip width and position."""
    out = []
    for dataset in _LEDGER["datasets"]:
        if dataset["name"].startswith("elhajjar_shams_2016"):
            for c in dataset["cases"]:
                point = ("rod", c["amplitude_p2p_mm"] / 2.0, c["width_mm"])
                if point not in out:
                    out.append(point)
        if dataset["name"].startswith("krishnappa_2024"):
            out += [(c["case"][:6], c["amplitude_p2p_mm"] / 2.0,
                     c["wavelength_mm"] / 2.0) for c in dataset["cases"]]
    return out


def test_the_length_estimate_is_the_fit_the_ledger_states():
    """l = 3.77 h^0.52 mm: one exponent for all 24 wrinkles, one
    coefficient per group, least squares on the logarithms."""
    import numpy as np

    points = _rod_and_strip_wrinkles()
    groups = sorted({g for g, _, _ in points})
    assert (len(points), len(groups)) == (24, 7)
    a = np.zeros((len(points), len(groups) + 1))
    b = np.log([length for _, _, length in points])
    for i, (group, height, _) in enumerate(points):
        a[i, groups.index(group)] = 1.0
        a[i, -1] = np.log(height)
    x = np.linalg.lstsq(a, b, rcond=None)[0]
    residual = b - a @ x
    variance = residual @ residual / (len(points) - len(x))
    error = np.sqrt(variance * np.linalg.inv(a.T @ a)[-1, -1])
    assert round(float(x[-1]), 2) == 0.52
    assert round(float(error), 2) == 0.10
    assert round(float(np.exp(x[groups.index("rod")])), 2) == 3.77

    heights = []
    for dataset in _LEDGER["datasets"]:
        if not dataset["name"].startswith("elhajjar_2025"):
            continue
        note = dataset["width_convention"]
        assert "l = 3.77 h^0.52 (mm)" in note and "47 of the 60" in note
        for c in dataset["cases"]:
            h = c["amplitude_p2p_mm"] / 2.0
            heights.append(h)
            assert c["wavelength_mm"] / 2.0 == pytest.approx(
                3.77 * h**0.52, rel=1e-9)
    assert sum(h < 0.28 for h in heights) == 47
    # The one wrinkle of the paper with a marked angle: 30 degrees.
    h = 0.25 * 2.43
    assert np.degrees(np.arctan(np.pi * h / (3.77 * h**0.52))) == (
        pytest.approx(33.3, abs=0.05))


# --------------------------------------------------------------------------- #
# Issue #254 — decay_floor symmetric under sign-flipped load
# --------------------------------------------------------------------------- #


def _graded_kd(loading: str, decay_floor: float) -> float:
    # Quasi-isotropic layup on a config whose through-thickness Gaussian
    # actually decays inside the laminate: 24 plies (T = 4.39 mm) with an
    # explicit 0.5 mm decay scale, so the surface plies see raw ~ 0 and
    # the floor governs how much angle they retain.
    cfg = AnalysisConfig(
        amplitude=0.75, wavelength=12.9, width=12.9,
        morphology="graded", decay_floor=decay_floor, loading=loading,
        angles=[0.0, 45.0, -45.0, 90.0] * 3
        + [90.0, -45.0, 45.0, 0.0] * 3,
        through_thickness_decay_scale=0.5,
    )
    return float(
        WrinkleAnalysis(cfg).run(analytical_only=True).analytical_knockdown
    )


@pytest.mark.parametrize("loading", ["compression", "tension"])
def test_decay_floor_effective_under_both_loadings_issue_254(loading):
    """decay_floor produces the same envelope semantics under a
    sign-flipped load: raising the floor retains more misalignment in
    the outer plies and monotonically lowers the knockdown, in tension
    AND compression. (Before the #254 fix, compression ignored the
    floor entirely while tension honored it.)"""
    kds = [_graded_kd(loading, f) for f in (0.0, 0.5, 1.0)]
    assert kds[0] > kds[1] > kds[2], (
        f"{loading}: KD must decrease monotonically as decay_floor "
        f"retains more angle, got {kds}"
    )
    # The floor must have a material effect, not a numerical whisper.
    assert kds[0] - kds[2] > 0.01


def test_decay_floor_one_disables_compression_decay():
    """floor=1.0 means every ply keeps the full angle — identical to a
    decay scale so large the Gaussian never drops below ~1.

    Compared on the kink-band value: floor=1.0 also makes the GEOMETRY a
    whole-thickness wave (both surfaces wavy), which the analytical decay
    scale does not, so the eccentric-column bound of issue #452 caps the
    first and not the second. The envelope semantics pinned here are the
    kink-band's."""
    def kink_band(**kw):
        cfg = AnalysisConfig(
            amplitude=0.75, wavelength=12.9, width=12.9,
            morphology="graded", loading="compression",
            angles=[0.0, 45.0, -45.0, 90.0] * 3
            + [90.0, -45.0, 45.0, 0.0] * 3, **kw,
        )
        res = WrinkleAnalysis(cfg).run(analytical_only=True)
        return float(res.kink_band_knockdown)

    kd_floor1 = kink_band(decay_floor=1.0, through_thickness_decay_scale=0.5)
    kd_nodecay = kink_band(decay_floor=0.0,
                           through_thickness_decay_scale=1.0e6)
    assert kd_floor1 == pytest.approx(kd_nodecay, rel=1e-9)


def test_ledger_recipe_round_trips_config():
    """The ledger carries everything needed to rebuild each config."""
    dataset = _LEDGER["datasets"][0]
    case = dataset["cases"][0]
    cfg = validate.case_config(dataset, case)
    assert cfg.amplitude == pytest.approx(case["amplitude_p2p_mm"] / 2.0)
    assert cfg.wavelength == pytest.approx(case["wavelength_mm"])
    assert len(cfg.angles) == 14 and set(cfg.angles) == {0.0}
    assert cfg.material.name == dataset["material"]


def test_replace_preserves_ledger_predictions():
    """dataclasses.replace on a ledger config does not perturb the KD
    (guards the sweep/convergence helpers that clone configs)."""
    dataset = _LEDGER["datasets"][0]
    case = dataset["cases"][0]
    cfg = validate.case_config(dataset, case)
    kd1 = WrinkleAnalysis(cfg).run(analytical_only=True).analytical_knockdown
    kd2 = WrinkleAnalysis(replace(cfg)).run(
        analytical_only=True
    ).analytical_knockdown
    assert kd1 == pytest.approx(kd2, rel=1e-12)


# --------------------------------------------------------------------------- #
# Issue #161 — penetration-gate strength path (UD amplitude effect)
# --------------------------------------------------------------------------- #


def _gate_cases():
    for dataset in _LEDGER["datasets"]:
        if "penetration_gate" not in dataset:
            continue
        for case in dataset["cases"]:
            yield pytest.param(
                dataset, case, id=f"{dataset['name']}-{case['case']}"
            )


@pytest.mark.parametrize(("dataset", "case"), list(_gate_cases()))
def test_gate_matches_pinned_baseline(dataset, case):
    """Pin the calibrated penetration-gate knockdown (issue #161).

    The gate is the package's best UD strength predictor — the only
    analytical path sensitive to amplitude and through-thickness
    position independently of the peak angle. Before this guard it was
    entirely unpinned: a drift in the gate formula, the preset
    constants, or the position factor was invisible to CI.
    """
    predicted = validate.run_case_gate(dataset, case)
    pinned = case["expected_gate_kd"]
    tol = _LEDGER["rel_tolerance"]
    assert predicted == pytest.approx(pinned, rel=tol), (
        f"{case['case']} penetration-gate KD drifted from the pinned "
        f"baseline ({predicted} vs {pinned}). If intentional, re-pin via "
        f"'python scripts/validate.py --update' and explain the move."
    )


def _gate_kd_by_case() -> dict:
    dataset = next(
        d for d in _LEDGER["datasets"] if "penetration_gate" in d
    )
    return {
        c["case"]: (validate.run_case_gate(dataset, c), c["measured_kd"])
        for c in dataset["cases"]
    }


def test_issue_161_amplitude_trend_at_constant_angle():
    """The #161 acceptance criterion, as a permanent regression guard.

    S-M-2 / S-M-4 / S-M-5 share the same 20-degree peak angle but span
    amplitude 1.5 / 1.0 / 0.5 mm (measured KD 0.629 / 0.943 / 1.000 —
    a ~60% strength spread invisible to any angle-only model). The
    penetration gate must reproduce each within +/-15% relative KD and
    preserve the monotonic amplitude ordering.
    """
    kd = _gate_kd_by_case()
    trio = ["S-M-2", "S-M-4", "S-M-5"]
    for name in trio:
        pred, meas = kd[name]
        assert abs(pred - meas) / meas <= 0.15, (
            f"{name}: gate KD {pred:.3f} vs measured {meas:.3f} exceeds "
            f"the +/-15% acceptance band of issue #161"
        )
    # Larger amplitude at the same angle => lower strength.
    assert kd["S-M-2"][0] < kd["S-M-4"][0] < kd["S-M-5"][0]


def test_issue_161_angle_trend_not_degraded():
    """Companion guard: the angle series S-M-1/2/3 (10/20/30 degrees at
    fixed amplitude 1.5 mm) stays monotonic under the gate, and every
    Li 2025 case stays within the +/-20% parity band the README claims
    for the UD datasets."""
    kd = _gate_kd_by_case()
    assert kd["S-M-1"][0] > kd["S-M-2"][0] > kd["S-M-3"][0]
    for name, (pred, meas) in kd.items():
        assert abs(pred - meas) / meas <= 0.20, (
            f"{name}: gate KD {pred:.3f} vs measured {meas:.3f} outside "
            f"the +/-20% parity band"
        )


def test_gate_position_factor_reproduces_near_surface_case():
    """S-A-2 is S-M-2's geometry at z = 10/14: the ledger's z_frac plus
    the gate's position factor P(z) must reproduce the measured
    near-surface mildness (KD 0.981 vs mid-plane 0.629)."""
    kd = _gate_kd_by_case()
    pred_mid, _ = kd["S-M-2"]
    pred_surf, meas_surf = kd["S-A-2"]
    assert pred_surf > pred_mid + 0.2
    assert pred_surf == pytest.approx(meas_surf, abs=0.02)
