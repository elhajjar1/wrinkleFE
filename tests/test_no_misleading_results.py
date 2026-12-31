"""Results that were computed but did not mean what they said (1.5.1).

Each test failed on 1.5.0: a ply's strength shown as the laminate's,
failure indices taken mid-ply in bending, a load factor that scaled the
cure stress with the load, cohesive-zone runs that reported no stiffness
loss or the wrong failure load, and a goal seek that missed a dip.
"""

from __future__ import annotations

import numpy as np
import pytest

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis, WrinkleSpec
from wrinklefe.core.laminate import Laminate, LoadState
from wrinklefe.core.material import MaterialLibrary
from wrinklefe.failure.evaluator import FailureEvaluator
from wrinklefe.failure.max_stress import MaxStressCriterion
from wrinklefe.goalseek import find_critical_value

QI8 = [0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]
PLY = 0.183


@pytest.fixture(scope="module")
def im7():
    return MaterialLibrary().get("IM7_8552")


def _closed_form(**fields):
    return WrinkleAnalysis(AnalysisConfig(analytical_only=True, **fields)).run()


# ----------------------------------------------------------------------
# Strength in MPa
# ----------------------------------------------------------------------

def test_the_mpa_strength_says_whose_it_is():
    """1200 MPa was printed as the strength of a quasi-isotropic laminate."""
    ud = _closed_form(angles=[0.0] * 8, amplitude=0.1)
    qi = _closed_form(angles=QI8, amplitude=0.1)
    assert ud.analytical_strength_basis == "laminate"
    assert "Predicted strength:" in ud.summary()
    assert qi.analytical_strength_basis == "0-degree ply"
    assert "0-degree ply strength:" in qi.summary()
    assert "Predicted strength:" not in qi.summary()


@pytest.mark.parametrize("angles", [[45.0, -45.0, -45.0, 45.0], [90.0] * 8])
@pytest.mark.parametrize("fields", [
    {}, {"loading": "tension"}, {"morphology": "graded"},
    {"wrinkles": [WrinkleSpec(amplitude=0.6, wavelength=10.0, width=8.0,
                              ply_interface=1)]},
])
def test_a_layup_without_a_0_degree_ply_is_out_of_scope(angles, fields, caplog):
    """Issue #573: "no strength loss" and a 1200 MPa strength, unexplained."""
    from wrinklefe.io.export import build_analysis_summary, render_summary_markdown
    from wrinklefe.io.results import results_to_dict

    result = _closed_form(
        **{"angles": angles, "amplitude": 0.6, "wavelength": 10.0, **fields})
    assert result.analytical_knockdown == 1.0  # the number is not changed
    assert result.layup_out_of_scope
    assert "no 0-degree ply" in result.layup_scope_caveat
    assert "no 0-degree ply" in caplog.text
    assert "WARNING (layup out of scope)" in result.summary()
    assert "0-degree ply strength:" not in result.summary()
    assert "Predicted strength:     none" in result.summary()

    document = results_to_dict(result)
    assert document["scope"]["layup_out_of_scope"] is True
    assert document["scope"]["layup_scope_caveat"] == result.layup_scope_caveat
    basis = document["analytical"]["analytical_strength_basis"]
    assert basis == "no 0-degree ply"

    text = render_summary_markdown(build_analysis_summary(
        defect={"layup": angles},
        engineering={"analytical_knockdown": 1.0,
                     "analytical_strength_MPa": 1200.0},
        warnings=result.validity_warnings()))
    assert "**Layup outside the scope of the closed-form models:**" in text
    assert "Predicted strength: none" in text


def test_the_layup_caveat_allows_for_the_bending_bound():
    """It said "no strength loss" beside a knockdown of 0.25."""
    result = _closed_form(angles=[45.0, -45.0, -45.0, 45.0], amplitude=0.6,
                          wavelength=10.0, morphology="uniform")
    assert result.governing_bound == "bending"
    assert result.analytical_knockdown < 0.3
    assert result.layup_out_of_scope
    assert "bending of a whole-thickness wave" in result.layup_scope_caveat
    assert "no strength loss" not in result.layup_scope_caveat


def test_tables_do_not_apply_the_knockdown_of_an_uncovered_layup(
    tmp_path, capsys,
):
    """The note under the table told the reader to apply the knockdown."""
    from wrinklefe.cli import main
    from wrinklefe.stochastic import probabilistic_analysis

    config = AnalysisConfig(angles=[45.0, -45.0, -45.0, 45.0],
                            analytical_only=True)
    path = tmp_path / "case.json"
    config.save(path)
    main(["compare", "--config", str(path), "--analytical-only"])
    printed = " ".join(capsys.readouterr().out.split())
    assert "do not use the knockdown" in printed
    assert "Apply the knockdown" not in printed

    summary = probabilistic_analysis(
        config, {"amplitude": ("uniform", 0.1, 0.2)}, n_samples=4).summary()
    assert "none (no 0-degree ply)" in summary
    assert "0-deg ply [MPa]" not in summary


def test_the_layup_scope_flag_is_only_for_a_wrinkle_the_models_miss():
    """Not for a flat laminate, a layup with 0-degree plies, or a gate."""
    from wrinklefe.core.penetration_gate import GATE_LI2025_VACBAG

    for fields in (
        dict(angles=[90.0] * 8, amplitude=0.0),
        dict(angles=QI8, amplitude=0.6),
        dict(angles=[90.0] * 8, amplitude=0.6,
             penetration_gate=GATE_LI2025_VACBAG),
    ):
        result = _closed_form(wavelength=10.0, **fields)
        assert not result.layup_out_of_scope
        assert result.layup_scope_caveat is None


def test_an_mpa_target_needs_a_unidirectional_layup():
    qi = AnalysisConfig(angles=QI8, analytical_only=True)
    with pytest.raises(ValueError, match="needs a unidirectional layup"):
        find_critical_value(qi, target_strength_MPa=900.0)
    with pytest.raises(ValueError, match="needs a unidirectional layup"):
        find_critical_value(qi, target_knockdown=0.9,
                            objective="strength_MPa")
    ud = AnalysisConfig(angles=[0.0] * 12, analytical_only=True)
    assert find_critical_value(ud, target_strength_MPa=900.0).status == "converged"


def test_the_exports_carry_the_basis():
    import json

    from wrinklefe.io.export import build_analysis_summary
    from wrinklefe.io.results import results_to_dict

    document = json.dumps(
        results_to_dict(_closed_form(angles=QI8, amplitude=0.1)))
    assert '"analytical_strength_basis": "0-degree ply"' in document
    for layup, basis in ((QI8, "0-degree ply"), ([0.0] * 4, "laminate")):
        summary = build_analysis_summary(
            defect={"layup": layup},
            engineering={"analytical_knockdown": 0.8})
        assert summary["engineering_analysis"][
            "predicted_strength_basis"] == basis


@pytest.mark.parametrize("command", ["compare", "sweep"])
def test_the_tables_explain_their_mpa_column(command, capsys):
    from wrinklefe.cli import main

    args = {
        "compare": ["compare", "--analytical-only"],
        "sweep": ["sweep", "--parameter", "amplitude", "--min", "0.1",
                  "--max", "0.2", "--steps", "2", "--analytical-only"],
    }[command]
    main(args)
    assert "0-degree ply strength" in " ".join(capsys.readouterr().out.split())


# ----------------------------------------------------------------------
# Laminate failure report under bending
# ----------------------------------------------------------------------

def _hand_load_factor(laminate, material, load):
    """Max-stress load factor over both faces of every ply, from ABD."""
    z = np.linspace(-0.5, 0.5, laminate.n_plies + 1) * laminate.total_thickness
    strain = np.linalg.solve(laminate.abd_matrix(), np.array(
        [load.Nx, load.Ny, load.Nxy, load.Mx, load.My, load.Mxy], float))
    nu21 = material.nu12 * material.E2 / material.E1
    d = 1.0 - material.nu12 * nu21
    Q = np.array([
        [material.E1 / d, material.nu12 * material.E2 / d, 0.0],
        [material.nu12 * material.E2 / d, material.E2 / d, 0.0],
        [0.0, 0.0, material.G12],
    ])
    worst = 0.0
    for k, ply in enumerate(laminate.plies):
        c, s = np.cos(np.radians(ply.angle)), np.sin(np.radians(ply.angle))
        T = np.array([[c * c, s * s, c * s], [s * s, c * c, -c * s],
                      [-2 * c * s, 2 * c * s, c * c - s * s]])
        for face in (z[k], z[k + 1]):
            s1, s2, t12 = Q @ T @ (strain[:3] + face * strain[3:])
            worst = max(
                worst,
                s1 / material.Xt, -s1 / material.Xc,
                s2 / material.Yt, -s2 / material.Yc,
                abs(t12) / material.S12,
            )
    return 1.0 / worst


@pytest.mark.parametrize("angles, load", [
    ([0.0], LoadState(Mx=10.0)),
    ([0.0, 90.0, 90.0, 0.0], LoadState(Mx=10.0)),
    (QI8, LoadState(Mx=10.0, My=3.0)),
    ([0.0, 0.0, 90.0, 90.0], LoadState(Nx=-100.0)),
])
def test_bending_is_evaluated_at_the_ply_faces(im7, angles, load):
    """A single ply in bending could not fail: its mid-plane is unstressed."""
    laminate = Laminate.from_angles(angles, im7, PLY)
    report = FailureEvaluator([MaxStressCriterion()]).evaluate_laminate(
        laminate, load)
    assert report.fpf["max_stress"]["load_factor"] == pytest.approx(
        _hand_load_factor(laminate, im7, load), rel=1e-9)


def test_membrane_loads_are_unchanged(im7):
    """No curvature: every position through a ply has the same stress."""
    laminate = Laminate.from_angles(QI8, im7, PLY)
    load = LoadState(Nx=-500.0, Nxy=40.0)
    evaluator = FailureEvaluator.default_criteria()
    report = evaluator.evaluate_laminate(laminate, load)
    fi, rf, _modes = evaluator._ply_results_at(laminate, [load], None, "mid")
    for name in fi:
        np.testing.assert_array_equal(
            report.ply_failure_indices[name], fi[name][0])
        np.testing.assert_array_equal(
            report.ply_reserve_factors[name], rf[name][0])


# ----------------------------------------------------------------------
# Load factor with a cure stress
# ----------------------------------------------------------------------

def test_the_load_factor_leaves_the_cure_stress_alone():
    """Re-solving at the reported factor must land on first failure."""
    case = dict(angles=QI8, amplitude=0.1, nx=8, ny=2, nz_per_ply=1,
                delta_T=-150.0)

    def run(factor):
        return WrinkleAnalysis(AnalysisConfig(
            load_state=LoadState(Nx=-300.0 * factor), **case)).run()

    factor = run(1.0).load_state_factor
    at_failure = run(factor)
    gauge = at_failure.mesh.gauge_elements()
    assert max(
        float(np.max(fi[gauge].mean(axis=1)))
        for fi in at_failure.failure_indices.values()
    ) == pytest.approx(1.0, rel=2e-3)
    assert at_failure.load_state_factor == pytest.approx(1.0, rel=1e-4)


# ----------------------------------------------------------------------
# Cohesive-zone runs
# ----------------------------------------------------------------------

CZM = dict(angles=[0.0] * 6, amplitude=0.2, wavelength=16.0, width=12.0,
           nx=12, ny=2, nz_per_ply=1)


@pytest.fixture(scope="module")
def cohesive_run():
    return WrinkleAnalysis(AnalysisConfig(
        enable_czm=True, applied_strain=-0.001, czm_n_load_increments=2,
        **CZM)).run()


def test_a_cohesive_run_reports_the_stiffness_loss(cohesive_run):
    """Both retentions were 1.0, the default of a field nobody filled."""
    linear = WrinkleAnalysis(
        AnalysisConfig(applied_strain=-0.001, **CZM)).run()
    assert linear.modulus_retention_global < 0.999
    assert cohesive_run.modulus_retention_global == pytest.approx(
        linear.modulus_retention_global, rel=1e-9)
    assert cohesive_run.modulus_retention == pytest.approx(
        linear.modulus_retention, rel=1e-9)


def test_a_completed_run_is_at_full_load(cohesive_run):
    assert cohesive_run.czm_converged
    assert cohesive_run.czm_load_fraction == 1.0
    assert "Stopped early" not in cohesive_run.summary()
    from wrinklefe.io.results import results_to_dict

    assert results_to_dict(cohesive_run)["cohesive_zone"] == {
        "converged": True, "load_fraction": 1.0}


def test_a_run_that_stops_early_scales_its_load_factor(cohesive_run):
    """Stopped at 0.2 of the load, it reported 1.07 for a 0.21 failure."""
    import copy

    stopped = copy.copy(cohesive_run)
    stopped.fe_failure_report = copy.deepcopy(cohesive_run.fe_failure_report)
    stopped.czm_converged = False
    stopped.czm_load_displacement = np.array([[0.1, 1.0], [0.2, 2.0]])
    before = cohesive_run.fe_failure_report
    WrinkleAnalysis._express_at_full_load(stopped)
    assert stopped.czm_load_fraction == 0.2
    for name in before.fpf:
        assert stopped.fe_failure_report.fpf[name][
            "load_factor"] == pytest.approx(
                0.2 * before.fpf[name]["load_factor"])
        np.testing.assert_allclose(
            stopped.fe_failure_report.ply_reserve_factors[name],
            0.2 * before.ply_reserve_factors[name])
    assert "at 20.0% of the applied strain" in stopped.summary()

    stopped.czm_load_displacement = np.empty((0, 2))
    WrinkleAnalysis._express_at_full_load(stopped)
    assert stopped.czm_load_fraction == 0.0
    assert stopped.fe_failure_report is None


# ----------------------------------------------------------------------
# Goal seek
# ----------------------------------------------------------------------

def test_goal_seek_finds_a_dip_between_scan_points():
    """It said no wavelength in 1 to 90 mm fails 0.7; 2.75 mm gives 0.55."""
    base = AnalysisConfig(morphology="graded", amplitude=0.366,
                          analytical_only=True)
    result = find_critical_value(
        base, parameter="wavelength", target_knockdown=0.7,
        bracket=(1.0, 90.0))
    assert min(result.scan_objectives) > 0.7  # the scan alone misses it
    assert min(ev.objective for ev in result.evaluations) < 0.7
    assert result.status == "non_monotonic"
    assert "2 sign changes" in result.message
    assert result.message in result.summary()


def test_goal_seek_still_reports_a_criterion_nothing_violates():
    base = AnalysisConfig(angles=[0.0] * 12, amplitude=0.2, width=8.0,
                          analytical_only=True)
    result = find_critical_value(
        base, parameter="amplitude", target_knockdown=0.5,
        bracket=(0.0, 0.05))
    assert result.status == "no_crossing"
    assert "searched around the lowest" in result.message
