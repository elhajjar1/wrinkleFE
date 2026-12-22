"""A load factor is one thing: the factor on the applied load at which the
first ply fails, with the cure stress left as it is.

``load_state_factor`` was searched for from the most loaded integration
point and the reports from element means, so one combined-load run printed
two first-failure factors, up to a third apart. The reports also scaled the
cure stress with the load.
"""

from __future__ import annotations

import numpy as np
import pytest

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis
from wrinklefe.core.laminate import Laminate, LoadState
from wrinklefe.core.material import MaterialLibrary
from wrinklefe.failure.evaluator import FailureEvaluator
from wrinklefe.failure.max_stress import MaxStressCriterion

QI8 = [0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]
MATERIAL = MaterialLibrary().get("IM7_8552")


def _run(**fields):
    return WrinkleAnalysis(AnalysisConfig(**{
        "angles": QI8, "amplitude": 0.15, "nx": 12, "ny": 2, **fields})).run()


@pytest.mark.parametrize("delta_T", [0.0, -150.0])
@pytest.mark.parametrize("state", [
    LoadState(Nx=-300.0), LoadState(Nx=-300.0, Nxy=100.0),
    LoadState(Nx=200.0, Ny=100.0),
])
def test_a_combined_load_run_reports_one_factor(state, delta_T):
    result = _run(load_state=state, delta_T=delta_T)
    wrinkled = result.fe_failure_report.fpf["larc05"]["load_factor"]
    flat = result.fe_failure_report_pristine.fpf["larc05"]["load_factor"]
    assert result.load_state_factor == wrinkled
    assert result.load_state_factor_pristine == flat
    assert result.load_state_factor_knockdown == wrinkled / flat
    assert result.retention_factors["larc05"] == pytest.approx(
        min(wrinkled / flat, 1.0))


@pytest.mark.parametrize("loading", ["compression", "tension"])
def test_loading_to_the_factor_fails_the_cured_coupon(loading):
    """Solved again at the factor, the FE index is 1 (it was not, while the
    cure stress was scaled too)."""
    strain = -0.004 if loading == "compression" else 0.002
    case = dict(loading=loading, delta_T=-120.0)
    first = _run(applied_strain=strain, **case)
    factor = first.fe_failure_report.fpf["larc05"]["load_factor"]
    again = _run(applied_strain=strain * factor, **case)
    assert again.fe_failure_report.fpf["larc05"]["load_factor"] == (
        pytest.approx(1.0, abs=1e-4))
    index = again.failure_indices["larc05"][again.mesh.gauge_elements()]
    assert index.mean(axis=1).max() == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("criteria", [None, [MaxStressCriterion()]])
@pytest.mark.parametrize("load", [
    LoadState(Nx=-300.0, delta_T=-150.0), LoadState(Nx=200.0, delta_T=-150.0),
    LoadState(Nx=100.0, Mx=30.0, delta_T=-150.0),
])
def test_the_laminate_report_agrees_with_itself_at_its_factor(criteria, load):
    laminate = Laminate.from_angles(QI8, MATERIAL, 0.125)
    evaluator = (FailureEvaluator.default_criteria() if criteria is None
                 else FailureEvaluator(criteria))
    report = evaluator.evaluate_laminate(laminate, load)
    for name, entry in report.fpf.items():
        at_failure = LoadState(
            Nx=load.Nx * entry["load_factor"],
            Mx=load.Mx * entry["load_factor"], delta_T=load.delta_T)
        again = evaluator.evaluate_laminate(laminate, at_failure)
        assert again.ply_failure_indices[name].max() == pytest.approx(
            1.0, abs=1e-5)


def test_a_cure_that_cracks_a_ply_leaves_no_load_factor():
    laminate = Laminate.from_angles(QI8, MATERIAL, 0.125)
    report = FailureEvaluator.default_criteria().evaluate_laminate(
        laminate, LoadState(Nx=100.0, delta_T=-900.0))
    assert report.fpf["larc05"]["load_factor"] == 0.0


def test_a_temperature_change_alone_is_the_load():
    laminate = Laminate.from_angles(QI8, MATERIAL, 0.125)
    evaluator = FailureEvaluator.default_criteria()
    factor = evaluator.evaluate_laminate(
        laminate, LoadState(delta_T=-100.0)).fpf["larc05"]["load_factor"]
    assert np.isfinite(factor) and factor > 1.0
    assert evaluator.evaluate_laminate(
        laminate, LoadState(delta_T=-100.0 * factor)
    ).ply_failure_indices["larc05"].max() == pytest.approx(1.0, abs=1e-5)
