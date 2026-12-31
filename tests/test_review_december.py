"""Faults found by reviewing the changes of versions 1.6.0 and later."""

from __future__ import annotations

import json
import logging

import numpy as np
import pytest

import wrinklefe.core.fit as fit_module
from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis
from wrinklefe.analysis._fe_report import _fe_failure_report
from wrinklefe.core.fit import fit_profile
from wrinklefe.core.laminate import Laminate, LoadState
from wrinklefe.core.material import MaterialLibrary, OrthotropicMaterial
from wrinklefe.core.mesh import WrinkleMesh
from wrinklefe.core.morphology import WrinkleConfiguration
from wrinklefe.core.wrinkle import GaussianSinusoidal
from wrinklefe.failure.evaluator import FailureEvaluator
from wrinklefe.failure.larc05 import LaRC05Criterion, with_resin
from wrinklefe.failure.max_strain import MaxStrainCriterion
from wrinklefe.failure.max_stress import MaxStressCriterion
from wrinklefe.failure.progressive import PlyDiscount
from wrinklefe.failure.tsai_hill import TsaiHillCriterion
from wrinklefe.goalseek import find_critical_value
from wrinklefe.solver.boundary import BoundaryHandler
from wrinklefe.solver.progressive_damage import ProgressiveDamageSolver

QI8 = [0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]
IM7 = MaterialLibrary().get("IM7_8552")


def _run(**fields):
    return WrinkleAnalysis(AnalysisConfig(**{
        "angles": QI8, "amplitude": 0.15, "nx": 12, "ny": 2, **fields})).run()


# --- cure stress ------------------------------------------------------

def test_a_cure_that_fails_the_flat_laminate_is_reported_not_a_crash(caplog):
    with caplog.at_level(logging.WARNING):
        result = _run(delta_T=-400.0)
    assert result.fe_failure_report_pristine.fpf["larc05"]["load_factor"] == 0.0
    assert result.retention_degenerate["larc05"]
    assert "before any load is applied" in caplog.text
    assert "cannot fail" not in caplog.text


def test_a_ply_cracked_by_the_cure_and_relieved_by_the_load_is_found():
    """Ten elements of one ply; the cure fails one that the load relieves,
    and the other nine rank above it at the applied load."""
    shape = (10, 8, 6)
    cure, load = np.zeros(shape), np.zeros(shape)
    load[:, :, 1] = 0.5 * IM7.Yt
    cure[0, :, 1], load[0, :, 1] = 1.2 * IM7.Yt, -1.1 * IM7.Yt
    stress = cure + load
    evaluator = FailureEvaluator([MaxStressCriterion()])
    ids = np.zeros(10, dtype=int)
    index, modes = evaluator.evaluate_field(stress, [IM7], ids)
    report = _fe_failure_report(
        evaluator, stress, [IM7], ids, ids, 1, index, modes,
        fixed_stress=cure)
    assert report.fpf["max_stress"]["load_factor"] == 0.0


def test_a_cohesive_run_holds_the_cure_stress_fixed_too():
    """Far below any opening the interfaces only add a little compliance, so
    the factor is that of the bonded coupon."""
    fields = dict(delta_T=-150.0, applied_strain=-0.001)
    bonded = _run(**fields).fe_failure_report.fpf["larc05"]["load_factor"]
    cohesive = _run(
        **fields, enable_czm=True, czm_n_load_increments=2,
    ).fe_failure_report.fpf["larc05"]["load_factor"]
    assert cohesive == pytest.approx(bonded, rel=0.03)


# --- pocket resin -----------------------------------------------------

def test_strength_fades_with_the_resin_share():
    criterion = LaRC05Criterion()
    ply = {"ply_thickness": 0.183, "ply_position": "embedded"}
    assert with_resin(ply, 0.0) is ply
    in_situ = np.array(criterion._in_situ_strengths(IM7, 0.183, "embedded"))
    own = np.array([IM7.Yt, IM7.S12])
    for share in (0.0, 0.02, 0.5, 1.0):
        np.testing.assert_allclose(
            criterion._in_situ_strengths(IM7, 0.183, "embedded", share),
            in_situ + share * (own - in_situ))
    stress = np.array([-300.0, 30.0, 0.0, 0.0, 20.0, 60.0])
    contexts = [with_resin(ply, share) for share in (0.0, 0.3, 1.0)]
    field, _modes = criterion.evaluate_field_indices(
        np.tile(stress, (3, 1)), IM7, contexts)
    np.testing.assert_allclose(field, [
        criterion.evaluate(stress, IM7, context).index for context in contexts])
    assert field[0] < field[1] < field[2]


@pytest.mark.parametrize("fields", [
    {"enable_resin_pocket": True},
    {"enable_vf_gradient": True, "morphology": "tool_flat"},
])
def test_an_element_keeps_its_ply_strength_but_for_its_resin(fields):
    """A ply adjusted for its fibre volume holds no pocket resin at all."""
    analysis = WrinkleAnalysis(AnalysisConfig(
        angles=QI8, amplitude=0.2, nx=24, ny=2, **fields))
    result = analysis.run()
    mesh, laminate = result.mesh, result.laminate
    _evaluator, _materials, ids, contexts = analysis._failure_eval_inputs(
        laminate, mesh)
    solver = ProgressiveDamageSolver(mesh, laminate, applied_strain=-0.01)
    _m, solver_ids, solver_contexts = solver._effective_materials()
    plies = laminate.in_situ_contexts()
    assert mesh.resin_blend_materials
    for e in mesh.resin_blend_materials:
        share = 0.0 if mesh.resin_blend is None else float(mesh.resin_blend[e])
        expected = with_resin(plies[int(mesh.ply_ids[e])], share)
        assert contexts[ids[e]] == expected
        assert solver_contexts[solver_ids[e]] == expected


# --- moment on a wavy face --------------------------------------------

@pytest.mark.parametrize(("load", "axis"), [
    (LoadState(Mx=20.0), 0), (LoadState(My=20.0), 1)])
def test_a_moment_does_not_pull_on_the_crests_of_a_wave(load, axis):
    laminate = Laminate.from_angles([0.0] * 8, IM7, 0.183)
    wave = GaussianSinusoidal(
        amplitude=0.5, wavelength=16.0, width=30.0, center=12.0)
    mesh = WrinkleMesh(
        laminate, WrinkleConfiguration.from_morphology_name(
            "uniform", wave, interface1=3, interface2=4),
        Lx=24.0, Ly=10.0, nx=24, ny=4, nz_per_ply=1).generate()
    force = BoundaryHandler(mesh).get_force_dofs(
        BoundaryHandler.load_state_to_bcs(load, mesh)).reshape(-1, 3)[:, axis]
    size = mesh.domain_size
    face = np.isclose(mesh.nodes[:, axis], size[axis])
    along = mesh.nodes[:, 1 - axis].round(6)
    for station in np.unique(along):
        assert force[face & (along == station)].sum() == pytest.approx(
            0.0, abs=1e-9)
    assert (force * mesh.nodes[:, 2])[face].sum() == pytest.approx(
        20.0 * size[1 - axis], rel=1e-9)


# --- fitting a dip ----------------------------------------------------

def _dip(tilt=0.0):
    x = np.linspace(0.0, 60.0, 241)
    shape = 0.3 * np.exp(-((x - 30.0) / 8.0) ** 2) * np.cos(
        2.0 * np.pi * (x - 30.0) / 16.0)
    noise = np.random.default_rng(1).normal(0.0, 0.003, x.size)
    return x, tilt * x - shape + noise


@pytest.mark.parametrize("tilt", [-0.1, 0.0, 0.05, 0.2])
def test_a_tilt_does_not_hide_a_dip(tilt):
    result = fit_profile(*_dip(tilt))
    assert result.downward
    assert result.amplitude == pytest.approx(0.3, rel=0.03)
    assert result.trend_coeffs[0] == pytest.approx(tilt, abs=1e-3)


def test_a_dip_is_fitted_when_the_rising_fit_fails(monkeypatch):
    x, z = _dip()
    fit = fit_module._fit_rising

    def fails_upward(x, trace, *args):
        if np.array_equal(trace, z):
            raise RuntimeError("did not converge")
        return fit(x, trace, *args)

    monkeypatch.setattr(fit_module, "_fit_rising", fails_upward)
    assert fit_profile(x, z).downward

    def fails(*args):
        raise RuntimeError("did not converge")

    monkeypatch.setattr(fit_module, "_fit_rising", fails)
    with pytest.raises(RuntimeError, match="did not converge"):
        fit_profile(x, z)


def test_analysing_a_dip_says_to_turn_the_part_over(caplog):
    x, z = _dip()
    with caplog.at_level(logging.WARNING):
        fit_profile(x, -z).to_config_kwargs()
        assert not caplog.text
        fit_profile(x, z).to_config_kwargs()
    assert "reverse the ply order" in caplog.text


# --- options that did something else ----------------------------------

def test_a_taper_across_the_width_is_centred():
    mesh = _run(
        amplitude_profile="gaussian", amplitude_profile_axis="y", ny=4).mesh
    y = mesh.nodes[:, 1].round(6)
    steepest = np.array([
        np.abs(mesh.fiber_angles[y == row]).max() for row in np.unique(y)])
    np.testing.assert_allclose(steepest, steepest[::-1], rtol=1e-9)
    assert steepest.argmax() == 2
    assert steepest[0] < 0.6 * steepest[2]


@pytest.mark.parametrize("fields", [
    {"delta_T": -155.0},
    {"delta_T": -155.0, "applied_strain": -0.001},
    {"load_state": LoadState(Nx=-500.0)},
])
def test_modulus_retention_is_a_stiffness_ratio_for_any_load(fields):
    plain, other = _run(), _run(**fields)
    assert other.modulus_retention == pytest.approx(
        plain.modulus_retention, rel=1e-6)
    assert other.modulus_retention_global == pytest.approx(
        plain.modulus_retention_global, rel=1e-6)
    assert not other.modulus_retention_failed


def test_a_tool_flat_config_runs_and_sweeps_analytically():
    config = AnalysisConfig(morphology="tool_flat", amplitude=0.2)
    assert config.enable_surface_resin_pockets
    alone = WrinkleAnalysis(config).run(analytical_only=True)
    swept = WrinkleAnalysis.parametric_sweep(
        config, "amplitude", [0.1, 0.2], analytical_only=True)
    assert swept[-1].analytical_knockdown == alone.analytical_knockdown
    direct = AnalysisConfig(
        morphology="tool_flat", amplitude=0.2, analytical_only=True)
    assert WrinkleAnalysis(direct).run().analytical_knockdown == (
        alone.analytical_knockdown)


@pytest.mark.parametrize("criterion", [
    MaxStrainCriterion(), TsaiHillCriterion()])
@pytest.mark.parametrize(("component", "lowered", "kept"), [
    (1, "E2", "G13"), (2, "G13", "E2")])
def test_ply_discount_knows_the_labels_of_every_criterion(
        criterion, component, lowered, kept):
    stress = np.zeros(6)
    stress[component] = 100.0
    failure = criterion.evaluate(stress, IM7)
    assert failure.index > 1.0
    after = PlyDiscount(0.01).degrade(IM7, failure)
    assert getattr(after, lowered) == pytest.approx(
        0.01 * getattr(IM7, lowered))
    assert getattr(after, kept) == getattr(IM7, kept)
    assert after.E3 == pytest.approx(0.01 * IM7.E3)


@pytest.mark.parametrize("length", [0, 300, 900, 5000])
def test_a_library_is_read_from_text_of_any_length(length, tmp_path):
    card = {**OrthotropicMaterial(name="MINE").to_dict(), "E1": 123456.0}
    text = " " * 2 + json.dumps({"MINE": card}) + " " * length
    assert MaterialLibrary.from_json(text).get("MINE").E1 == 123456.0
    short = json.dumps({"MINE": {"E1": 123456.0}}) + " " * length
    assert MaterialLibrary.from_json(short).get("MINE").E1 == 123456.0
    path = tmp_path / "library.json"
    path.write_text(text, encoding="utf-8")
    assert MaterialLibrary.from_json(path).get("MINE").E1 == 123456.0
    assert MaterialLibrary.from_json(str(path)).get("MINE").E1 == 123456.0


@pytest.mark.parametrize("wavelength", [16, 16.0, np.float64(16.0)])
def test_a_whole_number_length_can_be_searched(wavelength):
    # 0.6, not 0.8: since issue #565 the bending bound caps this
    # whole-thickness wave at 0.663 whatever its wavelength.
    found = find_critical_value(
        AnalysisConfig(wavelength=wavelength, morphology="uniform"),
        parameter="wavelength", target_knockdown=0.6).critical_value
    assert found == pytest.approx(14.04, abs=0.05)
    capped = find_critical_value(
        AnalysisConfig(wavelength=wavelength, morphology="uniform"),
        parameter="wavelength", target_knockdown=0.8)
    assert capped.critical_value is None
    assert capped.status == "target_unreachable"


def test_a_count_still_cannot_be_searched():
    with pytest.raises(ValueError, match="integer"):
        find_critical_value(
            AnalysisConfig(), parameter="nx", target_knockdown=0.8)
