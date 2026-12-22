"""Tests for FailureEvaluator and LaminateFailureReport with LaRC05."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from wrinklefe.core.laminate import Laminate, LoadState
from wrinklefe.core.material import OrthotropicMaterial
from wrinklefe.failure.base import FailureResult
from wrinklefe.failure.evaluator import FailureEvaluator, LaminateFailureReport
from wrinklefe.failure.larc05 import LaRC05Criterion


@pytest.fixture
def x850_material():
    return OrthotropicMaterial()


@pytest.fixture
def evaluator():
    """Evaluator with LaRC05 criterion."""
    return FailureEvaluator([LaRC05Criterion()])


@pytest.fixture
def quasi_iso_laminate(x850_material):
    """[0/45/-45/90]2s laminate."""
    half_angles = [0, 45, -45, 90, 0, 45, -45, 90]
    return Laminate.symmetric(half_angles, material=x850_material, ply_thickness=0.183)


# ======================================================================
# FailureEvaluator creation tests
# ======================================================================

class TestFailureEvaluatorCreation:

    def test_creation_with_larc05(self):
        ev = FailureEvaluator([LaRC05Criterion()])
        assert len(ev.criteria) == 1

    def test_empty_criteria_raises(self):
        with pytest.raises(ValueError):
            FailureEvaluator([])

    def test_default_criteria_creates_larc05(self):
        ev = FailureEvaluator.default_criteria()
        assert len(ev.criteria) == 1
        assert ev.criteria[0].name == "larc05"


# ======================================================================
# evaluate_point tests
# ======================================================================

class TestEvaluatePoint:

    def test_returns_dict_with_larc05(self, evaluator, x850_material):
        stress = np.array([500.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        results = evaluator.evaluate_point(stress, x850_material)
        assert isinstance(results, dict)
        assert "larc05" in results

    def test_result_is_failure_result(self, evaluator, x850_material):
        stress = np.array([500.0, 30.0, 0.0, 0.0, 0.0, 50.0])
        results = evaluator.evaluate_point(stress, x850_material)
        assert isinstance(results["larc05"], FailureResult)

    def test_invalid_stress_shape_raises(self, evaluator, x850_material):
        stress = np.array([500.0, 0.0, 0.0])
        with pytest.raises(ValueError):
            evaluator.evaluate_point(stress, x850_material)

    def test_zero_stress_fi_zero(self, evaluator, x850_material):
        stress = np.zeros(6)
        results = evaluator.evaluate_point(stress, x850_material)
        assert results["larc05"].index < 1e-10


# ======================================================================
# evaluate_laminate tests
# ======================================================================

class TestEvaluateLaminate:

    def test_returns_laminate_failure_report(self, evaluator, quasi_iso_laminate):
        load = LoadState(Nx=-500.0)
        report = evaluator.evaluate_laminate(quasi_iso_laminate, load)
        assert isinstance(report, LaminateFailureReport)

    def test_report_has_fpf_for_larc05(self, evaluator, quasi_iso_laminate):
        load = LoadState(Nx=-500.0)
        report = evaluator.evaluate_laminate(quasi_iso_laminate, load)
        assert "larc05" in report.fpf

    def test_report_has_ply_failure_indices(self, evaluator, quasi_iso_laminate):
        load = LoadState(Nx=-500.0)
        report = evaluator.evaluate_laminate(quasi_iso_laminate, load)
        fi_arr = report.ply_failure_indices["larc05"]
        assert fi_arr.shape == (quasi_iso_laminate.n_plies,)

    def test_critical_ply_is_valid_index(self, evaluator, quasi_iso_laminate):
        load = LoadState(Nx=-1000.0)
        report = evaluator.evaluate_laminate(quasi_iso_laminate, load)
        assert 0 <= report.critical_ply < quasi_iso_laminate.n_plies

    def test_critical_criterion_is_larc05(self, evaluator, quasi_iso_laminate):
        load = LoadState(Nx=-1000.0)
        report = evaluator.evaluate_laminate(quasi_iso_laminate, load)
        assert report.critical_criterion == "larc05"

    def test_summary_returns_string(self, evaluator, quasi_iso_laminate):
        load = LoadState(Nx=-500.0)
        report = evaluator.evaluate_laminate(quasi_iso_laminate, load)
        summary = report.summary()
        assert isinstance(summary, str)
        assert len(summary) > 0


# ======================================================================
# evaluate_field tests
# ======================================================================

class TestEvaluateField:

    def test_evaluate_field_with_synthetic_data(self, x850_material):
        evaluator = FailureEvaluator([LaRC05Criterion()])
        n_elements = 10
        n_gauss = 4
        rng = np.random.default_rng(42)
        stress_field = rng.uniform(-100, 100, (n_elements, n_gauss, 6))
        materials = [x850_material]
        ply_ids = np.zeros(n_elements, dtype=int)

        fi_fields, mode_fields = evaluator.evaluate_field(stress_field, materials, ply_ids)

        assert isinstance(fi_fields, dict)
        assert "larc05" in fi_fields
        assert fi_fields["larc05"].shape == (n_elements, n_gauss)

    def test_evaluate_field_invalid_shape_raises(self, x850_material):
        evaluator = FailureEvaluator([LaRC05Criterion()])
        stress_field = np.zeros((5, 4, 3))  # wrong last dim
        materials = [x850_material]
        ply_ids = np.zeros(5, dtype=int)
        with pytest.raises(ValueError):
            evaluator.evaluate_field(stress_field, materials, ply_ids)

    def test_evaluate_field_mismatched_ply_ids_raises(self, x850_material):
        evaluator = FailureEvaluator([LaRC05Criterion()])
        stress_field = np.zeros((5, 4, 6))
        materials = [x850_material]
        ply_ids = np.zeros(3, dtype=int)  # wrong length
        with pytest.raises(ValueError):
            evaluator.evaluate_field(stress_field, materials, ply_ids)

    def test_evaluate_field_zero_stress(self, x850_material):
        evaluator = FailureEvaluator([LaRC05Criterion()])
        stress_field = np.zeros((3, 2, 6))
        materials = [x850_material]
        ply_ids = np.zeros(3, dtype=int)
        fi_fields, mode_fields = evaluator.evaluate_field(stress_field, materials, ply_ids)
        assert_allclose(fi_fields["larc05"], 0.0, atol=1e-12)

    def test_evaluate_field_with_fiber_angles(self, x850_material):
        evaluator = FailureEvaluator([LaRC05Criterion()])
        n_elements = 5
        n_gauss = 2
        stress_field = np.zeros((n_elements, n_gauss, 6))
        stress_field[:, :, 0] = -800.0  # compression
        materials = [x850_material]
        ply_ids = np.zeros(n_elements, dtype=int)
        fiber_angles = np.array([0.0, 0.05, 0.10, 0.15, 0.20])

        fi_fields, mode_fields = evaluator.evaluate_field(
            stress_field, materials, ply_ids, fiber_angles=fiber_angles
        )

        # Higher misalignment should give higher FI
        fi_means = fi_fields["larc05"].mean(axis=1)
        assert fi_means[-1] > fi_means[0], "Higher misalignment should increase FI"

    def test_evaluate_field_returns_modes(self, x850_material):
        evaluator = FailureEvaluator([LaRC05Criterion()])
        stress_field = np.zeros((3, 2, 6))
        stress_field[:, :, 0] = -800.0  # compression
        materials = [x850_material]
        ply_ids = np.zeros(3, dtype=int)
        fiber_angles = np.array([0.1, 0.1, 0.1])

        fi_fields, mode_fields = evaluator.evaluate_field(
            stress_field, materials, ply_ids, fiber_angles=fiber_angles
        )

        assert "larc05" in mode_fields
        assert mode_fields["larc05"].shape == (3, 2)
        assert mode_fields["larc05"][0, 0] in (
            "fiber_kinking", "matrix_tension", "matrix_compression"
        )


class TestBatchedLaminateEvaluation:
    """evaluate_laminate and strength_ratio_envelope batch criteria whose
    field path is exact (FIELD_PATH_IS_EXACT) through evaluate_field. The
    batch must reproduce the per-ply evaluate() results exactly."""

    @pytest.fixture
    def laminate(self):
        mat = OrthotropicMaterial()
        return Laminate.from_angles(
            [0, 45, -45, 90, 90, -45, 45, 0], mat, ply_thickness=0.183
        )

    def test_report_matches_per_ply_evaluate(self, laminate):
        crit = LaRC05Criterion()
        assert crit.FIELD_PATH_IS_EXACT
        load = LoadState(Nx=-600.0, Ny=150.0, Nxy=80.0)
        ctxs = [{"misalignment_angle": 0.01 * k} for k in range(8)]
        report = FailureEvaluator([crit]).evaluate_laminate(
            laminate, load, ply_contexts=ctxs
        )
        # The evaluator adds each ply's thickness and position.
        ctxs = [{**ply, **ctx} for ply, ctx in zip(
            laminate.in_situ_contexts(), ctxs, strict=True)]
        for k in range(laminate.n_plies):
            s = laminate.ply_stresses_local(load, k, position="mid")
            stress = np.array([s[0], s[1], 0.0, 0.0, 0.0, s[2]])
            ref = crit.evaluate(stress, laminate.plies[k].material, ctxs[k])
            assert report.ply_failure_indices["larc05"][k] == ref.index
        fpf = report.fpf["larc05"]
        s = laminate.ply_stresses_local(load, fpf["ply"], position="mid")
        ref = crit.evaluate(
            np.array([s[0], s[1], 0.0, 0.0, 0.0, s[2]]),
            laminate.plies[fpf["ply"]].material, ctxs[fpf["ply"]],
        )
        assert fpf["load_factor"] == ref.reserve_factor
        assert fpf["mode"] == ref.mode

    def test_envelope_points_are_the_fpf_load_factor(self, laminate):
        ev = FailureEvaluator([LaRC05Criterion()])
        env = ev.strength_ratio_envelope(laminate, "Nx-Ny", n_points=8)
        for i, theta in enumerate(np.linspace(0, 2 * np.pi, 8, endpoint=False)):
            load = LoadState(Nx=np.cos(theta), Ny=np.sin(theta))
            sr = ev.evaluate_laminate(laminate, load).fpf["larc05"]["load_factor"]
            assert np.hypot(*env["larc05"][i]) == pytest.approx(sr, rel=1e-12)
