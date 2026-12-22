"""A reserve factor is the load factor to failure, for every criterion.

Scaling the stress by the reported reserve factor must put the failure
index at exactly 1.  Two things broke that:

* ``HashinCriterion`` took the reserve factor of whichever mode had the
  largest index at the applied load.  Matrix compression does not scale
  linearly with the load, so it can fail first while a fibre mode looks
  dominant: in 22 of 400 random states the reported value was too high,
  in one case 6.76 where the index at that load was already 4.2.
* The per-ply export wrote ``1 / FI``.  That is the reserve factor only
  for an index linear in the load, which LaRC05 fibre kinking (the
  analysis default) is not: the default analysis exported 232 where the
  reserve factor is 198.

The first class also checks each criterion at the strengths it is built
from, which is how the Puck formulas were found to be wrong.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis
from wrinklefe.core.laminate import Laminate, LoadState
from wrinklefe.core.material import MaterialLibrary
from wrinklefe.failure.evaluator import FailureEvaluator
from wrinklefe.failure.hashin import HashinCriterion
from wrinklefe.failure.larc05 import LaRC05Criterion
from wrinklefe.failure.max_strain import MaxStrainCriterion
from wrinklefe.failure.max_stress import MaxStressCriterion
from wrinklefe.failure.puck import PuckCriterion
from wrinklefe.failure.tsai_hill import TsaiHillCriterion
from wrinklefe.failure.tsai_wu import TsaiWuCriterion
from wrinklefe.io.results import _per_ply_rows, ply_min_reserve_factor

# LaRC05 as in a unidirectional laminate: no in-situ strength correction.
CRITERIA = [
    pytest.param(MaxStressCriterion(), id="max_stress"),
    pytest.param(MaxStrainCriterion(), id="max_strain"),
    pytest.param(TsaiHillCriterion(), id="tsai_hill"),
    pytest.param(TsaiWuCriterion(), id="tsai_wu"),
    pytest.param(HashinCriterion(), id="hashin"),
    pytest.param(PuckCriterion(), id="puck"),
    pytest.param(
        LaRC05Criterion(ply_position="unidirectional"), id="larc05"),
]


@pytest.fixture(scope="module")
def material():
    return MaterialLibrary().get("IM7_8552")


class TestEveryCriterion:
    @pytest.mark.parametrize("criterion", CRITERIA)
    def test_scaling_by_the_reserve_factor_reaches_failure(
        self, criterion, material
    ):
        rng = np.random.default_rng(11)
        states = rng.normal(size=(400, 6)) * [800, 40, 40, 30, 30, 40]
        _, _, rf = criterion.evaluate_field(states, material)
        assert np.all(np.isfinite(rf)) and np.all(rf > 0)
        at_failure = np.array([
            criterion.evaluate(r * s, material).index
            for r, s in zip(rf, states, strict=True)
        ])
        np.testing.assert_allclose(at_failure, 1.0, rtol=0, atol=1e-9)

    @pytest.mark.parametrize("criterion", CRITERIA)
    @pytest.mark.parametrize(
        "component, strength, sign",
        [
            (0, "Xt", 1), (0, "Xc", -1),
            (1, "Yt", 1), (1, "Yc", -1),
            (2, "Zt", 1), (2, "Zc", -1),
            (5, "S12", 1), (4, "S13", 1),
        ],
    )
    def test_index_is_one_at_each_uniaxial_strength(
        self, criterion, material, component, strength, sign
    ):
        stress = np.zeros(6)
        stress[component] = sign * getattr(material, strength)
        result = criterion.evaluate(stress, material)
        # 1e-4: the action-plane criteria search a 1-degree grid.
        assert result.index == pytest.approx(1.0, abs=1e-4)
        assert result.reserve_factor == pytest.approx(1.0, abs=1e-4)

    def test_action_plane_criteria_agree_on_transverse_shear(self, material):
        """Pure tau_23 is not a strength either criterion takes as input:
        both derive it from the fracture plane, and for this material both
        find tension failure on the 45-degree plane, at tau_23 = Yt."""
        stress = np.array([0.0, 0.0, 0.0, material.S23, 0.0, 0.0])
        puck = PuckCriterion().evaluate(stress, material).index
        larc = LaRC05Criterion(
            ply_position="unidirectional").evaluate(stress, material).index
        assert puck == pytest.approx(material.S23 / material.Yt, rel=1e-9)
        assert larc == pytest.approx(puck, rel=1e-6)


class TestHashinFirstModeToFail:
    # Fibre compression has the largest index, matrix compression fails first.
    STATE = np.array([-177.6, -98.5, -92.5, 30.6, 5.5, -51.9])

    def test_reserve_factor_is_the_matrix_modes(self, material):
        criterion = HashinCriterion()
        result = criterion.evaluate(self.STATE, material)
        assert result.mode == "fiber_compression"
        # Well below 1 / FI, which is what was reported before.
        assert result.reserve_factor < 0.5 / result.index
        at_failure = criterion.evaluate(
            result.reserve_factor * self.STATE, material
        )
        assert at_failure.index == pytest.approx(1.0, abs=1e-12)
        assert at_failure.mode == "matrix_compression"

    def test_field_path_agrees(self, material):
        criterion = HashinCriterion()
        _, _, rf = criterion.evaluate_field(self.STATE[None, :], material)
        assert rf[0] == pytest.approx(
            criterion.evaluate(self.STATE, material).reserve_factor, rel=1e-12
        )

    def test_unloaded_point_has_infinite_reserve(self, material):
        criterion = HashinCriterion()
        assert criterion.evaluate(np.zeros(6), material).reserve_factor == np.inf
        assert criterion.evaluate_field(np.zeros((1, 6)), material)[2][0] == np.inf


class TestLaminateReport:
    def test_report_carries_per_ply_reserve_factors(self, material):
        laminate = Laminate.from_angles([0, 45, -45, 90, 90, -45, 45, 0],
                                        material, 0.183)
        evaluator = FailureEvaluator([LaRC05Criterion(), TsaiWuCriterion()])
        report = evaluator.evaluate_laminate(laminate, LoadState(Nx=-400.0))
        for name in ("larc05", "tsai_wu"):
            rf = report.ply_reserve_factors[name]
            assert rf.shape == (8,)
            assert report.fpf[name]["load_factor"] == pytest.approx(rf.min())
            assert report.fpf[name]["ply"] == int(np.argmin(rf))
        # Tsai-Wu is quadratic in the load: 1 / FI is not its reserve factor.
        fi = report.ply_failure_indices["tsai_wu"]
        assert not np.allclose(1.0 / fi, report.ply_reserve_factors["tsai_wu"],
                               rtol=0.05)


class TestExport:
    def test_helper_prefers_the_reserve_factor(self):
        fi = {"larc05": [0.5, 0.25]}
        assert ply_min_reserve_factor(0, fi, {"larc05": [1.7, 3.1]}) == 1.7
        # No reserve factors on the report: 1 / FI, as before.
        assert ply_min_reserve_factor(1, fi) == 4.0
        assert ply_min_reserve_factor(1, fi, {}) == 4.0

    def test_helper_takes_the_smallest_across_criteria(self):
        fi = {"a": [0.5], "b": [0.4], "c": [0.8]}
        rf = {"a": [1.9], "b": [1.2]}  # c has none: 1 / 0.8 = 1.25
        assert ply_min_reserve_factor(0, fi, rf) == 1.2

    @pytest.mark.parametrize(
        "fi, rf",
        [
            ({"a": [0.0]}, None),
            ({"a": [0.0]}, {"a": [np.inf]}),
            ({"a": [0.3]}, {"a": [np.nan]}),
            ({"a": [0.3]}, {"a": [None]}),
            ({}, {}),
            ({"a": [0.3]}, None),  # ply index out of range below
        ],
    )
    def test_helper_returns_none_without_a_finite_value(self, fi, rf):
        ply = 5 if fi == {"a": [0.3]} and rf is None else 0
        assert ply_min_reserve_factor(ply, fi, rf) is None

    def test_per_ply_rows_use_the_report_not_one_over_fi(self):
        """The default analysis is governed by LaRC05 fibre kinking, where
        the two differ by 6% at the applied load."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = WrinkleAnalysis(AnalysisConfig()).run(analytical_only=False)
        report = result.failure_report
        assert report.fpf["larc05"]["mode"] == "fiber_kinking"
        rows = _per_ply_rows(result)
        rf = report.ply_reserve_factors["larc05"]
        for k, row in enumerate(rows):
            assert row["min_RF"] == pytest.approx(rf[k], rel=1e-12)
        critical = report.fpf["larc05"]["ply"]
        assert rows[critical]["min_RF"] == pytest.approx(
            report.fpf["larc05"]["load_factor"], rel=1e-12
        )
        assert abs(rows[critical]["min_RF"] * rows[critical]["max_FI"] - 1) > 0.03

    def test_per_ply_rows_fall_back_without_reserve_factors(self):
        """A report built by hand, or loaded from an archive written before
        the field existed, has none."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = WrinkleAnalysis(AnalysisConfig()).run(analytical_only=False)
        result.failure_report.ply_reserve_factors = {}
        for row in _per_ply_rows(result):
            assert row["min_RF"] == pytest.approx(1.0 / row["max_FI"], rel=1e-12)
