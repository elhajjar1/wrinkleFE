"""A failure inside the first load increment is interpolated.

The progressive solver reports the larger of two loads: the first-failure
load, interpolated to where the failure index reaches 1, and the largest
load carried after redistribution.  When the index had already passed 1
in the *first* increment there was no interpolation: the whole elastic
stress of that increment was taken, which overstates the first-failure
load by the factor the index had passed 1 by.  On a unidirectional coupon
loaded in two increments that gave 1,055 MPa where four or more
increments give 942, and a knockdown of 0.893 where they give 0.795.

The point before the first increment is the unloaded state, so the first
increment is now interpolated like every other.
"""

from __future__ import annotations

import math

import pytest

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis
from wrinklefe.core.material import MaterialLibrary
from wrinklefe.solver.progressive_damage import ProgressiveDamageSolver

_resolve = ProgressiveDamageSolver._resolve_peak


def test_a_first_increment_failure_is_interpolated_from_the_unloaded_state():
    # index 2 at 1000 MPa: the index reaches 1 at 500 MPa
    peak, failed_at = _resolve([(0.01, 1000.0, 2.0)], [(-0.01, 300.0)])
    assert peak == pytest.approx(500.0)
    assert failed_at == 1


def test_an_index_of_exactly_one_is_that_increments_stress():
    peak, failed_at = _resolve([(0.01, 800.0, 1.0)], [(-0.01, 100.0)])
    assert peak == pytest.approx(800.0)
    assert failed_at == 1


def test_a_later_failure_is_interpolated_as_before():
    elastic = [(0.005, 500.0, 0.5), (0.010, 1000.0, 1.5)]
    peak, failed_at = _resolve(elastic, [(-0.005, 500.0), (-0.010, 400.0)])
    assert peak == pytest.approx(750.0)
    assert failed_at == 2


def test_the_redistributed_load_still_wins_when_it_is_larger():
    peak, failed_at = _resolve(
        [(0.01, 1000.0, 2.0), (0.02, 1500.0, 3.0)],
        [(-0.01, 620.0), (-0.02, 700.0)],
    )
    assert peak == pytest.approx(700.0)
    assert failed_at == 1


def test_no_failure_reports_the_largest_carried_stress():
    peak, failed_at = _resolve(
        [(0.01, 300.0, 0.3), (0.02, 600.0, 0.6)],
        [(-0.01, 300.0), (-0.02, 600.0)],
    )
    assert peak == pytest.approx(600.0)
    assert failed_at is None


def test_an_infinite_index_does_not_produce_a_load():
    """A degraded element can report an infinite index.  The first-failure
    load is then the last load known to be below failure (none, in the
    first increment), and the redistributed load stands."""
    peak, failed_at = _resolve([(0.01, 1000.0, math.inf)], [(-0.01, 250.0)])
    assert peak == pytest.approx(250.0)
    assert failed_at == 1
    peak, _ = _resolve(
        [(0.005, 400.0, 0.6), (0.010, 800.0, math.inf)],
        [(-0.005, 400.0), (-0.010, 150.0)],
    )
    assert peak == pytest.approx(400.0)


@pytest.mark.parametrize("n_increments", [1, 2, 3, 5, 8, 13])
def test_a_linear_response_gives_the_same_load_at_any_increment_count(
    n_increments,
):
    """Stress and index both proportional to strain, failing at 640 MPa:
    however the ramp is cut, the first-failure load is 640."""
    modulus, failure_stress, final_strain = 80_000.0, 640.0, 0.02
    elastic = []
    for i in range(1, n_increments + 1):
        strain = final_strain * i / n_increments
        stress = modulus * strain
        elastic.append((strain, stress, stress / failure_stress))
    peak, failed_at = _resolve(elastic, [])
    assert peak == pytest.approx(failure_stress, rel=1e-12)
    assert failed_at is not None


@pytest.mark.slow
def test_two_increments_agree_with_eight():
    """End to end, on a small unidirectional coupon.  The two-increment
    run fails inside its first increment; it used to report 12 % more
    strength than the eight-increment run."""
    def run(n_increments: int):
        return WrinkleAnalysis(AnalysisConfig(
            amplitude=0.3, wavelength=12.0, width=8.0, morphology="graded",
            loading="compression",
            material=MaterialLibrary().get("IM7_8552"),
            angles=[0.0] * 8, ply_thickness=0.183,
            domain_length=24.0, domain_width=4.0, nx=10, ny=2, nz_per_ply=1,
            enable_progressive_damage=True,
            progressive_n_increments=n_increments,
        )).run()

    coarse, fine = run(2), run(8)
    assert coarse.progressive_strength_MPa == pytest.approx(
        fine.progressive_strength_MPa, rel=0.02
    )
    # The flat coupon fails at Xc whatever the increments: the index is not
    # linear in the load, and a straight line between two increments missed
    # it by 5 %.
    for run_ in (coarse, fine):
        assert run_.progressive_pristine_strength_MPa == pytest.approx(
            MaterialLibrary().get("IM7_8552").Xc, rel=1e-4
        )
    assert coarse.progressive_knockdown == pytest.approx(
        fine.progressive_knockdown, abs=0.01
    )
