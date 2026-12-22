"""LaRC05 is told each ply's thickness and position.

It used to take every ply for a 0.183 mm ply embedded between plies of
other orientations: scaling a laminate up changed nothing, and a
unidirectional laminate, which nothing constrains, got 2.6 times its
measured shear strength.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis
from wrinklefe.core.laminate import Laminate, LoadState
from wrinklefe.core.material import MaterialLibrary
from wrinklefe.failure.evaluator import FailureEvaluator
from wrinklefe.failure.larc05 import LaRC05Criterion


@pytest.fixture(scope="module")
def im7():
    return MaterialLibrary().get("IM7_8552")


def _described(laminate):
    return [
        (round(c["ply_thickness"], 9), c["ply_position"])
        for c in laminate.in_situ_contexts()
    ]


@pytest.mark.parametrize("angles, expected", [
    ([0.0] * 4, [(0.8, "unidirectional")] * 4),
    ([0.0, 90.0, 0.0],
     [(0.2, "outer"), (0.2, "embedded"), (0.2, "outer")]),
    ([0.0, 0.0, 45.0, 90.0, 90.0, 90.0, -45.0],
     [(0.4, "outer")] * 2 + [(0.2, "embedded")]
     + [(0.6, "embedded")] * 3 + [(0.2, "outer")]),
])
def test_adjacent_plies_of_one_orientation_count_as_one(im7, angles, expected):
    assert _described(Laminate.from_angles(angles, im7, 0.2)) == expected


def test_published_values_for_im7_8552():
    """Camanho et al. (2006) give about 160 and 130 MPa for a thin embedded
    ply and 101 and 107 MPa for a thin outer one, at 0.125 to 0.131 mm."""
    material = MaterialLibrary().get("IM7_8552")
    strengths = LaRC05Criterion()._in_situ_strengths
    assert strengths(material, 0.125, "embedded") == pytest.approx(
        (160.0, 130.0), rel=0.03)
    assert strengths(material, 0.125, "outer") == pytest.approx(
        (101.0, 107.0), rel=0.03)


def test_the_strengths_fall_with_thickness_to_the_thick_ply_value(im7):
    strengths = [
        LaRC05Criterion()._in_situ_strengths(im7, t, "embedded")
        for t in (0.1, 0.2, 0.4, 0.8, 1.6)
    ]
    transverse, shear = np.array(strengths).T
    assert np.all(np.diff(transverse) <= 0) and np.all(np.diff(shear) <= 0)
    assert transverse[0] > 1.5 * transverse[-1]
    assert transverse[-1] == pytest.approx(1.12 * np.sqrt(2.0) * im7.Yt)
    assert strengths[-1] == strengths[-2]


def test_an_unknown_position_is_refused(im7):
    with pytest.raises(ValueError, match="ply_position must be one of"):
        LaRC05Criterion(ply_position="inside")
    with pytest.raises(ValueError, match="ply_position must be one of"):
        LaRC05Criterion().evaluate(
            np.ones(6), im7, {"ply_position": "inside"})


def test_the_laminate_report_uses_them(im7):
    """A transverse load on [0/90_n/0]: the thicker the 90 block, the
    earlier it cracks."""
    evaluator = FailureEvaluator([LaRC05Criterion()])

    def cracking_strain(n):
        laminate = Laminate.from_angles([0.0] * 2 + [90.0] * n + [0.0] * 2,
                                        im7, 0.1)
        report = evaluator.evaluate_laminate(laminate, LoadState(Nx=100.0))
        factor = report.ply_reserve_factors["larc05"][2]
        return factor * 100.0 / (laminate.Ex * laminate.total_thickness)

    strains = [cracking_strain(n) for n in (1, 2, 4)]
    assert strains[0] > strains[1] > strains[2]


def test_the_field_report_and_point_evaluation_agree(im7):
    """The same ply description reaches every path."""
    laminate = Laminate.from_angles([0.0, 90.0, 90.0, 0.0], im7, 0.3)
    contexts = laminate.in_situ_contexts()
    criterion = LaRC05Criterion()
    stress = np.array([-200.0, 40.0, 0.0, 5.0, 20.0, 60.0])
    field = np.broadcast_to(stress, (4, 2, 6))
    indices, _ = FailureEvaluator([criterion]).evaluate_field(
        field, [im7] * 4, np.arange(4), contexts=contexts)
    for k in range(4):
        expected = criterion.evaluate(stress, im7, contexts[k]).index
        assert indices["larc05"][k] == pytest.approx(expected, rel=1e-12)
    assert indices["larc05"][0, 0] != pytest.approx(indices["larc05"][1, 0])


def test_the_fe_retention_does_not_treat_ud_plies_as_constrained(im7):
    """A unidirectional coupon at two scales is the same coupon: nothing in
    it has a length scale once no ply is constrained. A multidirectional
    one is weaker when its plies are thicker."""
    def factor(angles, scale):
        result = WrinkleAnalysis(AnalysisConfig(
            angles=angles, material=im7, ply_thickness=0.15 * scale,
            amplitude=0.12 * scale, wavelength=12.0 * scale,
            width=9.0 * scale, domain_width=4.0 * scale, morphology="uniform",
            loading="tension", nx=12, ny=2, nz_per_ply=1)).run()
        return result.fe_failure_report.fpf["larc05"]["load_factor"]

    assert factor([0.0] * 6, 3.0) == pytest.approx(
        factor([0.0] * 6, 1.0), rel=1e-6)
    cross_ply = [0.0, 90.0, 90.0, 0.0]
    assert factor(cross_ply, 3.0) < 0.97 * factor(cross_ply, 1.0)


def test_nonlinear_shear_lowers_the_in_situ_strength(im7):
    linear = dataclasses.replace(im7, beta_shear=0.0)
    criterion = LaRC05Criterion(ply_thickness=0.125)
    assert criterion._in_situ_strengths(im7)[1] < 0.6 * (
        criterion._in_situ_strengths(linear)[1])
