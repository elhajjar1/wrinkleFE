"""The stiffness share of the 0-degree plies and the in-situ shear strength.

Both are textbook quantities, so they are checked against lamination
theory and against the closed form written out by hand, not against
stored results.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from wrinklefe.analysis import (
    AnalysisConfig,
    WrinkleAnalysis,
    _zero_ply_stiffness_share,
)
from wrinklefe.core.laminate import Laminate
from wrinklefe.core.material import MaterialLibrary

_ML = MaterialLibrary()
_CARDS = ["IM7_8552", "T700GC_2510_AGATE", "M21E_IMA", "UD_CFRP_PILATO2022"]


# ----------------------------------------------------------------------
# The share f_0
# ----------------------------------------------------------------------

@pytest.mark.parametrize("angle", [45.0, -45.0])
@pytest.mark.parametrize("card", _CARDS)
def test_a_45_ply_counts_with_its_transformed_stiffness(card, angle):
    """Against A11 / t of a laminate of that one ply."""
    mat = _ML.get(card)
    qbar = float(Laminate.from_angles([angle], mat, 0.125).A[0, 0]) / 0.125
    assert _zero_ply_stiffness_share([0.0, angle], mat) == pytest.approx(
        mat.E1 / (mat.E1 + qbar), rel=1e-12)


def test_the_share_of_a_quasi_isotropic_layup():
    """IM7/8552 by hand: Q11 = 172354.9, Q22 = 9129.5 and Q12 = 2921.4 MPa
    with G12 = 5290 MPa give 52121.8 MPa for a 45-degree ply, so
    f_0 = 171420 / (171420 + 2 * 52121.8 + 9080) = 0.6020."""
    mat = _ML.get("IM7_8552")
    share = _zero_ply_stiffness_share([0, 45, -45, 90] * 3, mat)
    assert share == pytest.approx(
        171420.0 / (171420.0 + 2 * 52121.8185 + 9080.0), abs=1e-9)


@pytest.mark.parametrize("angles, expected", [
    ([0] * 8, 1.0), ([90] * 4, 0.0), ([45, -45] * 4, 0.0),
])
def test_limits_of_the_share(angles, expected):
    assert _zero_ply_stiffness_share(angles, _ML.get("IM7_8552")) == expected


def test_the_share_does_not_depend_on_the_order_or_the_unit():
    """Neither the stacking order nor the unit of the moduli matters."""
    mat = _ML.get("IM7_8552")
    share = _zero_ply_stiffness_share([0, 45, -45, 90, 0, 0], mat)
    assert _zero_ply_stiffness_share([90, 0, 0, 45, 0, -45], mat) == share
    in_gpa = replace(mat, **{
        name: getattr(mat, name) / 1e3
        for name in ("E1", "E2", "E3", "G12", "G13", "G23")
    })
    assert _zero_ply_stiffness_share(
        [0, 45, -45, 90, 0, 0], in_gpa) == pytest.approx(share, rel=1e-12)


# ----------------------------------------------------------------------
# The in-situ shear strength, read back from the matrix mechanism
# ----------------------------------------------------------------------

def _in_situ_shear(angles, material, ply_thickness: float) -> float:
    """S12_is (MPa), solved from ``kd_matrix`` at a 20-degree ply."""
    cfg = AnalysisConfig(
        angles=[float(a) for a in angles], material=material,
        ply_thickness=ply_thickness, loading="tension",
        morphology="uniform", analytical_only=True,
    )
    theta = math.radians(20.0)
    s, c = math.sin(theta), math.cos(theta)
    _, mech = WrinkleAnalysis._tension_knockdown_analytical(theta, cfg)
    transverse = s * s / (1.12 * math.sqrt(2.0) * material.Yt)
    total = 1.0 / (mech["kd_matrix"] * material.Xt)
    return s * c / math.sqrt(total ** 2 - transverse ** 2)


@pytest.mark.parametrize("block, expected", [(1, 328.279), (2, 232.128)])
def test_in_situ_shear_of_a_thin_block(block, expected):
    """sqrt(8 G12 G / (pi t)) with G = 1 N/mm: sqrt(8 * 5290 / (pi *
    0.125)) = 328.3 MPa for one ply of IM7/8552, less by sqrt(2) for a
    block of two."""
    layup = [0] * block + [45, -45, 90]
    assert _in_situ_shear(layup, _ML.get("IM7_8552"), 0.125) == pytest.approx(
        expected, abs=5e-3)


def test_in_situ_shear_follows_the_shear_modulus_not_the_transverse_one():
    """The crack opens in shear, so its compliance is 1 / G12: E2 does not
    enter, and four times the shear modulus doubles the strength."""
    mat = _ML.get("IM7_8552")
    layup = [0, 45, -45, 90]
    base = _in_situ_shear(layup, mat, 0.125)
    assert _in_situ_shear(
        layup, replace(mat, E2=1.5 * mat.E2), 0.125
    ) == pytest.approx(base, rel=1e-9)
    assert _in_situ_shear(
        layup, replace(mat, G12=4 * mat.G12), 0.125
    ) == pytest.approx(2 * base, rel=1e-9)


def test_a_thick_block_keeps_the_lamina_strength():
    mat = _ML.get("IM7_8552")
    assert _in_situ_shear([0] * 40, mat, 0.125) == pytest.approx(
        mat.S12, rel=1e-9)
