"""A ply and a laminate refuse values no ply can have.

``Ply`` is where a laminate's numbers enter, and it checked none of them:

- a NaN angle or thickness gave a laminate whose every stiffness is NaN;
- a negative thickness gave a laminate with a negative total thickness
  and a modulus that looked right;
- a material given by name failed later, inside the stiffness assembly.

``AnalysisConfig`` had the same gap for a NaN ply angle, because the shared
angle rule compared ``abs(angle) > 90``, which is false for NaN.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from wrinklefe.analysis import AnalysisConfig
from wrinklefe.core.laminate import Laminate, Ply
from wrinklefe.core.layup import parse_layup, validate_ply_angle
from wrinklefe.core.material import MaterialLibrary

NAN = float("nan")
INF = float("inf")


@pytest.fixture(scope="module")
def mat():
    return MaterialLibrary().get("IM7_8552")


# ----------------------------------------------------------------------
# The shared angle rule
# ----------------------------------------------------------------------

class TestAngleRule:
    @pytest.mark.parametrize("angle", [NAN, INF, -INF, 90.0001, -400.0])
    def test_it_refuses_what_is_not_in_the_range(self, angle):
        with pytest.raises(ValueError, match="canonical fibre-angle range"):
            validate_ply_angle(angle)

    @pytest.mark.parametrize("angle", [0.0, 90.0, -90.0, 45, -22.5, -0.0])
    def test_it_returns_a_valid_angle_unchanged(self, angle):
        assert validate_ply_angle(angle) == angle

    def test_the_context_names_the_offender(self):
        with pytest.raises(ValueError, match=r"angles\[3\] = Ply angle nan"):
            validate_ply_angle(NAN, context="angles[3] = ")

    @pytest.mark.parametrize("position", [0, 5, 23])
    def test_the_config_refuses_a_nan_ply_angle(self, position):
        angles = [0.0] * 24
        angles[position] = NAN
        with pytest.raises(
            ValueError, match=rf"AnalysisConfig\.angles\[{position}\]"
        ):
            AnalysisConfig(angles=angles)

    def test_the_config_still_accepts_its_default_layup(self):
        config = AnalysisConfig()
        assert all(math.isfinite(a) and abs(a) <= 90 for a in config.angles)

    def test_the_parser_never_produced_one(self):
        with pytest.raises(ValueError):
            parse_layup("[0/nan/90]")


# ----------------------------------------------------------------------
# Ply
# ----------------------------------------------------------------------

class TestPly:
    @pytest.mark.parametrize("angle", [NAN, INF, -INF])
    def test_a_non_finite_angle_is_refused(self, mat, angle):
        with pytest.raises(ValueError, match="Ply.angle must be finite"):
            Ply(mat, angle, 0.183)

    @pytest.mark.parametrize("thickness", [NAN, INF])
    def test_a_non_finite_thickness_is_refused(self, mat, thickness):
        with pytest.raises(ValueError, match="Ply.thickness must be finite"):
            Ply(mat, 0.0, thickness)

    @pytest.mark.parametrize("thickness", [0.0, -0.183, -1e-12])
    def test_a_thickness_that_is_not_positive_is_refused(self, mat, thickness):
        with pytest.raises(ValueError, match=r"Ply.thickness must be > 0 mm"):
            Ply(mat, 0.0, thickness)

    @pytest.mark.parametrize("field, value", [
        ("angle", "45"), ("angle", None), ("angle", True), ("angle", [45.0]),
        ("thickness", "0.183"), ("thickness", None), ("thickness", False),
    ])
    def test_a_value_that_is_not_a_number_is_a_type_error(self, mat, field, value):
        kwargs = {"material": mat, "angle": 0.0, "thickness": 0.183}
        kwargs[field] = value
        with pytest.raises(TypeError, match=f"Ply.{field} must be a real number"):
            Ply(**kwargs)

    @pytest.mark.parametrize("material", ["IM7_8552", None, 171420.0, {"E1": 1.0}])
    def test_a_material_that_is_not_a_card_is_a_type_error(self, material):
        with pytest.raises(TypeError, match="Ply.material must be an OrthotropicMaterial"):
            Ply(material, 0.0, 0.183)

    def test_the_material_error_says_how_to_get_a_card(self):
        with pytest.raises(TypeError, match=r"MaterialLibrary\(\)\.get"):
            Ply("IM7_8552", 0.0, 0.183)

    @pytest.mark.parametrize("angle, thickness", [
        (45, 1),
        (np.float64(-45.0), np.float32(0.183)),
        (np.int64(90), np.float64(0.125)),
        (0.0, 1e-6),
    ])
    def test_ints_and_numpy_scalars_are_numbers(self, mat, angle, thickness):
        ply = Ply(mat, angle, thickness)
        assert ply.angle == angle
        assert ply.thickness == thickness

    @pytest.mark.parametrize("angle", [135.0, -135.0, 180.0, 720.0])
    def test_any_finite_angle_is_a_ply(self, mat, angle):
        """The +-90 rule is the layup notation's, not the mechanics'."""
        ply = Ply(mat, angle, 0.183)
        wrapped = Ply(mat, ((angle + 90.0) % 180.0) - 90.0, 0.183)
        np.testing.assert_allclose(
            ply.Q_bar(), wrapped.Q_bar(), rtol=1e-9, atol=1e-6
        )


# ----------------------------------------------------------------------
# Laminate
# ----------------------------------------------------------------------

class TestLaminate:
    def test_a_nan_angle_no_longer_gives_a_nan_laminate(self, mat):
        with pytest.raises(ValueError, match="Ply.angle must be finite"):
            Laminate.from_angles([0.0, NAN, 0.0], mat, 0.183)

    @pytest.mark.parametrize("thickness", [-0.183, 0.0, NAN])
    def test_a_bad_ply_thickness_is_refused(self, mat, thickness):
        """A negative thickness used to give h = -2 t and a modulus that
        looked right."""
        with pytest.raises(ValueError, match="Ply.thickness"):
            Laminate.from_angles([0.0, 90.0], mat, thickness)

    def test_symmetric_goes_through_the_same_check(self, mat):
        with pytest.raises(ValueError, match="Ply.thickness"):
            Laminate.symmetric([0.0, 45.0], mat, -0.183)

    @pytest.mark.parametrize("item", [1, "0", None, (0.0, 0.183)])
    def test_plies_have_to_be_plies(self, mat, item):
        good = Ply(mat, 0.0, 0.183)
        with pytest.raises(TypeError, match=r"Laminate plies\[1\] must be a Ply"):
            Laminate([good, item])

    def test_an_empty_laminate_is_still_refused(self):
        with pytest.raises(ValueError, match="at least one ply"):
            Laminate([])

    def test_a_valid_laminate_is_what_it_was(self, mat):
        laminate = Laminate.from_angles([0.0, 45.0, -45.0, 90.0] * 2, mat, 0.183)
        assert laminate.total_thickness == pytest.approx(8 * 0.183)
        assert math.isfinite(laminate.Ex) and laminate.Ex > 0.0
        assert np.all(np.isfinite(laminate.A))
