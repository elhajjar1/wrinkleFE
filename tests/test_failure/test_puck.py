"""Tests for the Puck action-plane failure criterion."""

import numpy as np
import pytest

from wrinklefe.core.material import OrthotropicMaterial
from wrinklefe.failure.base import FailureResult
from wrinklefe.failure.puck import PuckCriterion


@pytest.fixture
def material():
    return OrthotropicMaterial()


@pytest.fixture
def criterion():
    return PuckCriterion()


class TestPuckUniaxial:

    def test_zero_stress_gives_fi_zero(self, criterion, material):
        result = criterion.evaluate(np.zeros(6), material)
        assert isinstance(result, FailureResult)
        assert result.index == pytest.approx(0.0, abs=1e-12)

    def test_pure_fibre_tension_at_Xt(self, criterion, material):
        """sigma_11 = Xt yields fibre-tension FI = sigma_11 / Xt = 1."""
        stress = np.array([material.Xt, 0.0, 0.0, 0.0, 0.0, 0.0])
        result = criterion.evaluate(stress, material)
        assert result.index == pytest.approx(1.0, abs=1e-10)
        assert result.mode == "fiber_tension"

    def test_pure_fibre_compression_at_Xc(self, criterion, material):
        """sigma_11 = -Xc yields fibre-compression FI = |sigma_11| / Xc = 1."""
        stress = np.array([-material.Xc, 0.0, 0.0, 0.0, 0.0, 0.0])
        result = criterion.evaluate(stress, material)
        assert result.index == pytest.approx(1.0, abs=1e-10)
        assert result.mode == "fiber_compression"

    def test_pure_transverse_tension_at_Yt(self, criterion, material):
        """sigma_22 = Yt is exactly the transverse tensile strength: mode A
        on the theta = 0 plane.  The old mode-A formula never used Yt and
        returned 0.47 here, so transverse tension failed only at 2.3 Yt."""
        stress = np.array([0.0, material.Yt, 0.0, 0.0, 0.0, 0.0])
        result = criterion.evaluate(stress, material)
        assert result.index == pytest.approx(1.0, abs=1e-12)
        assert result.mode == "iff_mode_a"

    def test_pure_transverse_compression_at_Yc(self, material):
        """sigma_22 = -Yc is exactly the transverse compressive strength,
        reached on the inclined plane cos^2(theta) = 1 / (2 (1 + p)): mode
        C.  The old formula gave 1.136."""
        stress = np.array([0.0, -material.Yc, 0.0, 0.0, 0.0, 0.0])
        result = PuckCriterion(n_theta=36001).evaluate(stress, material)
        assert result.index == pytest.approx(1.0, abs=1e-6)
        assert result.mode == "iff_mode_c"
        _, _, theta = PuckCriterion(n_theta=36001)._inter_fibre_failure(
            stress, material
        )
        expected = np.arccos(np.sqrt(1.0 / (2.0 * (1.0 + 0.25))))
        assert abs(theta) == pytest.approx(expected, abs=1e-3)
        # The default 1-degree grid lands within 1e-4 of it.
        assert PuckCriterion().evaluate(stress, material).index == pytest.approx(
            1.0, abs=1e-4
        )

    def test_pure_transverse_shear_is_finite(self, criterion, material):
        """tau_23 alone: the theta = 0 plane carries tau_nt = tau_23 with no
        normal stress, the 45-degree plane carries sigma_n = tau_23 with no
        shear.  The index is the larger of tau_23 / R_tt and tau_23 / Yt.
        The old mode C divided by a rounding-level sigma_n here and
        returned 3.5e15."""
        stress = np.array([0.0, 0.0, 0.0, material.S23, 0.0, 0.0])
        result = criterion.evaluate(stress, material)
        R_tt = material.Yc / (2.0 * (1.0 + criterion.p_perp_psi_c))
        assert result.index == pytest.approx(
            max(material.S23 / R_tt, material.S23 / material.Yt), rel=1e-9
        )

    def test_pure_inplane_shear_at_S12(self, criterion, material):
        """tau_12 = S12: on action plane theta=0, sigma_n=0, tau_n1=S12,
        tau_nt=0. Mode A with sigma_n=0 gives
        FI_A = sqrt((tau_n1/S12)^2) = 1.0.
        """
        stress = np.array([0.0, 0.0, 0.0, 0.0, 0.0, material.S12])
        result = criterion.evaluate(stress, material)
        assert result.index == pytest.approx(1.0, abs=1e-10)

    def test_returns_failure_result(self, criterion, material):
        stress = np.array([100.0, 10.0, 0.0, 0.0, 0.0, 5.0])
        result = criterion.evaluate(stress, material)
        assert isinstance(result, FailureResult)
        assert result.criterion_name == "puck"
        assert result.reserve_factor == pytest.approx(1.0 / result.index, rel=1e-12)

    def test_reserve_factor_is_inverse_of_index(self, criterion, material):
        stress = np.array([0.5 * material.Xt, 0.0, 0.0, 0.0, 0.0, 0.0])
        result = criterion.evaluate(stress, material)
        assert result.reserve_factor == pytest.approx(1.0 / result.index, rel=1e-12)


# ======================================================================
# Modes and load scaling (Puck & Schurmann 2002)
# ======================================================================

class TestPuckModesAndScaling:
    """For compression on the fracture plane, Puck's mode B is the
    shear-dominated branch, fracturing on the theta = 0 plane, and mode C
    the compression-dominated branch, on an inclined plane.  Issue #85
    had them the other way round."""

    def test_shear_with_mild_compression_is_mode_b_on_theta_zero(
        self, criterion, material
    ):
        stress = np.array([0.0, -20.0, 0.0, 0.0, 0.0, material.S12])
        fi, mode, theta = criterion._inter_fibre_failure(stress, material)
        assert mode == "iff_mode_b"
        assert theta == pytest.approx(0.0, abs=1e-12)
        # Compression on the plane raises its shear resistance.
        assert fi < 1.0

    def test_compression_with_mild_shear_is_mode_c_on_an_inclined_plane(
        self, criterion, material
    ):
        stress = np.array([0.0, -0.8 * material.Yc, 0.0, 0.0, 0.0, 10.0])
        _, mode, theta = criterion._inter_fibre_failure(stress, material)
        assert mode == "iff_mode_c"
        assert abs(np.degrees(theta)) > 30.0

    @pytest.mark.parametrize(
        "stress",
        [
            [0.0, 30.0, 0.0, 0.0, 0.0, 40.0],
            [0.0, -90.0, 0.0, 0.0, 0.0, 25.0],
            [0.0, -20.0, 10.0, 15.0, 5.0, 60.0],
            [0.0, 0.0, 0.0, 40.0, 0.0, 0.0],
        ],
    )
    def test_index_is_linear_in_load_so_rf_is_exact(
        self, criterion, material, stress
    ):
        """The stress exposure is homogeneous of degree one, so 1/FI is the
        load factor to failure.  The old mode A was not, and 1/FI was off
        by 8% for pure sigma_22."""
        s = np.array(stress)
        fi = criterion.evaluate(s, material).index
        assert criterion.evaluate(2.5 * s, material).index == pytest.approx(
            2.5 * fi, rel=1e-12
        )
        rf = criterion.evaluate(s, material).reserve_factor
        assert criterion.evaluate(rf * s, material).index == pytest.approx(
            1.0, rel=1e-12
        )


# ======================================================================
# Independent checks: Puck's plane-stress closed forms, frame invariance
# ======================================================================

def _coupled_p_perp_perp_c(material, p_par_c):
    """p_perp_perp^c for which Puck's closed-form mode C holds:
    p_perp_perp^c / R_tt = p_perp_par^c / S12."""
    return 0.5 * (np.sqrt(1.0 + 2.0 * p_par_c * material.Yc / material.S12) - 1.0)


def _plane_stress_closed_form(s2, t21, material, p_par_t, p_par_c, p_tt_c):
    """Puck & Schurmann's analytical modes A, B, C for (sigma_2, tau_21)."""
    Yt, Yc, S = material.Yt, material.Yc, material.S12
    R_tt = Yc / (2.0 * (1.0 + p_tt_c))
    t21c = S * np.sqrt(1.0 + 2.0 * p_tt_c)
    if s2 >= 0:
        fe = np.sqrt((t21 / S) ** 2 + ((1 - p_par_t * Yt / S) * s2 / Yt) ** 2)
        return fe + p_par_t * s2 / S, "iff_mode_a"
    if abs(s2) * abs(t21c) <= R_tt * abs(t21):
        return (np.sqrt(t21**2 + (p_par_c * s2) ** 2) + p_par_c * s2) / S, "iff_mode_b"
    fe = ((t21 / (2 * (1 + p_tt_c) * S)) ** 2 + (s2 / Yc) ** 2) * Yc / (-s2)
    return fe, "iff_mode_c"


class TestPuckAgainstPlaneStressClosedForm:
    """The action-plane search reproduces the analytical plane-stress
    solution, which is derived independently of any plane search."""

    @pytest.fixture
    def setup(self, material):
        p_par_t, p_par_c = 0.30, 0.25
        p_tt_c = _coupled_p_perp_perp_c(material, p_par_c)
        criterion = PuckCriterion(
            p_perp_par_t=p_par_t, p_perp_par_c=p_par_c,
            p_perp_psi_t=p_tt_c, p_perp_psi_c=p_tt_c, n_theta=7201,
        )
        return criterion, (p_par_t, p_par_c, p_tt_c)

    def test_index_matches_over_the_sigma2_tau21_plane(self, setup, material):
        criterion, params = setup
        worst = 0.0
        for s2 in np.linspace(-1.2 * material.Yc, 1.2 * material.Yt, 41):
            for t21 in np.linspace(0.0, 1.2 * material.S12, 25):
                if s2 == 0.0 and t21 == 0.0:
                    continue
                expected, _ = _plane_stress_closed_form(s2, t21, material, *params)
                stress = np.array([0.0, s2, 0.0, 0.0, 0.0, t21])
                got = criterion._inter_fibre_failure(stress, material)[0]
                worst = max(worst, abs(got - expected) / max(expected, 1e-12))
        assert worst < 1e-6

    @pytest.mark.parametrize(
        "s2_over_Yc, t21_over_S, expected_mode",
        [
            (0.3 * 62.3 / 199.8, 0.5, "iff_mode_a"),
            (-0.10, 0.9, "iff_mode_b"),
            (-0.30, 1.0, "iff_mode_b"),
            (-0.90, 0.3, "iff_mode_c"),
            (-1.00, 0.0, "iff_mode_c"),
        ],
    )
    def test_mode_matches(self, setup, material, s2_over_Yc, t21_over_S,
                          expected_mode):
        criterion, params = setup
        s2, t21 = s2_over_Yc * material.Yc, t21_over_S * material.S12
        assert _plane_stress_closed_form(s2, t21, material, *params)[1] == (
            expected_mode
        )
        stress = np.array([0.0, s2, 0.0, 0.0, 0.0, t21])
        assert criterion._inter_fibre_failure(stress, material)[1] == expected_mode


def _rotate_about_fibre(stress, angle):
    """The same stress state in axes rotated by *angle* about the fibre."""
    s1, s2, s3, t23, t13, t12 = stress
    c, s = np.cos(angle), np.sin(angle)
    return np.array([
        s1,
        s2 * c * c + s3 * s * s + 2 * t23 * s * c,
        s2 * s * s + s3 * c * c - 2 * t23 * s * c,
        (s3 - s2) * s * c + t23 * (c * c - s * s),
        t13 * c - t12 * s,
        t12 * c + t13 * s,
    ])


class TestPuckFrameInvariance:
    """A UD ply is transversely isotropic, so turning the 2-3 axes about
    the fibre must change neither the index nor the mode.  The old mode
    labels depended on the frame."""

    STATES = [
        [0.0, 30.0, -10.0, 12.0, 20.0, 40.0],
        [0.0, -120.0, 5.0, 0.0, 0.0, 30.0],
        [0.0, -30.0, -30.0, 0.0, 15.0, 70.0],
        [0.0, 5.0, -150.0, 20.0, 60.0, 0.0],
        [0.0, -40.0, -90.0, 35.0, 10.0, 25.0],
    ]

    @pytest.mark.parametrize("state", STATES)
    def test_quarter_turn_is_exact(self, criterion, material, state):
        base = criterion.evaluate(np.array(state), material)
        turned = criterion.evaluate(
            _rotate_about_fibre(np.array(state), np.pi / 2), material
        )
        assert turned.index == pytest.approx(base.index, rel=1e-12)
        assert turned.mode == base.mode

    @pytest.mark.parametrize("state", STATES)
    @pytest.mark.parametrize("degrees", [17.0, 30.0, 61.5])
    def test_any_turn_agrees_to_grid_resolution(self, material, state, degrees):
        fine = PuckCriterion(n_theta=3601)
        base = fine.evaluate(np.array(state), material)
        turned = fine.evaluate(
            _rotate_about_fibre(np.array(state), np.radians(degrees)), material
        )
        assert turned.index == pytest.approx(base.index, rel=1e-6)
        assert turned.mode == base.mode
