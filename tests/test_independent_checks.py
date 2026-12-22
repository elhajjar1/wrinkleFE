"""Results checked against hand formulas or a second, independent route.

An audit planted 51 bugs in the package; 13 were not caught by the tests
that cover the changed files. Each test here catches at least one of
them. The expected values are written out from the definitions (tensor
rotation, beam and laminate theory, the energy of a traction law) and do
not call the code they check.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis
from wrinklefe.core.laminate import Laminate
from wrinklefe.core.material import MaterialLibrary
from wrinklefe.core.mesh import WrinkleMesh
from wrinklefe.elements.cohesive8 import (
    Cohesive8Element,
    CohesiveProperties,
    make_initial_state,
)
from wrinklefe.elements.hex8 import Hex8Element
from wrinklefe.elements.hex8i import Hex8IElement
from wrinklefe.failure.larc05 import LaRC05Criterion
from wrinklefe.solver.static import StaticSolver

CUBE = np.array([
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
], dtype=float)


@pytest.fixture(scope="module")
def im7():
    return MaterialLibrary().get("IM7_8552")


def _rotation(axis: str, angle: float) -> np.ndarray:
    """Right-handed rotation matrix about a coordinate axis."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array({
        "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
        "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]],
    }[axis])


def _expansion_tensor(material, ply_angle: float, wrinkle: float) -> np.ndarray:
    """Thermal expansion of a ply turned by its angle, then the wrinkle.

    The element's wrinkle angle is the negated geometric angle (see
    ``test_angle_sign.py``), hence a positive turn about +y here.
    """
    turn = _rotation("y", wrinkle) @ _rotation("z", ply_angle)
    local = np.diag([material.alpha1, material.alpha2, material.alpha3])
    return turn @ local @ turn.T


def _to_tensor(strain: np.ndarray) -> np.ndarray:
    """Voigt [11, 22, 33, 23, 13, 12] engineering strain as a tensor."""
    e = strain
    return np.array([
        [e[0], e[5] / 2, e[4] / 2],
        [e[5] / 2, e[1], e[3] / 2],
        [e[4] / 2, e[3] / 2, e[2]],
    ])


# ----------------------------------------------------------------------
# Thermal stress in a wrinkled ply
# ----------------------------------------------------------------------

@pytest.mark.parametrize("ply_angle", [0.0, 30.0])
@pytest.mark.parametrize("wrinkle", [0.2, -0.2])
def test_expansion_of_a_turned_ply(im7, ply_angle, wrinkle):
    element = Hex8Element(
        CUBE, im7, ply_angle=ply_angle,
        wrinkle_angles=np.full(8, wrinkle), delta_T=-100.0)
    expected = _expansion_tensor(im7, math.radians(ply_angle), wrinkle)
    np.testing.assert_allclose(
        _to_tensor(element.thermal_expansion_global(0.0, 0.0, 0.0)),
        expected, atol=1e-18, rtol=1e-9)
    assert abs(expected[0, 2]) > 1e-7  # the coupling a sign error flips


def test_a_wrinkled_ply_cools_freely_without_stress(im7):
    """Both stress recoveries subtract the turned expansion."""
    laminate = Laminate.from_angles([30.0], im7, ply_thickness=0.5)
    mesh = WrinkleMesh(laminate=laminate, wrinkle_config=None,
                       Lx=3.0, Ly=2.0, nx=3, ny=2, nz_per_ply=1).generate()
    mesh.fiber_angles[:] = 0.2
    solver = StaticSolver(mesh, laminate, delta_T=-100.0)
    # The mesh stores the geometric angle; the element takes its negative.
    turn = float(solver.assembler.create_element(0).wrinkle_angles[0])
    assert turn == pytest.approx(-0.2)
    free = -100.0 * _expansion_tensor(im7, math.radians(30.0), turn)
    stress_g, stress_l, _strain_g, _strain_l = solver.recover_element_results(
        (mesh.nodes @ free).ravel())
    assert np.abs(stress_g).max() < 1e-9
    assert np.abs(stress_l).max() < 1e-9


# ----------------------------------------------------------------------
# Incompatible-mode element
# ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def distorted():
    rng = np.random.default_rng(0)
    return CUBE + rng.uniform(-0.15, 0.15, CUBE.shape)


def test_hex8i_passes_the_patch_test_on_a_distorted_element(im7, distorted):
    """A linear displacement gives its exact strain, without extra modes."""
    gradient = np.random.default_rng(1).uniform(-1e-3, 1e-3, (3, 3))
    element = Hex8IElement(distorted, im7)
    element.stiffness_matrix()  # recovery reads its condensation matrices
    strain = element.strain_at_gauss_points((distorted @ gradient.T).ravel())
    exact = 0.5 * (gradient + gradient.T)
    for at_point in strain:
        np.testing.assert_allclose(_to_tensor(at_point), exact, atol=1e-15)


def test_hex8i_cools_freely_without_force_or_stress(im7, distorted):
    element = Hex8IElement(distorted, im7, ply_angle=30.0, delta_T=-100.0)
    free = -100.0 * _expansion_tensor(im7, math.radians(30.0), 0.0)
    u = (distorted @ free).ravel()
    force = element.thermal_force_vector()
    np.testing.assert_allclose(
        element.stiffness_matrix() @ u, force,
        atol=1e-9 * np.abs(force).max())
    assert np.abs(element.stress_at_gauss_points(u)).max() < 1e-9


def test_hex8i_force_balances_its_own_stress(im7, distorted):
    """K u - f = integral of B^T sigma, with an uneven expansion.

    A uniform expansion does not excite the internal modes, so only this
    case exercises their thermal terms.
    """
    element = Hex8IElement(
        distorted, im7, ply_angle=30.0, delta_T=-100.0,
        wrinkle_angles=np.array([0.0, 0.3, 0.1, -0.2, 0.2, 0.0, -0.3, 0.1]))
    u = np.random.default_rng(2).uniform(-1e-3, 1e-3, 24)
    K, f = element.stiffness_matrix(), element.thermal_force_vector()
    from_stress = np.zeros(24)
    stresses = element.stress_at_gauss_points(u)
    for point, weight, stress in zip(
        element._gauss_points, element._gauss_weights, stresses, strict=True,
    ):
        volume = np.linalg.det(
            element.shape_derivatives(*point) @ element.node_coords)
        from_stress += weight * volume * element.B_matrix(*point).T @ stress
    np.testing.assert_allclose(
        K @ u - f, from_stress, atol=1e-9 * np.abs(f).max())


# ----------------------------------------------------------------------
# Geometric stiffness (buckling)
# ----------------------------------------------------------------------

@pytest.mark.parametrize("plane, modulus", [
    ((0, 2), "G13"), ((1, 2), "G23"), ((0, 1), "G12"),
])
def test_geometric_stiffness_uses_each_shear_stress_once(im7, plane, modulus):
    """v^T Kg v = integral of 2 tau_ij v,i v,j for v = x_i + x_j.

    Every normal stress is zero, so exchanging two shears shows.
    """
    i, j = plane
    gradient = np.zeros((3, 3))
    gradient[i, j] = 1.0e-3
    element = Hex8Element(CUBE, im7)
    Kg = element.geometric_stiffness_matrix((CUBE @ gradient.T).ravel())
    v = np.zeros((8, 3))
    v[:, 1] = CUBE[:, i] + CUBE[:, j]
    tau = getattr(im7, modulus) * 1.0e-3
    assert v.ravel() @ Kg @ v.ravel() == pytest.approx(2.0 * tau, rel=1e-9)


# ----------------------------------------------------------------------
# Cohesive law
# ----------------------------------------------------------------------

LAW = CohesiveProperties(K=1.0e5, sigma_max=50.0, tau_max=80.0,
                         GIc=0.5, GIIc=1.5)


def _pull(path, component, law=LAW):
    """Traction along an opening history; unit area, so force = traction."""
    element = Cohesive8Element(np.vstack([CUBE[:4]] * 2), law)
    state = make_initial_state(element.n_gp)
    history = []
    for opening in path:
        u = np.zeros((8, 3))
        u[4:, component] = opening
        _K, force, state = element.tangent_and_force(u.ravel(), state)
        history.append(float(force.reshape(8, 3)[4:, component].sum()))
    return np.array(history), state


@pytest.mark.parametrize("component, strength, toughness", [
    (2, 50.0, 0.5), (0, 80.0, 1.5), (1, 80.0, 1.5),
])
def test_the_law_has_the_stated_strength_and_toughness(
    component, strength, toughness,
):
    path = np.linspace(0.0, 0.05, 20_001)
    traction, state = _pull(path, component)
    assert traction.max() == pytest.approx(strength, rel=2e-3)
    assert np.trapezoid(traction, path) == pytest.approx(toughness, rel=1e-3)
    assert state[0].d == 1.0


def test_damage_does_not_heal_on_unloading():
    peak = 0.005
    out = np.linspace(0.0, peak, 501)
    back = np.linspace(peak, 0.0, 501)
    traction, _state = _pull(np.concatenate([out, back, out]), 2)
    first, unload, reload = traction[:501], traction[501:1002], traction[1002:]
    # Straight back to the origin, and up the same line again.
    np.testing.assert_allclose(unload, first[-1] * back / peak, atol=1e-9)
    np.testing.assert_allclose(reload, first[-1] * out / peak, atol=1e-9)


def test_a_failed_interface_still_carries_contact():
    traction, state = _pull([0.05, -0.001], 2)
    assert state[0].d == 1.0
    assert traction[0] == 0.0
    assert traction[1] == pytest.approx(-LAW.K * 0.001)


@pytest.mark.parametrize("opening", [0.05, -0.001])
def test_the_tangent_of_a_failed_interface(opening):
    """The derivative of the force, by differences, open and in contact."""
    element = Cohesive8Element(np.vstack([CUBE[:4]] * 2), LAW)
    _force, failed = _pull([0.05], 2)
    u = np.zeros(24)
    u[14::3] = opening
    K, base, _state = element.tangent_and_force(u, failed)
    step = 1e-7
    numeric = np.column_stack([
        (element.tangent_and_force(u + step * unit, failed)[1] - base) / step
        for unit in np.eye(24)
    ])
    np.testing.assert_allclose(K, numeric, atol=1e-5 * LAW.K)


def test_a_jump_straight_to_failure_records_the_mode():
    _traction, state = _pull([0.05], 0)
    assert state[0].d == 1.0
    assert state[0].mode_ratio_init == pytest.approx(1.0)


# ----------------------------------------------------------------------
# LaRC05
# ----------------------------------------------------------------------

def test_in_situ_strengths_from_the_toughnesses(im7):
    """Camanho et al. (2006), thin embedded ply, written out. The shear
    strength is where the nonlinear ply's energy measure, the integral of
    12 tau dgamma, reaches 48 GIIc / (pi t)."""
    t = 0.1
    nu21 = im7.nu12 * im7.E2 / im7.E1
    opening = 2.0 * (1.0 / im7.E2 - nu21**2 / im7.E1)
    tensile, shear = LaRC05Criterion()._in_situ_strengths(im7, t)
    assert tensile == pytest.approx(max(
        im7.Yt, math.sqrt(8.0 * im7.GIc / (math.pi * t * opening))))
    measure = 6.0 * shear**2 / im7.G12 + 9.0 * im7.beta_shear * shear**4
    assert measure == pytest.approx(48.0 * im7.GIIc / (math.pi * t))
    assert shear < math.sqrt(8.0 * im7.GIIc * im7.G12 / (math.pi * t))
    assert tensile > im7.Yt


# ----------------------------------------------------------------------
# Laminate theory
# ----------------------------------------------------------------------

def test_transverse_shear_stiffness(im7):
    """k * t * R diag(G13, G23) R^T with k = 5/6, ply by ply."""
    angles, t = [30.0, 0.0, 90.0], 0.2
    expected = np.zeros((2, 2))
    for angle in angles:
        turn = _rotation("z", math.radians(angle))[:2, :2]
        expected += 5.0 / 6.0 * t * (
            turn @ np.diag([im7.G13, im7.G23]) @ turn.T)
    laminate = Laminate.from_angles(angles, im7, ply_thickness=t)
    np.testing.assert_allclose(laminate.H, expected, rtol=1e-12)
    # A +30 ply is stiffer along +30 than along -30.
    assert laminate.H[0, 1] > 0.0


def test_poisson_ratio_of_an_unequal_laminate(im7):
    """-e_y / e_x under N_x alone; swapping the axes gives another value."""
    laminate = Laminate.from_angles([0.0, 0.0, 90.0, 0.0, 0.0], im7, 0.2)
    strain = np.linalg.solve(laminate.abd_matrix(), [1.0, 0, 0, 0, 0, 0])
    assert laminate.nu_xy == pytest.approx(-strain[1] / strain[0])
    other = np.linalg.solve(laminate.abd_matrix(), [0, 1.0, 0, 0, 0, 0])
    assert laminate.nu_xy != pytest.approx(-other[0] / other[1], rel=0.1)


@pytest.mark.parametrize("angle", [0.0, 20.0, 45.0, 90.0])
def test_axial_modulus_of_a_ply(im7, angle):
    from wrinklefe.core.eccentricity import _axial_modulus

    ply = Laminate.from_angles([angle], im7, 0.2)
    compliance = np.linalg.inv(ply.abd_matrix()[:3, :3])
    assert _axial_modulus(im7, angle) == pytest.approx(
        1.0 / (compliance[0, 0] * 0.2), rel=1e-9)


# ----------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------

def test_the_reaction_modulus_is_an_absolute_modulus(im7):
    """It divided out in the retention, so a wrong area did not show."""
    config = AnalysisConfig(
        angles=[0.0] * 4, amplitude=0.0, nx=4, ny=2, nz_per_ply=1,
        domain_length=20.0, domain_width=5.0)
    analysis = WrinkleAnalysis(config)
    result = analysis.run()
    modulus = analysis._reaction_modulus(result.mesh, result.laminate, -0.01)
    assert modulus == pytest.approx(im7.E1, rel=1e-6)


@pytest.mark.parametrize("amplitude", [0.05, 0.3])
def test_the_severity_index_formula(amplitude):
    """D = D0 (A / A_ref)^1.5 [1 + b max(theta - theta_c, 0)] M_f."""
    from wrinklefe import analysis as model

    result = WrinkleAnalysis(AnalysisConfig(
        amplitude=amplitude, wavelength=20.0, morphology="concave",
        analytical_only=True)).run()
    theta = math.atan(2.0 * math.pi * amplitude / 20.0)
    growth = 1.0 + model._BETA_ANGLE * max(theta - model._THETA_CRIT, 0.0)
    expected = (
        model._D0 * (amplitude / model._A_REF) ** 1.5 * growth
        * result.morphology_factor
    )
    assert result.damage_index == pytest.approx(min(expected, 0.999))


# ----------------------------------------------------------------------
# Saved results and the validation script
# ----------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["gaussian_decay", "sinusoidal_y"])
def test_a_through_width_wrinkle_can_be_reopened(tmp_path, mode):
    """It saved without complaint and then could not be loaded."""
    from wrinklefe.io.archive import load_results, save_results

    result = WrinkleAnalysis(AnalysisConfig(
        angles=[0.0] * 4, amplitude=0.1, morphology="uniform",
        transverse_mode=mode, nx=12, ny=4, nz_per_ply=1)).run()
    path = tmp_path / "case.wfr"
    save_results(result, path)
    again = load_results(path)
    before = result.wrinkle_config.wrinkles[0].profile
    after = again.wrinkle_config.wrinkles[0].profile
    x, y = np.linspace(0, 40, 9), np.linspace(0, 20, 9)
    np.testing.assert_array_equal(
        after.displacement(x, y), before.displacement(x, y))
    np.testing.assert_array_equal(
        again.field_results.displacement, result.field_results.displacement)


def test_the_validation_script_fails_on_nan(monkeypatch, capsys):
    """``nan > tolerance`` is false, so NaN predictions used to pass."""
    import sys
    from pathlib import Path

    scripts = str(Path(__file__).resolve().parents[1] / "scripts")
    monkeypatch.syspath_prepend(scripts)
    sys.modules.pop("validate", None)
    import validate

    nan = float("nan")
    monkeypatch.setattr(validate, "run_case_both", lambda d, c: (nan, nan))
    monkeypatch.setattr(validate, "run_case_gate", lambda d, c: nan)
    assert validate.main([]) != 0
    assert "DRIFT" in capsys.readouterr().out
