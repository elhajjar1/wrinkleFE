"""The wrinkled mesh has no preferred side.

Nodes on a ply boundary used to take the through-thickness decay of the
ply above them, which moved the wrinkle down by half a ply. The top ply
stayed flat, the crest did not reach the amplitude, and turning a part
over changed its predicted failure index from 2.03 to 1.76.
"""

from __future__ import annotations

import numpy as np
import pytest

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis
from wrinklefe.core.laminate import Laminate
from wrinklefe.core.material import MaterialLibrary
from wrinklefe.core.mesh import WrinkleMesh
from wrinklefe.core.morphology import WrinkleConfiguration, WrinklePlacement
from wrinklefe.core.wrinkle import GaussianSinusoidal
from wrinklefe.failure.evaluator import FailureEvaluator
from wrinklefe.solver.boundary import BoundaryHandler
from wrinklefe.solver.static import StaticSolver

LAYUP = [0.0, 0.0, 45.0, -45.0, 90.0, 45.0, -45.0, 0.0]
LENGTH = 48.0


class _Dent(GaussianSinusoidal):
    """The same wrinkle pointing the other way."""

    def displacement(self, x):
        return -super().displacement(x)

    def slope(self, x):
        return -super().slope(x)

    def curvature(self, x):
        return -super().curvature(x)


def _solve(angles, interface, z_position, mode, profile):
    laminate = Laminate.from_angles(
        angles, MaterialLibrary().get("IM7_8552"), 0.183)
    config = WrinkleConfiguration(
        [WrinklePlacement(
            profile=profile(amplitude=0.2, wavelength=16.0, width=12.0,
                            center=LENGTH / 2.0),
            ply_interface=interface, phase_offset=0.0)],
        decay_mode=mode,
    )
    config.wrinkle_z_position = z_position
    mesh = WrinkleMesh(
        laminate=laminate, wrinkle_config=config, Lx=LENGTH, Ly=5.0,
        nx=24, ny=2, nz_per_ply=1).generate()
    solver = StaticSolver(mesh, laminate)
    field = solver.solve(
        BoundaryHandler.compression_bcs(mesh, applied_strain=-0.01),
        keep_stiffness=True)
    reaction = float(np.sum(
        (solver._K @ field.displacement.ravel())[
            3 * mesh.nodes_on_face("x_max")]))
    indices, _modes = FailureEvaluator.default_criteria().evaluate_field(
        field.stress_local, [ply.material for ply in laminate.plies],
        mesh.ply_ids)
    height = mesh.nodes[:, 2].reshape(mesh.nz + 1, -1)
    return (
        reaction, max(float(np.max(v)) for v in indices.values()),
        height - height[:, :1],
    )


@pytest.mark.parametrize("mode, interface, z_position", [
    ("graded", 3, 0.3), ("default", 2, 0.5), ("uniform", 3, 0.5),
])
def test_a_part_turned_over_gives_the_same_answer(
    mode, interface, z_position,
):
    """Turned over: layup reversed with signs changed, position mirrored,
    and the bump now a dent."""
    n = len(LAYUP)
    force, index, lift = _solve(
        LAYUP, interface, z_position, mode, GaussianSinusoidal)
    turned_force, turned_index, turned_lift = _solve(
        [-a for a in reversed(LAYUP)], n - 2 - interface, 1.0 - z_position,
        mode, _Dent)
    np.testing.assert_allclose(lift, -turned_lift[::-1], atol=1e-14)
    assert turned_force == pytest.approx(force, rel=1e-9)
    assert turned_index == pytest.approx(index, rel=1e-6)


@pytest.mark.parametrize("nz_per_ply", [1, 2, 3])
@pytest.mark.parametrize("morphology", ["graded", "stack", "uniform"])
def test_the_crest_reaches_the_amplitude(morphology, nz_per_ply):
    """0.171 mm for 0.2 mm in 8 plies, and inverted elements at 3 per ply."""
    result = WrinkleAnalysis(AnalysisConfig(
        angles=[0.0] * 8, amplitude=0.1, morphology=morphology,
        interface_1=3, interface_2=3, nx=24, ny=2, nz_per_ply=nz_per_ply,
        domain_width=5.0)).run()
    mesh = result.mesh
    height = mesh.nodes[:, 2].reshape(mesh.nz + 1, -1)
    thickness = result.laminate.total_thickness
    flat = np.linspace(-thickness / 2.0, thickness / 2.0, mesh.nz + 1)
    assert (height - flat[:, None]).max() == pytest.approx(0.1, rel=1e-9)


@pytest.mark.parametrize("nz_per_ply", [2, 3])
def test_the_plies_do_not_depend_on_the_elements_through_them(nz_per_ply):
    """Ply boundaries sit at the same heights at any mesh density."""
    def boundaries(density):
        mesh = WrinkleAnalysis(AnalysisConfig(
            angles=[0.0] * 8, amplitude=0.1, morphology="graded",
            nx=24, ny=2, nz_per_ply=density, domain_width=5.0)).run().mesh
        return mesh.nodes[:, 2].reshape(mesh.nz + 1, -1)[::density]

    np.testing.assert_allclose(
        boundaries(nz_per_ply), boundaries(1), atol=1e-12)


@pytest.mark.parametrize("morphology", ["graded", "stack", "convex"])
def test_the_cohesive_mesh_has_the_same_shape(morphology):
    """It is built separately, with duplicated interface nodes."""
    common = dict(angles=[0.0] * 8, amplitude=0.1, morphology=morphology,
                  nx=16, ny=2, nz_per_ply=1, domain_width=5.0,
                  applied_strain=-0.0002)
    plain = WrinkleAnalysis(AnalysisConfig(**common)).run().mesh
    cohesive = WrinkleAnalysis(AnalysisConfig(
        enable_czm=True, czm_n_load_increments=1, **common)).run().mesh
    np.testing.assert_allclose(
        cohesive.nodes[cohesive.elements], plain.nodes[plain.elements],
        atol=1e-12)
    np.testing.assert_allclose(
        cohesive.fiber_angles[cohesive.elements],
        plain.fiber_angles[plain.elements], atol=1e-12)
