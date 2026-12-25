"""A load state reaches each ply as lamination theory shares it out, and a
graded wrinkle reaches its amplitude (issues #591 and #594)."""

from __future__ import annotations

import numpy as np
import pytest

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis
from wrinklefe.core.laminate import Laminate, LoadState
from wrinklefe.core.material import MaterialLibrary
from wrinklefe.core.mesh import WrinkleMesh
from wrinklefe.solver.boundary import BoundaryHandler
from wrinklefe.solver.static import StaticSolver

QI = [0, 45, -45, 90, 90, -45, 45, 0]
MATERIAL = MaterialLibrary().get("IM7_8552")

STATES = [
    LoadState(Nx=-500.0),
    LoadState(Ny=-500.0),
    LoadState(Nxy=300.0),
    LoadState(Nx=-400.0, Ny=100.0, Nxy=150.0),
]


@pytest.mark.parametrize("load", STATES)
@pytest.mark.parametrize("nz_per_ply", [1, 2])
def test_every_ply_of_a_flat_laminate_has_its_lamination_theory_stress(
        load, nz_per_ply):
    """Up to the edges: they used to carry one average stress."""
    laminate = Laminate.from_angles(QI, MATERIAL, 0.183)
    mesh = WrinkleMesh(laminate, None, Lx=12.0, Ly=6.0, nx=4, ny=3,
                       nz_per_ply=nz_per_ply).generate()
    stress = StaticSolver(mesh, laminate).solve_load_state(load).stress_local
    scale = np.abs(stress).max()
    for ply in range(laminate.n_plies):
        expected = laminate.ply_stresses_local(load, ply)
        found = stress[mesh.ply_ids == ply]
        for component, value in zip((0, 1, 5), expected, strict=True):
            np.testing.assert_allclose(
                found[..., component], value, atol=1e-6 * scale)


def test_an_unsymmetric_laminate_curves_as_lamination_theory_says():
    load = LoadState(Nx=-100.0, Mx=5.0)
    laminate = Laminate.from_angles([0, 0, 90, 90], MATERIAL, 0.183)
    mesh = WrinkleMesh(laminate, None, Lx=12.0, Ly=6.0, nx=4, ny=3,
                       nz_per_ply=1).generate()
    forces = BoundaryHandler(mesh).get_force_dofs(
        BoundaryHandler.load_state_to_bcs(load, mesh)).reshape(-1, 3)
    end = mesh.nodes_on_face("x_max")
    lever = mesh.nodes[end, 2] - mesh.nodes[:, 2].mean()
    assert forces[end, 0].sum() == pytest.approx(-100.0 * 6.0)
    assert forces[end, 0] @ lever == pytest.approx(5.0 * 6.0)
    assert np.abs(forces.sum(axis=0)).max() < 1e-9


def test_a_wrinkled_edge_carries_the_stated_load():
    result = WrinkleAnalysis(AnalysisConfig(
        angles=QI, morphology="graded", amplitude=0.3, nx=12, ny=2,
        load_state=LoadState(Ny=-500.0))).run()
    mesh = result.mesh
    forces = BoundaryHandler(mesh).get_force_dofs(
        BoundaryHandler.load_state_to_bcs(LoadState(Ny=-500.0), mesh))
    side = forces[1::3][mesh.nodes_on_face("y_max")].sum()
    assert side == pytest.approx(-500.0 * mesh.domain_size[0])


def test_the_same_load_gives_the_same_knockdown_by_force_and_by_strain():
    base = dict(angles=QI, morphology="graded", amplitude=0.3, nx=24, ny=4)
    strain = WrinkleAnalysis(AnalysisConfig(**base)).run()
    force = WrinkleAnalysis(AnalysisConfig(
        **base, load_state=LoadState(Nx=-500.0))).run()
    by_strain = (strain.retention_factors["larc05"]
                 * strain.modulus_retention_global)
    # 0.882 against 0.835 before.
    assert force.load_state_factor_knockdown == pytest.approx(
        by_strain, rel=0.02)
    flat = force.fe_failure_report_pristine.fpf["larc05"]["load_factor"]
    theory = force.failure_report.fpf["larc05"]["load_factor"]
    assert flat == pytest.approx(theory, rel=1e-4)


def test_the_gauge_section_can_leave_out_the_side_edges():
    laminate = Laminate.from_angles(QI, MATERIAL, 0.183)

    def rows(ny):
        mesh = WrinkleMesh(laminate, None, Lx=48.0, Ly=20.0, nx=12, ny=ny,
                           nz_per_ply=1).generate()
        inside = mesh.gauge_elements(side_edges=True)
        assert not np.any(inside & ~mesh.gauge_elements())
        row = (np.arange(mesh.n_elements) // mesh.nx) % mesh.ny
        return sorted(set(row[inside].tolist()))

    # Two thicknesses are 2.9 mm; the middle row where none is that far in.
    assert rows(10) == [2, 3, 4, 5, 6, 7]
    assert rows(3) == [1]
    assert rows(2) == [0, 1]


# --- #594 -------------------------------------------------------------

@pytest.mark.parametrize("n_plies", [3, 5, 7, 8])
@pytest.mark.parametrize("nz_per_ply", [1, 2, 3])
@pytest.mark.parametrize("position", [0.5, 0.4])
def test_a_graded_wrinkle_reaches_its_amplitude(n_plies, nz_per_ply, position):
    config = AnalysisConfig(
        angles=[0.0] * n_plies, morphology="graded", amplitude=0.05,
        wrinkle_z_position=position, nx=48, ny=2, nz_per_ply=nz_per_ply)
    mesh = WrinkleAnalysis(config).run().mesh
    z = mesh.nodes[:, 2].reshape(mesh.nz + 1, mesh.ny + 1, mesh.nx + 1)
    lift = z[:, 0, :] - np.linspace(z[0, 0, 0], z[-1, 0, 0], mesh.nz + 1)[:, None]
    assert np.abs(lift).max() == pytest.approx(0.05, rel=1e-6)
    # The outer surfaces stay flat, as they did.
    assert np.ptp(z[0]) == pytest.approx(0.0, abs=1e-12)
    assert np.ptp(z[-1]) == pytest.approx(0.0, abs=1e-12)
