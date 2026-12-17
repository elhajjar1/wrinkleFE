"""``ProgressiveDamageSolver.solve()`` leaves the caller's mesh as it found it.

The solver degrades an element by replacing its entry in
``mesh.element_material_override``.  It used to write those entries into
the caller's dict and leave them there, so a second solve on the same mesh
started from the damaged state: 622.8 MPa, then 262.2 MPa, on the mesh
below.  ``WrinkleAnalysis`` worked around it by saving and restoring the
attribute, which only helped when it was ``None`` beforehand.

The damage now goes to a working copy that is on the mesh only while the
solve runs, and comes back on the result as ``degraded_materials``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from wrinklefe.core.laminate import Laminate
from wrinklefe.core.material import OrthotropicMaterial
from wrinklefe.core.mesh import WrinkleMesh
from wrinklefe.solver.progressive_damage import ProgressiveDamageSolver


@pytest.fixture
def setup():
    laminate = Laminate.from_angles([0, 0, 0, 0], OrthotropicMaterial(), 0.183)
    mesh = WrinkleMesh(laminate, None, Lx=8.0, Ly=2.0, nx=4, ny=1).generate()
    return mesh, laminate


def _solver(mesh, laminate, **kwargs):
    return ProgressiveDamageSolver(
        mesh, laminate, applied_strain=-0.02, n_increments=3, **kwargs
    )


def test_second_solve_on_the_same_mesh_gives_the_same_answer(setup):
    mesh, laminate = setup
    first = _solver(mesh, laminate).solve()
    second = _solver(mesh, laminate).solve()
    assert first.n_failed_elements > 0
    assert second.peak_stress == pytest.approx(first.peak_stress, rel=1e-12)
    assert second.history == first.history


def test_mesh_without_an_override_still_has_none(setup):
    mesh, laminate = setup
    assert mesh.element_material_override is None
    result = _solver(mesh, laminate).solve()
    assert mesh.element_material_override is None
    assert result.degraded_materials


def test_callers_override_is_restored_unchanged(setup):
    """The caller's own entries are the starting state of the solve, and the
    same dict object, with the same content, is back afterwards."""
    mesh, laminate = setup
    stiffer = replace(OrthotropicMaterial(), E2=12000.0, name="callers")
    callers = {0: stiffer}
    mesh.element_material_override = callers
    result = _solver(mesh, laminate).solve()
    assert mesh.element_material_override is callers
    assert callers == {0: stiffer}
    # Element 0 was degraded from the caller's card, not from the ply's.
    assert result.degraded_materials[0].name.startswith("callers")


def test_override_is_restored_when_the_solve_raises(setup, monkeypatch):
    mesh, laminate = setup
    solver = _solver(mesh, laminate)

    def boom(*args, **kwargs):
        raise RuntimeError("solver failed")

    monkeypatch.setattr(solver, "_degrade_failed_elements", boom)
    with pytest.raises(RuntimeError, match="solver failed"):
        solver.solve()
    assert mesh.element_material_override is None


def test_degraded_materials_are_the_final_damage_state(setup):
    """Setting them as the override reproduces the end-of-ramp stiffness:
    a further solve from that state carries less than the first did."""
    mesh, laminate = setup
    first = _solver(mesh, laminate).solve()
    degraded = first.degraded_materials
    assert all(isinstance(m, OrthotropicMaterial) for m in degraded.values())
    assert all(0 <= e < mesh.n_elements for e in degraded)
    pristine = laminate.plies[0].material
    assert all(m.E1 < pristine.E1 or m.E2 < pristine.E2 or m.G12 < pristine.G12
               for m in degraded.values())

    mesh.element_material_override = dict(degraded)
    continued = _solver(mesh, laminate).solve()
    assert continued.peak_stress < 0.9 * first.peak_stress
    assert np.isfinite(continued.peak_stress)


def test_crack_band_path_leaves_the_mesh_alone_too(setup):
    mesh, laminate = setup
    first = _solver(mesh, laminate, crack_band=True).solve()
    assert mesh.element_material_override is None
    second = _solver(mesh, laminate, crack_band=True).solve()
    assert second.peak_stress == pytest.approx(first.peak_stress, rel=1e-12)
