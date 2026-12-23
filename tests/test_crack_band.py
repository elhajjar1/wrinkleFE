"""``crack_band=True`` follows its documented law.

The damage was driven by the index of the already softened stress, which
stops at 1 once the element yields, and every update softened a material
that had been softened before. A bar in compression carried its strength
for ever: it never failed and had no fracture energy.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from wrinklefe.core.laminate import Laminate
from wrinklefe.core.material import MaterialLibrary
from wrinklefe.core.mesh import WrinkleMesh
from wrinklefe.solver.progressive_damage import ProgressiveDamageSolver

MATERIAL = MaterialLibrary().get("AC318_S6C10_vacbag")
LENGTH = 12.0


def _bar(nx: int, toughness: float, n_increments: int = 40):
    """A flat unidirectional bar with one element 2 % weaker."""
    laminate = Laminate.from_angles([0.0, 0.0], MATERIAL, 0.44)
    mesh = WrinkleMesh(laminate, None, Lx=LENGTH, Ly=4.0, nx=nx, ny=1,
                       nz_per_ply=1).generate()
    column = np.floor(
        mesh.nodes[mesh.elements][:, :, 0].mean(axis=1) * nx / LENGTH)
    weak = dataclasses.replace(MATERIAL, Xc=0.98 * MATERIAL.Xc, name="weak")
    mesh.element_material_override = {
        int(e): weak for e in np.flatnonzero(column == nx // 2)}
    failure_strain = 2.0 * toughness / (MATERIAL.Xc * LENGTH)
    result = ProgressiveDamageSolver(
        mesh, laminate, applied_strain=-1.2 * failure_strain,
        n_increments=n_increments, crack_band=True, Gc_fiber=toughness,
        max_equilibrium_iters=40,
    ).solve()
    strain = np.array([0.0] + [abs(e) for e, _s in result.history])
    stress = np.array([0.0] + [s for _e, s in result.history])
    return result, strain, stress


@pytest.mark.parametrize("nx", [1, 3, 6])
def test_a_bar_dissipates_the_fracture_energy_whatever_the_mesh(nx):
    toughness = 30.0
    result, strain, stress = _bar(nx, toughness)
    assert result.peak_stress == pytest.approx(0.98 * MATERIAL.Xc, rel=5e-3)
    assert stress[-1] < 0.03 * MATERIAL.Xc
    # 3 % for the little stiffness a failed element keeps.
    assert np.trapezoid(stress, strain) * LENGTH == pytest.approx(
        toughness, rel=0.03)


def test_the_softening_is_a_straight_line():
    """One element: from Xc at the failure strain down to zero at
    ``2 Gc / (Xc h)``."""
    toughness = 30.0
    _result, strain, stress = _bar(1, toughness)
    strength = 0.98 * MATERIAL.Xc
    onset = strength / MATERIAL.E1
    final = 2.0 * toughness / (strength * LENGTH)
    falling = (strain > 1.05 * onset) & (strain < 0.95 * final)
    assert falling.sum() > 10
    line = strength * (final - strain[falling]) / (final - onset)
    np.testing.assert_allclose(stress[falling], line, atol=0.005 * strength)


def test_a_tougher_fibre_softens_later():
    """Same bar, same strain: more fracture energy, more stress left."""
    peaks = []
    for toughness in (20.0, 40.0):
        _result, strain, stress = _bar(3, toughness)
        peaks.append(np.interp(0.012, strain, stress))
    assert peaks[1] > 1.3 * peaks[0]
