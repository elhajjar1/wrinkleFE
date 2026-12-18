"""Displacements the Newton solver holds from the start of the ramp.

``NewtonRaphsonSolver`` scales every prescribed displacement by the load
factor, which is right for the load being ramped.  A state that exists
before loading starts needs the opposite: a coupon that has cooled freely
has its loaded end at the free thermal displacement in every increment,
and the mechanical displacement ramps on top of it (issue #505).
``constant_boundary_conditions`` carries those.
"""

from __future__ import annotations

import numpy as np
import pytest

from wrinklefe.core.laminate import Laminate, Ply
from wrinklefe.core.material import OrthotropicMaterial
from wrinklefe.core.mesh import MeshData
from wrinklefe.elements.cohesive8 import Cohesive8Element, CohesiveProperties
from wrinklefe.solver.assembler import GlobalAssembler
from wrinklefe.solver.boundary import BoundaryCondition, BoundaryHandler
from wrinklefe.solver.nonlinear import NewtonRaphsonSolver

_PROPS = CohesiveProperties(
    K=1.0e5, sigma_max=50.0, tau_max=80.0,
    GIc=0.5, GIIc=1.5, eta_BK=1.45, beta=1.0,
)
_TOP = np.array([12, 13, 14, 15])
_BOTTOM = np.array([0, 1, 2, 3])
_TOP_UZ = 3 * _TOP + 2


def _sandwich() -> tuple[GlobalAssembler, MeshData]:
    """Two stiff unit cubes joined by one cohesive element at z = 1."""
    quad = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    nodes = np.vstack([
        np.column_stack([quad, np.full(4, z)]) for z in (0.0, 1.0, 1.0, 2.0)
    ])
    mesh = MeshData(
        nodes=nodes,
        elements=np.array([[0, 1, 2, 3, 4, 5, 6, 7],
                           [8, 9, 10, 11, 12, 13, 14, 15]], dtype=np.intp),
        ply_ids=np.zeros(2, dtype=np.intp),
        fiber_angles=np.zeros(16),
        ply_angles=np.zeros(2),
        nx=1, ny=1, nz=2,
    )
    mat = OrthotropicMaterial(
        E1=1.0e8, E2=1.0e8, E3=1.0e8, G12=4.0e7, G13=4.0e7, G23=4.0e7,
        nu12=0.25, nu13=0.25, nu23=0.25, name="iso-stiff",
    )
    ids = np.arange(4, 12, dtype=np.intp)
    coh = Cohesive8Element(mesh.nodes[ids], _PROPS, node_ids=ids, elem_id=0)
    assembler = GlobalAssembler(
        mesh, Laminate([Ply(material=mat, angle=0.0, thickness=1.0)]),
        cohesive_elements=[(0, coh)],
    )
    return assembler, mesh


def _supports() -> list[BoundaryCondition]:
    return [
        BoundaryCondition(bc_type="fixed", node_ids=_BOTTOM, dofs=[0, 1, 2]),
        BoundaryCondition(bc_type="fixed", node_ids=_TOP, dofs=[0, 1]),
    ]


def _lift(uz: float) -> BoundaryCondition:
    return BoundaryCondition(
        bc_type="displacement", node_ids=_TOP, dofs=[2], value=float(uz)
    )


def _top_uz_per_increment(scaled, constant=None, n_increments=4):
    assembler, mesh = _sandwich()
    seen: list[tuple[float, float]] = []

    def record(inc: int, lam: float, u: np.ndarray) -> None:
        seen.append((lam, float(u[_TOP_UZ].mean())))

    solver = NewtonRaphsonSolver(
        assembler=assembler,
        bc_handler=BoundaryHandler(mesh),
        boundary_conditions=scaled,
        constant_boundary_conditions=constant,
        n_increments=n_increments,
        increment_callback=record,
    )
    outcome = solver.solve()
    assert outcome["converged"]
    return seen


# Openings well inside the elastic range of the interface (it starts to
# damage at sigma_max / K = 5e-4 mm).
_RAMPED = 1.0e-4
_HELD = 2.0e-4


def test_a_ramped_displacement_is_scaled_by_the_load_factor():
    seen = _top_uz_per_increment([*_supports(), _lift(_RAMPED)])
    for lam, uz in seen:
        assert uz == pytest.approx(lam * _RAMPED, rel=1e-6)
    assert [lam for lam, _ in seen] == [0.25, 0.5, 0.75, 1.0]


def test_a_constant_displacement_is_there_from_the_first_increment():
    """The same degree of freedom in both lists gets
    ``constant + load_factor * ramped``."""
    seen = _top_uz_per_increment(
        [*_supports(), _lift(_RAMPED)], constant=[_lift(_HELD)]
    )
    for lam, uz in seen:
        assert uz == pytest.approx(_HELD + lam * _RAMPED, rel=1e-6)
    # Already displaced at the first increment, by more than the ramp
    # alone would reach at the last.
    assert seen[0][1] > _RAMPED


def test_a_constant_displacement_on_its_own_degree_of_freedom():
    """Held at full value throughout when nothing ramps on it."""
    seen = _top_uz_per_increment(_supports(), constant=[_lift(_HELD)])
    for _lam, uz in seen:
        assert uz == pytest.approx(_HELD, rel=1e-6)


def test_no_constant_conditions_changes_nothing():
    plain = _top_uz_per_increment([*_supports(), _lift(_RAMPED)])
    empty = _top_uz_per_increment(
        [*_supports(), _lift(_RAMPED)], constant=[]
    )
    assert plain == empty
