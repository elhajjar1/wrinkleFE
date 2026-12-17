"""The constants a cohesive solve reuses instead of rebuilding.

A Newton iteration evaluates every cohesive element at four Gauss points.
Three things it needs are the same on every call: the displacement-jump
matrix at each Gauss point, the element's global DOFs, and the row and
column indices of its tangent.  They were rebuilt on every call, which was
about a quarter of the time of a delamination solve.  They are now built
once.

These tests pin that the cached values are the ones the code used to
compute, that a solve gives bit-for-bit the same answer, and that the
shared arrays cannot be changed from outside.
"""

from __future__ import annotations

import numpy as np
import pytest

from wrinklefe.core.laminate import Laminate, Ply
from wrinklefe.core.material import OrthotropicMaterial
from wrinklefe.core.mesh import MeshData
from wrinklefe.elements.cohesive8 import (
    Cohesive8Element,
    CohesiveProperties,
    _gauss_points_quad,
    _jump_matrices,
    _quad_shape_functions,
    make_initial_state,
)
from wrinklefe.solver.assembler import GlobalAssembler

_PROPS = CohesiveProperties(
    K=1.0e5, sigma_max=50.0, tau_max=80.0,
    GIc=0.5, GIIc=1.5, eta_BK=1.45, beta=1.0,
)
_QUAD = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


def _element(skew: float = 0.0, **kwargs) -> Cohesive8Element:
    """A unit-square interface element; ``skew`` tilts it out of plane."""
    face = np.column_stack([_QUAD, skew * _QUAD[:, 0]])
    return Cohesive8Element(np.vstack([face, face]), _PROPS, **kwargs)


def _jump_matrix_as_first_written(xi: float, eta: float) -> np.ndarray:
    """The matrix the element used to build on every call."""
    N = _quad_shape_functions(xi, eta)
    B = np.zeros((3, 24))
    for i in range(4):
        for axis in range(3):
            B[axis, 3 * i + axis] = -N[i]
            B[axis, 3 * (i + 4) + axis] = N[i]
    return B


# ----------------------------------------------------------------------
# The jump matrices
# ----------------------------------------------------------------------

class TestJumpMatrices:
    def test_one_matrix_per_gauss_point_of_the_2x2_rule(self):
        matrices = _jump_matrices(2)
        assert len(matrices) == 4
        assert all(B.shape == (3, 24) for B in matrices)

    def test_they_are_the_matrices_the_element_used_to_build(self):
        points, _ = _gauss_points_quad(order=2)
        for B, (xi, eta) in zip(_jump_matrices(2), points, strict=True):
            np.testing.assert_array_equal(
                B, _jump_matrix_as_first_written(xi, eta)
            )

    def test_a_rigid_separation_gives_that_jump_everywhere(self):
        """Shape functions sum to one, so moving the whole top face by a
        vector opens the interface by that vector at every Gauss point."""
        u = np.zeros(24)
        u[12:] = np.tile([0.3, -0.2, 0.5], 4)
        for B in _jump_matrices(2):
            np.testing.assert_allclose(B @ u, [0.3, -0.2, 0.5], atol=1e-15)

    def test_moving_both_faces_together_opens_nothing(self):
        u = np.tile([0.3, -0.2, 0.5], 8)
        for B in _jump_matrices(2):
            np.testing.assert_allclose(B @ u, 0.0, atol=1e-15)

    def test_every_element_shares_the_same_matrices(self):
        a, b = _element(), _element(skew=0.4)
        for g in range(4):
            assert a._B_jump(g) is b._B_jump(g)
            assert a._B_jump(g) is _jump_matrices(2)[g]

    def test_the_shared_matrices_cannot_be_written(self):
        """One element's caller must not be able to change every element."""
        with pytest.raises(ValueError, match="read-only"):
            _element()._B_jump(0)[0, 0] = 1.0


# ----------------------------------------------------------------------
# The element's tangent and force are unchanged
# ----------------------------------------------------------------------

def _tangent_and_force_as_first_written(elem, u, state_prev):
    """``tangent_and_force`` with the jump matrix rebuilt at each point."""
    K_t = np.zeros((24, 24))
    F_int = np.zeros(24)
    for g in range(elem._n_gp):
        B = _jump_matrix_as_first_written(*elem._gp_points[g])
        R = elem._R_gp[g]
        detJ = elem._detJ_gp[g]
        w = elem._gp_weights[g]
        delta_local = R @ (B @ u)
        T_local, D_local, _ = elem._law_local(delta_local, state_prev[g])
        F_int += B.T @ (R.T @ T_local) * detJ * w
        K_t += B.T @ (R.T @ D_local @ R) @ B * detJ * w
    return K_t, F_int


@pytest.mark.parametrize("skew", [0.0, 0.4])
@pytest.mark.parametrize(
    "top_face_motion",
    [
        (0.0, 0.0, 2.0e-4),      # opening, still elastic
        (0.0, 0.0, 4.0e-3),      # opening, damaging
        (3.0e-3, 1.0e-3, 0.0),   # shear, damaging
        (2.0e-3, 0.0, -1.0e-3),  # shear under compression
        (0.0, 0.0, 5.0e-2),      # fully failed
    ],
)
def test_tangent_and_force_are_bit_for_bit_what_they_were(
    skew, top_face_motion
):
    elem = _element(skew=skew)
    rng = np.random.default_rng(7)
    u = 1.0e-5 * rng.standard_normal(24)
    u[12:] += np.tile(top_face_motion, 4)
    state = make_initial_state(elem.n_gp)

    K_t, F_int, _ = elem.tangent_and_force(u, state)
    K_ref, F_ref = _tangent_and_force_as_first_written(elem, u, state)
    np.testing.assert_array_equal(K_t, K_ref)
    np.testing.assert_array_equal(F_int, F_ref)


def test_the_material_tangent_is_diagonal_in_the_local_frame():
    elem = _element()
    state = make_initial_state(elem.n_gp)[0]
    _, D_local, new = elem._law_local(np.array([4.0e-3, 1.0e-3, 0.0]), state)
    assert 0.0 < new.d < 1.0
    secant = (1.0 - new.d) * _PROPS.K
    np.testing.assert_array_equal(D_local, np.diag([secant, secant, secant]))
    # Under compression the normal direction keeps the full penalty.
    _, D_closed, _ = elem._law_local(np.array([-1.0e-3, 4.0e-3, 0.0]), new)
    assert D_closed[0, 0] == _PROPS.K
    assert np.count_nonzero(D_closed - np.diag(np.diag(D_closed))) == 0


# ----------------------------------------------------------------------
# The assembler's index arrays
# ----------------------------------------------------------------------

def _sandwich() -> tuple[GlobalAssembler, Cohesive8Element]:
    """Two stiff unit cubes joined by one cohesive element at z = 1."""
    nodes = np.vstack([
        np.column_stack([_QUAD, np.full(4, z)]) for z in (0.0, 1.0, 1.0, 2.0)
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
    return assembler, coh


class TestCohesiveIndices:
    def test_they_are_the_dofs_and_the_tangents_row_and_column_grid(self):
        assembler, coh = _sandwich()
        dofs, rows, cols = assembler._cohesive_indices(0, coh)
        expected = GlobalAssembler._cohesive_dof_indices(coh)
        np.testing.assert_array_equal(dofs, expected)
        ii, jj = np.meshgrid(expected, expected, indexing="ij")
        np.testing.assert_array_equal(rows, ii.ravel())
        np.testing.assert_array_equal(cols, jj.ravel())
        # Node 4 is the element's first node: DOFs 12, 13, 14.
        assert dofs[:3].tolist() == [12, 13, 14]
        assert rows.shape == cols.shape == (576,)

    def test_they_are_built_once(self):
        assembler, coh = _sandwich()
        first = assembler._cohesive_indices(0, coh)
        second = assembler._cohesive_indices(0, coh)
        assert all(a is b for a, b in zip(first, second, strict=True))

    def test_an_assembly_fills_the_cache(self):
        assembler, coh = _sandwich()
        assert assembler._cohesive_index_cache == {}
        assembler.assemble_residual_and_tangent(np.zeros(assembler.mesh.n_dof))
        assert list(assembler._cohesive_index_cache) == [0]

    def test_they_cannot_be_written(self):
        assembler, coh = _sandwich()
        for array in assembler._cohesive_indices(0, coh):
            with pytest.raises(ValueError, match="read-only"):
                array[0] = 0

    def test_replacing_the_node_ids_rebuilds_them(self):
        """The cache must not outlive the nodes it was built from."""
        assembler, coh = _sandwich()
        before, _, _ = assembler._cohesive_indices(0, coh)
        coh.node_ids = coh.node_ids[[1, 2, 3, 0, 5, 6, 7, 4]]
        after, rows, cols = assembler._cohesive_indices(0, coh)
        assert after is not before
        np.testing.assert_array_equal(
            after, GlobalAssembler._cohesive_dof_indices(coh)
        )
        ii, jj = np.meshgrid(after, after, indexing="ij")
        np.testing.assert_array_equal(rows, ii.ravel())
        np.testing.assert_array_equal(cols, jj.ravel())


def test_the_three_assembly_paths_agree_and_do_not_drift():
    """Tangent, internal force and the combined pass read the same cached
    indices; assembling twice must give the same matrices bit for bit."""
    assembler, _ = _sandwich()
    rng = np.random.default_rng(11)
    u = 1.0e-4 * rng.standard_normal(assembler.mesh.n_dof)
    u[36:] += 3.0e-3  # lift the top cube: the interface opens and damages

    K_a, F_a = assembler.assemble_residual_and_tangent(u)
    K_b, F_b = assembler.assemble_residual_and_tangent(u)
    np.testing.assert_array_equal(K_a.toarray(), K_b.toarray())
    np.testing.assert_array_equal(F_a, F_b)

    np.testing.assert_array_equal(
        assembler.assemble_tangent(u).toarray(), K_a.toarray()
    )
    np.testing.assert_array_equal(assembler.assemble_internal_force(u), F_a)
    # The cohesive element really contributed: the tangent couples the
    # two cubes, which share no node.
    assert K_a.toarray()[12:24, 24:36].any()
