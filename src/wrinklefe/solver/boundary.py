"""Boundary condition handling and CLT-to-3D load mapping.

Provides:

- :class:`BoundaryCondition` — a dataclass describing a single BC
  (fixed, displacement, force, pressure, or symmetry).
- :class:`BoundaryHandler` — resolves BCs against a mesh and applies
  them to the global system ``K u = F`` via the penalty method or the
  elimination (partitioning) method.
- Convenience functions for common loading scenarios (uniaxial
  compression, pure bending) and a mapping from CLT
  :class:`~wrinklefe.core.laminate.LoadState` to 3-D BCs.

References
----------
Bathe, K.-J. (2006). Finite Element Procedures, Chapter 4.
Cook, R.D. et al. (2002). Concepts and Applications of Finite Element
    Analysis, 4th ed., Chapter 2.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import sparse

from wrinklefe.core._checks import require_finite
from wrinklefe.core.laminate import Laminate, LoadState
from wrinklefe.core.mesh import MeshData

logger = logging.getLogger(__name__)

# ======================================================================
# Penalty method for displacement BCs
# ======================================================================

# Textbook penalty scaling (Bathe, Finite Element Procedures, sec. 4.2.2):
# alpha = _PENALTY_SCALE * max(|diag(K)|).  For typical FE stiffness diagonals
# (~1e3 - 1e6 N/mm), this puts alpha in the 1e11 - 1e14 range, which is
# large enough to enforce u_i ~= u_prescribed to ~8 significant digits but
# small enough to keep cond(K) well below the float64 limit (~1e16).  A
# fixed mega-penalty like 1e20 silently destroys accuracy in the
# unconstrained DOFs through ill-conditioning.
_PENALTY_SCALE = 1.0e8


def apply_penalty_bcs(
    K: sparse.csc_matrix,
    F: np.ndarray,
    constrained_dofs: dict[int, float],
    *,
    in_place: bool = False,
    penalty: float | None = None,
) -> tuple[sparse.csc_matrix, np.ndarray]:
    """Apply displacement boundary conditions via the penalty method.

    For each constrained DOF *i* with prescribed value *u_i*:

    .. math::

        K_{ii} \\mathrel{+}= \\alpha, \\qquad F_i \\mathrel{+}= \\alpha \\, u_i

    where the penalty factor scales with the problem,
    :math:`\\alpha = \\text{scale} \\cdot \\max(|\\mathrm{diag}(K)|, 1)`,
    with ``scale = _PENALTY_SCALE = 1e8`` (Bathe sec. 4.2.2).  This
    preserves matrix symmetry and sparsity, and keeps cond(K) bounded.

    Parameters
    ----------
    K : scipy.sparse.csc_matrix
        Global stiffness matrix.
    F : np.ndarray
        Global force vector (length ``n_dof``).
    constrained_dofs : dict[int, float]
        Mapping ``{dof_index: prescribed_value}``.
    in_place : bool, keyword-only, optional
        If ``True``, mutate ``K`` and ``F`` in place (faster, no copy).
        Default ``False``: both inputs are copied, so the caller's data
        is preserved.  Pass ``in_place=True`` only when the caller owns
        ``K`` and ``F`` exclusively (e.g. inside ``StaticSolver.solve``).
    penalty : float or None, optional
        Override the computed penalty value.  Normally ``None`` (the
        default), in which case ``alpha`` is derived from
        ``max(|diag(K)|)`` per the convention above.  Provided as an
        escape hatch for legacy callers and tests; prefer the default.

    Returns
    -------
    K_modified : scipy.sparse.csc_matrix
        Stiffness matrix with diagonal augmented at constrained DOFs
        (same object as input if ``in_place=True``, else a copy).
    F_modified : np.ndarray
        Force vector with penalty contribution added at constrained DOFs
        (same object as input if ``in_place=True``, else a copy).

    Notes
    -----
    Uses ``scipy.sparse.diags`` plus a sparse add to inject the diagonal
    contribution — no LIL round-trip is needed.  This is both faster and
    avoids changing the sparsity pattern outside the diagonal.
    """
    if not constrained_dofs:
        if in_place:
            return K, F
        return K.copy(), F.copy()

    if penalty is None:
        diag_max = float(np.abs(K.diagonal()).max())
        alpha = _PENALTY_SCALE * max(diag_max, 1.0)
    else:
        alpha = float(penalty)

    n_dof = K.shape[0]
    dofs = np.fromiter(constrained_dofs.keys(), dtype=np.intp,
                        count=len(constrained_dofs))
    vals = np.fromiter(constrained_dofs.values(), dtype=np.float64,
                        count=len(constrained_dofs))

    # Build a sparse diagonal contribution: alpha at each constrained DOF.
    diag_data = np.zeros(n_dof, dtype=np.float64)
    diag_data[dofs] = alpha
    K_pen = sparse.diags(diag_data, 0, format="csc")

    if in_place:
        # K is csc; (csc + csc) -> csc, but it returns a new object.  We
        # cannot truly modify K's data array in place without touching
        # its sparsity pattern, so re-bind the local name and let the
        # caller pick up the returned reference.
        K_out = (K + K_pen).tocsc()
        F[dofs] += alpha * vals
        return K_out, F

    K_out = (K + K_pen).tocsc()
    F_out = F.copy()
    F_out[dofs] += alpha * vals
    return K_out, F_out


# ======================================================================
# Internal helpers
# ======================================================================

def _quad_areas(nodes: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """Return the area of each Q4 quadrilateral, by triangle split.

    Splits each quad ``(n0, n1, n2, n3)`` along the ``n0-n2`` diagonal
    into two triangles and sums ``|d1 x d2| / 2`` for each.  This is
    exact for planar quads and a sensible bilinear approximation for
    mildly non-planar (e.g. wrinkled) faces.

    Parameters
    ----------
    nodes : np.ndarray
        Shape ``(n_nodes, 3)`` coordinate array.
    quads : np.ndarray
        Shape ``(n_quads, 4)`` corner-node-index array.

    Returns
    -------
    np.ndarray
        Shape ``(n_quads,)`` array of areas.
    """
    p0 = nodes[quads[:, 0]]
    p1 = nodes[quads[:, 1]]
    p2 = nodes[quads[:, 2]]
    p3 = nodes[quads[:, 3]]
    # Triangle 0-1-2
    cross1 = np.cross(p1 - p0, p2 - p0)
    # Triangle 0-2-3
    cross2 = np.cross(p2 - p0, p3 - p0)
    a1 = 0.5 * np.linalg.norm(cross1, axis=1)
    a2 = 0.5 * np.linalg.norm(cross2, axis=1)
    return np.asarray(a1 + a2)


#: Contact-pressure shapes of :meth:`BoundaryHandler.three_point_bend_bcs`.
_LOAD_PROFILES = ("uniform", "hertz")

#: How far a support may lie from the nearest line of nodes, as a share of
#: the span, before the fixture is refused.
_SUPPORT_TOLERANCE = 0.01


def _patch_shares(
    x: np.ndarray, start: float, stop: float, profile: str
) -> np.ndarray:
    """Share of a load on ``[start, stop]`` taken by each node of a line.

    The integral of the pressure times each node's linear shape function,
    in closed form, for a pressure whose total is one. The shares add up to
    one and have their centroid at the middle of the patch, whatever the
    spacing of *x* (ascending) and wherever the patch ends inside an
    element.
    """
    middle, half = 0.5 * (start + stop), 0.5 * (stop - start)

    def moments(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Integrals of p and of s p from the middle to *s* (in half-lengths)."""
        if profile == "uniform":
            return 0.5 * s, 0.25 * s**2
        root = np.sqrt(np.clip(1.0 - s**2, 0.0, None))
        return (s * root + np.arcsin(s)) / math.pi, -2.0 * root**3 / (3.0 * math.pi)

    zeroth, first = moments(np.clip((x - middle) / half, -1.0, 1.0))
    load = np.diff(zeroth)                              # on each interval
    lever = middle * load + half * np.diff(first)       # its moment about 0
    to_upper = (lever - x[:-1] * load) / np.diff(x)
    shares = np.zeros(len(x))
    shares[1:] += to_upper
    shares[:-1] += load - to_upper
    return shares


# ======================================================================
# BoundaryCondition dataclass
# ======================================================================

@dataclass
class BoundaryCondition:
    """A single boundary condition applied to mesh nodes.

    Exactly one of *face* or *node_ids* must be specified to identify
    the affected nodes.  For face-based BCs the node IDs are resolved
    at application time via :meth:`MeshData.nodes_on_face`.

    Parameters
    ----------
    bc_type : str
        Type of boundary condition:

        - ``"fixed"`` — constrain specified DOFs to zero.
        - ``"displacement"`` — prescribe a non-zero displacement.
        - ``"force"`` — apply a point force to each listed node.
        - ``"pressure"`` — apply a distributed force over a face,
          divided equally among face nodes.
        - ``"symmetry_x"`` — symmetry about the yz-plane (ux = 0).
        - ``"symmetry_y"`` — symmetry about the xz-plane (uy = 0).
        - ``"symmetry_z"`` — symmetry about the xy-plane (uz = 0).

    face : str or None
        Mesh face identifier: ``'x_min'``, ``'x_max'``, ``'y_min'``,
        ``'y_max'``, ``'z_min'``, ``'z_max'``.  Mutually exclusive
        with *node_ids*.
    node_ids : np.ndarray or None
        Explicit array of node indices (0-based).  Mutually exclusive
        with *face*.
    dofs : list[int]
        Which translational DOFs to affect (0 = ux, 1 = uy, 2 = uz).
        Default is ``[0, 1, 2]`` (all three).
    value : float
        Prescribed displacement (mm) or force magnitude (N).
        For ``"pressure"`` BCs, this is the total force (N) applied to
        the face, distributed equally among face nodes.

    Raises
    ------
    ValueError
        If ``bc_type`` or ``face`` is not a recognised name; if neither
        or both of ``face`` and ``node_ids`` are given; if ``dofs`` is
        empty, repeats a DOF or holds anything but 0, 1 and 2; if
        ``node_ids`` is empty or holds a negative index; or if ``value``
        is NaN or infinite.
    TypeError
        If ``value`` is not a real number, or ``node_ids`` is not an
        array of integers.

    Examples
    --------
    >>> bc = BoundaryCondition(bc_type="fixed", face="x_min", dofs=[0])
    >>> bc = BoundaryCondition(bc_type="displacement", face="x_max",
    ...                        dofs=[0], value=-0.5)
    """

    bc_type: str
    face: str | None = None
    node_ids: np.ndarray | None = None
    dofs: list[int] = field(default_factory=lambda: [0, 1, 2])
    value: float = 0.0

    _VALID_TYPES = frozenset({
        "fixed", "displacement", "force", "pressure",
        "symmetry_x", "symmetry_y", "symmetry_z",
    })
    _VALID_FACES = frozenset({
        "x_min", "x_max", "y_min", "y_max", "z_min", "z_max",
    })

    def __post_init__(self) -> None:
        if self.bc_type not in self._VALID_TYPES:
            raise ValueError(
                f"Unknown bc_type '{self.bc_type}'. "
                f"Must be one of {sorted(self._VALID_TYPES)}."
            )
        if self.face is None and self.node_ids is None:
            raise ValueError(
                "Either 'face' or 'node_ids' must be specified."
            )
        if self.face is not None and self.node_ids is not None:
            # ``resolve_nodes`` uses the face and drops the node list.
            raise ValueError(
                "Specify 'face' or 'node_ids', not both: the face would "
                "be used and the node list ignored."
            )
        if self.face is not None and self.face not in self._VALID_FACES:
            raise ValueError(
                f"Unknown face '{self.face}'. "
                f"Must be one of {sorted(self._VALID_FACES)}."
            )
        if self.node_ids is not None:
            ids = np.asarray(self.node_ids)
            if ids.size == 0:
                raise ValueError("'node_ids' must name at least one node.")
            if ids.dtype == bool or not np.issubdtype(ids.dtype, np.integer):
                raise TypeError(
                    f"'node_ids' must be an array of integers, got dtype "
                    f"{ids.dtype}"
                )
            if int(ids.min()) < 0:
                raise ValueError(
                    f"'node_ids' must be >= 0, got {int(ids.min())}"
                )
        # A DOF outside 0..2 is not refused by the arithmetic that uses
        # it: ``3 * node + dof`` lands on another node's DOF.
        dofs = list(self.dofs)
        if not dofs:
            raise ValueError("'dofs' must name at least one of 0, 1, 2.")
        for dof in dofs:
            if (
                isinstance(dof, bool)
                or not isinstance(dof, (int, np.integer))
                or dof not in (0, 1, 2)
            ):
                raise ValueError(
                    f"'dofs' entries must be 0, 1 or 2 (ux, uy, uz), got "
                    f"{dof!r}"
                )
        if len(set(dofs)) != len(dofs):
            raise ValueError(f"'dofs' repeats a DOF: {dofs}")
        if isinstance(self.value, bool) or not isinstance(
            self.value, (int, float, np.integer, np.floating)
        ):
            raise TypeError(
                f"'value' must be a real number, got "
                f"{type(self.value).__name__}"
            )
        if not math.isfinite(self.value):
            raise ValueError(f"'value' must be finite, got {self.value}")

    def resolve_nodes(self, mesh: MeshData) -> np.ndarray:
        """Return the node indices affected by this BC.

        If *face* is set, queries ``mesh.nodes_on_face(face)``.
        Otherwise returns *node_ids* directly.

        Parameters
        ----------
        mesh : MeshData
            The mesh to resolve face names against.

        Returns
        -------
        np.ndarray
            1-D array of node indices (0-based).
        """
        if self.node_ids is not None:
            return np.asarray(self.node_ids, dtype=np.intp)
        if self.face is None:
            raise ValueError(
                "BoundaryCondition needs either node_ids or face to "
                "resolve its node set"
            )
        return mesh.nodes_on_face(self.face)

    def effective_dofs(self) -> list[int]:
        """Return the DOF indices affected, accounting for symmetry types.

        For ``"symmetry_x"`` returns ``[0]``, for ``"symmetry_y"`` returns
        ``[1]``, for ``"symmetry_z"`` returns ``[2]``.  Otherwise returns
        ``self.dofs``.

        Returns
        -------
        list[int]
        """
        symmetry_map = {
            "symmetry_x": [0],
            "symmetry_y": [1],
            "symmetry_z": [2],
        }
        return symmetry_map.get(self.bc_type, self.dofs)


# ======================================================================
# BoundaryHandler
# ======================================================================

class BoundaryHandler:
    """Applies boundary conditions to the global system K u = F.

    Supports two methods for imposing prescribed displacements:

    - **Penalty method** (:meth:`apply_penalty`): adds a large diagonal
      value to the stiffness matrix.  Simple, preserves matrix size,
      works well with direct solvers.
    - **Elimination method** (:meth:`apply_elimination`): partitions the
      system into free and constrained DOFs, producing a reduced system.
      More accurate, but changes the matrix size.

    Parameters
    ----------
    mesh : MeshData
        The finite element mesh.

    Examples
    --------
    Illustrative usage (needs a generated ``mesh``, so the snippet is skipped
    under ``--doctest-modules``).

    >>> handler = BoundaryHandler(mesh)  # doctest: +SKIP
    >>> bcs = BoundaryHandler.compression_bcs(mesh, applied_strain=-0.01)  # doctest: +SKIP
    >>> constrained = handler.get_constrained_dofs(bcs)  # doctest: +SKIP
    >>> F = handler.get_force_dofs(bcs)  # doctest: +SKIP
    >>> K_mod, F_mod = handler.apply_penalty(K, F, constrained)  # doctest: +SKIP
    """

    def __init__(self, mesh: MeshData) -> None:
        self.mesh = mesh

    # ------------------------------------------------------------------
    # Resolve BCs to DOF-level prescriptions
    # ------------------------------------------------------------------

    def get_constrained_dofs(
        self, bcs: list[BoundaryCondition]
    ) -> dict[int, float]:
        """Convert displacement-type BCs to a DOF-value mapping.

        Processes BCs of type ``"fixed"``, ``"displacement"``,
        ``"symmetry_x"``, ``"symmetry_y"``, and ``"symmetry_z"``.

        Parameters
        ----------
        bcs : list[BoundaryCondition]
            All boundary conditions.  Force/pressure BCs are ignored.

        Returns
        -------
        dict[int, float]
            Mapping ``{global_dof_index: prescribed_value}``.
            For fixed and symmetry BCs the value is 0.0.
        """
        disp_types = {"fixed", "displacement",
                       "symmetry_x", "symmetry_y", "symmetry_z"}
        constrained: dict[int, float] = {}

        for bc in bcs:
            if bc.bc_type not in disp_types:
                continue

            nodes = bc.resolve_nodes(self.mesh)
            dof_list = bc.effective_dofs()
            val = 0.0 if bc.bc_type in ("fixed", "symmetry_x",
                                         "symmetry_y", "symmetry_z") else bc.value

            for nid in nodes:
                for d in dof_list:
                    global_dof = 3 * int(nid) + d
                    constrained[global_dof] = val

        return constrained

    def get_force_dofs(
        self, bcs: list[BoundaryCondition]
    ) -> np.ndarray:
        """Assemble the global force vector from force/pressure BCs.

        For ``"force"`` BCs, the value is applied directly to each
        specified node in the specified DOFs.

        For ``"pressure"`` BCs the value is the *total* force over the
        face and is distributed via **consistent face integration**
        (issue #50).  For each face quad with area :math:`A_e` we
        contribute :math:`t \\cdot A_e / 4` to each of its four corner
        nodes, where the traction :math:`t = \\text{value} / A_\\text{face}`
        is uniform over the face:

        .. math::

            F_i = \\int_\\Gamma N_i(\\xi, \\eta)\\, t\\, dA
                = t \\sum_{e \\ni i} \\frac{A_e}{4}.

        On a uniform grid this reproduces the corner-1/4, edge-1/2,
        interior-1 tributary-area weights; on a wrinkled mesh the
        per-quad areas vary so the weights are area-correct.  When a
        pressure BC is supplied via explicit ``node_ids`` (no face
        topology available) we fall back to equal per-node distribution.

        Parameters
        ----------
        bcs : list[BoundaryCondition]
            All boundary conditions.  Only ``"force"`` and ``"pressure"``
            types contribute; others are ignored.

        Returns
        -------
        np.ndarray
            Shape ``(n_dof,)`` global force vector.
        """
        n_dof = self.mesh.n_dof
        F = np.zeros(n_dof, dtype=np.float64)

        for bc in bcs:
            if bc.bc_type == "force":
                nodes = bc.resolve_nodes(self.mesh)
                for nid in nodes:
                    for d in bc.dofs:
                        F[3 * int(nid) + d] += bc.value

            elif bc.bc_type == "pressure":
                self._apply_pressure_bc(bc, F)

        return F

    def _apply_pressure_bc(
        self, bc: BoundaryCondition, F: np.ndarray,
    ) -> None:
        """Accumulate consistent nodal forces from a pressure BC.

        See :meth:`get_force_dofs` for the underlying math.  This method
        mutates ``F`` in place.
        """
        if bc.face is not None:
            face_elems = self.mesh.face_elements(bc.face)
            if face_elems.shape[0] == 0:
                return
            quad_areas = _quad_areas(self.mesh.nodes, face_elems)
            total_area = float(quad_areas.sum())
            if total_area <= 0.0:
                # Degenerate face — fall back to equal split to stay
                # consistent with the legacy behaviour.
                nodes = bc.resolve_nodes(self.mesh)
                n_nodes = len(nodes)
                if n_nodes == 0:
                    return
                share = bc.value / n_nodes
                for nid in nodes:
                    for d in bc.dofs:
                        F[3 * int(nid) + d] += share
                return

            traction = bc.value / total_area
            # Each face quad contributes t * A_e / 4 to each of its
            # 4 corner nodes (Q4 bilinear shape functions, uniform t).
            contrib = traction * quad_areas * 0.25  # shape (n_face_e,)
            for d in bc.dofs:
                # Scatter-add into F[3*nid + d] for each corner.
                np.add.at(
                    F, 3 * face_elems.ravel() + d,
                    np.repeat(contrib, 4),
                )
            return

        # No face topology — explicit node list.  Fall back to equal
        # division (legacy behaviour for ``node_ids``-based pressure).
        nodes = bc.resolve_nodes(self.mesh)
        n_nodes = len(nodes)
        if n_nodes == 0:
            return
        share = bc.value / n_nodes
        for nid in nodes:
            for d in bc.dofs:
                F[3 * int(nid) + d] += share

    # ------------------------------------------------------------------
    # Penalty method
    # ------------------------------------------------------------------

    def apply_penalty(
        self,
        K: sparse.csc_matrix,
        F: np.ndarray,
        constrained_dofs: dict[int, float],
        penalty: float | None = None,
    ) -> tuple[sparse.csc_matrix, np.ndarray]:
        """Apply the penalty method for prescribed displacements.

        Thin wrapper around :func:`apply_penalty_bcs` (module level) that
        preserves the historical signature.  Always returns *copies* of
        ``K`` and ``F`` (the input arrays are not mutated).

        For each constrained DOF *i* with prescribed value *v*:

        .. math::
            K_{ii} \\mathrel{+}= \\alpha, \\qquad F_i \\mathrel{+}= \\alpha \\, v

        Parameters
        ----------
        K : scipy.sparse.csc_matrix
            Global stiffness matrix (``n_dof x n_dof``).
        F : np.ndarray
            Global force vector (``n_dof,``).  Not mutated.
        constrained_dofs : dict[int, float]
            Mapping ``{dof_index: prescribed_value}`` from
            :meth:`get_constrained_dofs`.
        penalty : float or None, optional
            Override the penalty value.  ``None`` (the default) computes
            ``alpha = _PENALTY_SCALE * max(|diag(K)|, 1.0)`` per Bathe
            sec. 4.2.2 — the recommended setting; a fixed mega-penalty
            (e.g. ``1e20``) pushes cond(K) past the float64 limit and
            silently corrupts the unconstrained DOFs.

        Returns
        -------
        K_modified : scipy.sparse.csc_matrix
            Modified stiffness matrix in CSC format (copy).
        F_modified : np.ndarray
            Modified force vector (copy).
        """
        return apply_penalty_bcs(
            K, F, constrained_dofs, in_place=False, penalty=penalty,
        )

    # ------------------------------------------------------------------
    # Elimination method
    # ------------------------------------------------------------------

    def apply_elimination(
        self,
        K: sparse.csc_matrix,
        F: np.ndarray,
        constrained_dofs: dict[int, float],
    ) -> tuple[sparse.csc_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Apply the elimination (partitioning) method for prescribed displacements.

        Partitions the system into free (f) and constrained (c) DOFs:

        .. math::
            K_{ff} \\, u_f = F_f - K_{fc} \\, u_c

        This produces a reduced system of size ``n_free x n_free``.

        Parameters
        ----------
        K : scipy.sparse.csc_matrix
            Global stiffness matrix (``n_dof x n_dof``).
        F : np.ndarray
            Global force vector (``n_dof,``).
        constrained_dofs : dict[int, float]
            Mapping ``{dof_index: prescribed_value}``.

        Returns
        -------
        K_ff : scipy.sparse.csc_matrix
            Reduced stiffness matrix (``n_free x n_free``).
        F_reduced : np.ndarray
            Reduced force vector (``n_free,``), accounting for the
            effect of prescribed displacements.
        free_dofs : np.ndarray
            Sorted array of free (unconstrained) DOF indices.
        constrained_dof_indices : np.ndarray
            Sorted array of constrained DOF indices.
        constrained_values : np.ndarray
            Prescribed values corresponding to ``constrained_dof_indices``.
        """
        n_dof = K.shape[0]
        # Sort constrained DOFs for consistent ordering
        c_dofs_sorted = np.array(sorted(constrained_dofs.keys()), dtype=np.intp)
        c_vals = np.array([constrained_dofs[d] for d in c_dofs_sorted],
                          dtype=np.float64)

        # Free DOFs = all DOFs minus constrained DOFs
        is_free = np.ones(n_dof, dtype=bool)
        is_free[c_dofs_sorted] = False
        free_dofs = np.flatnonzero(is_free).astype(np.intp)

        # Extract sub-matrices using sparse indexing
        # K_ff: free x free, K_fc: free x constrained
        K_csr = K.tocsr()
        # scipy-stubs does not model ndarray fancy indexing on sparse
        # matrices; the runtime supports it.
        K_ff = K_csr[np.ix_(free_dofs, free_dofs)].tocsc()  # type: ignore[index]
        K_fc = K_csr[np.ix_(free_dofs, c_dofs_sorted)]  # type: ignore[index]

        # Build reduced RHS: F_f - K_fc * u_c
        F_free = F[free_dofs].copy()
        if c_vals.size > 0 and np.any(c_vals != 0.0):
            F_free -= K_fc @ c_vals

        return K_ff, F_free, free_dofs, c_dofs_sorted, c_vals

    # ------------------------------------------------------------------
    # CLT LoadState to 3-D boundary conditions
    # ------------------------------------------------------------------

    @staticmethod
    def _corner_node(mesh: MeshData, x: float, y: float, z: float) -> np.ndarray:
        """Index of the mesh node nearest the point ``(x, y, z)``."""
        d = np.sum((mesh.nodes - np.array([x, y, z])) ** 2, axis=1)
        return np.array([int(np.argmin(d))], dtype=np.intp)

    @staticmethod
    def _rigid_body_bcs(mesh: MeshData) -> list[BoundaryCondition]:
        """Six point constraints that remove rigid-body motion — and nothing else.

        A membrane state must be applied with **tractions only**: fixing a
        whole face would restrain the very deformation being applied (a
        clamped ``x_min`` suppresses the Poisson contraction, and a
        ``symmetry_y`` plane suppresses shear outright).  So rigid-body
        motion is removed at three points instead, statically determinately:

        ==========================  ====================================
        node                        constrained
        ==========================  ====================================
        ``(x_min, y_min, z_min)``   ``ux, uy, uz``  (3 translations)
        ``(x_max, y_min, z_min)``   ``uy, uz``      (rot. about z and x)
        ``(x_min, y_max, z_min)``   ``uz``          (rot. about y)
        ==========================  ====================================

        Six constraints in total.  Fixing ``uy`` at the second node picks
        the *simple-shear* gauge (``u_x = gamma y``, ``u_y = 0``) out of the
        family of fields that differ only by a rigid rotation — the strain
        state, which is what the solver reports, is identical either way.

        Raises
        ------
        ValueError
            If the three anchor points are not distinct (a degenerate mesh
            with no extent in x or y), since the constraint set would then
            leave a rigid mode and the stiffness matrix singular.
        """
        nodes = mesh.nodes
        x0, y0, z0 = nodes.min(axis=0)
        x1, y1 = nodes[:, 0].max(), nodes[:, 1].max()

        p0 = BoundaryHandler._corner_node(mesh, x0, y0, z0)
        p1 = BoundaryHandler._corner_node(mesh, x1, y0, z0)
        p2 = BoundaryHandler._corner_node(mesh, x0, y1, z0)
        if len({int(p0[0]), int(p1[0]), int(p2[0])}) != 3:
            raise ValueError(
                "Cannot remove rigid-body motion: the mesh has no extent in "
                f"x or y (anchor nodes {int(p0[0])}, {int(p1[0])}, "
                f"{int(p2[0])} are not distinct). A membrane load state "
                "needs a two-dimensional footprint."
            )
        return [
            BoundaryCondition(bc_type="fixed", node_ids=p0, dofs=[0, 1, 2]),
            BoundaryCondition(bc_type="fixed", node_ids=p1, dofs=[1, 2]),
            BoundaryCondition(bc_type="fixed", node_ids=p2, dofs=[2]),
        ]

    @staticmethod
    def _membrane_bcs(
        load: LoadState, mesh: MeshData
    ) -> list[BoundaryCondition]:
        """Self-equilibrated tractions for a uniform membrane state.

        Every non-zero in-plane resultant is applied on **both** opposing
        faces, with opposite sign — that is what makes the state uniform
        rather than a cantilever reaction:

        - ``Nx``  : x-traction on ``x_max`` (+) and ``x_min`` (-)
        - ``Ny``  : y-traction on ``y_max`` (+) and ``y_min`` (-)
        - ``Nxy`` : the **complementary** shear pair — y-traction on the
          x-faces *and* x-traction on the y-faces.  Applying it on the
          x-faces alone produces a tip-loaded cantilever, not pure shear.

        Resultants are per unit width, so a face force is the resultant
        times the length of the edge it acts on (``Ly`` for the x-faces,
        ``Lx`` for the y-faces); ``get_force_dofs`` then distributes each
        face total by consistent Q4 face integration.

        The load set is self-equilibrated, so the only kinematic
        constraints needed are the six rigid-body anchors from
        :meth:`_rigid_body_bcs`.
        """
        Lx, Ly, _Lz = mesh.domain_size
        bcs = BoundaryHandler._rigid_body_bcs(mesh)

        def traction(face: str, dof: int, value: float) -> None:
            if value != 0.0:
                bcs.append(BoundaryCondition(
                    bc_type="pressure", face=face, dofs=[dof], value=value,
                ))

        for face, sign in (("x_max", 1.0), ("x_min", -1.0)):
            traction(face, 0, sign * load.Nx * Ly)
            traction(face, 1, sign * load.Nxy * Ly)
        for face, sign in (("y_max", 1.0), ("y_min", -1.0)):
            traction(face, 1, sign * load.Ny * Lx)
            traction(face, 0, sign * load.Nxy * Lx)

        return bcs

    @staticmethod
    def _moment_bcs(
        mesh: MeshData, face: str, dof: int, moment: float
    ) -> list[BoundaryCondition]:
        """Nodal forces of a traction linear in ``z`` whose moment about
        the laminate's middle is *moment* (N mm), spread evenly along
        *face*, and whose resultant is zero.

        The lever arm is measured from the middle of the laminate at each
        station along the face. Measured from the middle of the whole face,
        it pulled on the crests of a wrinkle and pushed on its troughs.
        """
        quads = mesh.face_elements(face)
        # Corners in the order low-start, low-end, high-end, high-start:
        # nodes above each other share their number within a layer.
        layer, column = np.divmod(quads, (mesh.nx + 1) * (mesh.ny + 1))
        rows = np.arange(len(quads))[:, None]
        quads = quads[rows, np.lexsort((column, layer), axis=1)][:, [0, 1, 3, 2]]
        _columns, station = np.unique(column.min(axis=1), return_inverse=True)
        corners = mesh.nodes[quads]                       # (n, 4, 3)
        g = 1.0 / np.sqrt(3.0)
        points = np.array([[-g, -g], [g, -g], [g, g], [-g, g]])
        signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
        shape = 0.25 * (1.0 + points[:, None, 0] * signs[None, :, 0]) * (
            1.0 + points[:, None, 1] * signs[None, :, 1])  # (gauss, corner)
        along = 0.25 * signs[None, :, 0] * (
            1.0 + points[:, None, 1] * signs[None, :, 1])
        up = 0.25 * signs[None, :, 1] * (
            1.0 + points[:, None, 0] * signs[None, :, 0])
        length = np.linalg.norm(
            np.einsum("gc,ncd->ngd", along, corners)[..., :2], axis=2)
        height = np.einsum("gc,nc->ng", up, corners[:, :, 2])
        z = corners[:, :, 2] @ shape.T                    # (n, gauss)

        # The two Gauss points at each end of a quad's length form a station.
        end = (points[:, 0] > 0.0).astype(int)
        where = 2 * station.reshape(-1)[:, None] + end[None, :]
        n_stations = int(where.max()) + 1

        def through(values: np.ndarray) -> np.ndarray:
            """Integral through the thickness, back at every Gauss point."""
            total = np.zeros(n_stations)
            np.add.at(total, where, values * height)
            return np.asarray(total[where])

        thickness = through(np.ones_like(z))
        if not np.all(thickness > 0.0):
            raise ValueError(
                f"Cannot apply a moment to {face}: the face has no thickness."
            )
        lever = z - through(z) / thickness
        edge = float((length * height / thickness).sum())
        nodal = (
            (moment / edge) * lever / through(lever**2) * length * height
        ) @ shape                                         # (n, 4)
        forces = np.zeros(mesh.n_nodes)
        np.add.at(forces, quads.ravel(), nodal.ravel())
        return [
            BoundaryCondition(
                bc_type="force", node_ids=np.array([node], dtype=np.intp),
                dofs=[dof], value=float(forces[node]),
            )
            for node in np.unique(quads)
        ]

    @staticmethod
    def _bending_bcs(
        load: LoadState, mesh: MeshData
    ) -> list[BoundaryCondition]:
        """Self-equilibrated end moments for ``Mx`` / ``My``.

        A traction linear in ``z`` on both opposing faces, with opposite
        signs: tension at positive ``z`` for a positive moment, as in
        lamination theory.  The moment is then the stated one at every
        section, whatever the layup, and the laminate is free to curve
        across it.
        """
        Lx, Ly, _Lz = mesh.domain_size
        bcs: list[BoundaryCondition] = []
        for value, dof, faces, edge in (
            (load.Mx, 0, ("x_max", "x_min"), Ly),
            (load.My, 1, ("y_max", "y_min"), Lx),
        ):
            if value != 0.0:
                for face, sign in zip(faces, (1.0, -1.0), strict=True):
                    bcs.extend(BoundaryHandler._moment_bcs(
                        mesh, face, dof, sign * value * edge))
        return bcs

    @staticmethod
    def _ply_stress_bcs(
        load: LoadState, mesh: MeshData, laminate: Laminate
    ) -> list[BoundaryCondition]:
        """Tractions of the lamination-theory stress of each ply.

        On the x faces a ply carries its ``sigma_x`` and ``tau_xy``, on the
        y faces its ``sigma_y`` and ``tau_xy``, linear through the ply. A
        flat laminate is then in the lamination-theory state everywhere, on
        any mesh. One average traction for all the plies has the same
        resultants, but the plies have to share it out over some distance
        from the edge, and a flat quasi-isotropic laminate failed there 7 %
        early under ``Nx`` and 17 % early under ``Ny``.

        The forces belong to the ply, whatever its height on a wrinkled
        edge, so the resultants are the stated ones.
        """
        bcs = BoundaryHandler._rigid_body_bcs(mesh)
        response = laminate.midplane_strains(load)
        per_ply = mesh.nz // laminate.n_plies
        z_ply = laminate.z_coords()
        layer = np.arange(mesh.nz)
        ply, part = np.divmod(layer, per_ply)
        step = np.diff(z_ply)[ply] / per_ply
        low = z_ply[ply] + part * step
        q_bar = np.array([p.Q_bar() for p in laminate.plies])[ply]

        def stress(z: np.ndarray) -> np.ndarray:
            strain = response[:3] + z[:, None] * response[3:]
            return np.asarray(np.einsum("nij,nj->ni", q_bar, strain))

        bottom, top = stress(low), stress(low + step)
        # Consistent forces per unit length at the lower and upper edge of a
        # layer, for a traction linear between *bottom* and *top*.
        lower = step[:, None] * (2.0 * bottom + top) / 6.0
        upper = step[:, None] * (bottom + 2.0 * top) / 6.0

        SX, SY, SXY = 0, 1, 2
        n_layer = (mesh.nx + 1) * (mesh.ny + 1)
        for faces, along, components in (
            (("x_max", "x_min"), 1, ((0, SX), (1, SXY))),
            (("y_max", "y_min"), 0, ((1, SY), (0, SXY))),
        ):
            for face, sign in zip(faces, (1.0, -1.0), strict=True):
                quads = mesh.face_elements(face)
                quad_layer = quads.min(axis=1) // n_layer
                coordinate = mesh.nodes[quads, along]
                length = coordinate.max(axis=1) - coordinate.min(axis=1)
                is_upper = quads // n_layer > quad_layer[:, None]
                for dof, component in components:
                    share = 0.5 * sign * length[:, None] * np.where(
                        is_upper,
                        upper[quad_layer, component][:, None],
                        lower[quad_layer, component][:, None],
                    )
                    forces = np.zeros(mesh.n_nodes)
                    np.add.at(forces, quads.ravel(), share.ravel())
                    bcs.extend(
                        BoundaryCondition(
                            bc_type="force",
                            node_ids=np.array([node], dtype=np.intp),
                            dofs=[dof], value=float(forces[node]),
                        )
                        for node in np.unique(quads) if forces[node] != 0.0
                    )
        return bcs

    @staticmethod
    def load_state_to_bcs(
        load: LoadState, mesh: MeshData
    ) -> list[BoundaryCondition]:
        """Convert a CLT load state to 3-D boundary conditions.

        **Membrane states** (``Nx``, ``Ny``, ``Nxy``, in any combination)
        are applied as self-equilibrated tractions on all four in-plane
        faces, with rigid-body motion removed at three points.  Each ply
        carries its lamination-theory stress (:meth:`_ply_stress_bcs`), so a
        flat laminate reproduces lamination theory in every ply.  A mesh
        without a ``laminate`` gets the average traction over each face
        instead (:meth:`_membrane_bcs`).

        **Moments** (``Mx``, ``My``) are applied the same way, alone or with
        a membrane state (without a ``laminate``, as tractions linear through
        the thickness, :meth:`_bending_bcs`).  They used to be prescribed displacements on one
        face, ``kappa = M / D``, which gave a quarter of ``My`` in one
        laminate and a stray axial force with ``Mx``.

        ``Mxy``, ``Qx`` and ``Qy`` are refused: they were ignored without a
        message.

        Parameters
        ----------
        load : LoadState
            CLT load state with force/moment resultants.
        mesh : MeshData
            The mesh to resolve face node IDs.

        Returns
        -------
        list[BoundaryCondition]
            Boundary conditions suitable for :meth:`get_constrained_dofs`
            and :meth:`get_force_dofs`.  Empty when the state carries no
            mechanical load.

        Raises
        ------
        ValueError
            If the state has a component that cannot be applied, or if the
            mesh cannot support the required rigid-body anchors.
        """
        unsupported = [
            name for name in ("Mxy", "Qx", "Qy") if getattr(load, name) != 0.0
        ]
        if unsupported:
            raise ValueError(
                f"LoadState.{', '.join(unsupported)} cannot be applied to a "
                f"3-D mesh here; Nx, Ny, Nxy, Mx and My can."
            )
        if not any((load.Nx, load.Ny, load.Nxy, load.Mx, load.My)):
            return []
        laminate = mesh.laminate
        if laminate is not None and mesh.nz % laminate.n_plies == 0:
            return BoundaryHandler._ply_stress_bcs(
                replace(load, delta_T=0.0), mesh, laminate)
        moments = BoundaryHandler._bending_bcs(load, mesh)
        if load.Nx or load.Ny or load.Nxy:
            return BoundaryHandler._membrane_bcs(load, mesh) + moments
        if moments:
            return BoundaryHandler._rigid_body_bcs(mesh) + moments
        return []

    # ------------------------------------------------------------------
    # Convenience BC generators
    # ------------------------------------------------------------------

    @staticmethod
    def compression_bcs(
        mesh: MeshData,
        applied_strain: float = -0.01,
    ) -> list[BoundaryCondition]:
        """Standard uniaxial compression boundary conditions.

        Sets up a displacement-controlled compression test:

        - ``x_min``: ux = 0 (fixed in loading direction).
        - ``x_max``: ux = applied_strain * Lx (prescribed displacement).
        - ``y_min``: uy = 0 (symmetry about xz-plane).
        - One corner node fully fixed (rigid body suppression).

        Parameters
        ----------
        mesh : MeshData
            The finite element mesh.
        applied_strain : float, optional
            Applied nominal strain (negative for compression).
            Default is ``-0.01`` (1% compressive strain).

        Returns
        -------
        list[BoundaryCondition]
            List of BCs ready for the handler.

        Examples
        --------
        Illustrative usage (needs a generated ``mesh``, so the snippet is
        skipped under ``--doctest-modules``).

        >>> bcs = BoundaryHandler.compression_bcs(mesh, applied_strain=-0.005)  # doctest: +SKIP
        >>> handler = BoundaryHandler(mesh)  # doctest: +SKIP
        >>> constrained = handler.get_constrained_dofs(bcs)  # doctest: +SKIP
        """
        Lx = mesh.domain_size[0]
        prescribed_disp = applied_strain * Lx

        # Identify one corner node for full rigid body suppression
        xmin_nodes = mesh.nodes_on_face("x_min")
        zmin_nodes = mesh.nodes_on_face("z_min")
        # Corner node at (x_min, y_min, z_min)
        corner_candidates = np.intersect1d(xmin_nodes, zmin_nodes)
        if corner_candidates.size > 0:
            ymin_nodes = mesh.nodes_on_face("y_min")
            full_corner = np.intersect1d(corner_candidates, ymin_nodes)
            corner_node = np.array(
                [full_corner[0] if full_corner.size > 0 else corner_candidates[0]],
                dtype=np.intp,
            )
        else:
            corner_node = np.array([xmin_nodes[0]], dtype=np.intp)

        bcs = [
            # Fix ux on x_min (loading face support)
            BoundaryCondition(bc_type="fixed", face="x_min", dofs=[0]),
            # Prescribe ux on x_max (loading face)
            BoundaryCondition(
                bc_type="displacement", face="x_max",
                dofs=[0], value=prescribed_disp,
            ),
            # Symmetry: uy = 0 on y_min
            BoundaryCondition(bc_type="symmetry_y", face="y_min"),
            # Fully fix corner node for rigid body suppression (uy, uz)
            BoundaryCondition(
                bc_type="fixed", node_ids=corner_node, dofs=[1, 2],
            ),
        ]

        return bcs

    @staticmethod
    def bending_bcs(
        mesh: MeshData,
        curvature: float = 0.001,
    ) -> list[BoundaryCondition]:
        """Pure bending boundary conditions.

        Applies a linear through-thickness displacement on ``x_max``
        to produce a bending deformation:

        .. math::
            u_x(z) = \\kappa \\, (z - z_{\\text{mid}}) \\, L_x

        where ``z_mid`` is the laminate midplane z-coordinate.

        Support conditions:

        - ``x_min``: ux = 0, uy = 0.
        - ``y_min``: uy = 0 (symmetry).
        - One corner node fully fixed.

        Parameters
        ----------
        mesh : MeshData
            The finite element mesh.
        curvature : float, optional
            Applied curvature (1/mm).  Positive curvature produces
            tension on the z_max surface.  Default is ``0.001``.

        Returns
        -------
        list[BoundaryCondition]
            List of BCs for bending analysis.
        """
        Lx = mesh.domain_size[0]

        # Identify corner node
        xmin_nodes = mesh.nodes_on_face("x_min")
        zmin_nodes = mesh.nodes_on_face("z_min")
        ymin_nodes = mesh.nodes_on_face("y_min")
        corner_candidates = np.intersect1d(xmin_nodes, zmin_nodes)
        full_corner = np.intersect1d(corner_candidates, ymin_nodes)
        corner_node = np.array(
            [full_corner[0] if full_corner.size > 0 else xmin_nodes[0]],
            dtype=np.intp,
        )

        bcs = [
            # Fix ux and uy on x_min
            BoundaryCondition(bc_type="fixed", face="x_min", dofs=[0, 1]),
            # Symmetry: uy = 0 on y_min
            BoundaryCondition(bc_type="symmetry_y", face="y_min"),
            # Fully fix corner node (uz for rigid body)
            BoundaryCondition(
                bc_type="fixed", node_ids=corner_node, dofs=[2],
            ),
        ]

        # Linear through-thickness displacement on x_max
        xmax_nodes = mesh.nodes_on_face("x_max")
        z_coords_xmax = mesh.nodes[xmax_nodes, 2]
        z_mid = 0.5 * (z_coords_xmax.min() + z_coords_xmax.max())

        for nid in xmax_nodes:
            z = float(mesh.nodes[nid, 2])
            ux = curvature * (z - z_mid) * Lx
            bcs.append(BoundaryCondition(
                bc_type="displacement",
                node_ids=np.array([nid], dtype=np.intp),
                dofs=[0],
                value=ux,
            ))

        return bcs

    @staticmethod
    def three_point_bend_bcs(
        mesh: MeshData,
        span: float,
        total_force: float,
        *,
        patch_length: float,
        load_profile: str = "uniform",
        centre: float | None = None,
        half_width: bool = False,
    ) -> list[BoundaryCondition]:
        """Three-point bend: two line supports below, a loaded patch above.

        The supports hold ``uz`` along the width on the bottom face, half a
        span either side of the nose. The nose is a vertical force on the
        top face, spread over *patch_length*. There is no contact: the
        patch does not grow with the load, and the supports hold the
        specimen down as well as up.

        The force on each node is the integral of the pressure times the
        node's shape function over the face seen from above. The total and
        its line of action are then exact on an uneven or wrinkled face, so
        each support carries half the force on any mesh. An equal split
        over the nodes, or weights by the sloping area of a wrinkled face,
        would move the load towards the finer or steeper side. A patch
        shorter than an element keeps its total, but acts as a load spread
        over that element.

        Rigid-body motion is removed with constraints that carry no load:
        ``ux`` and ``uy`` at one node of the left support and ``uy`` at one
        node of the right one, or ``ux`` at one node and the symmetry plane
        with *half_width*.

        Parameters
        ----------
        mesh : MeshData
            The finite element mesh, with the beam along x.
        span : float
            Distance between the supports (mm).
        total_force : float
            Force on the **modelled** width (N), positive pressing down.
            With *half_width* give half the force of the test.
        patch_length : float
            Length of the loaded patch in x (mm).
        load_profile : str, optional
            ``"uniform"`` (default), or ``"hertz"`` for the elliptical
            pressure of a cylinder on a flat face.
        centre : float, optional
            Position of the nose in x. The middle of the mesh by default.
        half_width : bool, optional
            The mesh is one half of the specimen, cut at ``y_min``, which
            gets symmetry (``uy = 0``). Default ``False``.

        Returns
        -------
        list[BoundaryCondition]
            Supports, rigid-body constraints and one force per loaded node.

        Raises
        ------
        ValueError
            If the fixture does not fit the mesh, a number is not finite, or
            a support is not on a line of nodes. A support takes the nearest
            line when that is within 1 % of the span (a message is logged),
            and is refused otherwise, because moving it changes the moment
            and the shear span the caller asked for.

        See Also
        --------
        wrinklefe.core.mesh.MeshData.bending_gauge_elements :
            The elements to read such a model in.
        """
        left, start, stop, right = mesh.three_point_stations(
            span, patch_length, centre)
        require_finite("total_force", total_force)
        if load_profile not in _LOAD_PROFILES:
            raise ValueError(
                f"load_profile must be one of {list(_LOAD_PROFILES)}, got "
                f"{load_profile!r}"
            )

        # i is the fastest index, so the first nx + 1 nodes are the lines
        # of nodes along x, and a node's line is its index modulo nx + 1.
        x_lines = mesh.nodes[: mesh.nx + 1, 0]
        bottom = mesh.nodes_on_face("z_min")
        supports = []
        for wanted in (left, right):
            line = int(np.argmin(np.abs(x_lines - wanted)))
            miss = float(abs(x_lines[line] - wanted))
            if miss > _SUPPORT_TOLERANCE * span:
                raise ValueError(
                    f"no line of nodes at the support x = {wanted:g} mm; the "
                    f"nearest is at {x_lines[line]:g} mm. Choose nx so that "
                    f"both supports fall on the mesh"
                )
            if miss > 1e-6 * span:
                logger.warning(
                    "Support moved from x = %g to the line of nodes at %g mm",
                    wanted, x_lines[line],
                )
            supports.append(bottom[bottom % (mesh.nx + 1) == line])
        on_left, on_right = supports

        bcs = [
            BoundaryCondition(bc_type="fixed", node_ids=ids, dofs=[2])
            for ids in supports
        ]
        # The first node of a support line is the one on y_min.
        if half_width:
            bcs.append(BoundaryCondition(bc_type="symmetry_y", face="y_min"))
            bcs.append(BoundaryCondition(
                bc_type="fixed", node_ids=on_left[:1], dofs=[0]))
        else:
            bcs.append(BoundaryCondition(
                bc_type="fixed", node_ids=on_left[:1], dofs=[0, 1]))
            bcs.append(BoundaryCondition(
                bc_type="fixed", node_ids=on_right[:1], dofs=[1]))

        # Shape functions of the face, seen from above, are products of one
        # in x and one in y, and the load is even across the width.
        along = _patch_shares(x_lines, start, stop, load_profile)
        y_lines = mesh.nodes[: (mesh.nx + 1) * (mesh.ny + 1) : mesh.nx + 1, 1]
        across = _patch_shares(
            y_lines, float(y_lines[0]), float(y_lines[-1]), "uniform")
        top = mesh.nodes_on_face("z_max").reshape(mesh.ny + 1, mesh.nx + 1)
        forces = -total_force * np.outer(across, along)
        bcs.extend(
            BoundaryCondition(
                bc_type="force", node_ids=top[j, i : i + 1], dofs=[2],
                value=float(forces[j, i]),
            )
            for j, i in np.argwhere(forces)
        )
        return bcs
