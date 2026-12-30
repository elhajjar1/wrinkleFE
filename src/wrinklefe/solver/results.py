"""Post-processing and field results container for FE analysis.

Provides :class:`FieldResults`, a structured container for displacement, stress,
and strain fields from a static (or other) finite element solution.  Derived
quantities such as von Mises stress, principal stresses, interlaminar stresses,
and CLT-equivalent resultants are computed lazily on first access.

Stress and strain use Voigt notation throughout::

    [sigma_11, sigma_22, sigma_33, tau_23, tau_13, tau_12]

References
----------
Zienkiewicz, O.C. & Taylor, R.L. (2000). The Finite Element Method, Vol. 1.
Jones, R.M. (1999). Mechanics of Composite Materials, 2nd ed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

import numpy as np
from scipy import sparse

from wrinklefe.core.laminate import Laminate
from wrinklefe.core.mesh import MeshData
from wrinklefe.elements.gauss import gauss_points_hex
from wrinklefe.elements.hex8 import Hex8Element


@dataclass
class FieldResults:
    """Complete solution field data from an FE analysis.

    Contains displacement, stress, and strain at nodes and/or Gauss points,
    plus derived quantities computed lazily.

    Parameters
    ----------
    displacement : np.ndarray
        Shape ``(n_nodes, 3)`` nodal displacements (ux, uy, uz) in mm.
    stress_global : np.ndarray
        Shape ``(n_elements, n_gauss, 6)`` stress in global coordinates (MPa).
        Voigt ordering: [sigma_11, sigma_22, sigma_33, tau_23, tau_13, tau_12].
    stress_local : np.ndarray
        Shape ``(n_elements, n_gauss, 6)`` stress in local material coordinates (MPa).
    strain_global : np.ndarray
        Shape ``(n_elements, n_gauss, 6)`` engineering strain in global coordinates.
    strain_local : np.ndarray
        Shape ``(n_elements, n_gauss, 6)`` engineering strain in local material coordinates.
    mesh : MeshData
        Reference to the finite element mesh.
    laminate : Laminate
        Reference to the laminate definition.

    Notes
    -----
    Derived quantities (von Mises stress, principal stresses) are computed
    lazily on first access via ``@property`` methods.  This keeps the
    object lightweight when only displacements are needed.
    """

    # Primary solution
    displacement: np.ndarray           # (n_nodes, 3)

    # Element-level results at Gauss points
    stress_global: np.ndarray          # (n_elements, n_gauss, 6)
    stress_local: np.ndarray           # (n_elements, n_gauss, 6)
    strain_global: np.ndarray          # (n_elements, n_gauss, 6)
    strain_local: np.ndarray           # (n_elements, n_gauss, 6)

    # Mesh reference
    mesh: MeshData = field(repr=False)
    laminate: Laminate = field(repr=False)

    # Derived quantities (computed lazily)
    _von_mises: np.ndarray | None = field(default=None, repr=False)
    _max_principal: np.ndarray | None = field(default=None, repr=False)
    _elem_centers: np.ndarray | None = field(default=None, repr=False)

    # ------------------------------------------------------------------
    # Derived stress quantities
    # ------------------------------------------------------------------

    @property
    def von_mises(self) -> np.ndarray:
        """Von Mises equivalent stress at each Gauss point.

        .. math::

            \\sigma_{vm} = \\sqrt{
                \\sigma_{11}^2 + \\sigma_{22}^2 + \\sigma_{33}^2
                - \\sigma_{11}\\sigma_{22} - \\sigma_{22}\\sigma_{33}
                - \\sigma_{11}\\sigma_{33}
                + 3(\\tau_{12}^2 + \\tau_{23}^2 + \\tau_{13}^2)
            }

        Returns
        -------
        np.ndarray
            Shape ``(n_elements, n_gauss)`` von Mises stress (MPa).
        """
        if self._von_mises is not None:
            return self._von_mises

        if self.stress_global.size == 0:
            self._von_mises = np.empty((0, 0))
            return self._von_mises

        s = self.stress_global  # (n_elem, n_gp, 6)
        s11 = s[:, :, 0]
        s22 = s[:, :, 1]
        s33 = s[:, :, 2]
        t23 = s[:, :, 3]
        t13 = s[:, :, 4]
        t12 = s[:, :, 5]

        vm_sq = (
            s11**2 + s22**2 + s33**2
            - s11 * s22 - s22 * s33 - s11 * s33
            + 3.0 * (t12**2 + t23**2 + t13**2)
        )
        # Guard against small negative values from floating-point arithmetic
        vm_sq = np.maximum(vm_sq, 0.0)
        self._von_mises = np.sqrt(vm_sq)
        return cast(np.ndarray, self._von_mises)

    @property
    def max_principal_stress(self) -> np.ndarray:
        """Maximum principal stress at each Gauss point.

        Computed from eigenvalues of the 3x3 symmetric stress tensor
        reconstructed from the 6-component Voigt vector.

        Returns
        -------
        np.ndarray
            Shape ``(n_elements, n_gauss)`` maximum principal stress (MPa).
        """
        if self._max_principal is not None:
            return self._max_principal

        if self.stress_global.size == 0:
            self._max_principal = np.empty((0, 0))
            return self._max_principal

        # Reconstruct all symmetric 3x3 tensors from the Voigt vectors by
        # slice assignment and solve them in one batched eigvalsh call
        # (issue #295) — replaces a Python double loop that called LAPACK
        # once per Gauss point.
        # Voigt: [s11, s22, s33, t23, t13, t12]
        s = self.stress_global  # (n_elem, n_gp, 6)
        n_elem, n_gp, _ = s.shape
        tensors = np.empty((n_elem, n_gp, 3, 3), dtype=np.float64)
        tensors[..., 0, 0] = s[..., 0]
        tensors[..., 1, 1] = s[..., 1]
        tensors[..., 2, 2] = s[..., 2]
        tensors[..., 0, 1] = tensors[..., 1, 0] = s[..., 5]
        tensors[..., 0, 2] = tensors[..., 2, 0] = s[..., 4]
        tensors[..., 1, 2] = tensors[..., 2, 1] = s[..., 3]

        eigvals = np.linalg.eigvalsh(tensors)  # (n_elem, n_gp, 3), ascending
        self._max_principal = np.ascontiguousarray(eigvals[..., -1])
        return self._max_principal

    @property
    def element_centers(self) -> np.ndarray:
        """Centroids of all elements, computed once and cached (#295).

        Returns
        -------
        np.ndarray
            Shape ``(n_elements, 3)`` centroid coordinates (mm).
            Equivalent to stacking ``mesh.element_center(e)`` for every
            element, but built with one vectorised gather-and-mean so
            repeated through-thickness / column queries do not rebuild
            the array.
        """
        if self._elem_centers is not None:
            return self._elem_centers
        if self.mesh.n_elements == 0:
            self._elem_centers = np.empty((0, 3))
            return self._elem_centers
        self._elem_centers = self.mesh.nodes[self.mesh.elements].mean(axis=1)
        return cast(np.ndarray, self._elem_centers)

    # ------------------------------------------------------------------
    # Through-thickness queries
    # ------------------------------------------------------------------

    def stress_through_thickness(
        self, x: float, y: float, component: int = 0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract stress component vs z at a specific (x, y) location.

        Finds the column of elements nearest to ``(x, y)`` and extracts
        the average stress at the centroid z-level of each element.

        Parameters
        ----------
        x, y : float
            Physical coordinates (mm).
        component : int, optional
            Stress component index in Voigt notation:
            0 = sigma_11, 1 = sigma_22, 2 = sigma_33,
            3 = tau_23, 4 = tau_13, 5 = tau_12.
            Default is 0.

        Returns
        -------
        z_values : np.ndarray
            Shape ``(n_through,)`` z-coordinate at element centroids (mm).
        stress_values : np.ndarray
            Shape ``(n_through,)`` stress component values (MPa).
        """
        if self.stress_global.size == 0:
            return np.empty(0), np.empty(0)

        # Element centroids — computed once per FieldResults and cached
        # (issue #295); repeated column queries reuse the array.
        elem_centers = self.element_centers

        # Find elements closest to (x, y) in the x-y plane
        xy_dist = np.sqrt(
            (elem_centers[:, 0] - x) ** 2 + (elem_centers[:, 1] - y) ** 2
        )
        min_dist = xy_dist.min()
        tol = min_dist + 1.0e-6 * (xy_dist.max() - min_dist + 1.0e-30)
        column_mask = xy_dist <= tol

        column_indices = np.flatnonzero(column_mask)
        if column_indices.size == 0:
            return np.empty(0), np.empty(0)

        # Extract z and average stress at each element in the column
        z_values = elem_centers[column_indices, 2]
        # Average over Gauss points within each element
        stress_values = self.stress_global[column_indices, :, component].mean(axis=1)

        # Sort by z
        order = np.argsort(z_values)
        return z_values[order], stress_values[order]

    def _interface_components(self) -> np.ndarray:
        """``sigma_33``, ``tau_23`` and ``tau_13`` on the plane of the plies.

        The normal follows the wrinkle. The shears are along the ply surface
        in the laminate's x and y directions, not along the fibres, so both
        sides of an interface between plies of different angles use the same
        axes. The angle is that of the ply surface everywhere, including in
        pocket resin, where ``stress_local`` is only partly turned. Like
        the mesh's fibre angles, it leaves out a slope across the width.

        Returns
        -------
        np.ndarray
            Shape ``(n_elements, n_gauss, 3)``.
        """
        points, _ = gauss_points_hex(order=2)
        shape = np.array([Hex8Element.shape_functions(*p) for p in points])
        angle = self.mesh.fiber_angles[self.mesh.elements] @ shape.T
        c, s = np.cos(angle), np.sin(angle)
        s11, _s22, s33, t23, t13, t12 = np.moveaxis(self.stress_global, -1, 0)
        return np.stack([
            s11 * s**2 + s33 * c**2 - 2.0 * t13 * s * c,
            t23 * c - t12 * s,
            (s33 - s11) * s * c + t13 * (c**2 - s**2),
        ], axis=-1)

    def interlaminar_stresses(
        self, *, frame: str = "ply"
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Peak interlaminar stresses at each ply interface.

        For every interface, the Gauss points **on the interface side** of
        the two adjoining element layers are collected — the upper half of
        the elements below, the lower half of those above — and each
        component is reduced to the signed value of largest magnitude
        across the interface plane.

        Parameters
        ----------
        frame : str, keyword-only, optional
            ``"ply"`` (default) gives the stresses that act between the
            plies: ``sigma_33`` normal to the ply surface, and the shears
            along it in the laminate's x (``tau_13``) and y (``tau_23``)
            directions. ``"global"`` gives the components in the fixed
            global axes. The two are the same on a flat laminate.

        Returns
        -------
        sigma_33 : np.ndarray
            Shape ``(n_interfaces,)`` peak through-thickness normal stress
            (MPa, signed) at each ply interface.
        tau_13 : np.ndarray
            Shape ``(n_interfaces,)`` peak transverse shear ``tau_13`` (MPa).
        tau_23 : np.ndarray
            Shape ``(n_interfaces,)`` peak transverse shear ``tau_23`` (MPa).

        Raises
        ------
        ValueError
            If *frame* is neither ``"ply"`` nor ``"global"``.

        Notes
        -----
        Interface *k* lies between ply *k* (below) and ply *k+1* (above).

        **The default changed with issue #596, and with it the numbers on a
        wrinkled mesh.** The method used to return the global components,
        which on a sloping interface are not the stresses between the plies:
        in a unidirectional wave of 6 degrees the shear at the middle
        interfaces read 63 to 87 MPa where 203 to 225 act, and the normal
        stress had the wrong sign at three of seven interfaces.
        ``frame="global"`` still gives the earlier numbers.

        The shears are not in fibre axes. For the fibre-frame components of
        a ply, as the failure criteria use them, read :attr:`stress_local`.

        **This used to return a plane average, and that number was
        meaningless.**  The previous implementation took the mean over
        *all* Gauss points of *all* elements in the two adjoining plies —
        a domain average of a field whose mean is ~0 by equilibrium.  On a
        flat laminate it reported exactly 0.0000 MPa where the free-edge
        peak is 24.8 MPa; on a wrinkled one, 0.92 MPa against a peak of
        24.5 MPa, a 26x under-report.  Since delamination is driven by the
        peak and not the average, and since a wrinkled mesh — this
        package's whole subject — never has a uniform interlaminar field,
        the reduction is now an extremum.

        Each component is reduced independently, so the three values may
        come from different points on the interface.
        """
        if frame not in ("ply", "global"):
            raise ValueError(f"frame must be 'ply' or 'global', got {frame!r}")
        n_plies = self.laminate.n_plies
        n_interfaces = n_plies - 1

        if n_interfaces <= 0 or self.stress_global.size == 0:
            empty = np.empty(0)
            return empty, empty.copy(), empty.copy()

        n_gp = self.stress_global.shape[1]
        # 2x2x2 Gauss points alternate zeta = -/+ 1/sqrt(3), so the odd
        # indices are the element's upper half and the even ones its lower
        # half.  Anything else (a different rule) falls back to all points.
        if n_gp == 8:
            upper_half = np.arange(1, 8, 2)   # zeta > 0
            lower_half = np.arange(0, 8, 2)   # zeta < 0
        else:  # pragma: no cover - defensive, only 2x2x2 is produced today
            upper_half = lower_half = np.arange(n_gp)

        # sigma_33, tau_23, tau_13 at every Gauss point
        stress = (
            self._interface_components() if frame == "ply"
            else self.stress_global[..., 2:5]
        )

        sigma_33 = np.zeros(n_interfaces)
        tau_13 = np.zeros(n_interfaces)
        tau_23 = np.zeros(n_interfaces)

        for k in range(n_interfaces):
            samples = []
            below = self.mesh.elements_in_ply(k)
            if below.size > 0:
                samples.append(stress[np.ix_(below, upper_half)].reshape(-1, 3))
            above = self.mesh.elements_in_ply(k + 1)
            if above.size > 0:
                samples.append(stress[np.ix_(above, lower_half)].reshape(-1, 3))
            if not samples:
                continue
            at_interface = np.concatenate(samples, axis=0)  # (n_pts, 3)

            for out, comp in ((sigma_33, 0), (tau_23, 1), (tau_13, 2)):
                col = at_interface[:, comp]
                finite = np.isfinite(col)
                if finite.any():
                    col = col[finite]
                    out[k] = float(col[np.argmax(np.abs(col))])

        return sigma_33, tau_13, tau_23

    # ------------------------------------------------------------------
    # CLT-equivalent resultants
    # ------------------------------------------------------------------

    def equivalent_resultants(self) -> tuple[np.ndarray, np.ndarray]:
        """Integrate stresses through thickness to get CLT-equivalent resultants.

        Performs numerical integration of the stress field through the
        laminate thickness at the element centroid column nearest to the
        domain centre.

        .. math::

            N_i = \\int_{-h/2}^{h/2} \\sigma_i \\, dz \\quad (i = 1, 2, 6)

            M_i = \\int_{-h/2}^{h/2} \\sigma_i \\cdot z \\, dz

        Returns
        -------
        N : np.ndarray
            Shape ``(3,)`` — force resultants [Nx, Ny, Nxy] (N/mm).
        M : np.ndarray
            Shape ``(3,)`` — moment resultants [Mx, My, Mxy] (N*mm/mm).

        Notes
        -----
        Useful for comparing 3-D FE results with CLT predictions.

        Each element is integrated over its own height with the two Gauss
        levels the recovery produces, which is exact for a stress linear in
        ``z``.  The height is that of the element's middle, not of the box
        around it: in a wrinkled mesh the box of a sloping element is
        taller, and overstated the force by two thirds in one case.  The
        moment is taken about the middle of the column.

        **This replaces a trapezoid over element centroids, which violated
        equilibrium.**  Sampling at centroids spans only ``h - t`` rather
        than ``h``, so the outer half-element at each surface was omitted
        entirely, and a trapezoid additionally smooths across the stress
        jump at every ply boundary.  For ``[0, 90, 90, 0]`` the exact sum
        ``s1+s2+s3+s4`` degenerated to ``s1/2+s2+s3+s4/2`` — dropping half
        of each stiff surface ply.  Recovered ``Nx`` against an applied
        ``-100``:

        * ``nz_per_ply=1``: was ``-52.5`` (0.52x), now ``-100`` to
          solver tolerance
        * ``nz_per_ply=2``: was ``-76.2`` (0.76x), now ``-100``
        * ``nz_per_ply=4``: was ``-92.4`` (0.92x), now ``-100``

        The old form converged only as O(1/nz); the new one is exact at
        any mesh density.
        """
        if self.stress_global.size == 0:
            return np.zeros(3), np.zeros(3)

        # Use domain centre as the evaluation point
        Lx, Ly, _ = self.mesh.domain_size
        x_mid = self.mesh.nodes[:, 0].min() + Lx / 2.0
        y_mid = self.mesh.nodes[:, 1].min() + Ly / 2.0

        centres = self.element_centers
        xy_dist = (centres[:, 0] - x_mid) ** 2 + (centres[:, 1] - y_mid) ** 2
        near = xy_dist.min()
        tol = near + 1.0e-6 * (xy_dist.max() - near + 1.0e-30)
        column = np.flatnonzero(xy_dist <= tol)
        if column.size == 0:
            return np.zeros(3), np.zeros(3)
        column = column[np.argsort(centres[column, 2])]

        # Each element's own height at its middle: the lower and upper faces
        # are nodes 0-3 and 4-7.
        z_nodes = self.mesh.nodes[self.mesh.elements[column]][:, :, 2]
        bottom = z_nodes[:, :4].mean(axis=1)
        top = z_nodes[:, 4:].mean(axis=1)
        height = top - bottom
        if not np.all(height > 0.0):
            return np.zeros(3), np.zeros(3)
        middle = 0.5 * (bottom + top)

        # sigma_11, sigma_22, tau_12 on the lower and upper Gauss levels
        # (the points alternate, zeta = -/+ 1/sqrt(3)).
        stress = self.stress_global[column][:, :, [0, 1, 5]]
        if stress.shape[1] == 8:
            lower = stress[:, 0::2].mean(axis=1)
            upper = stress[:, 1::2].mean(axis=1)
        else:  # pragma: no cover - only 2x2x2 is produced today
            lower = upper = stress.mean(axis=1)
        offset = height / (2.0 * np.sqrt(3.0))

        # The equidistance test can tie: when the domain centre falls on a
        # node or an edge, two or four stacks are all "nearest".  Each has
        # the full thickness, so the sums are over all of them and divided
        # by their number.
        stacks = column.size / np.unique(self.mesh.ply_ids[column]).size
        per_ply = max(self.mesh.nz // max(self.laminate.n_plies, 1), 1)
        stacks /= per_ply
        centre = float((middle * height).sum() / height.sum())
        half = 0.5 * height[:, None]
        N = ((lower + upper) * half).sum(axis=0) / stacks
        M = (
            (lower * (middle - offset - centre)[:, None]
             + upper * (middle + offset - centre)[:, None]) * half
        ).sum(axis=0) / stacks
        return N, M

    # ------------------------------------------------------------------
    # Scalar queries
    # ------------------------------------------------------------------

    def max_displacement(self) -> tuple[float, int]:
        """Maximum displacement magnitude and its node index.

        Returns
        -------
        mag : float
            Maximum displacement magnitude (mm).
        node_idx : int
            Node index where maximum occurs.
        """
        magnitudes = np.linalg.norm(self.displacement, axis=1)
        node_idx = int(np.argmax(magnitudes))
        return float(magnitudes[node_idx]), node_idx

    def max_stress(
        self, component: int = 0, coord: str = 'local'
    ) -> tuple[float, int, int]:
        """Maximum stress value, element index, and Gauss point index.

        Parameters
        ----------
        component : int, optional
            Stress component in Voigt notation (0-5). Default is 0 (sigma_11).
        coord : str, optional
            ``'global'`` or ``'local'`` coordinate system. Default is ``'local'``.

        Returns
        -------
        value : float
            Maximum stress value (MPa).
        elem_idx : int
            Element index where maximum occurs.
        gp_idx : int
            Gauss point index within the element.
        """
        if coord == 'local':
            arr = self.stress_local
        elif coord == 'global':
            arr = self.stress_global
        else:
            raise ValueError(f"coord must be 'global' or 'local', got {coord!r}")

        if arr.size == 0:
            return 0.0, 0, 0

        comp_data = arr[:, :, component]  # (n_elem, n_gp)
        flat_idx = int(np.argmax(np.abs(comp_data)))
        n_gp = comp_data.shape[1]
        elem_idx = flat_idx // n_gp
        gp_idx = flat_idx % n_gp
        return float(comp_data[elem_idx, gp_idx]), elem_idx, gp_idx

    def max_displacement_location(self) -> tuple[float, np.ndarray]:
        """Maximum displacement magnitude and its physical location.

        Coordinate-aware companion to :meth:`max_displacement`: resolves the
        node index to its ``(x, y, z)`` coordinates via the mesh, so
        reporting / visualisation need no manual index -> coordinate lookup.

        Returns
        -------
        mag : float
            Maximum displacement magnitude (mm).
        location : np.ndarray
            Shape ``(3,)`` node coordinates ``(x, y, z)`` (mm) where the
            maximum occurs (undeformed reference coordinates).
        """
        mag, node_idx = self.max_displacement()
        return mag, np.asarray(self.mesh.nodes[node_idx], dtype=float)

    def max_stress_location(
        self, component: int = 0, coord: str = 'local'
    ) -> tuple[float, np.ndarray]:
        """Maximum stress value and the physical location of its element.

        Coordinate-aware companion to :meth:`max_stress`: resolves the
        element index to its centroid ``(x, y, z)`` via the mesh.

        Parameters
        ----------
        component : int, optional
            Stress component in Voigt notation (0-5). Default is 0 (sigma_11).
        coord : str, optional
            ``'global'`` or ``'local'`` coordinate system. Default ``'local'``.

        Returns
        -------
        value : float
            Maximum stress value (MPa).
        location : np.ndarray
            Shape ``(3,)`` centroid coordinates ``(x, y, z)`` (mm) of the
            element containing the maximum.
        """
        value, elem_idx, _gp_idx = self.max_stress(
            component=component, coord=coord
        )
        if self.mesh.n_elements == 0:
            return value, np.zeros(3, dtype=float)
        return value, np.asarray(
            self.mesh.element_center(elem_idx), dtype=float
        )

    def reaction_forces(
        self,
        K_global: sparse.csc_matrix,
        constrained_dofs: dict[int, float],
        applied_force: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute reaction forces at nodes with constrained DOFs.

        The reaction force vector is:

        .. math::

            R = K \\cdot u - F_{ext}

        With displacement BCs only, the external force at the constrained
        DOFs is zero and the reaction is ``K @ u`` there.  With a thermal
        load or tractions on those nodes, pass them as *applied_force*.

        Results are grouped by node (using the convention ``dof = 3 * node_id + d``
        with ``d in {0, 1, 2}`` for ``Rx, Ry, Rz``).  For a node where only some
        of the three DOFs are constrained, the unconstrained components are
        reported as ``0.0``.

        Parameters
        ----------
        K_global : scipy.sparse.csc_matrix
            Global stiffness matrix (before BC modification).
        constrained_dofs : dict[int, float]
            Mapping from global DOF index to prescribed displacement value.
        applied_force : np.ndarray, optional
            Shape ``(n_dof,)``: the load vector ``F_ext``, thermal part
            included (``GlobalAssembler.assemble_thermal_force``).

        Returns
        -------
        np.ndarray
            Shape ``(n_nodes_with_reactions, 4)`` array where each row is
            ``[node_id, Rx, Ry, Rz]``.  Rows are sorted by ``node_id``.
        """
        u_flat = self.displacement.ravel()
        R_full = np.asarray(K_global @ u_flat).ravel()  # full residual
        if applied_force is not None:
            R_full = R_full - np.asarray(applied_force).ravel()

        # Group constrained DOFs by node id (dof = 3 * node + d).
        node_reactions: dict[int, np.ndarray] = {}
        for dof in constrained_dofs:
            node_id = int(dof) // 3
            d = int(dof) % 3
            if node_id not in node_reactions:
                node_reactions[node_id] = np.zeros(3, dtype=float)
            node_reactions[node_id][d] = float(R_full[int(dof)])

        node_ids = sorted(node_reactions.keys())
        result = np.empty((len(node_ids), 4), dtype=float)
        for i, node_id in enumerate(node_ids):
            result[i, 0] = node_id
            result[i, 1:4] = node_reactions[node_id]

        return result

    def strain_energy(self) -> float:
        """Elastic strain energy of the model.

        .. math::

            U = \\frac{1}{2} \\int \\boldsymbol{\\sigma}^T
                \\mathbf{S} \\, \\boldsymbol{\\sigma} \\, dV

        with :math:`\\mathbf{S}` each element's compliance, so the free
        thermal strain of a cured laminate does not count, and with the
        elements' own volumes.

        Returns
        -------
        float
            Total strain energy (N*mm = mJ).
        """
        n_elem = self.stress_local.shape[0]
        if self.stress_local.size == 0:
            return 0.0
        points, weights = gauss_points_hex(2)
        signs = np.array([
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
        ], dtype=float)
        factors = 1.0 + points[:, None, :] * signs[None]    # (gauss, node, 3)
        gradient = 0.125 * np.stack([
            signs[:, 0] * factors[..., 1] * factors[..., 2],
            signs[:, 1] * factors[..., 0] * factors[..., 2],
            signs[:, 2] * factors[..., 0] * factors[..., 1],
        ], axis=1)                                          # (gauss, 3, node)
        corners = self.mesh.nodes[self.mesh.elements]
        volume = np.abs(np.linalg.det(
            np.einsum("gan,enb->egab", gradient, corners))) * weights

        plies = self.laminate.plies
        by_material: dict[int, tuple[np.ndarray, list[int]]] = {}
        for e in range(n_elem):
            material = self.mesh.element_material(
                e, plies[int(self.mesh.ply_ids[e])].material)
            by_material.setdefault(
                id(material), (material.compliance_matrix, []))[1].append(e)
        return float(sum(
            0.5 * np.einsum(
                "egi,ij,egj,eg->", self.stress_local[members], compliance,
                self.stress_local[members], volume[members])
            for compliance, members in by_material.values()
        ))

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """Generate a text summary of key results.

        Returns
        -------
        str
            Multi-line summary including max displacement, max stresses
            (each component), max strains, and total strain energy.
        """
        lines = ["=" * 60, "  FE Analysis Results Summary", "=" * 60]

        # Displacement
        max_disp, max_disp_node = self.max_displacement()
        lines.append(
            f"  Max displacement: {max_disp:.6e} mm "
            f"(node {max_disp_node})"
        )
        lines.append(
            f"    Components at max node: "
            f"ux={self.displacement[max_disp_node, 0]:.6e}, "
            f"uy={self.displacement[max_disp_node, 1]:.6e}, "
            f"uz={self.displacement[max_disp_node, 2]:.6e}"
        )

        # Stress (local coordinates)
        labels = ["sigma_11", "sigma_22", "sigma_33", "tau_23", "tau_13", "tau_12"]
        lines.append("")
        lines.append("  Max stress (local coords, absolute value):")
        for comp, label in enumerate(labels):
            if self.stress_local.size > 0:
                val, e_idx, gp_idx = self.max_stress(comp, coord='local')
                lines.append(
                    f"    {label:>10s}: {val:12.4f} MPa  "
                    f"(elem {e_idx}, gp {gp_idx})"
                )
            else:
                lines.append(f"    {label:>10s}:  (no data)")

        # Strain
        lines.append("")
        lines.append("  Max strain (global coords, absolute value):")
        strain_labels = ["eps_11", "eps_22", "eps_33", "gamma_23", "gamma_13", "gamma_12"]
        for comp, label in enumerate(strain_labels):
            if self.strain_global.size > 0:
                comp_data = self.strain_global[:, :, comp]
                flat_idx = int(np.argmax(np.abs(comp_data)))
                n_gp = comp_data.shape[1]
                e_idx = flat_idx // n_gp
                gp_idx = flat_idx % n_gp
                val = float(comp_data[e_idx, gp_idx])
                lines.append(
                    f"    {label:>10s}: {val:12.6e}  "
                    f"(elem {e_idx}, gp {gp_idx})"
                )
            else:
                lines.append(f"    {label:>10s}:  (no data)")

        # Strain energy
        U = self.strain_energy()
        lines.append("")
        lines.append(f"  Total strain energy: {U:.6e} N*mm")
        lines.append("=" * 60)

        return "\n".join(lines)
