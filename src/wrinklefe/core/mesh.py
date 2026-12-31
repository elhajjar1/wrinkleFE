"""Structured hexahedral mesh generation for wrinkled composite laminates.

Generates 3-D hex8 meshes where the z-coordinates align with ply boundaries
from a :class:`~wrinklefe.core.laminate.Laminate` and can be deformed by a
:class:`~wrinklefe.core.morphology.WrinkleConfiguration` to represent fiber
waviness defects.

The mesh uses standard finite-element node ordering:

* i (x-direction) varies fastest
* j (y-direction) varies next
* k (z-direction) varies slowest

So node index for grid point (i, j, k) is::

    k * (ny + 1) * (nx + 1)  +  j * (nx + 1)  +  i

Hex8 node numbering follows the VTK/Abaqus convention (bottom face CCW,
then top face CCW).

References
----------
Jin, L. et al. (2026). Thin-Walled Structures 219, 114237.
Elhajjar, R. (2025). Scientific Reports 15, 25977.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from wrinklefe.core._checks import require_count, require_finite
from wrinklefe.core.laminate import Laminate
from wrinklefe.elements._hex8_geometry import _GP, _detJ_at_gauss_points_batch

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from wrinklefe.core.material import OrthotropicMaterial
    from wrinklefe.core.morphology import WrinkleConfiguration


# Below this absolute tolerance, a det(J) is treated as zero
# (degenerate element); strictly non-positive values are always rejected.
_DETJ_TOL: float = 1.0e-12


class MeshValidationError(ValueError):
    """Raised by :meth:`MeshData.validate` when the mesh contains
    inverted or degenerate hex8 elements (det(J) <= 0 at a Gauss
    point).  Catching ``ValueError`` also catches this exception
    for backwards compatibility with callers that previously relied on
    ``WrinkleMesh.generate()`` only ever raising ``ValueError``.

    Attributes
    ----------
    inverted_element_indices : np.ndarray or None
        Indices of the inverted/degenerate elements, attached at raise.
    detJ : np.ndarray or None
        Lowest Jacobian determinant over the Gauss points of each element,
        attached at raise.
    """

    inverted_element_indices: np.ndarray | None = None
    detJ: np.ndarray | None = None


# Largest share of an element's height a wrinkle may take away and still
# leave a margin: the same 0.8 as ``TOOL_FLAT_SAFE_FRACTION``. At 1 the
# element has no volume left at a Gauss point.
MESH_SQUEEZE_SAFE: float = 0.8

# Minimum in-plane elements per wrinkle wavelength (issue #306). A trilinear
# hex mesh needs several elements per wavelength to represent the sinusoid;
# below this the FE "wrinkle" is aliasing noise even though the solve
# completes. Stock defaults give exactly 4 elements/wavelength and validated
# configs used ~8, so warning below 4 keeps default runs silent while
# flagging the clearly-inadequate 1-3/wavelength regime. Analogous to the
# analytical path's own Nyquist guard in ``core/wrinkle.py``.
MESH_RESOLUTION_WARN_RATIO: float = 4.0

# Aspect-ratio quality warning (issue #303). Ply-by-ply solid meshes are
# intentionally thin through-thickness (one ply per element), so a large
# overall max/min bounding-box ratio is the inherent "pancake" shape of the
# discretization, not a defect — a fixed threshold flags ~every element of
# ~every run. Instead, baseline off the mesh's own *median* element aspect
# ratio and flag only elements ``ASPECT_RATIO_REL_FACTOR`` x worse than that
# (wrinkle-induced distortion / in-plane slivers), never below
# ``ASPECT_RATIO_ABS_FLOOR``:1 so genuinely cubic meshes still catch true
# slivers.
ASPECT_RATIO_REL_FACTOR: float = 3.0
ASPECT_RATIO_ABS_FLOOR: float = 10.0


@dataclass(frozen=True)
class MeshShearDiagnostics:
    """Whether a wrinkle leaves every element of a mesh a positive volume.

    Built by :meth:`WrinkleMesh.shear_diagnostics`. The amplitude of a
    decaying wrinkle changes from one element layer to the next, and that
    change comes off the height of the elements over a crest or a trough.
    """

    squeeze: float
    """Largest share of an element's height the wrinkle takes away, at a
    Gauss point. 1 or more is an inverted element."""
    amplitude: float
    """Of the steepest wrinkle (mm). A pair such as ``stack`` is built from
    two wrinkles of half the configured amplitude."""
    wavelength: float
    n_wrinkles: int
    ply_thickness: float
    nx: int
    nz_per_ply: int
    Lx: float
    nz_per_ply_safe: int | None
    """Largest ``nz_per_ply``, up to the current one, that is safe at this
    amplitude. ``None`` when none is: fewer elements help only where the
    change falls on a single element at a laminate surface."""
    amplitude_factor: float
    """Largest safe amplitude on this mesh over the current one, with every
    wrinkle scaled alike. Infinite for a wrinkle that does not change
    through the thickness."""

    @property
    def is_safe(self) -> bool:
        return self.squeeze <= MESH_SQUEEZE_SAFE

    @property
    def will_invert(self) -> bool:
        """Whether :meth:`MeshData.validate` rejects this mesh."""
        return self.squeeze >= 1.0

    def message(self) -> str:
        """Human-readable summary with one-knob-at-a-time remediation suggestions."""
        single = self.n_wrinkles == 1
        suggestions = [
            f"  • amplitude ≤ {self.amplitude_factor * self.amplitude:.3g} mm "
            f"(currently {self.amplitude:.3g} mm)" if single else
            f"  • amplitude ≤ {self.amplitude_factor:.2f} times the current one"
        ]
        if (self.nz_per_ply_safe is not None
                and self.nz_per_ply_safe < self.nz_per_ply):
            suggestions.append(
                f"  • nz_per_ply ≤ {self.nz_per_ply_safe} "
                f"(currently {self.nz_per_ply})"
            )
        suggestions.append(
            "  • more plies, or a morphology that changes less from ply to "
            "ply ('uniform', or 'graded' with a higher decay_floor)"
        )
        return (
            f"{'Applied wrinkle' if single else 'Steepest wrinkle'}: "
            f"A={self.amplitude:.3g} mm, "
            f"λ={self.wavelength:.3g} mm; mesh: nx={self.nx}, "
            f"nz_per_ply={self.nz_per_ply}, "
            f"ply_thickness={self.ply_thickness:.3g} mm, Lx={self.Lx:.3g} mm. "
            f"The amplitude is too large for this laminate and mesh: it "
            f"changes so much through the thickness that it takes "
            f"{self.squeeze:.2f} times the height of an element (1 inverts "
            f"it, up to {MESH_SQUEEZE_SAFE:g} is safe). Change one of:\n"
            + "\n".join(suggestions)
        )


# ---------------------------------------------------------------------------
# MeshData — immutable container for a generated mesh
# ---------------------------------------------------------------------------

@dataclass
class MeshData:
    """Container for finite element mesh data.

    All arrays are read-only after construction.  Node and element numbering
    is 0-based throughout; the Abaqus exporter converts to 1-based on write.

    Parameters
    ----------
    nodes : np.ndarray
        Shape ``(n_nodes, 3)`` — x, y, z coordinates (mm).
    elements : np.ndarray
        Shape ``(n_elements, 8)`` — node connectivity for hex8 elements.
    ply_ids : np.ndarray
        Shape ``(n_elements,)`` — ply index (0-based) for each element.
    fiber_angles : np.ndarray
        Shape ``(n_nodes,)`` — local fiber misalignment angle from wrinkle
        geometry (radians), **signed**: positive where the fibre tilts
        toward +z. The FE consumes ``-fiber_angles`` as the material
        rotation about y (see ``tests/test_solver/test_angle_sign.py``);
        report severities with ``np.abs()``.
    ply_angles : np.ndarray
        Shape ``(n_elements,)`` — nominal ply orientation angle (degrees).
    nx : int
        Number of elements in x.
    ny : int
        Number of elements in y.
    nz : int
        Number of elements in z (= ``n_plies * nz_per_ply``).
    laminate : Laminate, optional
        The :class:`~wrinklefe.core.laminate.Laminate` the mesh was
        generated from.  Attached by :meth:`WrinkleMesh.generate` so
        downstream consumers (e.g. boundary-condition helpers that need
        the bending-stiffness matrix ``D``) can recover it without a
        separate plumbing path.  Defaults to ``None`` for hand-built
        mesh fixtures that have no associated laminate.
    """

    nodes: np.ndarray
    elements: np.ndarray
    ply_ids: np.ndarray
    fiber_angles: np.ndarray
    ply_angles: np.ndarray
    nx: int
    ny: int
    nz: int
    laminate: Laminate | None = None

    # ---- resin-pocket material zone (Li et al. 2024/2025) ------------------
    # Optional fibre-free isotropic inclusion at a wrinkle crest.  When
    # ``resin_mask`` is set, elements flagged ``True`` use ``resin_material``
    # (an isotropic epoxy card) instead of their host ply's material, and
    # their fibre-misalignment angle is treated as zero (resin has no
    # fibres to kink).  Both the stiffness assembler and the stress-recovery
    # path consult these via :meth:`element_material` / :meth:`is_resin`.
    resin_mask: np.ndarray | None = None
    resin_material: OrthotropicMaterial | None = None
    # Graded resin pocket: per-element blend weight in [0, 1] (1 = neat
    # resin at the lens centre, 0 = host fibre at the boundary) and the
    # corresponding precomputed per-element blended materials.  When set,
    # these supersede the binary ``resin_mask`` path: the element material
    # is the blend and the fibre-misalignment angle is scaled by
    # ``(1 - weight)`` so the wrinkle defect is counted once (no
    # double-count with the misaligned-fibre crest elements).
    resin_blend: np.ndarray | None = None
    resin_blend_materials: dict[int, OrthotropicMaterial] | None = None

    # ---- per-element material override (progressive damage) ----------------
    # Maps element index -> material, taking precedence over both the
    # resin pocket and the host ply.  The progressive-damage solver
    # populates this with degraded materials as elements fail; it is
    # ``None`` for ordinary (undamaged) analyses.
    element_material_override: dict[int, OrthotropicMaterial] | None = None

    # ---- derived quantities ------------------------------------------------

    @property
    def n_nodes(self) -> int:
        """Total number of nodes."""
        return int(self.nodes.shape[0])

    @property
    def n_elements(self) -> int:
        """Total number of elements."""
        return int(self.elements.shape[0])

    @property
    def n_dof(self) -> int:
        """Total degrees of freedom (3 per node)."""
        return self.n_nodes * 3

    @property
    def domain_size(self) -> tuple[float, float, float]:
        """Domain extents ``(Lx, Ly, Lz)`` from node coordinate ranges (mm)."""
        mins = self.nodes.min(axis=0)
        maxs = self.nodes.max(axis=0)
        extent = maxs - mins
        return (float(extent[0]), float(extent[1]), float(extent[2]))

    def loaded_face_area(self) -> float:
        """Area (mm^2) of the ``x_max`` face: the section that carries the
        axial load, for turning a reaction force into a nominal stress.

        Not ``Ly * Lz`` from :attr:`domain_size`. That is the bounding box,
        which a wrinkle that moves an outer surface makes taller than the
        laminate: a long 0.5 mm wave in an 8-ply laminate read as 1.6
        times too thick, and its stiffness as 0.61 of the flat laminate's.
        """
        corners = self.nodes[self.face_elements("x_max")]
        diagonals = np.cross(
            corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1]
        )
        return float(0.5 * np.linalg.norm(diagonals, axis=1).sum())

    def gauge_elements(self, *, side_edges: bool = False) -> np.ndarray:
        """Elements clear of the loaded ends, as a boolean mask.

        An element counts when all of it lies more than one laminate
        thickness from both ends in x. Where a loaded end meets a free
        edge, the plies of a multidirectional laminate are held at
        different contractions and the stress grows without limit as the
        mesh is refined: a flat quasi-isotropic coupon "failed" there at
        0.68 of the applied load with 12 elements along it and at 0.61
        with 48, where its middle fails at 0.69 with either. A test reads
        its gauge section too, between tabs.

        All ``True`` when the mesh is too short to have such elements.

        With *side_edges* the elements also lie two thicknesses from the
        edges in y, or in the middle row where the mesh has none that far
        in. A load state is applied on those edges too, where they cross
        the wrinkle: the index there grew from 0.90 to 1.17 as the mesh was
        refined, against 0.74 inside.
        """
        x = self.nodes[self.elements, 0]
        start, stop = float(self.nodes[:, 0].min()), float(self.nodes[:, 0].max())
        width = self.domain_size[1]
        margin = self.loaded_face_area() / width if width > 0.0 else 0.0
        clear = (x.min(axis=1) >= start + margin) & (
            x.max(axis=1) <= stop - margin
        )
        if not clear.any():
            clear = np.ones(self.n_elements, dtype=bool)
        if side_edges:
            y = self.nodes[self.elements, 1]
            low, high = y.min(axis=1), y.max(axis=1)
            start, stop = float(y.min()), float(y.max())
            inside = (low >= start + 2.0 * margin) & (
                high <= stop - 2.0 * margin
            )
            if not inside.any():
                middle, slack = 0.5 * (start + stop), 1e-9 * width
                inside = (low <= middle + slack) & (high >= middle - slack)
            clear = clear & inside
        return np.asarray(clear)

    def three_point_stations(
        self, span: float, patch_length: float, centre: float | None = None
    ) -> tuple[float, float, float, float]:
        """Where a three-point-bend fixture touches the mesh, in x (mm).

        Parameters
        ----------
        span : float
            Distance between the two supports (mm).
        patch_length : float
            Length in x of the loaded patch under the nose (mm).
        centre : float, optional
            Position of the nose; the supports are half a span either side.
            The middle of the mesh by default.

        Returns
        -------
        tuple[float, float, float, float]
            Left support, start of the patch, end of the patch, right
            support.

        Raises
        ------
        ValueError
            If a length is not positive and finite, a support is off the
            mesh, or the patch reaches the supports.
        """
        require_finite("span", span, 0.0, strict=True)
        require_finite("patch_length", patch_length, 0.0, strict=True)
        start, stop = float(self.nodes[:, 0].min()), float(self.nodes[:, 0].max())
        if centre is None:
            centre = 0.5 * (start + stop)
        require_finite("centre", centre)
        left, right = centre - 0.5 * span, centre + 0.5 * span
        slack = 1e-9 * (stop - start)
        if left < start - slack or right > stop + slack:
            raise ValueError(
                f"the supports at x = {left:g} and {right:g} mm are outside "
                f"the mesh, which runs from {start:g} to {stop:g} mm"
            )
        if patch_length >= span:
            raise ValueError(
                f"patch_length ({patch_length:g} mm) must be shorter than "
                f"the span ({span:g} mm)"
            )
        return left, centre - 0.5 * patch_length, centre + 0.5 * patch_length, right

    def bending_gauge_elements(
        self,
        span: float,
        patch_length: float,
        *,
        clearance: float | None = None,
        band: float | None = None,
        centre: float | None = None,
    ) -> np.ndarray:
        """Elements in the shear spans of a three-point-bend model, clear of
        the contacts, as a boolean mask.

        The stress grows without limit at a support line as the mesh is
        refined: the largest shear stress in a flat short beam went from 2.6
        times beam theory with 48 x 10 elements to 9.8 times with 192 x 40.
        A maximum over the whole model says nothing about the specimen. This
        is for bending what :meth:`gauge_elements` is for a coupon loaded
        at its ends.

        An element counts when all of it lies between a support and the
        near end of the loaded patch, and every corner is at least
        *clearance* from the patch on the top face and from the supports on
        the bottom one. The distance is measured in the x-z plane on the
        deformed mesh, in height from the face straight above or below, so
        elements deep in the laminate may start right beside the patch.

        Parameters
        ----------
        span, patch_length, centre : float
            The fixture, as given to
            :meth:`~wrinklefe.solver.boundary.BoundaryHandler.three_point_bend_bcs`.
        clearance : float, optional
            Distance to keep from the contacts (mm). A quarter of the
            thickness by default.
        band : float, optional
            Keep only the element layers in this middle fraction of the
            thickness, from above 0 to 1; 0.5 is the middle half. The layers
            are counted as built, so they follow the wrinkle and a wrinkled
            mesh gives the same layers as the flat one. The layers next to
            the middle are always kept. All layers by default.

        Returns
        -------
        np.ndarray
            Shape ``(n_elements,)`` boolean mask.

        Raises
        ------
        ValueError
            If the fixture does not fit the mesh, *clearance* or *band* is
            out of range, or no element is left. Unlike
            :meth:`gauge_elements` this never falls back to the whole mesh,
            because that would hand back the contact stresses.
        """
        left, patch_start, patch_stop, right = self.three_point_stations(
            span, patch_length, centre)
        if clearance is None:
            clearance = 0.25 * self.loaded_face_area() / self.domain_size[1]
        require_finite("clearance", clearance, 0.0)

        # Height of every node below the top face and above the bottom one,
        # in its own column.
        per_layer = (self.nx + 1) * (self.ny + 1)
        column = np.arange(self.n_nodes) % per_layer
        z = self.nodes[:, 2]
        below_top = z[self.n_nodes - per_layer + column] - z
        above_bottom = z - z[column]

        x = self.nodes[:, 0]
        to_patch = np.hypot(
            np.maximum(np.maximum(patch_start - x, x - patch_stop), 0.0),
            below_top)
        to_support = np.hypot(
            np.minimum(np.abs(x - left), np.abs(x - right)), above_bottom)
        slack = 1e-9 * span
        far = np.minimum(to_patch, to_support) >= clearance - slack
        clear = far[self.elements].all(axis=1)

        x_elem = x[self.elements]
        low, high = x_elem.min(axis=1), x_elem.max(axis=1)
        clear &= ((low >= left - slack) & (high <= patch_start + slack)) | (
            (low >= patch_stop - slack) & (high <= right + slack))

        if band is not None:
            require_finite("band", band, 0.0, strict=True)
            if band > 1.0:
                raise ValueError(f"band must be at most 1, got {band}")
            layer = np.arange(self.n_elements) // (self.nx * self.ny)
            # Distance from mid-thickness to the element's middle, in layers.
            off_middle = np.abs(layer + 0.5 - 0.5 * self.nz)
            clear &= off_middle <= max(0.5 * band * self.nz, 0.5)
        if not clear.any():
            raise ValueError(
                f"no element of the shear spans is {clearance:g} mm clear of "
                f"the contacts (span {span:g} mm, patch {patch_length:g} mm); "
                f"reduce clearance or refine the mesh"
            )
        return np.asarray(clear)

    # ---- element queries ---------------------------------------------------

    def element_nodes(self, elem_idx: int) -> np.ndarray:
        """Return the ``(8, 3)`` array of node coordinates for an element.

        Parameters
        ----------
        elem_idx : int
            Element index (0-based).

        Returns
        -------
        np.ndarray
            Shape ``(8, 3)`` coordinate array.
        """
        return np.asarray(self.nodes[self.elements[elem_idx]])

    def element_center(self, elem_idx: int) -> np.ndarray:
        """Return the ``(3,)`` centroid of an element.

        Parameters
        ----------
        elem_idx : int
            Element index (0-based).

        Returns
        -------
        np.ndarray
            Shape ``(3,)`` centroid coordinates (mm).
        """
        return np.asarray(self.element_nodes(elem_idx).mean(axis=0))

    def element_fiber_angle(self, elem_idx: int) -> float:
        """Return the average fiber misalignment angle for an element (radians).

        Averages the nodal fiber angles over the 8 nodes of the hex element.

        Parameters
        ----------
        elem_idx : int
            Element index (0-based).

        Returns
        -------
        float
            Mean fiber misalignment angle (radians).
        """
        node_ids = self.elements[elem_idx]
        return float(self.fiber_angles[node_ids].mean())

    def element_fiber_angles_array(self) -> np.ndarray:
        """Return per-element fiber misalignment angles for all elements.

        Returns
        -------
        np.ndarray
            Shape ``(n_elements,)`` array of mean fiber angles (radians).
        """
        return np.asarray(self.fiber_angles[self.elements].mean(axis=1))

    # ---- resin-pocket queries ----------------------------------------------

    def is_resin(self, elem_idx: int) -> bool:
        """Whether an element belongs to the resin-pocket zone.

        Returns ``False`` when no resin pocket is attached.

        Parameters
        ----------
        elem_idx : int
            Element index (0-based).
        """
        if self.resin_mask is None:
            return False
        return bool(self.resin_mask[elem_idx])

    def element_material(
        self, elem_idx: int, ply_material: OrthotropicMaterial
    ) -> OrthotropicMaterial:
        """Resolve an element's material, honouring overrides and the pocket.

        Resolution precedence (highest first):

        1. ``element_material_override[elem_idx]`` — per-element degraded
           material from the progressive-damage solver, when present.
        2. ``resin_material`` — for elements inside the resin lens.
        3. ``ply_material`` — the host-ply material (the supplied fallback).

        Callers pass the host-ply material they would otherwise have used
        so this method stays the single decision point.

        Parameters
        ----------
        elem_idx : int
            Element index (0-based).
        ply_material : OrthotropicMaterial
            The host-ply material (fallback).
        """
        if self.element_material_override is not None:
            override = self.element_material_override.get(elem_idx)
            if override is not None:
                return override
        if self.resin_blend_materials is not None:
            blended = self.resin_blend_materials.get(elem_idx)
            if blended is not None:
                return blended
        if self.is_resin(elem_idx) and self.resin_material is not None:
            return self.resin_material
        return ply_material

    def resin_fraction(self, elem_idx: int) -> float:
        """Share of pocket resin in an element, in [0, 1]. Zero for a ply
        whose material was only adjusted for its local fibre volume."""
        if self.resin_blend is not None:
            return float(self.resin_blend[elem_idx])
        return 1.0 if self.is_resin(elem_idx) else 0.0

    def resin_angle_scale(self, elem_idx: int) -> float:
        """Fibre-misalignment retention factor for an element, in [0, 1].

        Graded pocket: ``1 - blend_weight`` (the resin centre carries no
        fibre angle; the boundary carries the full wrinkle angle).  Binary
        pocket: ``0`` for lens elements (fibre-free), ``1`` elsewhere.
        Used by the assembler and stress recovery so the wrinkle defect is
        represented once.
        """
        return 1.0 - self.resin_fraction(elem_idx)

    def nodes_on_face(self, face: str) -> np.ndarray:
        """Return node indices on a boundary face of the domain.

        Parameters
        ----------
        face : str
            One of ``'x_min'``, ``'x_max'``, ``'y_min'``, ``'y_max'``,
            ``'z_min'``, ``'z_max'``.

        Returns
        -------
        np.ndarray
            1-D array of node indices (0-based).

        Raises
        ------
        ValueError
            If *face* is not a recognised name.
        """
        axis_map = {
            "x_min": (0, "min"),
            "x_max": (0, "max"),
            "y_min": (1, "min"),
            "y_max": (1, "max"),
            "z_min": (2, "min"),
            "z_max": (2, "max"),
        }
        if face not in axis_map:
            raise ValueError(
                f"Unknown face '{face}'. Must be one of {list(axis_map)}"
            )
        axis, side = axis_map[face]

        # Resolve faces topologically using the structured (i, j, k) grid
        # rather than geometrically.  On wrinkled meshes the z-coordinates of
        # the k=0 and k=nz planes are perturbed, so an exact-equality test
        # against ``coords.min()/max()`` silently drops most surface nodes
        # (see issue #93).  Using the (i, j, k) layout — i fastest, k slowest
        # with node index ``k*(ny+1)*(nx+1) + j*(nx+1) + i`` — makes the face
        # sets independent of geometry and correct for both flat and wrinkled
        # meshes.
        nxp = self.nx + 1
        nyp = self.ny + 1
        n = self.n_nodes
        # Recover (i, j, k) for every node from its flat index.
        flat = np.arange(n)
        k_idx, rem = np.divmod(flat, nxp * nyp)
        j_idx, i_idx = np.divmod(rem, nxp)
        grid_idx = (i_idx, j_idx, k_idx)[axis]
        target_grid = 0 if side == "min" else (self.nx, self.ny, self.nz)[axis]
        return np.flatnonzero(grid_idx == target_grid)

    def face_elements(self, face: str) -> np.ndarray:
        """Return Q4 face-element connectivity on a boundary face.

        For consistent face-load integration (issue #50) we need to know
        which 4 corner nodes form each surface quadrilateral on a face,
        not just the unordered set of face nodes.  Each row gives the
        four global node indices of one face quad, counter-clockwise when
        viewed from outside the domain.

        The quads are enumerated topologically from the structured ``(i,
        j, k)`` grid (same convention as :meth:`nodes_on_face`), so the
        result is correct for both flat and wrinkled meshes — only the
        geometric node coordinates change, never the connectivity.

        Parameters
        ----------
        face : str
            One of ``'x_min'``, ``'x_max'``, ``'y_min'``, ``'y_max'``,
            ``'z_min'``, ``'z_max'``.

        Returns
        -------
        np.ndarray
            Shape ``(n_face_elements, 4)`` array of node indices
            (0-based).  ``n_face_elements`` is ``ny*nz`` for x-faces,
            ``nx*nz`` for y-faces, and ``nx*ny`` for z-faces.

        Raises
        ------
        ValueError
            If *face* is not a recognised name.
        """
        valid = {"x_min", "x_max", "y_min", "y_max", "z_min", "z_max"}
        if face not in valid:
            raise ValueError(
                f"Unknown face '{face}'. Must be one of {sorted(valid)}"
            )

        nxp = self.nx + 1
        nyp = self.ny + 1

        def node_id(i: np.ndarray, j: np.ndarray, k: np.ndarray) -> np.ndarray:
            return np.asarray(k * (nyp * nxp) + j * nxp + i)

        if face in ("x_min", "x_max"):
            i_fix = 0 if face == "x_min" else self.nx
            ej = np.arange(self.ny)
            ek = np.arange(self.nz)
            kk_g, jj_g = np.meshgrid(ek, ej, indexing="ij")
            kk = kk_g.ravel()
            jj = jj_g.ravel()
            ii = np.full_like(jj, i_fix)
            # CCW viewed from outside (+x or -x normal)
            n0 = node_id(ii, jj, kk)
            n1 = node_id(ii, jj + 1, kk)
            n2 = node_id(ii, jj + 1, kk + 1)
            n3 = node_id(ii, jj, kk + 1)
        elif face in ("y_min", "y_max"):
            j_fix = 0 if face == "y_min" else self.ny
            ei = np.arange(self.nx)
            ek = np.arange(self.nz)
            kk_g, ii_g = np.meshgrid(ek, ei, indexing="ij")
            kk = kk_g.ravel()
            ii = ii_g.ravel()
            jj = np.full_like(ii, j_fix)
            n0 = node_id(ii, jj, kk)
            n1 = node_id(ii + 1, jj, kk)
            n2 = node_id(ii + 1, jj, kk + 1)
            n3 = node_id(ii, jj, kk + 1)
        else:  # z_min, z_max
            k_fix = 0 if face == "z_min" else self.nz
            ei = np.arange(self.nx)
            ej = np.arange(self.ny)
            jj_g, ii_g = np.meshgrid(ej, ei, indexing="ij")
            jj = jj_g.ravel()
            ii = ii_g.ravel()
            kk = np.full_like(ii, k_fix)
            n0 = node_id(ii, jj, kk)
            n1 = node_id(ii + 1, jj, kk)
            n2 = node_id(ii + 1, jj + 1, kk)
            n3 = node_id(ii, jj + 1, kk)

        return np.column_stack([n0, n1, n2, n3]).astype(np.intp)

    def elements_in_ply(self, ply_idx: int) -> np.ndarray:
        """Return element indices belonging to a given ply.

        Parameters
        ----------
        ply_idx : int
            Ply index (0-based, bottom to top).

        Returns
        -------
        np.ndarray
            1-D array of element indices.
        """
        return np.flatnonzero(self.ply_ids == ply_idx)

    def midplane_elements(self) -> np.ndarray:
        """Return element indices at or nearest the laminate midplane.

        The midplane is at z = 0.  This method selects the layer of elements
        whose centroids have the smallest absolute z-coordinate.

        Returns
        -------
        np.ndarray
            1-D array of element indices.
        """
        # Compute z-centroid for every element using vectorised indexing
        # elements shape: (n_elem, 8)
        node_z = self.nodes[:, 2]  # (n_nodes,)
        elem_z = node_z[self.elements].mean(axis=1)  # (n_elem,)
        abs_z = np.abs(elem_z)
        min_abs = abs_z.min()
        tol = 1.0e-10 * (node_z.max() - node_z.min() + 1.0e-30)
        return np.flatnonzero(abs_z - min_abs < tol)

    def interface_nodes(self, ply_above: int, ply_below: int) -> np.ndarray:
        """Return node indices on the interface between two adjacent plies.

        The interface is the shared z-plane between the top surface of
        *ply_below* and the bottom surface of *ply_above*.  The method finds
        all nodes whose z-coordinate matches that boundary.

        Parameters
        ----------
        ply_above : int
            Index of the ply above the interface.
        ply_below : int
            Index of the ply below the interface.

        Returns
        -------
        np.ndarray
            1-D array of node indices.

        Raises
        ------
        ValueError
            If the plies are not adjacent (``ply_above != ply_below + 1``).
        """
        if ply_above != ply_below + 1:
            raise ValueError(
                f"Plies must be adjacent: ply_above ({ply_above}) "
                f"must equal ply_below ({ply_below}) + 1."
            )
        # The interface z is at the top of ply_below.  In an undeformed mesh
        # this is a constant, but for a wrinkled mesh the z-coordinates vary.
        # We identify interface nodes as those shared by elements in both plies.
        elems_above = set(self.elements[self.elements_in_ply(ply_above)].ravel())
        elems_below = set(self.elements[self.elements_in_ply(ply_below)].ravel())
        shared = np.array(sorted(elems_above & elems_below), dtype=np.intp)
        return shared

    # ---- quality checks ----------------------------------------------------

    def validate(self) -> list[str]:
        """Check mesh quality and return a list of warning messages.

        An empty list means all checks passed.

        Checks performed:

        * No NaN or Inf values in node coordinates.
        * Element connectivity indices are within ``[0, n_nodes)``.
        * Element aspect ratios (bounding-box based) are not anomalous
          relative to the mesh's own median — flags wrinkle-induced
          distortion, not the inherent ply-pancake shape (issue #303).
        * No degenerate elements (all 8 nodes collapsed to a single point).
        * Element Jacobian determinant ``det(J)`` is strictly positive at
          the 2x2x2 Gauss points of every hex8 element, the points where
          ``Hex8Element._check_detJ`` (issue #45, PR #120) checks it, so
          inverted / tangled elements are rejected during mesh
          construction rather than mid-solve.  When any element fails this
          check, ``validate()`` raises :class:`MeshValidationError`
          listing the offending indices.

        Returns
        -------
        list[str]
            Warning messages for any failed checks (excluding the
            Jacobian check, which raises on failure).

        Raises
        ------
        MeshValidationError
            If one or more hex8 elements have a non-positive Jacobian
            determinant at a Gauss point (inverted or degenerate).
        """
        warnings: list[str] = []

        # 1. Finite node coordinates
        if not np.all(np.isfinite(self.nodes)):
            warnings.append("Mesh contains NaN or Inf node coordinates")

        # 2. Element connectivity bounds
        connectivity_ok = True
        if self.elements.size > 0:
            if np.any(self.elements < 0) or np.any(self.elements >= self.n_nodes):
                warnings.append(
                    "Element connectivity contains out-of-bounds node indices"
                )
                connectivity_ok = False

        # 3. Aspect ratio check (bounding-box based, sampled for large
        #    meshes). Ply-by-ply solid meshes are inherently pancake-shaped
        #    (each element is one ply thick), so a fixed max/min threshold
        #    flags every element of every run (issue #303). Baseline off the
        #    mesh's own median element aspect ratio and flag only outliers
        #    materially worse than that — wrinkle-induced distortion rather
        #    than the inherent through-thickness pancake.
        if self.elements.size > 0 and connectivity_ok:
            n_check = min(self.n_elements, 500)
            rng = np.random.default_rng(42)
            sample_ids = rng.choice(self.n_elements, size=n_check, replace=False)
            ratios: list[float] = []
            for eid in sample_ids:
                coords = self.nodes[self.elements[eid]]  # (8, 3)
                extents = coords.max(axis=0) - coords.min(axis=0)
                # Replace zeros to avoid division issues
                nonzero = extents[extents > 0]
                if nonzero.size >= 2:
                    ratios.append(float(nonzero.max() / nonzero.min()))
            if ratios:
                ratios_arr = np.asarray(ratios)
                baseline = float(np.median(ratios_arr))
                threshold = max(
                    ASPECT_RATIO_ABS_FLOOR,
                    ASPECT_RATIO_REL_FACTOR * baseline,
                )
                bad_aspect = int(np.count_nonzero(ratios_arr > threshold))
                if bad_aspect > 0:
                    pct = 100.0 * bad_aspect / len(ratios)
                    warnings.append(
                        f"{bad_aspect}/{len(ratios)} sampled elements have "
                        f"aspect ratio > {threshold:.0f}:1 ({pct:.1f}%), well "
                        f"above the mesh's typical {baseline:.0f}:1 — possible "
                        f"distortion"
                    )

        # 4. Degenerate element check (all 8 nodes at same point)
        if self.elements.size > 0 and connectivity_ok:
            n_check = min(self.n_elements, 500)
            rng = np.random.default_rng(43)
            sample_ids = rng.choice(self.n_elements, size=n_check, replace=False)
            n_degen = 0
            for eid in sample_ids:
                coords = self.nodes[self.elements[eid]]  # (8, 3)
                span = coords.max(axis=0) - coords.min(axis=0)
                if np.all(span < 1e-15):
                    n_degen += 1
            if n_degen > 0:
                warnings.append(
                    f"{n_degen}/{n_check} sampled elements are degenerate "
                    f"(all nodes at same point)"
                )

        # 5. Jacobian-sign check at the Gauss points (every element). It
        #    catches inversion / tangling that the bounding-box-based
        #    checks above cannot see. The centroid alone passed elements
        #    that the solver then refused (issue #598).  Failure here raises rather than warns: an
        #    inverted hex8 element produces non-physical stiffness in the
        #    solver and there is no useful work to do downstream.
        if self.elements.size > 0 and connectivity_ok and np.all(np.isfinite(self.nodes)):
            elem_coords = self.nodes[self.elements]  # (n_elem, 8, 3)
            detJ = _detJ_at_gauss_points_batch(elem_coords).min(axis=1)
            bad_mask = detJ <= _DETJ_TOL
            n_bad = int(bad_mask.sum())
            if n_bad > 0:
                bad_indices = np.flatnonzero(bad_mask)
                worst_idx = int(bad_indices[np.argmin(detJ[bad_indices])])
                # Show up to 10 indices in the message; full list still
                # available on the ``inverted_element_indices`` attribute
                # of the exception.
                shown = bad_indices[:10].tolist()
                tail = "" if n_bad <= 10 else f", ... ({n_bad - 10} more)"
                err = MeshValidationError(
                    f"{n_bad} inverted hex8 elements at indices "
                    f"{shown}{tail} (worst: element {worst_idx}, "
                    f"det(J)={detJ[worst_idx]:.3e} at a Gauss point). "
                    "Check node ordering / wrinkle amplitude vs element size."
                )
                err.inverted_element_indices = bad_indices
                err.detJ = detJ
                raise err

        return warnings


# ---------------------------------------------------------------------------
# WrinkleMesh — mesh generator
# ---------------------------------------------------------------------------

def mesh_resolution_warning(
    nx: int, length: float, wavelengths: Sequence[float]
) -> str | None:
    """Warn when *nx* elements over *length* under-sample a wavelength.

    ``None`` when every wavelength spans at least
    :data:`MESH_RESOLUTION_WARN_RATIO` elements. See
    ``WrinkleMesh._wrinkle_resolution_warning`` (issue #306).
    """
    dx = length / nx
    lam_min = min(wavelengths)  # shortest wavelength -> worst sampling
    elems_per_wave = lam_min / dx
    if elems_per_wave >= MESH_RESOLUTION_WARN_RATIO:
        return None
    nx_needed = int(math.ceil(MESH_RESOLUTION_WARN_RATIO * length / lam_min))
    return (
        f"Wrinkle wavelength {lam_min:.3g} mm is sampled by only "
        f"{elems_per_wave:.1f} elements/wavelength (element dx="
        f"{dx:.3g} mm), below the recommended "
        f"{MESH_RESOLUTION_WARN_RATIO:.0f}: the hex mesh cannot represent "
        f"the wrinkle and the result may be aliasing noise. Increase nx "
        f"to >= {nx_needed} (or shorten domain_length), or run a "
        f"convergence study (`wrinklefe converge`)."
    )


def bending_mesh_warning(
    nx: int, length: float, thickness: float
) -> str | None:
    """Warn when *nx* elements over *length* are longer than the laminate
    is thick.

    A wrinkle that carries the whole laminate straightens by bending, and
    such elements are too stiff for that: a 0.5 mm wave over 60 mm in an
    8-ply laminate kept 0.90 of its modulus with 36 elements along it,
    against 0.855 with 288 and by beam theory.
    """
    if length <= nx * thickness * (1.0 + 1.0e-9):
        return None
    return (
        f"The elements are {length / nx:.2g} mm long in a laminate "
        f"{thickness:.2g} mm thick: too coarse for the bending of a wrinkled "
        f"part. Stiffness comes out too high and strength retention too low. "
        f"Use nx >= {math.ceil(length / thickness)}."
    )


class WrinkleMesh:
    """Generate a structured hexahedral mesh for a wrinkled composite laminate.

    The mesh covers a rectangular domain ``[0, Lx] x [0, Ly]`` with
    through-thickness coordinates determined by the laminate ply boundaries.
    An optional :class:`WrinkleConfiguration` deforms the nodal z-coordinates
    to represent fiber waviness.

    Parameters
    ----------
    laminate : Laminate
        Laminate definition providing ply thicknesses and orientations.
    wrinkle_config : WrinkleConfiguration or None
        Wrinkle geometry applied to the mesh.  If ``None``, the mesh is flat.
    Lx : float
        Domain length in x (mm), finite and positive.
    Ly : float
        Domain width in y (mm), finite and positive.
    nx : int
        Number of elements in x, at least 1.
    ny : int
        Number of elements in y, at least 1.
    nz_per_ply : int
        Number of elements per ply through the thickness, at least 1.

    Raises
    ------
    ValueError
        If a length is NaN, infinite or not positive, or a count is
        below 1.
    TypeError
        If a count is not an integer.
    """

    def __init__(
        self,
        laminate: Laminate,
        wrinkle_config: WrinkleConfiguration | None = None,
        Lx: float = 48.0,
        Ly: float = 20.0,
        nx: int = 50,
        ny: int = 20,
        nz_per_ply: int = 1,
    ) -> None:
        require_finite("Lx", Lx, 0.0, strict=True)
        require_finite("Ly", Ly, 0.0, strict=True)
        require_count("nx", nx, 1)
        require_count("ny", ny, 1)
        require_count("nz_per_ply", nz_per_ply, 1)

        self.laminate = laminate
        self.wrinkle_config = wrinkle_config
        self.Lx = Lx
        self.Ly = Ly
        self.nx = nx
        self.ny = ny
        self.nz_per_ply = nz_per_ply
        self.nz = laminate.n_plies * nz_per_ply

    # =======================================================================
    # Public API
    # =======================================================================

    def generate(self) -> MeshData:
        """Generate the full mesh.

        Steps
        -----
        1. Create regular grid of nodes ``(nx+1) x (ny+1) x (nz+1)``.
        2. Set z-coordinates based on ply boundaries from the laminate.
        3. If a wrinkle configuration exists, deform nodes via
           ``wrinkle_config.apply_to_nodes()``.
        4. Create hex8 element connectivity.
        5. Compute fiber angles at nodes from wrinkle geometry.
        6. Assign ply IDs and ply angles to elements.

        Returns
        -------
        MeshData
            The generated mesh.
        """
        nodes, node_ply_ids = self.deformed_nodes()

        elements = self._create_hex_connectivity()
        ply_ids, ply_angles = self._assign_ply_ids()
        fiber_angles = self._compute_fiber_angles(nodes, node_ply_ids)

        mesh_data = MeshData(
            nodes=nodes,
            elements=elements,
            ply_ids=ply_ids,
            fiber_angles=fiber_angles,
            ply_angles=ply_angles,
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            laminate=self.laminate,
        )

        # Run basic quality checks.  When the wrinkle field would shear
        # hex8 elements into themselves (det(J) <= 0 at a Gauss point),
        # ``validate()`` raises ``MeshValidationError``.  The raw message
        # tells the user *what* went wrong but not *which knob to turn* —
        # so for the wrinkle-driven path we re-raise with the actual
        # geometry parameters and a small remediation table.  Issue #244.
        try:
            mesh_warnings = mesh_data.validate()
        except MeshValidationError as err:
            raise self._augment_inversion_error(err) from err
        for w in mesh_warnings:
            logger.warning(w)

        resolution_warning = self._wrinkle_resolution_warning()
        if resolution_warning is not None:
            logger.warning(resolution_warning)

        return mesh_data

    def deformed_nodes(
        self, x_origin: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Node coordinates after the wrinkle deformation, and their ply ids.

        Steps 1-3 of :meth:`generate` (regular grid, ply-boundary
        z-coordinates, wrinkle displacement) without building elements or
        validating them, so geometry-only consumers such as
        :func:`wrinklefe.core.eccentricity.load_path_eccentricity` read the
        exact surface the FE mesh is built on.

        Parameters
        ----------
        x_origin : float
            Where the grid starts in x (mm). The default 0 is the FE
            mesh, from 0 to ``Lx``. Another value moves the grid along x
            before the wrinkle displaces it, to sample the same wrinkle
            on a window that is not the model (issue #564).

        Returns
        -------
        nodes : np.ndarray
            Shape ``(n_nodes, 3)``, ordered k (z, slowest) -> j (y) -> i
            (x, fastest), as in :meth:`_create_regular_grid`.
        node_ply_ids : np.ndarray
            Shape ``(n_nodes,)`` height of each node counted in plies
            (:meth:`_node_ply_positions`).
        """
        nodes = self._create_regular_grid()
        if x_origin != 0.0:
            nodes[:, 0] += x_origin
        node_ply_ids = self._node_ply_positions()
        if self.wrinkle_config is not None:
            nodes = self.wrinkle_config.apply_to_nodes(
                nodes, node_ply_ids, self.laminate.n_plies
            )
        return nodes, node_ply_ids

    def shear_diagnostics(self) -> MeshShearDiagnostics:
        """How close this wrinkle comes to inverting an element of this mesh.

        Read off the deformed grid itself. The nodes only move in z, so an
        element's Jacobian at a Gauss point has the sign of its height
        there, interpolated between its four edges. The height the wrinkle
        takes away is proportional to the amplitude, which gives the
        largest safe amplitude without another mesh.

        It used to be judged by ``nz_per_ply * A / ply_thickness``, which
        ignores the ply count (issue #598). More elements per ply share the
        change of amplitude between two plies, so away from a laminate
        surface they do not matter.
        """
        squeeze = self._squeeze()
        wrinkles = getattr(self.wrinkle_config, "wrinkles", ()) or ()
        amplitude, wavelength = 0.0, 0.0
        for w in wrinkles:
            inner = getattr(w.profile, "profile", w.profile)
            a = float(getattr(inner, "amplitude", 0.0))
            lam = float(getattr(inner, "wavelength", 0.0))
            if lam > 0.0 and a * wavelength >= amplitude * lam:
                amplitude, wavelength = a, lam
        nz_safe: int | None = self.nz_per_ply
        if squeeze > MESH_SQUEEZE_SAFE:
            nz_safe = next(
                (n for n in range(self.nz_per_ply - 1, 0, -1)
                 if self._squeeze(n) <= MESH_SQUEEZE_SAFE), None)
        return MeshShearDiagnostics(
            squeeze=squeeze,
            amplitude=amplitude,
            wavelength=wavelength,
            n_wrinkles=len(wrinkles),
            ply_thickness=float(self.laminate.plies[0].thickness),
            nx=self.nx,
            nz_per_ply=self.nz_per_ply,
            Lx=float(self.Lx),
            nz_per_ply_safe=nz_safe,
            amplitude_factor=(
                MESH_SQUEEZE_SAFE / squeeze if squeeze > 0.0 else math.inf
            ),
        )

    def _squeeze(self, nz_per_ply: int | None = None) -> float:
        """Largest share of an element's height the wrinkle takes away at a
        Gauss point, for this mesh or one with another *nz_per_ply*."""
        mesh = self if nz_per_ply is None else WrinkleMesh(
            self.laminate, self.wrinkle_config, Lx=self.Lx, Ly=self.Ly,
            nx=self.nx, ny=self.ny, nz_per_ply=nz_per_ply,
        )
        shape = (mesh.nz + 1, mesh.ny + 1, mesh.nx + 1)
        flat = np.diff(mesh._create_regular_grid()[:, 2].reshape(shape), axis=0)
        height = np.diff(mesh.deformed_nodes()[0][:, 2].reshape(shape), axis=0)
        lost = 1.0 - height / flat
        near, far = 0.5 * (1.0 + _GP), 0.5 * (1.0 - _GP)
        for axis in (1, 2):
            low = np.take(lost, range(lost.shape[axis] - 1), axis=axis)
            high = np.take(lost, range(1, lost.shape[axis]), axis=axis)
            lost = np.concatenate(
                [near * low + far * high, far * low + near * high])
        worst = float(lost.max())
        return worst if worst > 1e-9 else 0.0  # rounding, on a flat grid

    def _wrinkle_resolution_warning(self) -> str | None:
        """Warn when the in-plane mesh under-samples the wrinkle wave.

        The trilinear hex mesh needs several elements per wavelength to
        represent the sinusoid; below :data:`MESH_RESOLUTION_WARN_RATIO`
        the FE "wrinkle" is aliasing noise even though the solve completes
        and returns failure indices with full confidence (issue #306). The
        element x-size and each wrinkle's wavelength are both known here, so
        the adequacy ratio ``lambda / dx`` is one division; multi-wrinkle
        configs are governed by the shortest wavelength (fewest elements per
        wavelength). Returns ``None`` when adequately resolved or flat.
        """
        cfg = self.wrinkle_config
        if cfg is None or self.nx <= 0 or self.Lx <= 0.0:
            return None
        wavelengths = []
        for w in getattr(cfg, "wrinkles", ()) or ():
            inner = getattr(w.profile, "profile", w.profile)
            lam = float(getattr(inner, "wavelength", 0.0))
            if lam > 0.0:
                wavelengths.append(lam)
        if not wavelengths:
            return None
        return mesh_resolution_warning(self.nx, self.Lx, wavelengths)

    def _augment_inversion_error(
        self, err: MeshValidationError
    ) -> MeshValidationError:
        """Attach wrinkle parameters and tuning suggestions to an inversion error.

        Uses :meth:`shear_diagnostics`, so the post-failure message and any
        proactive pre-run UI warnings stay in sync.
        """
        diag = self.shear_diagnostics()
        if diag.squeeze <= 0.0:
            return err  # Flat mesh — nothing wrinkle-specific to add.

        new_msg = f"{err}\n{diag.message()}"
        new_err = MeshValidationError(new_msg)
        for attr in ("inverted_element_indices", "detJ"):
            if hasattr(err, attr):
                setattr(new_err, attr, getattr(err, attr))
        return new_err

    # =======================================================================
    # Grid and connectivity helpers
    # =======================================================================

    def _create_regular_grid(self) -> np.ndarray:
        """Create ``(nx+1)*(ny+1)*(nz+1)`` nodes on a regular grid.

        * x: uniform from 0 to ``Lx``
        * y: uniform from 0 to ``Ly``
        * z: matches ply boundaries from ``laminate.z_coords()``.
          Within each ply, subdivide uniformly if ``nz_per_ply > 1``.

        Node ordering: k (z, slowest) -> j (y) -> i (x, fastest).
        Node index ``(i, j, k) = k*(ny+1)*(nx+1) + j*(nx+1) + i``.

        Returns
        -------
        np.ndarray
            Shape ``(n_nodes, 3)`` coordinate array (mm).
        """
        nxp = self.nx + 1
        nyp = self.ny + 1

        # Build 1-D coordinate arrays
        x1d = np.linspace(0.0, self.Lx, nxp)
        y1d = np.linspace(0.0, self.Ly, nyp)
        z1d = self._build_z_coordinates()  # length nzp

        # Create full grid using broadcasting (vectorised, no Python loops)
        # Indices: i -> x, j -> y, k -> z
        # Output shape of each meshgrid component: (nzp, nyp, nxp)
        xi, yj, zk = np.meshgrid(x1d, y1d, z1d, indexing="ij")
        # meshgrid with indexing='ij' gives shape (nxp, nyp, nzp)
        # We want flat order: k slowest, j middle, i fastest
        # Transpose to (nzp, nyp, nxp) then ravel
        xi = xi.transpose(2, 1, 0).ravel()
        yj = yj.transpose(2, 1, 0).ravel()
        zk = zk.transpose(2, 1, 0).ravel()

        nodes = np.column_stack([xi, yj, zk])
        return nodes

    def _build_z_coordinates(self) -> np.ndarray:
        """Build the 1-D array of z-coordinates matching ply boundaries.

        Returns an array of length ``nz + 1``.  Ply interfaces are located at
        the positions given by ``laminate.z_coords()``, and each ply is
        subdivided into ``nz_per_ply`` equal sub-layers.

        Returns
        -------
        np.ndarray
            Shape ``(nz + 1,)`` z-coordinates (mm).
        """
        ply_z = self.laminate.z_coords()  # (n_plies + 1,)
        n_plies = self.laminate.n_plies

        z_all = np.empty(self.nz + 1, dtype=float)
        for p in range(n_plies):
            z_bot = ply_z[p]
            z_top = ply_z[p + 1]
            k_start = p * self.nz_per_ply
            sub_z = np.linspace(z_bot, z_top, self.nz_per_ply + 1)
            # Write sub-layer boundaries (avoid duplicating shared interfaces)
            z_all[k_start: k_start + self.nz_per_ply + 1] = sub_z

        return z_all

    def _create_hex_connectivity(self) -> np.ndarray:
        """Create hex8 element connectivity.

        Element ``(i, j, k)`` has 8 nodes following the standard convention:

        * Bottom face (k):   n0(i,j,k), n1(i+1,j,k), n2(i+1,j+1,k), n3(i,j+1,k)
        * Top face (k+1):    n4(i,j,k+1), n5(i+1,j,k+1), n6(i+1,j+1,k+1), n7(i,j+1,k+1)

        Returns
        -------
        np.ndarray
            Shape ``(n_elements, 8)`` array of node indices (0-based).
        """
        nxp = self.nx + 1
        nyp = self.ny + 1

        # Element grid indices
        ei = np.arange(self.nx)
        ej = np.arange(self.ny)
        ek = np.arange(self.nz)

        # 3-D index arrays — shape (nz, ny, nx) with k slowest, j middle, i fastest
        ki_g, ji_g, ii_g = np.meshgrid(ek, ej, ei, indexing="ij")
        ki = ki_g.ravel()
        ji = ji_g.ravel()
        ii = ii_g.ravel()

        def node_id(i: np.ndarray, j: np.ndarray, k: np.ndarray) -> np.ndarray:
            """Convert (i, j, k) grid indices to flat node index."""
            return np.asarray(k * (nyp * nxp) + j * nxp + i)

        n0 = node_id(ii, ji, ki)
        n1 = node_id(ii + 1, ji, ki)
        n2 = node_id(ii + 1, ji + 1, ki)
        n3 = node_id(ii, ji + 1, ki)
        n4 = node_id(ii, ji, ki + 1)
        n5 = node_id(ii + 1, ji, ki + 1)
        n6 = node_id(ii + 1, ji + 1, ki + 1)
        n7 = node_id(ii, ji + 1, ki + 1)

        elements = np.column_stack([n0, n1, n2, n3, n4, n5, n6, n7])
        return elements

    def _assign_ply_ids(self) -> tuple[np.ndarray, np.ndarray]:
        """Assign ply index and ply orientation angle to each element.

        Element ``(i, j, k)`` belongs to ply ``k // nz_per_ply``.

        Returns
        -------
        ply_ids : np.ndarray
            Shape ``(n_elements,)`` — ply index (0-based).
        ply_angles : np.ndarray
            Shape ``(n_elements,)`` — nominal ply orientation (degrees).
        """
        # Element k-indices in the same ravel order used by _create_hex_connectivity
        ek = np.arange(self.nz)
        # Repeat for all (j, i) in each k-layer
        k_per_elem = np.repeat(ek, self.nx * self.ny)

        ply_ids = k_per_elem // self.nz_per_ply

        # Map ply IDs to ply angles
        angles_lookup = np.array(
            [self.laminate.plies[p].angle for p in range(self.laminate.n_plies)],
            dtype=float,
        )
        ply_angles = angles_lookup[ply_ids]

        return ply_ids, ply_angles

    def _node_ply_positions(self) -> np.ndarray:
        """Each node's height counted in plies, ply ``p`` centred at ``p``.

        A node on the boundary between plies ``p`` and ``p + 1`` is at
        ``p + 0.5``, and nodes inside a ply lie in between. The two outer
        faces take the position of the outermost ply, where the decaying
        morphologies are flat.

        Nodes used to take the whole number of the ply above them. That
        moved the wrinkle down by half a ply: the top ply stayed flat
        while the bottom one deformed, the crest did not reach its
        amplitude (0.17 mm for 0.2 mm in 8 plies), turning the part over
        changed the result, and with several elements per ply all of the
        change between two plies fell on one element.

        Returns
        -------
        np.ndarray
            Shape ``(n_nodes,)``, from 0 to ``n_plies - 1``.
        """
        n_layer = (self.nx + 1) * (self.ny + 1)
        k_idx = np.arange(n_layer * (self.nz + 1)) // n_layer
        return np.clip(
            k_idx / self.nz_per_ply - 0.5, 0.0, self.laminate.n_plies - 1.0
        )

    def _compute_fiber_angles(
        self, nodes: np.ndarray, ply_ids_per_node: np.ndarray
    ) -> np.ndarray:
        """Compute fiber misalignment angle at each node from wrinkle geometry.

        If no ``wrinkle_config`` is set, all angles are zero.  Otherwise, the
        angles are obtained from ``wrinkle_config.fiber_angles_at_nodes()``.

        Parameters
        ----------
        nodes : np.ndarray
            Shape ``(n_nodes, 3)`` node coordinates.
        ply_ids_per_node : np.ndarray
            Shape ``(n_nodes,)`` ply index for each node.

        Returns
        -------
        np.ndarray
            Shape ``(n_nodes,)`` fiber misalignment angle (radians).
        """
        if self.wrinkle_config is None:
            return np.zeros(nodes.shape[0], dtype=float)
        # Pass the authoritative laminate ply count -- the same value
        # given to apply_to_nodes -- so the displacement and fibre-angle
        # decay fields share an identical through-thickness basis (#146).
        return self.wrinkle_config.fiber_angles_at_nodes(
            nodes, ply_ids_per_node, self.laminate.n_plies
        )

    # =======================================================================
    # Export methods
    # =======================================================================

    def to_abaqus_inp(self, mesh: MeshData, filename: str) -> None:
        """Write the mesh in Abaqus ``.inp`` format.

        Nodes and elements use **1-based** indexing as required by Abaqus.
        Elements are grouped into element sets ``PLY_<k>`` for easy section
        assignment.  This is :func:`wrinklefe.io.export.export_abaqus_inp`
        with this mesher's laminate.

        Parameters
        ----------
        mesh : MeshData
            Generated mesh data.
        filename : str
            Output file path (should end with ``.inp``).
        """
        from wrinklefe.io.export import export_abaqus_inp

        export_abaqus_inp(mesh, self.laminate, filename)

    def to_vtk(self, mesh: MeshData, filename: str) -> None:
        """Write the mesh in VTK legacy format for ParaView visualisation.

        Writes an unstructured grid (``.vtk``) file with:

        * **Point data**: ``fiber_angle`` (radians)
        * **Cell data**: ``ply_id``, ``ply_angle`` (degrees)

        This is :func:`wrinklefe.io.export.export_vtk` with no field
        results; call that directly to add displacements and stresses.

        Parameters
        ----------
        mesh : MeshData
            Generated mesh data.
        filename : str
            Output file path (should end with ``.vtk``).
        """
        from wrinklefe.io.export import export_vtk

        export_vtk(mesh, None, filename)
