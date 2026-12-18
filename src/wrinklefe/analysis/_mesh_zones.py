"""The mesh variants and material zones a run builds.

The flat baseline mesh, the transverse (through-width) surface, and
the zones installed in a wrinkled mesh: the resin pocket at the
wrinkle, the surface resin pockets and the fibre-volume gradient.

Import from :mod:`wrinklefe.analysis`, not from this module.
"""

from __future__ import annotations

import logging

import numpy as np

from wrinklefe.analysis._common import (
    _AnalysisPart,
)
from wrinklefe.core.laminate import Laminate
from wrinklefe.core.material import MaterialLibrary, OrthotropicMaterial
from wrinklefe.core.mesh import MeshData, WrinkleMesh
from wrinklefe.core.morphology import (
    WrinkleConfiguration,
)
from wrinklefe.core.wrinkle import (
    GaussianSinusoidal,
    WrinkleProfile,
    WrinkleSurface3D,
)

# One logger for the whole package: the name predates the split, and
# log filters and tests address it.
logger = logging.getLogger("wrinklefe.analysis")


class _MeshZonesMixin(_AnalysisPart):
    """Builds the flat mesh and installs material zones in a mesh."""

    def _wrap_transverse_surface(
        self, profile: WrinkleProfile
    ) -> WrinkleSurface3D:
        """Wrap *profile* in a through-width :class:`WrinkleSurface3D` (#300).

        Resolves the transverse span and localization half-width from the
        config, defaulting ``span_y`` to the meshed ``domain_width`` and
        ``width_y`` to ``span_y / 4`` (a localized mid-width patch). Only
        called for a non-uniform ``transverse_mode``; validation has already
        rejected the analytical-only, multi-wrinkle, and CZM combinations.
        """
        cfg = self.config
        span_y = (
            cfg.transverse_span
            if cfg.transverse_span is not None
            else cfg.domain_width
        )
        width_y = (
            cfg.transverse_width
            if cfg.transverse_width is not None
            else span_y / 4.0
        )
        return WrinkleSurface3D(
            profile,
            transverse_mode=cfg.transverse_mode,
            width_y=width_y,
            span_y=span_y,
        )

    def _build_flat_mesh(self, laminate: Laminate) -> MeshData:
        """Generate a pristine (zero-amplitude) mesh matching the config.

        Shared by the retention-factor baseline and the progressive-damage
        pristine reference so both compare against the same flat laminate.
        """
        cfg = self.config
        flat_profile = GaussianSinusoidal(
            amplitude=0.0,
            wavelength=cfg.wavelength,
            width=cfg.width,
            center=cfg.domain_length / 2.0,
        )
        # Both interface indices are populated by AnalysisConfig.__post_init__.
        assert cfg.interface_1 is not None and cfg.interface_2 is not None
        flat_config = WrinkleConfiguration.from_morphology_name(
            "stack", flat_profile,
            interface1=cfg.interface_1,
            interface2=cfg.interface_2,
        )
        return WrinkleMesh(
            laminate=laminate,
            wrinkle_config=flat_config,
            Lx=cfg.domain_length,
            Ly=cfg.domain_width,
            nx=cfg.nx,
            ny=cfg.ny,
            nz_per_ply=cfg.nz_per_ply,
        ).generate()

    def _attach_resin_pocket(
        self, mesh: MeshData, laminate: Laminate
    ) -> None:
        """Tag the resin-lens elements and attach the resin material.

        Builds a :class:`~wrinklefe.core.resin_pocket.ResinPocketSpec`
        from the wrinkle geometry and the configured scale knobs, flags
        the hex elements whose centroids fall inside the lens, and stores
        the boolean mask plus the resin material on *mesh* so the
        assembler, stress-recovery and failure paths pick them up.

        The resin material defaults to the built-in ``EPOXY_S6C10``
        isotropic card when ``resin_pocket_material`` is unset.
        """
        from wrinklefe.core.resin_pocket import (
            ResinPocketSpec,
            compute_resin_blend,
            compute_resin_mask,
        )

        cfg = self.config
        # Place the pocket relative to the mesh's ACTUAL z-extent, which
        # is centred on the mid-plane (z in [-T/2, +T/2]) — not the
        # bottom-referenced [0, T].  ``wrinkle_z_position`` maps 0 -> bottom
        # surface, 0.5 -> mid-plane (where the graded morphology places the
        # wrinkle crest), 1 -> top surface.  Using ``z_frac * T`` (the old
        # form) put a mid-plane pocket at the top surface, mis-locating it
        # away from the high-angle crest entirely.
        z_lo = float(mesh.nodes[:, 2].min())
        z_hi = float(mesh.nodes[:, 2].max())
        z_center = z_lo + float(cfg.wrinkle_z_position) * (z_hi - z_lo)
        center_x = cfg.domain_length / 2.0

        spec = ResinPocketSpec.from_wrinkle(
            amplitude=cfg.amplitude,
            wavelength=cfg.wavelength,
            center_x=center_x,
            z_center=z_center,
            height_scale=cfg.resin_pocket_height_scale,
            length_scale=cfg.resin_pocket_length_scale,
        )

        resin_material = cfg.resin_pocket_material
        if resin_material is None:
            resin_material = MaterialLibrary().get("EPOXY_S6C10")
        mesh.resin_material = resin_material

        if cfg.resin_pocket_graded:
            # Graded pocket: per-element blend weight + precomputed blended
            # materials (host ply <-> resin), and the fibre angle scaled by
            # (1 - weight) downstream via ``resin_angle_scale``.
            weight = compute_resin_blend(mesh, spec)
            mesh.resin_blend = weight
            blend_mats: dict[int, OrthotropicMaterial] = {}
            for e_np in np.flatnonzero(weight > 0.0):
                e = int(e_np)
                ply_mat = laminate.plies[int(mesh.ply_ids[e])].material
                blend_mats[e] = ply_mat.blend(
                    resin_material, float(weight[e])
                )
            mesh.resin_blend_materials = blend_mats
            n_resin = int((weight > 0.0).sum())
        else:
            mesh.resin_mask = compute_resin_mask(mesh, spec)
            n_resin = int(mesh.resin_mask.sum())

        if cfg.verbose:
            import logging
            logging.getLogger(__name__).info(
                "Resin pocket (%s): %d/%d elements tagged "
                "(half_length=%.3g mm, h_center=%.3g mm, z_center=%.3g mm)",
                "graded" if cfg.resin_pocket_graded else "binary",
                n_resin, mesh.n_elements, spec.half_length,
                spec.h_center, z_center,
            )

    def _attach_surface_resin_pockets(
        self, mesh: MeshData, laminate: Laminate,
        wrinkle_config: WrinkleConfiguration,
    ) -> None:
        """Tag the surface resin pockets under the tool-flat surface(s).

        Computes the per-element surface-pocket blend weight from the
        deformed mesh (:func:`compute_surface_resin_blend`) and attaches it
        to *mesh* using the same fields the crest lens uses, so the
        assembler / stress-recovery / failure paths pick it up unchanged.

        The two pocket systems **compose**: when the crest lens has already
        written ``resin_blend`` / ``resin_blend_materials`` (or the binary
        ``resin_mask``), the surface weight is merged by per-element maximum
        and the blended materials are rebuilt from the combined weight, so
        no element is double-blended.  Both reuse ``resin_pocket_material``.
        """
        from wrinklefe.core.resin_pocket import (
            SurfacePocketSpec,
            compute_surface_resin_blend,
        )

        cfg = self.config
        spec = SurfacePocketSpec(
            side=cfg.surface_pocket_side,
            min_gap_threshold=cfg.surface_pocket_min_gap,
        )
        weight = compute_surface_resin_blend(mesh, wrinkle_config, spec)

        resin_material = cfg.resin_pocket_material
        if resin_material is None:
            resin_material = MaterialLibrary().get("EPOXY_S6C10")
        mesh.resin_material = resin_material

        if cfg.resin_pocket_graded:
            # Compose with any crest-lens weight already on the mesh, then
            # rebuild the blended materials from the combined weight so ties
            # resolve to the larger resin fraction (no double-blend).
            if mesh.resin_blend is not None:
                weight = np.maximum(mesh.resin_blend, weight)
            mesh.resin_blend = weight
            blend_mats: dict[int, OrthotropicMaterial] = {}
            for e_np in np.flatnonzero(weight > 0.0):
                e = int(e_np)
                ply_mat = laminate.plies[int(mesh.ply_ids[e])].material
                blend_mats[e] = ply_mat.blend(resin_material, float(weight[e]))
            mesh.resin_blend_materials = blend_mats
            n_surface = int((weight > 0.0).sum())
        else:
            # Binary rule for surface pockets: any transition element with a
            # gap above ``surface_pocket_min_gap`` is neat resin.  (Unlike the
            # crest lens, the excess-stretch fraction is a partial fill that
            # rarely exceeds 0.5, so a ``> 0.5`` cut would tag nothing; graded
            # is the default and recommended path.)
            surface_mask = weight > 0.0
            if mesh.resin_mask is not None:
                surface_mask = surface_mask | mesh.resin_mask
            mesh.resin_mask = surface_mask
            n_surface = int(surface_mask.sum())

        max_gap = 0.0
        if np.any(weight > 0.0):
            ez = mesh.nodes[mesh.elements][:, :, 2]
            h = ez.max(axis=1) - ez.min(axis=1)
            max_gap = float(np.max(weight * h))

        if cfg.verbose:
            import logging
            logging.getLogger(__name__).info(
                "Surface resin pockets (%s): %d/%d elements tagged "
                "(max gap %.3g mm)",
                cfg.surface_pocket_side, n_surface, mesh.n_elements, max_gap,
            )

    def _attach_vf_gradient(
        self, mesh: MeshData, laminate: Laminate
    ) -> None:
        """Install the compaction-driven local-``Vf`` materials (issue #379).

        Derives the per-element fibre volume fraction from the deformed
        element heights (``Vf_local = vf_nominal * h0 / h``; see
        :mod:`~wrinklefe.core.compaction`) and attaches one ratio-anchored
        material per occupied ``Vf`` bin.

        Channel
        -------
        The materials go on ``mesh.resin_blend_materials``, **not**
        ``mesh.element_material_override``.  That channel belongs to
        :class:`~wrinklefe.solver.progressive_damage.ProgressiveDamageSolver`,
        which degrades an element by replacing its entry there, so a card
        parked there would be replaced by the degraded one during a solve.
        ``resin_blend_materials`` sits one step lower in
        :meth:`~wrinklefe.core.mesh.MeshData.element_material` precedence,
        which is exactly right: damage still wins over compaction, and the
        assembler / stress recovery / failure evaluator already consume this
        channel with no solver change.

        ``mesh.resin_blend`` (the fibre-angle suppression weight) is left
        alone: a compacted or resin-enriched element still has fibres, and
        they still carry the wrinkle misalignment.  Where the crest resin
        lens has already blended an element, the blend is re-applied on top
        of the local-``Vf`` host so the two compose without double-counting.
        """
        from wrinklefe.core.compaction import (
            VfGradientSpec,
            build_vf_materials,
            compute_vf_field,
        )

        cfg = self.config
        assert cfg.material is not None
        spec = VfGradientSpec.for_material(
            cfg.material.name,
            fiber=cfg.vf_fiber,
            matrix=cfg.vf_matrix,
            vf_nominal=cfg.vf_nominal,
            vf_max=cfg.vf_max,
        )
        vf_field = compute_vf_field(mesh, spec)

        # One call per distinct ply material so a mixed-material laminate is
        # scaled against the right preset card.
        ply_ids = np.asarray(mesh.ply_ids)
        vf_materials: dict[int, OrthotropicMaterial] = {}
        by_material: dict[int, tuple[OrthotropicMaterial, list[int]]] = {}
        for elem in range(int(mesh.n_elements)):
            ply_material = laminate.plies[int(ply_ids[elem])].material
            entry = by_material.setdefault(id(ply_material), (ply_material, []))
            entry[1].append(elem)
        for ply_material, elems in by_material.values():
            vf_materials.update(
                build_vf_materials(
                    ply_material, vf_field, spec,
                    element_ids=np.asarray(elems, dtype=np.int64),
                )
            )

        # Compose with an already-attached crest resin lens: rebuild its
        # blend from the local-Vf host rather than discarding either.
        blend_weight = mesh.resin_blend
        existing = dict(mesh.resin_blend_materials or {})
        if blend_weight is not None and vf_materials:
            resin_material = cfg.resin_pocket_material
            if resin_material is None:
                resin_material = MaterialLibrary().get("EPOXY_S6C10")
            for elem, material in vf_materials.items():
                w = float(blend_weight[elem])
                existing[elem] = (
                    material.blend(resin_material, w) if w > 0.0 else material
                )
        else:
            existing.update(vf_materials)
        mesh.resin_blend_materials = existing

        n_sat = int(np.count_nonzero(vf_field >= spec.vf_max))
        logger.info(
            "Vf gradient (issue #379): %d/%d elements re-materialised "
            "(Vf %.3f-%.3f about nominal %.3f, %d shared materials, "
            "%d saturated at vf_max=%.3f).",
            len(vf_materials), mesh.n_elements,
            float(vf_field.min()), float(vf_field.max()), spec.vf_nominal,
            len({id(m) for m in vf_materials.values()}), n_sat, spec.vf_max,
        )
