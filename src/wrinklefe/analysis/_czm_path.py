"""The cohesive-zone (delamination) path of a run.

Which interfaces get cohesive elements, the law they use, the mesh
with those interfaces inserted, and the incremental solve.

Import from :mod:`wrinklefe.analysis`, not from this module.
"""

from __future__ import annotations

import logging

import numpy as np

from wrinklefe.analysis._common import (
    _free_thermal_strain,
    _iterative_solver_kwargs,
)
from wrinklefe.analysis._evaluation import _EvaluationMixin
from wrinklefe.analysis._results import (
    AnalysisResults,
)
from wrinklefe.core.cohesive_mesh import insert_cohesive_interface
from wrinklefe.core.laminate import Laminate
from wrinklefe.core.mesh import MeshData, WrinkleMesh
from wrinklefe.core.morphology import (
    WrinkleConfiguration,
)
from wrinklefe.elements.cohesive8 import (
    Cohesive8Element,
    CohesiveProperties,
    make_initial_state,
)
from wrinklefe.failure.delamination import build_delamination_report
from wrinklefe.solver.assembler import GlobalAssembler
from wrinklefe.solver.boundary import BoundaryCondition, BoundaryHandler
from wrinklefe.solver.czm_history import CzmDamageRecorder
from wrinklefe.solver.nonlinear import NewtonRaphsonSolver
from wrinklefe.solver.results import FieldResults
from wrinklefe.solver.static import StaticSolver

# One logger for the whole package: the name predates the split, and
# log filters and tests address it.
logger = logging.getLogger("wrinklefe.analysis")


class _CzmPathMixin(_EvaluationMixin):
    """Runs the cohesive-zone path."""

    # ------------------------------------------------------------------
    # Cohesive-zone modelling (Phase 3 wiring)
    # ------------------------------------------------------------------

    def _resolve_cohesive_interfaces(
        self, laminate: Laminate, wrinkle_config: WrinkleConfiguration,
    ) -> list[int]:
        """Resolve ``cfg.czm_interfaces`` to an explicit ply-interface list.

        Parameters
        ----------
        laminate : Laminate
            The fully built laminate; supplies the ply z-coordinates.
        wrinkle_config : WrinkleConfiguration
            Used to locate the wrinkle peaks when
            ``cfg.czm_interfaces == "near_crest"``: scalar configs pick
            the single interface nearest the (largest-amplitude)
            wrinkle; multi-wrinkle configs pick the interface nearest
            *each* wrinkle, deduplicated (issue #283).

        Returns
        -------
        list[int]
            Sorted, de-duplicated list of ply-interface indices in
            ``[0, n_plies - 2]`` (0 = bottom-most interior interface).
        """
        cfg = self.config
        n_plies = laminate.n_plies
        if isinstance(cfg.czm_interfaces, list):
            return sorted({int(i) for i in cfg.czm_interfaces})
        if cfg.czm_interfaces == "all":
            return list(range(n_plies - 1))
        if cfg.czm_interfaces == "near_crest":
            # Pick the *interior* interface closest to the wrinkle peak.
            # The wrinkle peak amplitude in the un-deformed (flat) mesh
            # lies at the wrinkle's reference centre, i.e. at the
            # nominal z of its ply-interface index, shifted in z by the
            # wrinkle's peak displacement.  For the dual-wrinkle modes
            # the two interfaces straddle the laminate midplane; for
            # single-wrinkle modes there is one wrinkle interface.
            ply_z = laminate.z_coords()  # length n_plies + 1
            # Note: interface_z[i] is the midpoint between plies i+1 and
            # i+2; we want a z value associated with the boundary
            # between plies i and i+1, i.e. ply_z[i+1].  Use that
            # directly.
            boundary_z = ply_z[1:n_plies]  # internal boundaries
            # The wrinkle's reference centre z is the boundary z of its
            # ply_interface.  Take the wrinkle with the largest amplitude
            # (most-likely-to-delaminate driver) and pick the boundary
            # closest to that wrinkle's centre.
            wrinkles = list(getattr(wrinkle_config, "wrinkles", ()))

            def _nearest_boundary(placement) -> int:
                # The wrinkle's z reference is the ply boundary above ply
                # ``ply_interface``; ``ply_interface`` is in the [0,
                # n_plies-2] range and references the boundary at
                # ply_z[ply_interface + 1].
                k = int(placement.ply_interface)
                if 1 <= k + 1 <= n_plies - 1:
                    target_z = float(ply_z[k + 1])
                else:
                    target_z = 0.0
                return int(np.argmin(np.abs(boundary_z - target_z)))

            if not wrinkles:
                # No wrinkle placements (flat mesh) — default to the
                # interior boundary nearest the midplane.
                return [int(np.argmin(np.abs(boundary_z)))]
            if cfg.wrinkles is not None:
                # Multi-wrinkle configuration (issue #283): nominate the
                # interface nearest *each* wrinkle so a delamination can
                # initiate at any crest and, where wrinkles share an
                # interface index, run along one continuous cohesive
                # surface between them (crest-to-crest link-up).
                return sorted({_nearest_boundary(w) for w in wrinkles})
            # Scalar (named-morphology) configuration: keep the legacy
            # single-interface choice — the wrinkle with the largest
            # amplitude is the most-likely-to-delaminate driver.
            w_best = max(
                wrinkles,
                key=lambda w: abs(getattr(w.profile, "amplitude", 0.0)),
            )
            return [_nearest_boundary(w_best)]
        # Validation in ``__post_init__`` already constrains the values
        # this method sees; the catch-all keeps mypy happy.
        raise ValueError(
            f"Unrecognised czm_interfaces value: {cfg.czm_interfaces!r}"
        )

    def _build_cohesive_properties(
        self, laminate: Laminate,
    ) -> CohesiveProperties:
        """Build ``CohesiveProperties`` from config-or-material defaults.

        Falls back to ply-0's material when a CZM strength / toughness
        is not explicitly set on the config.  Raises ``ValueError`` when
        the laminate's first ply lacks ``GIc`` / ``GIIc`` and the user
        did not override them on the config.
        """
        cfg = self.config
        # Reference material: ply 0 (simpler than per-interface lookup,
        # matches the v1 spec).
        mat = laminate.plies[0].material

        def _coalesce(cfg_val: float | None, mat_val) -> float:
            if cfg_val is not None:
                return float(cfg_val)
            if mat_val is None:
                raise ValueError(
                    "Cohesive zone modelling requires GIc, GIIc, "
                    "sigma_max and tau_max either as explicit "
                    "AnalysisConfig.czm_* overrides or as material "
                    "defaults.  Material "
                    f"{mat.name!r} (ply 0) is missing one of them."
                )
            return float(mat_val)

        return CohesiveProperties(
            K=float(cfg.czm_penalty),
            sigma_max=_coalesce(cfg.czm_sigma_max, mat.sigma_max),
            tau_max=_coalesce(cfg.czm_tau_max, mat.tau_max),
            GIc=_coalesce(cfg.czm_GIc, mat.GIc),
            GIIc=_coalesce(cfg.czm_GIIc, mat.GIIc),
            eta_BK=float(cfg.czm_BK_eta),
            beta=1.0,
        )

    def _build_mesh_with_cohesive_interfaces(
        self,
        laminate: Laminate,
        wrinkle_config: WrinkleConfiguration,
        iface_indices: list[int],
        cohesive_props: CohesiveProperties,
    ) -> tuple[MeshData, list[tuple[int, Cohesive8Element]], dict[int, range]]:
        """Build a wrinkled mesh with cohesive elements inserted.

        The flat (un-deformed) mesh is built first so that ply-interface
        nodes lie on exact z-planes; cohesive elements are inserted on
        those flat planes; finally the wrinkle displacement field is
        applied to **all** nodes (including the duplicated interface
        nodes), so the cohesive layer sits at a curved surface in the
        deformed configuration.  This keeps the
        :func:`insert_cohesive_interface` topology check valid (which
        requires axis-aligned interface planes in the reference
        configuration) while letting the rest of the pipeline see the
        normal wrinkled geometry.

        Returns
        -------
        mesh : MeshData
            Final wrinkled mesh with duplicated interface nodes.
        cohesive_elements : list[tuple[int, Cohesive8Element]]
            Entries suitable for :class:`GlobalAssembler`.  The integer
            key is the *global* cohesive-element id, unique across
            interfaces.  Element ``node_coords`` are refreshed against
            the wrinkled ``mesh.nodes`` so the assembler's exact-equality
            check passes.
        elem_ranges : dict[int, range]
            Map from ply-interface index to the contiguous range of
            global cohesive-element ids belonging to that interface,
            used downstream for per-interface aggregation.
        """
        cfg = self.config

        # --- Step 1: flat mesh, no wrinkle deformation ---------------
        flat_mesh_gen = WrinkleMesh(
            laminate=laminate,
            wrinkle_config=None,
            Lx=cfg.domain_length,
            Ly=cfg.domain_width,
            nx=cfg.nx,
            ny=cfg.ny,
            nz_per_ply=cfg.nz_per_ply,
        )
        mesh = flat_mesh_gen.generate()

        # --- Step 2: insert cohesive layers at requested z-planes ----
        ply_z = laminate.z_coords()  # length n_plies + 1
        # ply-interface index ``i`` corresponds to the boundary between
        # plies ``i`` and ``i + 1`` => z = ply_z[i + 1].
        elem_ranges: dict[int, range] = {}
        cohesive_elements: list[tuple[int, Cohesive8Element]] = []
        next_global_id = 0
        for iface_idx in iface_indices:
            z_iface = float(ply_z[iface_idx + 1])
            mesh, coh_elems = insert_cohesive_interface(
                mesh, z_iface, cohesive_props,
            )
            start = next_global_id
            for c_elem in coh_elems:
                # Reassign elem_id to be unique across interfaces.
                c_elem.elem_id = next_global_id
                cohesive_elements.append((next_global_id, c_elem))
                next_global_id += 1
            elem_ranges[iface_idx] = range(start, next_global_id)

        # --- Step 3: apply wrinkle deformation to the expanded mesh -
        # Rebuild the node_ply_ids array for the new (duplicated) node
        # set.  WrinkleMesh._node_to_element_ply assigns ply ids by the
        # z-layer index; for duplicated nodes the natural choice is to
        # carry the original ply id of the node they were duplicated
        # from.  The cleanest way to derive this without re-deriving
        # internal mesh state is to assign each node by the z-value of
        # its original (flat) coordinate, falling back to the original
        # ply id for nodes that exactly straddle a boundary.
        node_ply_ids = self._derive_node_ply_ids(mesh, laminate)
        deformed_nodes = wrinkle_config.apply_to_nodes(
            mesh.nodes, node_ply_ids, laminate.n_plies,
        )
        fiber_angles = wrinkle_config.fiber_angles_at_nodes(
            mesh.nodes, node_ply_ids, n_plies=laminate.n_plies,
        )
        mesh = MeshData(
            nodes=deformed_nodes,
            elements=mesh.elements,
            ply_ids=mesh.ply_ids,
            fiber_angles=fiber_angles,
            ply_angles=mesh.ply_angles,
            nx=mesh.nx,
            ny=mesh.ny,
            nz=mesh.nz,
            laminate=laminate,
        )

        # --- Step 4: refresh cohesive node_coords against the deformed
        # node array so the GlobalAssembler equality check passes -----
        refreshed: list[tuple[int, Cohesive8Element]] = []
        for gid, c_elem in cohesive_elements:
            new_coords = mesh.nodes[c_elem.node_ids]
            new_elem = Cohesive8Element(
                node_coords=new_coords,
                properties=c_elem.properties,
                node_ids=c_elem.node_ids,
                elem_id=c_elem.elem_id,
            )
            refreshed.append((gid, new_elem))
        return mesh, refreshed, elem_ranges

    @staticmethod
    def _derive_node_ply_ids(mesh: MeshData, laminate: Laminate) -> np.ndarray:
        """Assign a ply id to every mesh node from its z-coordinate.

        Used after :func:`insert_cohesive_interface` has duplicated
        interface nodes: those duplicates need the *same* ply id as the
        originals so the wrinkle through-thickness decay treats them as
        belonging to the same ply.  A node sitting exactly on a ply
        boundary z is assigned to the ply *below* (lower index); the
        wrinkle decay field is continuous across boundaries so this
        choice has no physical consequence.
        """
        ply_z = laminate.z_coords()  # n_plies + 1
        z = mesh.nodes[:, 2]
        # ``np.searchsorted(side='right') - 1`` puts a node sitting
        # exactly on a boundary into the ply below the boundary.
        ids = np.searchsorted(ply_z, z, side="right") - 1
        ids = np.clip(ids, 0, laminate.n_plies - 1)
        return ids.astype(np.intp)

    @staticmethod
    def _carry_material_zones(src: MeshData, dst: MeshData) -> None:
        """Copy the per-element resin-zone tags of *src* onto *dst*.

        *dst* is the cohesive-enriched rebuild of *src* (same structured
        hex grid, same element numbering, extra duplicated interface
        nodes), so the crest-lens and tool-flat surface-pocket tags --
        ``resin_mask`` / ``resin_blend`` / ``resin_blend_materials`` and
        their ``resin_material`` -- apply index for index. Raises when the
        element counts or ply ids disagree, which would mean the two
        meshes are not the same grid.
        """
        if src.n_elements != dst.n_elements or not np.array_equal(
            src.ply_ids, dst.ply_ids
        ):
            raise ValueError(
                "Cannot carry resin-zone tags onto the cohesive mesh: the "
                "hex element grids differ "
                f"({src.n_elements} vs {dst.n_elements} elements)."
            )
        dst.resin_material = src.resin_material
        dst.resin_mask = (
            None if src.resin_mask is None else np.array(src.resin_mask)
        )
        dst.resin_blend = (
            None if src.resin_blend is None else np.array(src.resin_blend)
        )
        dst.resin_blend_materials = (
            None if src.resin_blend_materials is None
            else dict(src.resin_blend_materials)
        )

    @staticmethod
    def _express_at_full_load(results: AnalysisResults) -> None:
        """State the first-ply load factors relative to the applied strain.

        The stresses are those of the last converged increment. When the
        run stopped at a fraction of the load, the factor on those stresses
        is not the factor on the applied strain: a run stopped at 0.2
        reported 1.07 where the coupon fails at 0.21. A run in which no
        increment converged has no stresses to report on.
        """
        curve = results.czm_load_displacement
        fraction = (
            float(curve[-1][0]) if curve is not None and len(curve) else 0.0
        ) if results.czm_converged is False else 1.0
        results.czm_load_fraction = fraction
        report = results.fe_failure_report
        if fraction == 1.0 or report is None:
            return
        if fraction <= 0.0:
            results.fe_failure_report = None
            return
        for entries in (report.fpf, report.max_index):
            for data in entries.values():
                data["load_factor"] *= fraction
        for name in report.ply_reserve_factors:
            report.ply_reserve_factors[name] = (
                report.ply_reserve_factors[name] * fraction
            )

    def _run_czm_path(
        self,
        results: AnalysisResults,
        laminate: Laminate,
        flat_mesh: MeshData,
        wrinkle_config: WrinkleConfiguration,
    ) -> None:
        """End-to-end CZM solve: insert interfaces, run Newton, populate results.

        The ``flat_mesh`` argument is the wrinkled hex8 mesh that the
        linear path would use; we rebuild a *different* mesh here that
        also carries cohesive layers (see
        :meth:`_build_mesh_with_cohesive_interfaces`) and use that for
        the solve.  The mesh passed in is otherwise unused — it is the
        sentinel value that the linear-path callers (``_evaluate_failure``,
        ``_compute_retention_factors``) consume; we overwrite
        ``results.mesh`` with our enriched mesh below.
        """
        cfg = self.config

        iface_indices = self._resolve_cohesive_interfaces(
            laminate, wrinkle_config,
        )
        results.czm_interfaces_used = list(iface_indices)

        cohesive_props = self._build_cohesive_properties(laminate)
        mesh, cohesive_elements, elem_ranges = (
            self._build_mesh_with_cohesive_interfaces(
                laminate, wrinkle_config, iface_indices, cohesive_props,
            )
        )
        # The cohesive mesh is rebuilt from scratch, so the material zones
        # the linear path tagged on ``flat_mesh`` (crest resin lens,
        # tool-flat surface pockets) must be carried over or the CZM solve
        # would silently run without them (issue #453). Both meshes are the
        # same structured hex grid -- inserting cohesive layers duplicates
        # nodes but never renumbers hex elements -- so the per-element tags
        # transfer index for index.
        self._carry_material_zones(flat_mesh, mesh)
        results.mesh = mesh
        if mesh.fiber_angles.size > 0:
            results.mesh_max_angle_rad = float(np.max(np.abs(mesh.fiber_angles)))

        # Boundary conditions: ``compression_bcs`` is sign-agnostic (the
        # sign of ``applied_strain`` selects compression vs tension), so
        # we use it for both loading modes here, matching the linear
        # path.
        bcs = BoundaryHandler.compression_bcs(
            mesh, applied_strain=cfg.applied_strain
        )
        # With a thermal load the coupon has cooled freely before the
        # ramp starts (issue #505): its loaded end sits at the free
        # thermal displacement throughout, and the mechanical strain
        # ramps on top of that.
        free_thermal = _free_thermal_strain(cfg, laminate)
        constant_bcs = [
            BoundaryCondition(
                bc_type="displacement", face="x_max", dofs=[0],
                value=free_thermal * mesh.domain_size[0],
            )
        ] if free_thermal != 0.0 else []
        bc_handler = BoundaryHandler(mesh)
        assembler = GlobalAssembler(
            mesh, laminate, cohesive_elements=cohesive_elements,
            delta_T=cfg.delta_T,
        )

        # Per-increment damage record (issue #453): cheap next to a Newton
        # iteration, observational only, so it is always taken.
        _lx, ly, lz = mesh.domain_size
        recorder = CzmDamageRecorder(
            assembler,
            applied_strain=float(cfg.applied_strain),
            reaction_dofs=3 * mesh.nodes_on_face("x_max"),
            area=ly * lz,
            n_increments=int(cfg.czm_n_load_increments),
        )
        solver = NewtonRaphsonSolver(
            assembler=assembler,
            bc_handler=bc_handler,
            boundary_conditions=bcs,
            n_increments=int(cfg.czm_n_load_increments),
            tol_residual=float(cfg.czm_newton_tol),
            increment_callback=recorder,
            constant_boundary_conditions=constant_bcs,
        )
        outcome = solver.solve(verbose=cfg.verbose)
        results.czm_damage_history = recorder.finish(
            completed=bool(outcome.get("converged", False))
            and not outcome.get("stopped_early", False)
        )
        _onset = results.czm_damage_history.initiation()
        if _onset is not None and _onset.at_loaded_end:
            # With cohesive layers near the outer plies (e.g.
            # czm_interfaces="all") a mild wrinkle can initiate first where
            # a loaded end meets the free edge: a boundary-condition
            # artefact (issue #465). Say so, with the gauge-section onset.
            _gauge = results.czm_damage_history.gauge_initiation()
            logger.warning(
                "CZM damage onset (%.1f MPa) is at a loaded end of the model, "
                "set by the end boundary condition rather than the wrinkle; "
                "the gauge-section onset is %s.",
                _onset.nominal_stress,
                f"{_gauge.nominal_stress:.1f} MPa" if _gauge is not None
                else "not available",
            )

        results.czm_converged = bool(outcome.get("converged", False))
        results.czm_failure_diagnostics = outcome.get("failure_diagnostics")
        results.czm_failure_hint = outcome.get("failure_hint")
        results.czm_load_displacement = outcome.get(
            "load_displacement", None,
        )

        # ----- Bulk hex8 stress / strain recovery from the final Newton u -----
        # The CZM path now populates ``field_results`` so users can run
        # ply-level failure criteria (LaRC05, Hashin, ...) on the bulk
        # material alongside the interface delamination output.  We reuse
        # StaticSolver's stress-recovery machinery: instantiate it on the
        # CZM-enriched mesh (without cohesive_elements registered, so the
        # assemble_stiffness guard does not fire) and call
        # recover_element_results on the converged displacement.
        u_final = outcome["displacement"]
        recovery_solver = StaticSolver(
            mesh, laminate, delta_T=self.config.delta_T,
            **_iterative_solver_kwargs(self.config)
        )
        stress_g, stress_l, strain_g, strain_l = (
            recovery_solver.recover_element_results(u_final, verbose=False)
        )
        results.field_results = FieldResults(
            displacement=u_final.reshape(-1, 3),
            stress_global=stress_g,
            stress_local=stress_l,
            strain_global=strain_g,
            strain_local=strain_l,
            mesh=mesh,
            laminate=laminate,
        )
        self._evaluate_failure(results, laminate, results.field_results, mesh)
        self._express_at_full_load(results)

        # ----- Extract per-Gauss-point CZM state -----
        n_iface = len(cohesive_elements)
        if n_iface == 0:
            results.czm_damage = np.empty((0, 0))
            results.czm_separation = np.empty((0, 0, 3))
            results.czm_traction = np.empty((0, 0, 3))
            results.czm_energy_dissipated = 0.0
            results.czm_energy_per_interface = {}
            results.czm_crack_length_per_interface = {}
            results.czm_element_centroids = np.empty((0, 2))
            results.czm_delamination_report = build_delamination_report({})
            return

        n_gp = cohesive_elements[0][1].n_gp
        damage = np.zeros((n_iface, n_gp), dtype=float)
        separation = np.zeros((n_iface, n_gp, 3), dtype=float)
        traction = np.zeros((n_iface, n_gp, 3), dtype=float)

        # In-plane (x, y) centroid of each interface element in the
        # reference configuration; consumed by the viz layer to colour
        # damage on the interface plane without touching the assembler.
        centroids_xy = np.zeros((n_iface, 2), dtype=float)
        for row, (_gid, c_elem) in enumerate(cohesive_elements):
            bottom_xy = c_elem.node_coords[:4, :2]
            centroids_xy[row] = bottom_xy.mean(axis=0)
        results.czm_element_centroids = centroids_xy

        u = outcome["displacement"]
        # Iterate in the same order as `cohesive_elements` was built.
        for row, (gid, c_elem) in enumerate(cohesive_elements):
            # Damage from the assembler-committed state.  Fall back to
            # virgin Gauss-point states (d = 0) for elements the
            # assembler never committed; ``_law_local`` requires a real
            # ``CohesiveState`` (a ``None`` entry would crash it).
            state = assembler.cohesive_state.get(
                gid, make_initial_state(c_elem.n_gp)
            )
            for g in range(c_elem.n_gp):
                damage[row, g] = float(state[g].d)

            # Recompute the local separation and traction at each GP
            # from the final displacement.  ``tangent_and_force`` returns
            # the assembled force / tangent but does not expose
            # per-GP values; we recompute the kinematic / constitutive
            # pieces directly here.
            dofs = GlobalAssembler._cohesive_dof_indices(c_elem)
            u_e = u[dofs]
            for g in range(c_elem.n_gp):
                B = c_elem._B_jump(g)
                R = c_elem._R_gp[g]
                delta_global = B @ u_e
                delta_local = R @ delta_global
                separation[row, g] = delta_local
                # Traction via the committed-state law evaluation.
                T_local, _D_local, _new = c_elem._law_local(
                    delta_local, state[g],
                )
                traction[row, g] = T_local

        results.czm_damage = damage
        results.czm_separation = separation
        results.czm_traction = traction

        # ----- Per-interface energy + crack length -----
        # Per-element dissipated energy (approximate):
        # E_e ≈ 0.5 * sigma_max * delta_f * area_e * d_avg, where
        # delta_f is mode-dependent.  We use the simpler bound
        # GIc * area * d_avg which is accurate for mode-I-dominated
        # failure and gives the right total in the fully-failed limit.
        energy_per_iface: dict[int, float] = {}
        crack_len_per_iface: dict[int, float] = {}
        damage_per_iface: dict[int, np.ndarray] = {}

        # Mesh width in y for crack-length estimation.  Use the bounding
        # box of the *original* (flat) coordinates which the cohesive
        # element retains internally; falls back to the deformed mesh.
        y_min = float(mesh.nodes[:, 1].min())
        y_max = float(mesh.nodes[:, 1].max())
        Ly = max(y_max - y_min, 1e-12)

        for iface_idx, gid_range in elem_ranges.items():
            rows = list(range(gid_range.start, gid_range.stop))
            d_iface = damage[rows]
            damage_per_iface[iface_idx] = d_iface

            # Energy: sum per element of GIc * area * d_mean (mode-I
            # bound).  Mode-mixity refines this in principle but the
            # mode-I approximation suffices for the v1 reporter.
            e_iface = 0.0
            crack_area = 0.0
            for row, gid in enumerate(rows):
                _, c_elem = cohesive_elements[gid]
                area_e = c_elem.area
                d_avg = float(d_iface[row].mean())
                e_iface += cohesive_props.GIc * area_e * d_avg
                if d_iface[row].max() > 0.99:
                    crack_area += area_e
            energy_per_iface[iface_idx] = float(e_iface)
            crack_len_per_iface[iface_idx] = float(crack_area / Ly)

        results.czm_energy_per_interface = energy_per_iface
        results.czm_crack_length_per_interface = crack_len_per_iface
        results.czm_energy_dissipated = float(sum(energy_per_iface.values()))
        results.czm_delamination_report = build_delamination_report(
            damage_per_iface,
            energy_per_interface=energy_per_iface,
            crack_length_per_interface=crack_len_per_iface,
        )
