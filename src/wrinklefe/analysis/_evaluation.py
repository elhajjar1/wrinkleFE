"""What a run computes from a solved field.

Failure evaluation on the FE field and by lamination theory, the
first-ply load factors, the strength retention against the flat
baseline, and the modulus retention.

Import from :mod:`wrinklefe.analysis`, not from this module.
"""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from typing import Any

import numpy as np

from wrinklefe.analysis._common import (
    _free_thermal_strain,
    _iterative_solver_kwargs,
    _mechanical_bcs,
    _reaction_solve_duplicates_mechanical,
)
from wrinklefe.analysis._fe_report import (
    _NUMERICAL_ERRORS,
    _fe_failure_report,
)
from wrinklefe.analysis._mesh_zones import _MeshZonesMixin
from wrinklefe.analysis._results import (
    AnalysisResults,
)
from wrinklefe.core.laminate import Laminate, LoadState
from wrinklefe.core.mesh import MeshData
from wrinklefe.failure.evaluator import FailureEvaluator, LaminateFailureReport
from wrinklefe.failure.larc05 import UNCONSTRAINED, with_resin
from wrinklefe.solver.boundary import BoundaryHandler
from wrinklefe.solver.results import FieldResults
from wrinklefe.solver.static import StaticSolver

# One logger for the whole package: the name predates the split, and
# log filters and tests address it.
logger = logging.getLogger("wrinklefe.analysis")


#: A pristine max FI below this fraction of the wrinkled one means the
#: baseline cannot fail at all, so ``pristine / wrinkled`` is an
#: undefined ratio rather than a small retention.  Measured: an all-0 deg
#: UD laminate under LaRC05 gives ~1e-10 against a wrinkled ~0.68, i.e.
#: ~2e-10 -- eight orders of magnitude below this cut, so the test is not
#: sensitive to where exactly it sits.
_RETENTION_DEGENERATE_RATIO = 1.0e-6


class _EvaluationMixin(_MeshZonesMixin):
    """Evaluates failure, load factors and retention for a solved run."""

    def _evaluate_failure(
        self,
        results: AnalysisResults,
        laminate: Laminate,
        field_results: FieldResults,
        mesh: MeshData,
        *,
        bonded_mesh: MeshData | None = None,
    ) -> None:
        """Evaluate failure criteria on the FE stress field.

        The cure stress, held fixed in the load factors, is solved for on
        *mesh*, or on *bonded_mesh*: the same elements without cohesive
        interfaces, which the cooled, unloaded coupon has not opened.
        """
        evaluator, materials, eval_ply_ids, contexts = (
            self._failure_eval_inputs(laminate, mesh)
        )

        # Field-level evaluation
        fi_fields, mode_fields = evaluator.evaluate_field(
            field_results.stress_local,
            materials,
            eval_ply_ids,
            contexts=contexts,
        )
        results.failure_indices = fi_fields
        results.failure_modes = mode_fields
        results.fe_failure_report = _fe_failure_report(
            evaluator, field_results.stress_local, materials, eval_ply_ids,
            mesh.ply_ids, laminate.n_plies, fi_fields, mode_fields,
            contexts,
            mesh.gauge_elements(
                side_edges=self.config.load_state is not None),
            self._residual_stress(bonded_mesh or mesh, laminate),
        )

        # Laminate-level (CLT) evaluation of the pristine laminate at the
        # applied load
        self._evaluate_clt_failure(results, laminate)

    def _failure_eval_inputs(
        self,
        laminate: Laminate,
        mesh: MeshData,
    ) -> tuple[FailureEvaluator, list, np.ndarray, list[dict]]:
        """Resolve the per-element inputs the failure criteria need.

        Returns ``(evaluator, materials, eval_ply_ids, contexts)``, with
        one context per material: the thickness and position of the ply
        (:meth:`~wrinklefe.core.laminate.Laminate.in_situ_contexts`), with
        the share of pocket resin in an element that has some, or
        :data:`~wrinklefe.failure.larc05.UNCONSTRAINED` for neat resin.
        Shared by :meth:`_evaluate_failure` and the proportional
        load-factor search (issue #275) so both evaluate the field
        through exactly the same material routing and misalignment
        scaling — a second copy of this resolution is how the two would
        drift apart.
        """
        evaluator = FailureEvaluator.default_criteria()

        # Build material list for each ply
        materials = [ply.material for ply in laminate.plies]
        contexts = laminate.in_situ_contexts()

        # No per-element misalignment is passed to LaRC05. The FE local
        # stress is already in the wrinkled fibre frame (the static solver
        # rotates it by the same, resin-scaled, wrinkle angle), so the
        # wrinkle reaches the kinking check as tau_13 and its kink-plane
        # search finds it. Passing the angle again rotated already-rotated
        # stresses a second time, in the wrong (in-plane) plane.

        # Resin-pocket zone (Li et al. 2024/2025): route lens elements to
        # their pocket material (graded blend, or the binary resin card)
        # so failure is evaluated at the locally-softened strengths. (The
        # resin retention of the fibre angle is already in the local
        # stress frame, applied by the static solver.)
        eval_ply_ids = np.asarray(mesh.ply_ids)
        if mesh.resin_blend_materials:
            # Graded pocket: each blended element gets its own material.
            extra = list(mesh.resin_blend_materials.items())
            base = len(materials)
            mat_index = {e: base + i for i, (e, _m) in enumerate(extra)}
            materials = [*materials, *(m for _e, m in extra)]
            contexts = [*contexts, *(
                with_resin(
                    contexts[int(mesh.ply_ids[e])], mesh.resin_fraction(e))
                for e, _m in extra
            )]
            eval_ply_ids = eval_ply_ids.copy()
            for e, idx in mat_index.items():
                eval_ply_ids[e] = idx
        elif mesh.resin_mask is not None and mesh.resin_material is not None:
            resin_idx = len(materials)
            materials = [*materials, mesh.resin_material]
            contexts = [*contexts, UNCONSTRAINED]
            eval_ply_ids = np.where(
                mesh.resin_mask, resin_idx, mesh.ply_ids
            )

        return evaluator, materials, eval_ply_ids, contexts

    def _clt_load_state(self, laminate: Laminate) -> LoadState:
        """The applied load as a CLT :class:`LoadState`.

        The mechanical part is the load the config asks for:

        - With ``AnalysisConfig.load_state`` set (issue #275), that state.
        - Otherwise the uniaxial resultant that strains the laminate's
          mid-plane by ``applied_strain``:
          ``Nx = applied_strain / a11``, with ``a11`` the first entry of
          the inverse ABD matrix.  For a symmetric laminate this is
          ``Ex * thickness * applied_strain``.

        It used to be a nominal ``Nx = applied_strain * 1000`` N/mm, which
        for a typical laminate is a few tenths of a percent of the applied
        load, so the report's indices and load factors did not refer to
        the applied strain.

        The environmental part carries ``AnalysisConfig.delta_T``
        (issue #273), so the cure residual stresses superpose on the
        mechanical ones.  ``delta_T`` is the temperature change *from* the
        stress-free (cure) state, so a cool-down is negative.

        Parameters
        ----------
        laminate : Laminate
            The laminate whose compliance converts the strain to a load.

        Returns
        -------
        LoadState
            Load state for the laminate-level (CLT) failure evaluation.
        """
        cfg = self.config
        if cfg.load_state is not None:
            return replace(cfg.load_state, delta_T=cfg.delta_T)
        compliance = float(laminate.abd_inverse()[0, 0])
        return LoadState(
            Nx=cfg.applied_strain / compliance,
            delta_T=cfg.delta_T,
        )

    def _evaluate_clt_failure(
        self,
        results: AnalysisResults,
        laminate: Laminate,
    ) -> None:
        """Run the laminate-level (CLT) failure evaluation into *results*.

        This is first-ply failure of the **flat (pristine) laminate** at
        the applied load, by classical lamination theory.  It does not
        include the wrinkle: the wrinkle's effect is in the knockdowns and
        the FE field results.

        Shared by the FE path (alongside the field-level evaluation) and
        the analytical path (when a thermal load is present), so both
        consume the same :meth:`_clt_load_state`.
        """
        evaluator = FailureEvaluator.default_criteria()
        try:
            load = self._clt_load_state(laminate)
            report = evaluator.evaluate_laminate(laminate, load)
            results.failure_report = report
        except _NUMERICAL_ERRORS:
            # A laminate the theory cannot solve (a singular ABD matrix,
            # say) leaves the run without this report. A programming
            # error is not caught: it used to be, and the report then
            # vanished without a trace.
            logger.warning(
                "Laminate-level (CLT) failure evaluation failed; "
                "failure_report is left as None",
                exc_info=True,
            )

    @staticmethod
    def _compute_load_factors(results: AnalysisResults) -> None:
        """Proportional load factors for the wrinkled coupon and baseline.

        The first-ply load factors of the two reports, over all criteria.
        They used to be searched for separately, from the most loaded
        integration point instead of the element mean, so one run gave two
        factors for the same thing, up to a third apart.
        """
        def smallest(report: LaminateFailureReport | None) -> float | None:
            factors = [
                float(entry["load_factor"])
                for entry in (report.fpf.values() if report else ())
            ]
            finite = [f for f in factors if math.isfinite(f)]
            return min(finite) if finite else None

        results.load_state_factor = smallest(results.fe_failure_report)
        results.load_state_factor_pristine = smallest(
            results.fe_failure_report_pristine)
        if (
            results.load_state_factor is not None
            and results.load_state_factor_pristine
        ):
            results.load_state_factor_knockdown = (
                results.load_state_factor / results.load_state_factor_pristine
            )

    def _residual_stress(
        self, mesh: MeshData, laminate: Laminate
    ) -> np.ndarray | None:
        """Local cure stress of *mesh* with the load removed, or ``None``.

        The same constraints as the loaded solve, without its tractions or
        with its loaded end where the cooled, unloaded coupon would put it.
        ``None`` when the configuration has no ``delta_T``.
        """
        cfg = self.config
        if cfg.delta_T == 0.0:
            return None
        supports = [
            bc for bc in _mechanical_bcs(cfg, mesh, laminate)
            if bc.bc_type not in ("force", "pressure")
        ] if cfg.load_state is not None else BoundaryHandler.compression_bcs(
            mesh,
            applied_strain=_free_thermal_strain(cfg, laminate),
        )
        solver = StaticSolver(
            mesh, laminate, delta_T=cfg.delta_T,
            **_iterative_solver_kwargs(cfg)
        )
        return solver.solve(supports, solver=cfg.solver).stress_local

    def _compute_elastic_modulus_retention(
        self,
        results: AnalysisResults,
        laminate: Laminate,
        wrinkled_mesh: MeshData,
    ) -> None:
        """Fill both modulus retentions from two linear solves.

        For the runs whose own solution is not that of the uniaxially
        strained, bonded coupon at constant temperature: a cohesive-zone
        run (*wrinkled_mesh* is then the mesh before the cohesive layers go
        in), a general load state or a thermal load. The mean fibre stress
        of those is not proportional to the stiffness.
        """
        cfg = self.config
        if cfg.applied_strain == 0.0:
            return

        def respond(mesh: MeshData) -> tuple[FieldResults, float | None]:
            solver = StaticSolver(
                mesh, laminate, delta_T=0.0, **_iterative_solver_kwargs(cfg)
            )
            field = solver.solve(
                BoundaryHandler.compression_bcs(
                    mesh, applied_strain=cfg.applied_strain),
                solver=cfg.solver, keep_stiffness=True,
            )
            return field, self._reaction_modulus(
                mesh, laminate, cfg.applied_strain, K=solver._K, field=field)

        try:
            wrinkled, modulus = respond(wrinkled_mesh)
            flat, modulus_flat = respond(self._build_flat_mesh(laminate))
            mean, mean_flat = (
                float(f.stress_local[:, :, 0].mean()) for f in (wrinkled, flat)
            )
            if modulus is None or not modulus_flat or not mean_flat:
                raise ValueError("no finite modulus")
            results.modulus_retention = abs(mean / mean_flat)
            results.modulus_retention_global = abs(modulus / modulus_flat)
        except _NUMERICAL_ERRORS:
            logger.warning(
                "Modulus-retention computation failed; both retentions "
                "keep the 1.0 fallback and are flagged as failed",
                exc_info=True,
            )
            results.modulus_retention_failed = True
            results.modulus_retention_global_failed = True

    def _compute_retention_factors(
        self,
        results: AnalysisResults,
        laminate: Laminate,
        *,
        mechanical_K: Any = None,
        mechanical_field: FieldResults | None = None,
    ) -> None:
        """Compute retention factors by running a pristine (no-wrinkle) baseline.

        Retention = wrinkled first-ply load factor / pristine first-ply
        load factor, per criterion, capped at 1.

        Each load factor is the factor on the applied load at which the
        first ply fails (:func:`_fe_failure_report`), so their ratio is
        the ratio of the two laminates' first-ply failure loads.  It does
        not depend on the applied strain.  The ratio of the two maximum
        failure indices, which this used to be, does: an index such as
        LaRC05 fibre kinking is not linear in the load (issue #503).

        A retention of 1.0 means no knockdown; 0.5 means the wrinkled
        laminate's first ply fails at half the load the pristine one's
        does.  Both are read in the gauge section, clear of the loaded
        ends (:meth:`~wrinklefe.core.mesh.MeshData.gauge_elements`).
        Under displacement control that is a ratio of failure *strains*;
        the ratio of failure stresses is this times the modulus retention.

        Parameters
        ----------
        mechanical_K, mechanical_field : optional
            The stiffness and field of the already-solved *wrinkled*
            mechanical problem. Passed only when
            :func:`_reaction_solve_duplicates_mechanical` holds, in which
            case the global modulus is read off them instead of solving
            the identical problem a second time. Both ``None`` restores
            the independent solve.
        """
        cfg = self.config
        # interface_1 / interface_2 are filled in __post_init__.
        assert cfg.interface_1 is not None and cfg.interface_2 is not None

        if results.failure_indices is None:
            return

        # Build a flat (no wrinkle) mesh with same dimensions
        flat_mesh = self._build_flat_mesh(laminate)

        # Solve with same BCs
        # Same thermal state AND the same mechanical load state as the
        # wrinkled run, so the retention factor compares like with like
        # (issues #273 Stage 2 and #275).
        flat_solver = StaticSolver(
            flat_mesh, laminate, delta_T=cfg.delta_T,
            **_iterative_solver_kwargs(cfg)
        )
        flat_bcs = _mechanical_bcs(cfg, flat_mesh, laminate)
        reuse = _reaction_solve_duplicates_mechanical(cfg)
        flat_field = flat_solver.solve(
            flat_bcs, solver=cfg.solver, verbose=False, keep_stiffness=reuse,
        )

        # Evaluate failure on flat mesh (no fiber misalignment)
        evaluator = FailureEvaluator.default_criteria()
        materials = [ply.material for ply in laminate.plies]

        flat_fi_fields, flat_mode_fields = evaluator.evaluate_field(
            flat_field.stress_local,
            materials,
            flat_mesh.ply_ids,
            contexts=laminate.in_situ_contexts(),
        )
        results.fe_failure_report_pristine = _fe_failure_report(
            evaluator, flat_field.stress_local, materials, flat_mesh.ply_ids,
            flat_mesh.ply_ids, laminate.n_plies,
            flat_fi_fields, flat_mode_fields, laminate.in_situ_contexts(),
            flat_mesh.gauge_elements(side_edges=cfg.load_state is not None),
            self._residual_stress(flat_mesh, laminate),
        )

        # Proportional load factors under a general load state (#275).
        if cfg.load_state is not None and results.field_results is not None:
            self._compute_load_factors(results)

        # Compute retention for each criterion
        retention = {}
        baseline = {}
        degenerate = {}
        wrinkled_factor = {}

        # _evaluate_failure fills both together with failure_indices.
        assert results.fe_failure_report is not None
        wrinkled_fpf = results.fe_failure_report.fpf
        pristine_fpf = results.fe_failure_report_pristine.fpf

        for crit_name in results.failure_indices:
            # Pristine max FI at the applied load, reported as the baseline
            fi_p = flat_fi_fields[crit_name][flat_mesh.gauge_elements(
                side_edges=cfg.load_state is not None)]
            fi_p_mean = fi_p.mean(axis=-1)  # avg over Gauss pts
            finite_p = fi_p_mean[np.isfinite(fi_p_mean)]
            baseline[crit_name] = (
                float(finite_p.max()) if finite_p.size > 0 else 0.0
            )

            # Factor on the applied load at which each laminate's first
            # ply fails; ``inf`` for a laminate that cannot fail.
            lf_w = float(wrinkled_fpf[crit_name]["load_factor"])
            lf_p = float(pristine_fpf[crit_name]["load_factor"])
            wrinkled_factor[crit_name] = lf_w

            if not math.isfinite(lf_w):
                # The wrinkled laminate cannot fail: nothing is lost.
                ratio = 1.0
            elif not math.isfinite(lf_p) or lf_p == 0.0:
                ratio = 0.0
            else:
                ratio = lf_w / lf_p
            retention[crit_name] = min(ratio, 1.0)

            # A pristine baseline that cannot fail, or that the cure has
            # failed before any load, makes the ratio meaningless rather
            # than small.  See
            # ``AnalysisResults.retention_degenerate``.
            degenerate[crit_name] = ratio < _RETENTION_DEGENERATE_RATIO

        results.retention_factors = retention
        results.baseline_fi = baseline
        results.retention_degenerate = degenerate

        cured_out = sorted(
            name for name in degenerate
            if float(pristine_fpf[name]["load_factor"]) == 0.0
        )
        if cured_out:
            logger.warning(
                "The cure stress of delta_T = %g fails a ply of the flat "
                "laminate before any load is applied, under %s: there is no "
                "strength to retain and retention_factors is undefined. "
                "Check delta_T and the expansion coefficients.",
                cfg.delta_T, ", ".join(cured_out),
            )
        bad = sorted(
            name for name, flag in degenerate.items()
            if flag and name not in cured_out
        )
        if bad:
            logger.warning(
                "Pristine baseline cannot fail under %s (max FI %.3g at "
                "the applied load; the wrinkled laminate's first ply "
                "fails at a load factor of %.3g), so retention_factors %s "
                "is not a strength retention — it is an undefined ratio "
                "reported as ~0. Use the analytical knockdown (or the "
                "penetration gate for UD) instead; see "
                "AnalysisResults.retention_degenerate.",
                ", ".join(bad),
                min(baseline[n] for n in bad),
                min(wrinkled_factor[n] for n in bad),
                {n: retention[n] for n in bad},
            )

        # --- Modulus retention from FE ---
        # Two complementary estimators of the axial-modulus knockdown
        # ``E_x / E_x0`` (wrinkled vs pristine), both populated here:
        #
        #   modulus_retention        — LOCAL σ₁₁ proxy: E_eff = <σ₁₁> /
        #     ε_applied, the mean element-frame fibre-direction stress over
        #     the coupon divided by the applied strain.  Misses the load
        #     carried across inclined fibres (issue #328).
        #
        #   modulus_retention_global — GLOBAL reaction response: E_eff =
        #     σ_nominal / ε_applied with σ_nominal = R / A, the total axial
        #     reaction on the loaded (x_max) face over that face's
        #     area.  A true coupon-level stiffness that captures load
        #     redistribution around the wrinkle, so it tracks the measured
        #     modulus knockdown more closely, and equals the mean axial
        #     stress over the coupon's volume.
        if not reuse and results.mesh is not None:
            self._compute_elastic_modulus_retention(
                results, laminate, results.mesh)
            return
        try:
            results.modulus_retention = self._local_modulus_retention(
                results, flat_field, cfg.applied_strain
            )
        except _NUMERICAL_ERRORS:
            logger.warning(
                "Local (σ₁₁ proxy) modulus-retention computation failed; "
                "forcing modulus_retention to the 1.0 fallback "
                "(modulus_retention_failed=True)",
                exc_info=True,
            )
            results.modulus_retention = 1.0
            results.modulus_retention_failed = True

        # --- Global (reaction-based) modulus retention ---
        try:
            applied_strain = cfg.applied_strain
            wrinkled_mesh = results.mesh
            if applied_strain == 0.0 or wrinkled_mesh is None:
                results.modulus_retention_global = 1.0
            else:
                E_w_global = self._reaction_modulus(
                    wrinkled_mesh, laminate, applied_strain,
                    K=mechanical_K, field=mechanical_field,
                )
                E_p_global = self._reaction_modulus(
                    flat_mesh, laminate, applied_strain,
                    K=flat_solver._K, field=flat_field,
                )
                if E_w_global is not None and E_p_global is not None and (
                    abs(E_p_global) > 1e-12
                ):
                    results.modulus_retention_global = float(
                        abs(E_w_global) / abs(E_p_global)
                    )
                else:
                    results.modulus_retention_global = 1.0
        except _NUMERICAL_ERRORS:
            logger.warning(
                "Global reaction-based modulus-retention computation failed; "
                "forcing modulus_retention_global to the 1.0 fallback "
                "(modulus_retention_global_failed=True)",
                exc_info=True,
            )
            results.modulus_retention_global = 1.0
            results.modulus_retention_global_failed = True

    def _local_modulus_retention(
        self,
        results: AnalysisResults,
        flat_field: FieldResults,
        applied_strain: float,
    ) -> float:
        """LOCAL σ₁₁-proxy axial-modulus retention ``E_wrinkled / E_pristine``.

        ``E_eff = <σ₁₁> / ε_applied`` from the mean element-frame fibre-
        direction stress, wrinkled vs pristine. Returns ``1.0`` for the
        degenerate zero-strain / zero-pristine-stress cases. Extracted so the
        caller's ``except`` can flag a genuine computation failure distinctly
        from this legitimate ``1.0`` (issue #374); numerics are unchanged.
        """
        if applied_strain == 0.0:
            return 1.0
        # Set by the FE path before retention factors run; if it were ever
        # None the caller's except restores the default and flags failure.
        assert results.field_results is not None
        stress_w = results.field_results.stress_local  # (n_elem, n_gauss, 6)
        stress_p = flat_field.stress_local

        # Mean fiber-direction stress σ₁₁ (Voigt component 0)
        s11_w = stress_w[:, :, 0].mean()
        s11_p = stress_p[:, :, 0].mean()

        E_wrinkled = s11_w / applied_strain
        E_pristine = s11_p / applied_strain

        if abs(E_pristine) > 1e-6:
            return float(abs(E_wrinkled) / abs(E_pristine))
        return 1.0

    def _reaction_modulus(
        self,
        mesh: MeshData,
        laminate: Laminate,
        applied_strain: float,
        *,
        K: Any = None,
        field: FieldResults | None = None,
    ) -> float | None:
        """Coupon-level axial modulus from the global reaction force.

        Solves the compression problem on ``mesh`` (retaining the
        unmodified stiffness ``K``) and returns the effective axial modulus
        ``E_eff = σ_nominal / ε_applied`` where the nominal stress is the
        total axial reaction on the loaded ``x_max`` face divided by that
        face's area.

        Reuses the exact reaction-extraction pattern of the
        progressive-damage solver: ``reaction = sum((K @ u)[xmax_dofs])``
        over the loaded-face x-DOFs (``3 * nodes_on_face("x_max")``), so the
        two agree.  Returns ``None`` if the reaction/area/strain cannot give
        a finite modulus.

        Parameters
        ----------
        K, field : optional
            A stiffness and displacement field for *this* mesh under
            *this* compression problem, already computed. Supplied only
            when :func:`_reaction_solve_duplicates_mechanical` holds, in
            which case the solve below is skipped because it would
            reproduce them exactly. Passing one without the other is
            treated as passing neither, so a partial hand-off can never
            silently mix a stiffness with a foreign displacement.
        """
        if applied_strain == 0.0:
            return None

        if K is None or field is None:
            # Deliberately thermal-free (delta_T=0): this routine divides
            # the reaction force by area*strain to report a MODULUS.  A
            # cure residual load adds a strain-independent reaction
            # offset, which would show up as a spurious stiffness change
            # (issue #273 Stage 2).  Residual stress belongs in the
            # stress/failure output, not in a measured elastic constant.
            solver = StaticSolver(
                mesh, laminate, delta_T=0.0,
                **_iterative_solver_kwargs(self.config)
            )
            bcs = BoundaryHandler.compression_bcs(
                mesh, applied_strain=applied_strain
            )
            field = solver.solve(
                bcs, solver=self.config.solver, verbose=False,
                keep_stiffness=True,
            )
            K = solver._K

        if K is None or field is None:
            return None

        xmax_nodes = mesh.nodes_on_face("x_max")
        xmax_dofs = 3 * xmax_nodes  # ux DOFs on the loaded face
        area = mesh.loaded_face_area()
        if area <= 0.0:
            return None

        u = field.displacement.ravel()
        reaction = float(np.sum((K @ u)[xmax_dofs]))
        sigma_nominal = reaction / area
        E_eff = sigma_nominal / applied_strain
        if not np.isfinite(E_eff):
            return None
        return float(E_eff)
