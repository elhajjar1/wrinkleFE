"""The analysis pipeline: ``WrinkleAnalysis``.

Mesh, solve, failure evaluation, the cohesive and progressive paths and
the parameter sweeps, with the small helpers only the pipeline uses.

Import from :mod:`wrinklefe.analysis`, not from this module.
"""

from __future__ import annotations

import itertools
import logging
import math
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields, replace
from typing import Any, Literal, cast

import numpy as np

from wrinklefe.analysis._analytical import (
    _A_REF,
    _BETA_ANGLE,
    _D0,
    _N_PROFILE_PTS,
    _THETA_CRIT,
    ONSET_ESTIMATE_CAVEAT,
    _effective_gamma_Y,
    _is_ud_dominated,
    _is_unidirectional,
    _laminate_modulus_knockdown,
    _max_consecutive_zero_plies,
    _profile_modulus_knockdown,
    _profile_proportional_kd,
    _ud_kink_strain_budget,
)
from wrinklefe.analysis._config import (
    AnalysisConfig,
)
from wrinklefe.analysis._fe_report import (
    _NUMERICAL_ERRORS,
    _fe_failure_report,
    _proportional_load_factor,
)
from wrinklefe.analysis._results import (
    AnalysisResults,
)
from wrinklefe.analysis._validation import _reject_fe_only_under_analytical
from wrinklefe.core.cohesive_mesh import insert_cohesive_interface
from wrinklefe.core.laminate import Laminate, LoadState
from wrinklefe.core.material import MaterialLibrary, OrthotropicMaterial
from wrinklefe.core.mesh import MeshData, WrinkleMesh
from wrinklefe.core.morphology import (
    SINGLE_WRINKLE_MODES,
    WrinkleConfiguration,
    WrinklePlacement,
)
from wrinklefe.core.penetration_gate import (
    penetration_gate_kd,
)
from wrinklefe.core.wrinkle import (
    GaussianSinusoidal,
    WrinkleProfile,
    WrinkleSurface3D,
)
from wrinklefe.elements.cohesive8 import (
    Cohesive8Element,
    CohesiveProperties,
    make_initial_state,
)
from wrinklefe.failure.delamination import build_delamination_report
from wrinklefe.failure.evaluator import FailureEvaluator
from wrinklefe.solver.assembler import GlobalAssembler
from wrinklefe.solver.boundary import BoundaryCondition, BoundaryHandler
from wrinklefe.solver.czm_history import CzmDamageRecorder
from wrinklefe.solver.nonlinear import NewtonRaphsonSolver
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


# ======================================================================
# Sweep parallelism helpers (issue #260)
# ======================================================================


def _iterative_solver_kwargs(cfg: AnalysisConfig) -> dict:
    """Map the iterative-solver ``AnalysisConfig`` fields to
    :class:`~wrinklefe.solver.static.StaticSolver` keyword arguments.

    The controls are inert on the direct path but are threaded through
    every solver built from ``cfg`` so the iterative path is fully driven
    by the config (issue #265).
    """
    return {
        "iterative_rtol": cfg.iterative_rtol,
        "iterative_maxiter": cfg.iterative_maxiter,
        "ilu_drop_tol": cfg.ilu_drop_tol,
        "ilu_fill_factor": cfg.ilu_fill_factor,
        "preconditioner": cfg.preconditioner,
    }


def _free_thermal_strain(cfg: AnalysisConfig, laminate: Laminate) -> float:
    """Axial strain the flat laminate takes when it cools freely.

    Its mid-plane ``eps_x`` by lamination theory under ``delta_T`` and no
    load: the strain a coupon with free ends has before any load is
    applied.  Zero without a thermal load.

    ``applied_strain`` is the strain applied to that cooled, free coupon
    (issue #505), so a displacement-controlled solve holds its loaded end
    at ``(applied_strain + this) * length``.  Holding it at
    ``applied_strain * length`` instead restrains the contraction and
    leaves out the residual stress it sets up: about 32 MPa in the
    0-degree plies of a quasi-isotropic IM7/8552 laminate at -155 deg C.

    The wrinkled coupon is given the same end displacement as its flat
    baseline.  Its own free contraction differs from the flat laminate's
    only through the fibre angle over the wrinkle, a second-order effect.
    """
    if cfg.delta_T == 0.0:
        return 0.0
    return float(
        laminate.midplane_strains(LoadState(delta_T=cfg.delta_T))[0]
    )


def _end_strain(cfg: AnalysisConfig, laminate: Laminate) -> float:
    """Strain the loaded end is displaced by, from the stress-free length:
    ``applied_strain`` on top of the free thermal strain."""
    return float(cfg.applied_strain) + _free_thermal_strain(cfg, laminate)


def _mechanical_bcs(
    cfg: AnalysisConfig, mesh: MeshData, laminate: Laminate
) -> list:
    """Boundary conditions for the mechanical load the config asks for.

    ``AnalysisConfig.load_state`` (issue #275), when set, is the whole
    mechanical load: its resultants become the self-equilibrated traction
    set of
    :meth:`~wrinklefe.solver.boundary.BoundaryHandler.load_state_to_bcs`.
    Otherwise the uniaxial displacement BCs from ``applied_strain`` are
    used.  With a thermal load the loaded end is displaced by
    :func:`_end_strain`, so the strain is applied to the cooled, free
    coupon; without one this is ``applied_strain``, bit-identical to
    before.

    Shared by the wrinkled run and its pristine retention baseline so the
    two are always solved under the same load.
    """
    if cfg.load_state is not None:
        return BoundaryHandler.load_state_to_bcs(cfg.load_state, mesh)
    return BoundaryHandler.compression_bcs(
        mesh, applied_strain=_end_strain(cfg, laminate)
    )


def _reaction_solve_duplicates_mechanical(cfg: AnalysisConfig) -> bool:
    """Would the reaction-modulus solve just redo the mechanical solve?

    ``_reaction_modulus`` solves its own compression problem to get the
    global reaction. That problem is the *same* one the run has already
    solved exactly when two things hold:

    - ``delta_T == 0``. ``_reaction_modulus`` is deliberately
      thermal-free (it reports a modulus, and a cure residual would show
      up as a spurious stiffness change -- issue #273 Stage 2), so a
      thermal run's mechanical solve carries a load vector the reaction
      solve must not have. The stiffness is the same either way; only
      the displacement differs.
    - ``load_state is None``. Otherwise ``_mechanical_bcs`` returns the
      traction set of the load state (issue #275) rather than the
      uniaxial ``compression_bcs`` the reaction solve uses.

    The CZM path needs no test here: it returns from ``run`` before
    retention factors are computed, so its Newton displacement never
    reaches this code.

    Measured on a 2,560-element run with both conditions true, the two
    solves produce a bit-identical displacement field (max |du| = 0.0)
    and a stiffness with no differing entries.
    """
    return cfg.delta_T == 0.0 and cfg.load_state is None


def _sweep_run_one(
    cfg: AnalysisConfig, analytical_only: bool
) -> AnalysisResults:
    """Run one sweep point.  Module-level so it pickles for
    ``ProcessPoolExecutor`` workers."""
    return WrinkleAnalysis(cfg).run(analytical_only=analytical_only)


def _replace_swept(
    base_config: AnalysisConfig,
    parameter: str,
    value: float,
    *,
    analytical_only: bool | None = None,
) -> AnalysisConfig:
    """Clone *base_config* with *parameter* set to *value*.

    Resets the ``domain_length`` sentinel when sweeping ``wavelength``
    from a config that left it auto-derived (``domain_length ==
    3 * wavelength``) — ``replace`` re-runs ``__post_init__`` but does
    not clear un-passed fields, so a stale derived ``domain_length``
    would silently hold the domain fixed while the wavelength moved.
    An explicitly pinned ``domain_length`` is preserved untouched.

    Shared by :meth:`WrinkleAnalysis.parametric_sweep` and
    :mod:`wrinklefe.goalseek` so the two cannot diverge.

    Parameters
    ----------
    base_config : AnalysisConfig
        Configuration to clone.
    parameter : str
        Field name to override.
    value : float
        New value for *parameter*.
    analytical_only : bool or None, optional
        When not ``None``, bake this solve-path choice into the clone so
        the returned config records the path it was actually run on.

    Returns
    -------
    AnalysisConfig
        Validated clone (``replace`` re-invokes ``__post_init__``).
    """
    overrides: dict[str, Any] = {parameter: value}
    if (
        parameter == "wavelength"
        and base_config.domain_length == 3.0 * base_config.wavelength
    ):
        overrides["domain_length"] = 0.0
    if analytical_only is not None:
        overrides["analytical_only"] = analytical_only
    return replace(base_config, **overrides)


def _resolve_sweep_workers(n_workers: int) -> int:
    """Validate and resolve a sweep worker count (``0`` -> all cores)."""
    if not isinstance(n_workers, int) or isinstance(n_workers, bool):
        raise ValueError(
            f"n_workers must be an int >= 0, got {n_workers!r}"
        )
    if n_workers < 0:
        raise ValueError(f"n_workers must be >= 0, got {n_workers}")
    if n_workers == 0:
        return os.cpu_count() or 1
    return n_workers


# ======================================================================
# Main analysis class
# ======================================================================

class WrinkleAnalysis:
    """High-level orchestrator for wrinkled laminate analysis.

    This class chains together all modules in the WrinkleFE framework:
    material → laminate → wrinkle → mesh → solve → failure → statistics.

    Parameters
    ----------
    config : AnalysisConfig
        Complete analysis configuration.

    Examples
    --------
    >>> config = AnalysisConfig(morphology="concave", amplitude=0.366)
    >>> analysis = WrinkleAnalysis(config)
    >>> result = analysis.run()  # doctest: +SKIP
    >>> print(f"Strength = {result.analytical_strength_MPa:.1f} MPa")  # doctest: +SKIP
    """

    def __init__(self, config: AnalysisConfig) -> None:
        self.config = config

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(
        self,
        analytical_only: bool | None = None,
        progress_callback: Callable[[str, float], None] | None = None,
    ) -> AnalysisResults:
        """Execute the complete analysis pipeline.

        Parameters
        ----------
        analytical_only : bool, optional
            If True, skip the FE assembly path (mesh generation, static
            solve, failure evaluation, retention factors) and return only
            the analytical predictions.  If None (default), the
            ``AnalysisConfig.analytical_only`` field is used.
        progress_callback : callable, optional
            Optional progress reporter invoked at each phase boundary as
            ``progress_callback(label, fraction)`` where ``label`` is a
            short human-readable phase name and ``fraction`` is the
            cumulative completion in ``[0, 1]``.  Defaults to ``None``
            (no reporting), so non-Streamlit callers (CLI, tests) are
            unaffected.  The callback always fires at least once with
            ``fraction == 1.0`` on successful completion.

        Steps
        -----
        1. Build laminate from material and ply angles.
        2. Create wrinkle profile and morphology configuration.
        3. Compute analytical predictions (knockdown, strength).
        4. Generate mesh with wrinkle deformation.
        5. Run static FE analysis.
        6. Evaluate failure criteria on the FE stress field.

        Returns
        -------
        AnalysisResults
            Complete results from all analysis steps.
        """
        cfg = self.config
        # interface_1 / interface_2 are filled in __post_init__.
        assert cfg.interface_1 is not None and cfg.interface_2 is not None
        # _validate constrained these to the literal sets that
        # WrinkleConfiguration expects.
        amp_profile = cast(
            Literal["constant", "gaussian", "linear"], cfg.amplitude_profile
        )
        amp_axis = cast(Literal["x", "y"], cfg.amplitude_profile_axis)
        if analytical_only is None:
            analytical_only = cfg.analytical_only

        # FE-only features must be rejected here too: ``_validate`` only
        # ever saw ``cfg.analytical_only``, so a run-time override used to
        # bypass every construction guard and silently drop the feature.
        # ``parametric_sweep`` and ``probabilistic_analysis`` both default
        # to the analytical path, so this is the common way in.
        if analytical_only:
            _reject_fe_only_under_analytical(
                cfg, where="run(analytical_only=True)",
            )

        # Multi-wrinkle FE solve (issue #252): overlapping and
        # non-overlapping layouts run through the linear FE path, and
        # (issue #283) through the CZM path — cohesive layers are
        # inserted along the full length of every interface a wrinkle
        # nominates, so delaminations can link up between adjacent
        # wrinkles sharing an interface.
        results = AnalysisResults(config=cfg)

        # Phase weights (sum to 1.0 on the full FE path).  The FE solve
        # dominates wall-clock for typical mesh densities, so it gets the
        # largest slice.  In analytical-only mode the analytical step is
        # rescaled to 1.0 below.
        #
        #   build mesh / wrinkle geom : 0.05
        #   analytical predictions    : 0.05
        #   FE assembly (mesh build)  : 0.15
        #   FE solve                  : 0.50
        #   failure evaluation        : 0.15  (stress recovery + criteria)
        #   retention factors         : 0.10
        def _report(label: str, fraction: float) -> None:
            if progress_callback is not None:
                progress_callback(label, max(0.0, min(1.0, float(fraction))))

        logger.info(
            "Starting analysis: morphology=%s A=%.4g lambda=%.4g "
            "analytical_only=%s czm=%s",
            cfg.morphology, cfg.amplitude, cfg.wavelength,
            analytical_only, cfg.enable_czm,
        )

        _report("Building laminate", 0.0)

        # 1. Build laminate
        laminate = self._build_laminate()
        results.laminate = laminate

        # 2. Create wrinkle configuration (centered in specimen)
        wrinkle_center = cfg.domain_length / 2.0

        # Multi-wrinkle override: build a WrinkleConfiguration directly
        # from the user-supplied WrinkleSpec list.  Each spec carries its
        # own geometry (A, lambda, w) and is placed at its own ply
        # interface with its own phase offset.  Bypasses the single/dual
        # name dispatch entirely.
        if cfg.wrinkles is not None:
            placements = []
            for spec in cfg.wrinkles:
                spec_profile = GaussianSinusoidal(
                    amplitude=spec.amplitude,
                    wavelength=spec.wavelength,
                    width=spec.width,
                    center=wrinkle_center,
                )
                placements.append(
                    WrinklePlacement(
                        profile=spec_profile,
                        ply_interface=spec.ply_interface,
                        phase_offset=spec.phase_offset,
                    )
                )
            is_graded = cfg.morphology.lower().strip() == "graded"
            wrinkle_config = WrinkleConfiguration(
                placements,
                decay_mode="graded" if is_graded else "default",
                decay_floor=cfg.decay_floor if is_graded else 0.0,
                amplitude_profile=amp_profile,
                amplitude_profile_decay_length=cfg.amplitude_profile_decay_length,
                amplitude_profile_axis=amp_axis,
            )
            results.wrinkle_config = wrinkle_config
        else:
            base_profile = GaussianSinusoidal(
                amplitude=cfg.amplitude,
                wavelength=cfg.wavelength,
                width=cfg.width,
                center=wrinkle_center,
            )
            # Through-width variation (#300): wrap the x-only profile in a
            # 3-D transverse surface only when a non-uniform mode is
            # requested. ``"uniform"`` leaves the bare GaussianSinusoidal
            # untouched, so the default path stays bit-identical. The
            # morphology layer already consumes WrinkleSurface3D end-to-end
            # (node deformation + fibre-angle fields); multi-wrinkle/CZM
            # combinations are rejected earlier in _validate.
            profile: WrinkleProfile | WrinkleSurface3D = (
                self._wrap_transverse_surface(base_profile)
                if cfg.transverse_mode != "uniform"
                else base_profile
            )
            if cfg.phase is not None and (
                cfg.morphology.lower().strip() not in SINGLE_WRINKLE_MODES
            ):
                # Explicit phase overrides the named-morphology phase so
                # arbitrary dual-wrinkle phase offsets can be analysed/swept.
                wrinkle_config = WrinkleConfiguration.dual_wrinkle(
                    profile,
                    interface1=cfg.interface_1,
                    interface2=cfg.interface_2,
                    phase=float(cfg.phase),
                    amplitude_profile=amp_profile,
                    amplitude_profile_decay_length=cfg.amplitude_profile_decay_length,
                    amplitude_profile_axis=amp_axis,
                )
                wrinkle_config.decay_floor = max(0.0, min(1.0, cfg.decay_floor))
            else:
                wrinkle_config = WrinkleConfiguration.from_morphology_name(
                    cfg.morphology, profile,
                    interface1=cfg.interface_1,
                    interface2=cfg.interface_2,
                    decay_floor=cfg.decay_floor,
                    amplitude_profile=amp_profile,
                    amplitude_profile_decay_length=cfg.amplitude_profile_decay_length,
                    amplitude_profile_axis=amp_axis,
                    # tool_flat: the tool-flat surface(s) reuse the
                    # surface-pocket side, and the transition-zone width
                    # controls the pocket depth / inversion margin.
                    tool_side=cast(
                        Literal["top", "bottom", "both"], cfg.surface_pocket_side
                    ),
                    surface_transition_plies=cfg.surface_transition_plies,
                    free_face_fraction=cfg.tool_flat_free_face_fraction,
                )
            results.wrinkle_config = wrinkle_config

        # Through-thickness wrinkle position (item D.5): the graded decay
        # is centred here (0.5 = mid-plane).  Off-mid values place the
        # wrinkle nearer a surface (Li 2025 S-A-2).
        wrinkle_config.wrinkle_z_position = float(cfg.wrinkle_z_position)
        results.wrinkle_config = wrinkle_config

        _report("Computing analytical predictions", 0.05)

        # 3. Analytical predictions
        self._compute_analytical(results, wrinkle_config)

        # 3a. Load-path eccentricity and the bending-regime flag (#439),
        # and the eccentric-column bending bound on a bending-dominated
        # whole-thickness wave in compression (#452), which can lower the
        # analytical knockdown set in step 3. Geometry only (the ply
        # boundaries the FE mesh is built on, not a solve), so it runs on
        # the analytical path too.
        self._compute_eccentricity(results, laminate, wrinkle_config)

        # 3a'. Manufacturing-process and gate scope (issue #445).
        # Reporting only, like 3a.
        self._compute_process_scope(results)

        # 3b. CLT first-ply-failure under the thermal load (issue #273).
        #
        # Only runs when ``delta_T != 0``. The closed-form knockdown above
        # is a fibre-kinking / fracture model with no temperature term, so
        # without this step a thermally-loaded analytical run would produce
        # no output that depends on ``delta_T`` at all — the silent no-op
        # this issue exists to remove. Cure-induced residual stress is
        # present at zero mechanical load, so the ply-level CLT report is
        # the quantity that actually carries it.
        #
        # Left off for ``delta_T == 0`` so the default analytical run is
        # bit-identical (and ``failure_report`` keeps its documented
        # "absent on analytical_only runs" contract, which the JSON/CSV
        # exporters rely on for their load-factor fallback).
        if cfg.delta_T != 0.0:
            self._evaluate_clt_failure(results, laminate)

        # In analytical-only mode, skip mesh, solve, failure, and retention.
        if analytical_only:
            _report("Analytical predictions complete", 1.0)
            logger.info(
                "Analysis complete (analytical only): knockdown=%s",
                results.analytical_knockdown,
            )
            return results

        _report("Assembling FE mesh", 0.10)

        # 4. Generate mesh
        mesh_gen = WrinkleMesh(
            laminate=laminate,
            wrinkle_config=wrinkle_config,
            Lx=cfg.domain_length,
            Ly=cfg.domain_width,
            nx=cfg.nx,
            ny=cfg.ny,
            nz_per_ply=cfg.nz_per_ply,
        )
        mesh = mesh_gen.generate()

        # 4a2. Resin-pocket material zone (Li et al. 2024/2025).
        if cfg.enable_resin_pocket:
            self._attach_resin_pocket(mesh, laminate)

        # 4a3. Surface resin pockets under a tool-flat surface (issue #361).
        # Runs after the crest lens so the two compose (per-element max)
        # rather than overwrite.  The compaction Vf gradient (#379) is the
        # continuous generalization of this binary tag — the resin-rich
        # trough is simply the low-Vf end of the same field — so when the
        # gradient is on the binary tagging is skipped rather than applied
        # on top of it (which would soften the trough twice).
        if cfg.enable_surface_resin_pockets and not cfg.enable_vf_gradient:
            self._attach_surface_resin_pockets(mesh, laminate, wrinkle_config)
        elif cfg.enable_surface_resin_pockets:
            logger.info(
                "Surface resin pockets superseded by the compaction Vf "
                "gradient (issue #379): the binary trough tag is the "
                "resin-rich extreme of the continuous Vf field, so it is "
                "not applied on top of it."
            )

        # 4a4. Compaction-driven Vf / ply-thickness gradient (issue #379).
        # Runs after the crest lens so the lens blend composes on top of the
        # locally-compacted host material.
        if cfg.enable_vf_gradient:
            self._attach_vf_gradient(mesh, laminate)

        results.mesh = mesh

        # 4b. Mesh-based max fiber angle (accounts for decay mode)
        results.mesh_max_angle_rad = (
            float(np.max(np.abs(mesh.fiber_angles)))
            if mesh.fiber_angles.size > 0 else 0.0
        )

        _report("Solving FE system", 0.25)

        # 5. FE solve — branch on CZM mode.
        if cfg.enable_czm:
            self._run_czm_path(results, laminate, mesh, wrinkle_config)
            _report("Analysis complete", 1.0)
            logger.info(
                "Analysis complete (CZM path): knockdown=%s",
                results.analytical_knockdown,
            )
            return results

        # Progressive-damage path: carries the solve to ultimate load and
        # reports a strength knockdown (the only path that knocks down
        # pristine UD compression).  Still runs the linear solve below so
        # the usual field/failure/retention outputs remain populated.
        if cfg.enable_progressive_damage:
            self._run_progressive_path(results, laminate, mesh)

        # Linear (legacy) path.  ``delta_T`` adds the thermal
        # initial-strain load vector (issue #273 Stage 2).
        solver = StaticSolver(
            mesh, laminate, delta_T=cfg.delta_T,
            **_iterative_solver_kwargs(cfg)
        )
        # A general load state (issue #275) replaces the uniaxial
        # displacement BCs with the traction set its resultants define.
        bcs = _mechanical_bcs(cfg, mesh, laminate)
        # Retain K only when the retention step can reuse this solve;
        # otherwise the copy is pure memory cost (see ``keep_stiffness``).
        reuse = _reaction_solve_duplicates_mechanical(cfg)
        field_results = solver.solve(
            bcs, solver=cfg.solver, verbose=cfg.verbose,
            keep_stiffness=reuse,
        )
        results.field_results = field_results

        _report("Evaluating failure criteria", 0.75)

        # 6. Failure evaluation on FE field
        self._evaluate_failure(results, laminate, field_results, mesh)

        _report("Computing retention factors", 0.90)

        # 6b. Retention factor (baseline pristine comparison)
        self._compute_retention_factors(
            results, laminate,
            mechanical_K=solver._K if reuse else None,
            mechanical_field=field_results if reuse else None,
        )

        _report("Analysis complete", 1.0)
        logger.info(
            "Analysis complete: knockdown=%s",
            results.analytical_knockdown,
        )

        return results

    # ------------------------------------------------------------------
    # Morphology comparison
    # ------------------------------------------------------------------

    @staticmethod
    def compare_morphologies(
        base_config: AnalysisConfig,
        morphologies: Sequence[str] = ("stack", "convex", "concave"),
        analytical_only: bool = False,
    ) -> dict[str, AnalysisResults]:
        """Run the full FE analysis for multiple morphologies and compare.

        Parameters
        ----------
        base_config : AnalysisConfig
            Base configuration.  The ``morphology`` field is overridden
            for each entry in *morphologies*.
        morphologies : sequence of str
            Morphology names to compare.
        analytical_only : bool, optional
            If True, skip the FE assembly path for each morphology and
            return only the analytical predictions.  Default ``False``.

        Returns
        -------
        dict[str, AnalysisResults]
            Mapping from morphology name to its results.
        """
        all_results: dict[str, AnalysisResults] = {}

        for morph in morphologies:
            changes: dict[str, Any] = {"morphology": morph}
            if analytical_only:
                # Build each config on the analytical path too, so an
                # FE-only extra a morphology switches on by itself
                # (tool_flat's surface resin pockets) is not then refused
                # by run(analytical_only=True) (issue #471).
                changes["analytical_only"] = True
            cfg = replace(base_config, **changes)
            all_results[morph] = WrinkleAnalysis(cfg).run(
                analytical_only=analytical_only
            )

        return all_results

    # ------------------------------------------------------------------
    # Parametric sweep
    # ------------------------------------------------------------------

    @staticmethod
    def parametric_sweep(
        base_config: AnalysisConfig,
        parameter: str,
        values: Sequence[float],
        analytical_only: bool = False,
        n_workers: int = 1,
    ) -> list[AnalysisResults]:
        """Sweep a single parameter over a range of values.

        Parameters
        ----------
        base_config : AnalysisConfig
            Base configuration to clone for each value.
        parameter : str
            Name of the parameter to vary.  Must be a numeric field of
            :class:`AnalysisConfig` (e.g. ``'amplitude'``, ``'wavelength'``,
            ``'width'``, ``'applied_strain'``).
        values : sequence of float
            Parameter values to evaluate.
        analytical_only : bool, optional
            If True, skip the FE assembly path for each sweep value and
            return only the analytical predictions.  Default ``False``.
        n_workers : int, optional
            Number of worker processes (issue #260).  ``1`` (default)
            keeps the sequential in-process path; ``0`` uses all CPU
            cores; ``> 1`` runs the independent per-value analyses on a
            ``ProcessPoolExecutor``.  Results come back in the order of
            *values* either way.  Peak memory scales with ``n_workers``
            x the per-solve footprint (each worker returns a full
            :class:`AnalysisResults`, including mesh and field arrays on
            the FE path) — size the worker count by available RAM for
            fine meshes.

        Returns
        -------
        list[AnalysisResults]
            One result per value, in the same order as *values*.

        Raises
        ------
        AttributeError
            If *parameter* is not a valid :class:`AnalysisConfig` field.
        """
        valid_field_names = {f.name for f in fields(base_config)}
        if parameter not in valid_field_names:
            raise AttributeError(
                f"AnalysisConfig has no field '{parameter}'"
            )
        n_workers = _resolve_sweep_workers(n_workers)

        # ``_replace_swept`` owns the ``domain_length`` sentinel reset
        # (auto-derived only — an explicitly pinned domain is kept), so
        # the sweep and the goal-seek clone configs identically.
        configs: list[AnalysisConfig] = [
            _replace_swept(base_config, parameter, val) for val in values
        ]

        if n_workers == 1:
            return [
                _sweep_run_one(cfg, analytical_only) for cfg in configs
            ]

        # Parallel path: each value is an independent analysis, so fan
        # the solves out over processes.  ``executor.map`` preserves the
        # submission order, so the returned list lines up with *values*
        # exactly like the sequential path.
        executor = ProcessPoolExecutor(max_workers=n_workers)
        try:
            results_list = list(
                executor.map(
                    _sweep_run_one,
                    configs,
                    itertools.repeat(analytical_only),
                )
            )
        except BaseException:
            # KeyboardInterrupt (or a worker failure): cancel queued
            # futures instead of letting the pool drain.
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            executor.shutdown(wait=True)
        return results_list

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_laminate(self) -> Laminate:
        """Build the Laminate from config."""
        # material / angles are filled in __post_init__.
        assert self.config.angles is not None
        assert self.config.material is not None
        return Laminate.from_angles(
            self.config.angles,
            self.config.material,
            ply_thickness=self.config.ply_thickness,
        )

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

    def _analytical_modulus_knockdown(
        self, angles: list[float], morphology_factor: float
    ) -> float:
        """Closed-form axial-modulus knockdown for a wavy laminate.

        Populated for arbitrary layups and multi-wrinkle layouts. The
        unidirectional single-wrinkle case is served by the scalar fast path
        :func:`_profile_modulus_knockdown` (so the pinned UD baselines stay
        bit-identical); every other case is routed through the CLT membrane
        series-average :func:`_laminate_modulus_knockdown`, which reduces
        exactly to the UD result for ``[0]_n``. Returns ``1.0`` only for a
        degenerate (zero-amplitude / zero-wavelength) wrinkle.
        """
        cfg = self.config
        mat = cfg.material
        assert mat is not None  # filled in __post_init__
        graded = cfg.morphology.lower().strip() == "graded"

        # --- Single-wrinkle UD fast path (unchanged, pins F/G baselines) ---
        if cfg.wrinkles is None and _is_unidirectional(angles):
            if cfg.wavelength <= 1e-12 or cfg.amplitude <= 0.0:
                return 1.0
            if cfg.through_thickness_decay_scale is not None:
                decay_scale = float(cfg.through_thickness_decay_scale)
            else:
                decay_scale = max(cfg.wavelength / 2.0, cfg.amplitude)
            return _profile_modulus_knockdown(
                amplitude=cfg.amplitude,
                wavelength=cfg.wavelength,
                width=cfg.width,
                domain_length=cfg.domain_length,
                ply_thickness=cfg.ply_thickness,
                n_plies=len(angles),
                E1=mat.E1, E2=mat.E2, G12=mat.G12, nu12=mat.nu12,
                morphology_factor=morphology_factor,
                through_thickness_decay=graded,
                z_position_fraction=float(cfg.wrinkle_z_position),
                decay_scale=decay_scale,
                decay_floor=float(cfg.decay_floor),
            )

        # --- Generalized laminate / multi-wrinkle path -------------------
        # Build the longitudinal slope field(s) and the per-ply
        # through-thickness decay, then hand to the CLT membrane
        # series-average. The composition mirrors the FE's
        # "compose then differentiate" multi-wrinkle field.
        n_plies = len(angles)
        if n_plies == 0:
            return 1.0
        ply_thickness = cfg.ply_thickness
        total_thickness = n_plies * ply_thickness
        decay_floor = float(cfg.decay_floor)
        x = np.linspace(
            -cfg.domain_length / 2.0, cfg.domain_length / 2.0, _N_PROFILE_PTS
        )

        # Collect (amplitude, wavelength, width, z_center, decay_scale,
        # phase_shift_x) for every wrinkle. The single (non-UD) wrinkle and
        # the multi-wrinkle list are normalized to the same representation.
        specs: list[tuple[float, float, float, float, float, float]] = []
        if cfg.wrinkles is not None:
            for spec in cfg.wrinkles:
                if spec.wavelength <= 1e-12 or spec.amplitude <= 0.0:
                    continue
                # Through-thickness decay centred on this wrinkle's interface.
                z_center = (spec.ply_interface + 1.0) * ply_thickness
                z_center = min(max(z_center, 0.0), total_thickness)
                ds = (
                    float(cfg.through_thickness_decay_scale)
                    if cfg.through_thickness_decay_scale is not None
                    else max(spec.wavelength / 2.0, spec.amplitude)
                )
                dx_shift = spec.phase_offset * spec.wavelength / (2.0 * np.pi)
                specs.append(
                    (spec.amplitude, spec.wavelength, spec.width,
                     z_center, ds, dx_shift)
                )
        else:
            if cfg.wavelength <= 1e-12 or cfg.amplitude <= 0.0:
                return 1.0
            z_center = float(cfg.wrinkle_z_position) * total_thickness
            ds = (
                float(cfg.through_thickness_decay_scale)
                if cfg.through_thickness_decay_scale is not None
                else max(cfg.wavelength / 2.0, cfg.amplitude)
            )
            specs.append(
                (cfg.amplitude, cfg.wavelength, cfg.width, z_center, ds, 0.0)
            )

        if not specs:
            return 1.0

        n_w = len(specs)
        # Per-wrinkle slope along x and per-(ply, wrinkle) decay.
        slope_field = np.empty((n_w, _N_PROFILE_PTS), dtype=float)
        ply_decays = np.empty((n_plies, n_w, _N_PROFILE_PTS), dtype=float)
        use_decay = graded or cfg.wrinkles is not None
        for w, (amp, lam, wid, z_center, ds, dx_shift) in enumerate(specs):
            dxw = x - dx_shift
            gauss_env = np.exp(-(dxw ** 2) / (wid ** 2))
            k = 2.0 * np.pi / lam
            slope = amp * gauss_env * (
                (-2.0 * dxw / (wid ** 2)) * np.cos(k * dxw)
                - k * np.sin(k * dxw)
            )
            slope_field[w] = slope * morphology_factor
            sigma_sq2 = 2.0 * ds * ds
            for p in range(n_plies):
                z_p = (p + 0.5) * ply_thickness
                if use_decay:
                    raw = math.exp(-((z_p - z_center) ** 2) / sigma_sq2)
                    ply_decays[p, w, :] = decay_floor + (1.0 - decay_floor) * raw
                else:
                    ply_decays[p, w, :] = 1.0

        laminate = Laminate.from_angles(list(angles), mat, ply_thickness)
        return _laminate_modulus_knockdown(
            slope_field=slope_field,
            ply_decays=ply_decays,
            angles=angles,
            stiffness_3d=mat.stiffness_matrix,
            ply_thickness=ply_thickness,
            E_x0=laminate.Ex,
        )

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

    def _compute_analytical(
        self,
        results: AnalysisResults,
        wrinkle_config: WrinkleConfiguration,
    ) -> None:
        """Fill analytical prediction fields in results.

        Uses the unattenuated sinusoidal angle theta = arctan(2*pi*A/lambda)
        rather than the Gaussian-envelope max angle, because D/T-based
        experimental data references the full wrinkle amplitude A.
        """
        cfg = self.config

        mf = wrinkle_config.aggregate_morphology_factor(cfg.loading)

        # Unattenuated sinusoidal angle: theta = arctan(2*pi*A/lambda)
        # This is the correct angle for D/T-based knockdown comparison,
        # since D/T uses the full amplitude A without Gaussian attenuation.
        if cfg.wrinkles is not None:
            # Multi-wrinkle analytical model: peak-angle over all wrinkles (initial implementation).
            # Each wrinkle gets its own theta_max,i = arctan(2*pi*A_i/lambda_i)
            # and we take the maximum, then scale by the aggregate morphology
            # factor. This is intentionally coarse; calibration against the
            # Li et al. (2025) Dataset F multi-wrinkle specimens is a
            # follow-up activity (D-AB-2, D-A-2, D-M-2, T-M-2).
            theta_max = 0.0
            for spec in cfg.wrinkles:
                if spec.wavelength > 1e-12:
                    theta_i = float(
                        np.arctan(2.0 * np.pi * spec.amplitude / spec.wavelength)
                    )
                    if theta_i > theta_max:
                        theta_max = theta_i
        elif cfg.wavelength > 1e-12:
            theta_max = float(np.arctan(2.0 * np.pi * cfg.amplitude / cfg.wavelength))
        else:
            theta_max = 0.0
        theta_eff = theta_max * mf

        # Analytical stiffness (axial-modulus) knockdown — generalized to
        # arbitrary layups and multi-wrinkle layouts, loading-independent,
        # set on both the gate and Budiansky-Fleck paths below. Resolve the
        # layup the same way each path does.
        if cfg.penetration_gate is not None:
            _mod_angles = cfg.angles if cfg.angles else [0.0]
        else:
            _mod_angles = (
                cfg.angles if cfg.angles else [0.0, 45.0, -45.0, 90.0] * 6
            )
        results.analytical_modulus_knockdown = (
            self._analytical_modulus_knockdown(_mod_angles, mf)
        )

        # Penetration-gate path (item D.3): when a calibrated gate is
        # configured, the analytical knockdown is the two-parameter
        # (theta, D/T) gate value instead of Budiansky-Fleck.  Uses the
        # peak angle and the penetration D/T = A / (t_ply * n_plies), both
        # on the section-2.7 conventions (config amplitude is the
        # half-amplitude).  Returns early — the BF / tension blocks below
        # are bypassed.
        if cfg.penetration_gate is not None:
            angles_g = cfg.angles if cfg.angles else [0]
            T = cfg.ply_thickness * len(angles_g)
            if cfg.wrinkles is not None:
                # Multi-wrinkle gate (issue #342): evaluate the gate per
                # spec — each wrinkle carries its own angle
                # theta_i = arctan(2*pi*A_i/lambda_i), penetration
                # D_i/T = A_i/T, and through-thickness position
                # z_i = (ply_interface + 1) / n_plies (the boundary the
                # spec nominates; ``cfg.wrinkle_z_position`` is a
                # scalar-path parameter and is ignored here) — and take
                # the weakest-link (minimum) knockdown.  Previously
                # ``dt`` silently read the leftover scalar
                # ``cfg.amplitude`` while theta came from the specs,
                # producing a plausible-looking wrong answer (e.g. kd
                # 0.98 instead of 0.64 on the issue's repro).
                n_plies_g = len(angles_g)
                kd_gate = 1.0
                for spec in cfg.wrinkles:
                    if spec.wavelength > 1e-12:
                        theta_i = float(np.arctan(
                            2.0 * np.pi * spec.amplitude / spec.wavelength
                        ))
                    else:
                        theta_i = 0.0
                    dt_i = (spec.amplitude / T) if T > 0 else 0.0
                    z_i = (spec.ply_interface + 1) / n_plies_g
                    kd_i = penetration_gate_kd(
                        math.degrees(theta_i), dt_i, cfg.penetration_gate,
                        z_position=float(z_i),
                    )
                    kd_gate = min(kd_gate, float(kd_i))
            else:
                dt = (cfg.amplitude / T) if T > 0 else 0.0
                kd_gate = penetration_gate_kd(
                    math.degrees(theta_max), dt, cfg.penetration_gate,
                    z_position=float(cfg.wrinkle_z_position),
                )
            results.morphology_factor = mf
            results.max_angle_rad = theta_max
            results.effective_angle_rad = theta_eff
            results.gamma_Y_eff = cfg.penetration_gate.gamma_Y
            results.analytical_knockdown = float(kd_gate)
            material = cfg.material
            assert material is not None  # set by AnalysisConfig.__post_init__
            ref = (material.Xt if cfg.loading == "tension"
                   else material.Xc)
            results.analytical_strength_MPa = float(ref) * float(kd_gate)
            return

        # Compute layup-dependent effective gamma_Y from confinement
        angles: list[float] = (
            cfg.angles if cfg.angles else [0.0, 45.0, -45.0, 90.0] * 6
        )
        gamma_Y_eff = _effective_gamma_Y(angles)

        # Compression KD (CLT-weighted Budiansky-Fleck) for compression;
        # the three-mechanism model for tension. The compression value
        # used to floor the tension KD ("tension cannot be worse than
        # compression"); issue #454 removed that floor. It had no
        # tension mechanism behind it: it was propping up a tension model
        # that collapsed on steep wrinkles, and on Dataset M it set the
        # answer on all 13 coupons and was unsafe on 10 (up to +39 %). It
        # also tied the tension prediction to the compression strain
        # budget, so a kink-band recalibration moved tension results.
        # With the collapse fixed at its source (per-ply curvature,
        # strength-bounded interlaminar tractions, the in-situ shear
        # bound) the tension model stands on its own.
        mat = cfg.material
        assert mat is not None  # filled in __post_init__
        E11 = mat.E1
        E22 = mat.E2
        G12 = mat.G12

        n_0 = sum(1 for a in angles if abs(a) < 5)
        n_45 = sum(1 for a in angles if 40 < abs(a) < 50)
        n_90 = sum(1 for a in angles if abs(a) > 85)

        Q11_0 = E11
        Q11_45 = E11 / 4.0 + E22 / 4.0 + G12 / 2.0
        Q11_90 = E22

        total_stiffness = n_0 * Q11_0 + n_45 * Q11_45 + n_90 * Q11_90
        f_0 = n_0 * Q11_0 / total_stiffness if total_stiffness > 0 else 1.0

        # For graded morphology (embedded wrinkle), use profile-proportional
        # knockdown: the BF knockdown is averaged over the wrinkle profile
        # in both x (local angle varies with dz/dx) and z (Gaussian decay).
        # For other morphologies (stack/convex/concave/uniform), the wrinkle
        # extends through the full thickness and fills the coupon, so failure
        # is governed by the peak-angle cross-section.
        #
        # KD_lam = (1/N) sum_p [ (1/L_s) int 1/(1 + theta(x)*Phi(z_p)/gY) dx ]
        # Force the non-graded peak-angle path when a multi-wrinkle
        # override is active: the graded profile-proportional helper
        # below uses cfg.amplitude / cfg.wavelength / cfg.width directly
        # and would silently ignore the per-spec geometry.
        is_graded = (
            cfg.morphology.lower().strip() == "graded"
            and cfg.wrinkles is None
        )
        n_plies = len(angles)

        # Resolve through-thickness Gaussian decay scale (mm).  The user
        # can override the auto formula via
        # ``cfg.through_thickness_decay_scale``; default is
        # ``max(wavelength / 2, amplitude)``.  Used for both the
        # compression profile-proportional KD and the tension graded-
        # averaging block.
        if cfg.through_thickness_decay_scale is not None:
            decay_scale_eff = float(cfg.through_thickness_decay_scale)
        else:
            decay_scale_eff = max(cfg.wavelength / 2.0, cfg.amplitude)
        c_AF = float(cfg.kink_band_quadratic_coeff)

        if is_graded and n_0 > 0 and n_plies > 1:
            # ``wrinkle_z_position`` shifts the through-thickness decay
            # centre off the midplane to model wrinkles closer to the
            # surface (Li et al. 2025 Dataset F: Above/Below positions).
            z_pos = float(cfg.wrinkle_z_position)

            if cfg.loading == "tension":
                # Average tension knockdown over 0-deg plies at local angles
                # (profile-proportional, using stretched linear grading
                # on the new ``decay_scale_eff`` so the support tracks
                # the wrinkle's longitudinal extent rather than the
                # full half-thickness).  The grading centre ``p_mid`` is
                # shifted by ``wrinkle_z_position`` so the per-ply taper
                # peaks at the user-set through-thickness position
                # rather than the midplane (legacy: midplane).
                p_mid = z_pos * (n_plies - 1)
                zero_positions = [i for i, a in enumerate(angles) if abs(a) < 5]
                decay_floor = cfg.decay_floor
                # Stretched linear support: width = decay_scale / t_ply
                # plies.  Falls back to the legacy half-thickness norm if
                # the decay scale would exceed it (keeps backwards-
                # compatible behaviour for cases where the auto formula
                # is at least the legacy support).
                t_ply = cfg.ply_thickness
                p_support_decay = decay_scale_eff / max(t_ply, 1e-12)
                p_support_legacy = (n_plies - 1) / 2.0
                p_norm = max(min(p_support_decay, p_support_legacy), 1e-12)
                kd_0_sum = 0.0
                for p in zero_positions:
                    raw = max(0.0, 1.0 - abs(p - p_mid) / p_norm)
                    B_p = decay_floor + (1.0 - decay_floor) * raw
                    theta_p = theta_max * B_p
                    # The ply's amplitude decays with the same B_p as its
                    # angle, so its curvature-driven interlaminar stress
                    # does too (issue #454).
                    kd_p, _ = self._tension_knockdown_analytical(
                        theta_p, cfg, _return_kd0_only=True,
                        amplitude_scale=B_p,
                    )
                    kd_0_sum += kd_p
                kd_0_avg = kd_0_sum / len(zero_positions)
                kd = f_0 * kd_0_avg + (1.0 - f_0)
                # Get mechanisms at peak angle for reporting
                _, mechanisms = self._tension_knockdown_analytical(theta_max, cfg)
                mechanisms["mode"] = mechanisms["mode"] + " (graded avg)"
                ref_strength = mat.Xt
                results.tension_mechanisms = mechanisms
            else:
                # Profile-proportional compression knockdown
                # (graded/embedded).
                kd_profile = _profile_proportional_kd(
                    amplitude=cfg.amplitude,
                    wavelength=cfg.wavelength,
                    width=cfg.width,
                    domain_length=cfg.domain_length,
                    ply_thickness=cfg.ply_thickness,
                    n_plies=n_plies,
                    gamma_Y=gamma_Y_eff,
                    theta_max=theta_max,
                    morphology_factor=1.0,
                    through_thickness_decay=True,
                    z_position_fraction=z_pos,
                    decay_scale=decay_scale_eff,
                    decay_floor=cfg.decay_floor,
                    kink_band_quadratic_coeff=c_AF,
                )
                kd = f_0 * kd_profile + (1.0 - f_0)
                ref_strength = mat.Xc
                results.tension_mechanisms = None
        elif cfg.loading == "tension":
            # Non-graded: the three mechanisms at the peak angle.
            kd, mechanisms = self._tension_knockdown_analytical(theta_max, cfg)
            ref_strength = mat.Xt
            results.tension_mechanisms = mechanisms
        else:
            # Non-graded: peak-angle BF at the critical cross-section,
            # with the Argon-Fleck quadratic extension.
            #
            # Issue #451: a UD-dominated laminate takes the strain budget
            # from its material card, g = S12 / Xc (Budiansky-Fleck with
            # an intrinsic misalignment, normalised by the pristine Xc),
            # not from the layup confinement model, which was calibrated
            # on multidirectional laminates and left UD carbon 58-78 %
            # conservative on this path (Thor 2021, Pilato 2022). With
            # the default c_AF = 0 this is KD_BF = g / (g + theta_eff);
            # a user-set c_AF still applies on top. The graded
            # profile-proportional branch above keeps gamma_Y_eff: its
            # budget is calibrated jointly with the profile average. When
            # this was decided it was not biased conservative on UD carbon
            # (Hsiao-Daniel -22 %, Krishnappa WM -7 % to -34 %, and Shi
            # +0.2 % to +26 % while its one-sided troughs were scored as
            # graded), so g there would have pushed Shi further unsafe
            # (and, until issue #454 removed the compression floor from
            # tension, Dataset M's UD tension floor too). Since issue
            # #461 Shi is scored as tool_flat, on this branch.
            if _is_ud_dominated(angles):
                gamma_Y_eff = _ud_kink_strain_budget(mat)
            r_bf = theta_eff / gamma_Y_eff
            kd_bf = 1.0 / (1.0 + r_bf + c_AF * r_bf * r_bf)
            kd = f_0 * kd_bf + (1.0 - f_0)
            ref_strength = mat.Xc
            results.tension_mechanisms = None
        results.gamma_Y_eff = gamma_Y_eff

        # Damage index (for reporting; not used in knockdown computation)
        D = (_D0
             * (cfg.amplitude / _A_REF) ** 1.5
             * (1.0 + _BETA_ANGLE * max(theta_max - _THETA_CRIT, 0.0))
             * mf)
        D = min(D, 0.999)

        results.morphology_factor = mf
        results.max_angle_rad = theta_max
        results.effective_angle_rad = theta_eff
        results.damage_index = D
        results.analytical_knockdown = kd

        # Populate the delamination-onset KD from the tension mechanisms
        # dict (None for compression and for materials lacking GIc/GIIc).
        if (
            cfg.loading == "tension"
            and results.tension_mechanisms is not None
            and mat.GIc is not None
            and mat.GIIc is not None
        ):
            onset_val = results.tension_mechanisms.get("kd_onset")
            results.analytical_onset_knockdown = (
                float(onset_val) if onset_val is not None else None
            )
        else:
            results.analytical_onset_knockdown = None
        results.analytical_onset_caveat = (
            ONSET_ESTIMATE_CAVEAT
            if results.analytical_onset_knockdown is not None
            else None
        )

        results.analytical_strength_MPa = ref_strength * kd

    # ------------------------------------------------------------------
    # Tension analytical model — three-mechanism knockdown
    # ------------------------------------------------------------------

    @staticmethod
    def _tension_knockdown_analytical(
        theta: float, cfg: AnalysisConfig,
        _return_kd0_only: bool = False,
        amplitude_scale: float = 1.0,
    ) -> tuple[float, dict]:
        """Three-mechanism tension knockdown (LaRC04 + curved-beam OOP).

        Computes the laminate-level retention factor for tension loading
        by combining three competing failure mechanisms for the 0-degree
        plies, weighted by CLT axial stiffness fractions:

        1. **Fiber tension** (LaRC04 #3, Pinho Eq. 82): KD = cos²θ
        2. **Matrix tension** (LaRC04 #1, Pinho Eq. 40): Hashin σ₂₂/τ₁₂
           interaction with in-situ strengths (Yt_is, S12_is)
        3. **Out-of-plane delamination** (Timoshenko curved-beam):
           the interlaminar tension σ₃₃ at the crest, bounded by the
           interface strength it is compared with (issue #454, below)

        The 0-degree ply knockdown is min(KD_fiber, KD_matrix, KD_oop).
        Off-axis plies (±45, 90) are assumed unaffected by the waviness
        for tension loading. The laminate knockdown is the CLT-weighted
        average: KD_lam = f_0 × KD_0 + (1 − f_0) × 1.0.

        Parameters
        ----------
        theta : float
            Local fibre misalignment angle of the 0-degree ply (rad).
        cfg : AnalysisConfig
            The analysis configuration (material, layup, wrinkle shape).
        _return_kd0_only : bool
            Return only the 0-degree ply knockdown (no CLT weighting, no
            mechanisms dict); used by the graded per-ply average.
        amplitude_scale : float
            Fraction of ``cfg.amplitude`` the ply actually carries. The
            graded per-ply average attenuates each ply's angle by its
            through-thickness factor ``B_p`` and passes the same ``B_p``
            here, so the ply's curvature (and the interlaminar stresses
            it drives) is attenuated consistently with its angle (issue
            #454). ``1.0`` (the peak ply, every non-graded path) leaves
            the result unchanged.

        References
        ----------
        - Pinho et al. (2005) NASA-TM-2005-213530, Eq. 40, 47, 57, 82
        - Camanho et al. (2006) Compos. Part A 37:165 (in-situ strengths)
        - Timoshenko & Gere (1961), Theory of Elastic Stability (curved beam)
        - Elhajjar (2025) Scientific Reports 15:25977 (experimental data)
        - Elhajjar & Shams (2016) Compos. Sci. Technol. 122:140 (Dataset
          M: delamination onset at 11-30 % of the pristine ultimate,
          ultimate at 40-78 %)
        """
        # Filled in __post_init__.  (The previous ``if mat is None:
        # return 1.0`` guard returned a bare float from a function whose
        # callers always unpack a (kd, mechanisms) tuple, so it could
        # never have worked anyway.)
        mat = cfg.material
        assert mat is not None
        angles: list[float] = (
            cfg.angles if cfg.angles else [0.0, 45.0, -45.0, 90.0] * 6
        )

        E11 = mat.E1
        E22 = mat.E2
        G12 = mat.G12
        Xt = mat.Xt
        Yt = mat.Yt if mat.Yt else 49.0
        S12 = mat.S12 if mat.S12 else 85.0

        # --- Mechanism 1: Fiber tension  cos²θ ---
        kd_fiber = float(np.cos(theta) ** 2)

        # --- Mechanism 2: Matrix tension (Hashin with in-situ strengths) ---
        # In-situ transverse: Yt_is = 1.12·√2·Yt (Pinho Eq. 47, thin ply)
        # In-situ shear: thick-ply correction from Camanho (2006)
        #   S12_is = sqrt(8·GIIc / (pi·t_eff·Lambda_22))
        #   For typical carbon/epoxy (GIIc ≈ 1.0 N/mm), this gives
        #   S12_is ≈ 2.3·S12 for n_adj=2 adjacent 0-deg plies.
        #   Falls back to sqrt(2)·S12 for single-ply (thin) case.
        #   Bounded below by the lamina strength S12 (issue #454): the
        #   thin-ply formula falls as 1/sqrt(t_eff) and, past the
        #   thin/thick transition, drops below the strength measured on
        #   thick UD coupons, which an in-situ strength cannot do (the
        #   constraint of neighbouring plies only raises it; Camanho et
        #   al. 2006 hold thick plies at a constant in-situ value). Only
        #   very thick 0-blocks reach the bound (a [0]16 block of
        #   T700GC/2510: 66.5 MPa against S12 = 154.4 MPa); every other
        #   validated layup sits above it and is unchanged.
        n_adj = _max_consecutive_zero_plies(angles)
        t_eff = n_adj * cfg.ply_thickness
        Yt_is = 1.12 * np.sqrt(2.0) * Yt
        # Thick-ply in-situ shear: GIIc ≈ 1.0 N/mm for carbon/epoxy
        _GIIc_typical = 1.0  # N/mm
        _Lambda22 = 2.0 * (1.0 / E22 - (mat.nu12 ** 2) / E11)
        if _Lambda22 > 0 and t_eff > 0:
            S12_is = max(
                float(np.sqrt(
                    8.0 * _GIIc_typical / (np.pi * t_eff * _Lambda22)
                )),
                S12,
            )
        else:
            S12_is = np.sqrt(2.0) * S12

        if theta > 1e-10:
            sin_t = np.sin(theta)
            cos_t = np.cos(theta)
            term1 = (sin_t ** 2 / Yt_is) ** 2
            term2 = (sin_t * cos_t / S12_is) ** 2
            sigma_fail = 1.0 / np.sqrt(term1 + term2)
            kd_matrix = min(sigma_fail / Xt, 1.0)
        else:
            kd_matrix = 1.0

        # --- Mechanism 3: Out-of-plane delamination (curved-beam) ---
        # The ply's own amplitude: the graded per-ply average passes the
        # through-thickness factor that already attenuates its angle, so
        # a ply near a flat face is not charged the crest curvature
        # (issue #454; before, every ply carried the peak σ₃₃ and a flat
        # surface ply of Dataset M kept KD_oop = 0.01-0.24).
        amplitude = cfg.amplitude * amplitude_scale
        wavelength = cfg.wavelength

        # Effective thickness: max consecutive 0-degree plies. With no
        # continuous 0-degree block (n_adj == 0) the curved-beam model
        # has no fibrous load path to develop the interlaminar σ₃₃, so
        # the OOP mechanism is inactive (kd_oop = 1.0).
        n_adj_oop = _max_consecutive_zero_plies(angles)

        # Interlaminar tension at the 0-block interface (held for both
        # the stress-based OOP mechanism above AND the energy-based
        # onset criterion below).  At ``λ = 1`` (applied stress = Xt)
        # this is the σ₃₃ at the crest.
        #
        # An interlaminar shear term, τ₁₃ = Xt·h·(2π/λ)³·A at the
        # inflection, was dropped: it is not dimensionally consistent
        # (MPa/mm against a strength in MPa), and it governed no
        # prediction in the validation ledger.
        sigma33 = 0.0
        h_eff_oop = 0.0
        if n_adj_oop == 0 or amplitude <= 1e-12 or wavelength <= 1e-12:
            kd_oop = 1.0
        else:
            # Peak curvature at crest: κ = (2π/λ)² A
            kappa_max = (2.0 * np.pi / wavelength) ** 2 * amplitude

            h_eff_oop = n_adj_oop * cfg.ply_thickness

            # σ₃₃ at crest (mode I)
            sigma33 = Xt * h_eff_oop * kappa_max

            # Failure index.
            #
            # The interlaminar traction is bounded by the interface
            # strength it is compared with (issue #454). The quadratic
            # interaction 1/sqrt(1 + FI) reads the interlaminar stress as
            # a load the bonded interface keeps carrying, which holds only
            # up to its strength: past it the interface delaminates and
            # softens (the cohesive-zone picture), shedding σ₃₃
            # rather than transmitting more. Read unbounded, the curved-
            # beam stress drove KD_oop to 0.01-0.24 on the steep wrinkles
            # of Dataset M, as if the delamination ended the ply's load
            # path; those coupons delaminated at 11-30 % of the pristine
            # ultimate (the DIC limit point) and went on to fail, by fibre
            # fracture, at 40-78 %. Bounded, KD_oop >= 1/sqrt(2): once the
            # interface has failed the misaligned ply's own fibre / matrix
            # mechanisms set its ultimate. Below the interface strength
            # (FI <= 1, e.g. every OOP-governed Dataset B case) nothing
            # changes. The unbounded σ₃₃ still drives the onset
            # criterion below.
            FI_s33 = min(sigma33 / Yt, 1.0) ** 2

            kd_oop = 1.0 / np.sqrt(1.0 + FI_s33)

        # 0-degree ply knockdown: minimum of all three mechanisms
        kd_0 = min(kd_fiber, kd_matrix, kd_oop)

        # ----------------------------------------------------------------
        # Delamination-onset KD (Mukhopadhyay et al. 2015 first-load-drop)
        # ----------------------------------------------------------------
        # The three-mechanism kd_0 above is the *ultimate* fibre-failure
        # KD.  Embedded-wrinkle tests (Mukhopadhyay 2015) also exhibit an
        # earlier *first-load-drop* corresponding to delamination
        # initiation at the curved 0-block interface.  We estimate that
        # initiation knockdown with a mode I energy criterion driven by
        # the σ₃₃ already computed for the OOP mechanism, compared with
        # GIc rather than with the strength allowable Yt.
        #
        # Derivation (notation: λ = applied stress / Xt):
        #   σ₃₃(λ) = λ · σ₃₃   (above, evaluated at λ = 1)
        # Energy release rate at a notional interfacial flaw of size a:
        #   G_I  = σ₃₃² · π · a / (2 · E_3),  which scales as λ².
        # Initiation at G_I = GIc:
        #   λ²·(G_I/GIc) = 1   →   λ_onset = 1 / sqrt(G_I/GIc), capped at 1.
        # If the criterion is met at λ < 1, the onset KD is below the
        # ultimate KD.  (A mode II term driven by the interlaminar shear
        # τ₁₃ was dropped together with that stress; see above.)
        #
        # Flaw size: a = t_eff (the 0-block thickness ``n_adj * t_ply``).
        # The spec proposed a = t_ply but with that single-ply scale the
        # criterion gives λ_onset > 1 for all the Mukhopadhyay cases —
        # i.e. no onset before fibre fracture, which is unphysical.  An
        # embedded delamination at the 0-block interface naturally spans
        # the block thickness, so a = t_eff is the correct local scale.
        #
        # The gate still asks for both GIc and GIIc, so an onset is
        # reported for exactly the materials it was reported for before.
        kd_onset = None
        if (
            mat.GIc is not None
            and mat.GIIc is not None
            and n_adj_oop > 0
            and amplitude > 1e-12
            and wavelength > 1e-12
        ):
            a_flaw = h_eff_oop  # = t_eff = n_adj_oop * ply_thickness
            R_I = (sigma33 ** 2) * np.pi * a_flaw / (2.0 * mat.E3) / mat.GIc

            if R_I <= 1.0:
                # Energy criterion not met even at λ = 1.  No separate
                # initiation event before fibre fracture; report onset
                # equal to the ultimate.
                lam_onset = 1.0
            else:
                # Floor at 1e-4, as the bisection this replaces did, so a
                # vanishing onset load never reads as exactly zero.
                lam_onset = max(1.0 / float(np.sqrt(R_I)), 1.0e-4)

            kd_onset = float(lam_onset)

        # For graded averaging: return just the 0-deg ply KD without CLT
        if _return_kd0_only:
            return float(kd_0), {}

        # CLT-weighted laminate knockdown
        n_0 = sum(1 for a in angles if abs(a) < 5)
        n_45 = sum(1 for a in angles if 40 < abs(a) < 50)
        n_90 = sum(1 for a in angles if abs(a) > 85)

        Q11_0 = E11
        Q11_45 = E11 / 4.0 + E22 / 4.0 + G12 / 2.0
        Q11_90 = E22

        total_stiffness = n_0 * Q11_0 + n_45 * Q11_45 + n_90 * Q11_90
        if total_stiffness > 0:
            f_0 = n_0 * Q11_0 / total_stiffness
        else:
            f_0 = 1.0

        kd_lam = f_0 * kd_0 + (1.0 - f_0) * 1.0

        # CLT-weight the 0-ply onset KD to the laminate level, matching
        # the kd_0 \u2192 kd_lam pattern.  Then ensure the onset KD is
        # strictly less than the ultimate KD: any local interfacial
        # delamination event must precede (or coincide with) the
        # laminate ultimate, so we cap onset at ``kd_lam * 0.999``
        # whenever the raw energy-based onset is not already below it.
        # This guarantees the spec's requirement that onset KD < KD_oop
        # and onset KD < analytical_knockdown.
        kd_onset_lam: float | None = None
        if kd_onset is not None:
            kd_onset_lam_raw = f_0 * kd_onset + (1.0 - f_0) * 1.0
            kd_onset_lam = min(kd_onset_lam_raw, float(kd_lam) * 0.999)

        # Determine controlling mode
        if kd_oop <= kd_fiber and kd_oop <= kd_matrix:
            mode = "OOP \u03c3\u2083\u2083"
        elif kd_matrix <= kd_fiber:
            mode = "matrix"
        else:
            mode = "fiber"

        mechanisms = {
            "kd_fiber": kd_fiber,
            "kd_matrix": kd_matrix,
            "kd_oop": kd_oop,
            "kd_0": kd_0,
            "kd_lam": float(kd_lam),
            "kd_onset": kd_onset_lam,
            "f_0": f_0,
            "mode": mode,
        }

        return float(kd_lam), mechanisms

    def _compute_eccentricity(
        self,
        results: AnalysisResults,
        laminate: Laminate,
        wrinkle_config: WrinkleConfiguration,
    ) -> None:
        """Populate the load-path eccentricity and the bending flag (#439),
        and apply the eccentric-column bending bound (#452).

        Runs after :meth:`_compute_analytical`. On a compression analysis
        that is bending-dominated (``e / t`` at or above the threshold)
        AND a whole-thickness wave (both outer surfaces follow the load
        path), the analytical knockdown becomes the lower of the
        kink-band (or gate) value and
        :func:`~wrinklefe.core.eccentricity.bending_knockdown`. Below the
        threshold, on a one-sided trough, and in tension nothing changes.
        """
        from wrinklefe.core.eccentricity import (
            ECCENTRICITY_REGIME_THRESHOLD,
            bending_knockdown,
            load_path_eccentricity,
        )

        cfg = self.config
        ecc = load_path_eccentricity(
            laminate, wrinkle_config, cfg.domain_length, cfg.domain_width,
        )
        results.load_path_eccentricity_mm = ecc.e_mm
        results.load_path_eccentricity_ratio = ecc.ratio
        results.whole_thickness_wave = ecc.whole_thickness
        compression = str(cfg.loading).lower().strip() != "tension"
        results.bending_dominated = bool(
            compression and ecc.ratio >= ECCENTRICITY_REGIME_THRESHOLD
        )
        if not compression:
            # Tension is left alone: an axial pull straightens the wave
            # (the P-delta moment reduces the offset rather than growing
            # it), and the #439 evidence is compression only.
            return
        kd_kink = float(results.analytical_knockdown)
        results.kink_band_knockdown = kd_kink
        results.governing_bound = "kink_band"
        if not results.bending_dominated:
            return
        # INFO, not WARNING, from here on: the flag and the bound already
        # reach the summary, the exports and the app, and a stochastic or
        # sweep run would otherwise log them once per sample.
        if not ecc.whole_thickness:
            logger.info(
                "Load-path eccentricity e/t = %.3f is at or above %.2f: "
                "bending-dominated, outside the regime where the kink-band "
                "knockdown was validated (issue #439). Not a whole-thickness "
                "wave (top/bottom surface offsets %.3f / %.3f mm against "
                "e = %.3f mm), so the bending bound does not apply (issue "
                "#452). Prefer FE on the measured wrinkle profile.",
                ecc.ratio, ECCENTRICITY_REGIME_THRESHOLD,
                ecc.top_surface_offset_mm, ecc.bottom_surface_offset_mm,
                ecc.e_mm,
            )
            return
        kd_bend = bending_knockdown(ecc)
        results.bending_bound_applied = True
        results.bending_knockdown = kd_bend
        if kd_bend < kd_kink:
            results.governing_bound = "bending"
            results.analytical_knockdown = kd_bend
            material = cfg.material
            assert material is not None  # set by AnalysisConfig.__post_init__
            results.analytical_strength_MPa = float(material.Xc) * kd_bend
        logger.info(
            "Load-path eccentricity e/t = %.3f is at or above %.2f on a "
            "whole-thickness wave: eccentric-column bending bound %.4f "
            "against kink-band %.4f, %s governs (issue #452).",
            ecc.ratio, ECCENTRICITY_REGIME_THRESHOLD, kd_bend, kd_kink,
            results.governing_bound,
        )

    def _compute_process_scope(self, results: AnalysisResults) -> None:
        """Populate the manufacturing-process and gate scope flags (#445)."""
        from wrinklefe.core.process import (
            gate_scope_caveat,
            process_scope_caveat,
        )

        cfg = self.config
        results.manufacturing_process = cfg.manufacturing_process
        results.process_scope_caveat = process_scope_caveat(
            cfg.manufacturing_process
        )
        results.process_out_of_scope = results.process_scope_caveat is not None
        material_name = getattr(cfg.material, "name", None)
        results.gate_scope_caveat = gate_scope_caveat(
            cfg.penetration_gate, material_name, cfg.manufacturing_process,
        )
        results.gate_out_of_scope = results.gate_scope_caveat is not None
        # INFO, not WARNING, for the reason _compute_eccentricity gives.
        if results.process_out_of_scope:
            logger.info(
                "Manufacturing process %r is outside the validated scope "
                "(issue #445); the knockdowns are unvalidated for it.",
                cfg.manufacturing_process,
            )
        if results.gate_out_of_scope:
            logger.info(
                "Penetration-gate preset %r is applied outside the material "
                "system or process it was fitted to (issue #445).",
                cfg.penetration_gate.name if cfg.penetration_gate else None,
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

    def _run_progressive_path(
        self, results: AnalysisResults, laminate: Laminate, mesh: MeshData
    ) -> None:
        """Run the load-stepping progressive-damage solver to ultimate load.

        Solves the wrinkled mesh (with any resin pocket already attached)
        and a pristine flat baseline, then records the ultimate strengths
        and their ratio as the progressive-damage knockdown.  The solver
        leaves each mesh as it found it, so the subsequent linear
        field/failure/retention pass is unaffected.
        """
        from wrinklefe.solver.progressive_damage import (
            ProgressiveDamageResult,
            ProgressiveDamageSolver,
        )

        cfg = self.config
        # Auto-size the strain ramp to bracket fibre failure (~1.8x the
        # compressive failure strain Xc / E1 of the 0-degree material).
        if cfg.progressive_max_strain is not None:
            target = float(cfg.progressive_max_strain)
        else:
            mat0 = laminate.plies[0].material
            eps_f = mat0.Xc / mat0.E1
            target = 1.8 * eps_f
        sign = -1.0 if cfg.applied_strain <= 0 else 1.0
        applied = sign * abs(target)

        def _run(m: MeshData) -> ProgressiveDamageResult:
            return ProgressiveDamageSolver(
                m, laminate,
                applied_strain=applied,
                n_increments=cfg.progressive_n_increments,
                residual_factor=cfg.progressive_residual_factor,
                solver=cfg.solver,
                verbose=cfg.verbose,
                delta_T=cfg.delta_T,
                thermal_end_strain=_free_thermal_strain(cfg, laminate),
            ).solve()

        # Wrinkled run. solve() leaves the mesh as it found it, so the later
        # linear pass sees the undamaged mesh.
        wr = _run(mesh)

        pristine = _run(self._build_flat_mesh(laminate))

        results.progressive_strength_MPa = wr.peak_stress
        results.progressive_pristine_strength_MPa = pristine.peak_stress
        results.progressive_history = wr.history
        if pristine.peak_stress > 0:
            results.progressive_knockdown = (
                wr.peak_stress / pristine.peak_stress
            )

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

    def _evaluate_failure(
        self,
        results: AnalysisResults,
        laminate: Laminate,
        field_results: FieldResults,
        mesh: MeshData,
    ) -> None:
        """Evaluate failure criteria on the FE stress field."""
        evaluator, materials, eval_ply_ids, elem_fiber_angles = (
            self._failure_eval_inputs(laminate, mesh)
        )

        # Field-level evaluation
        fi_fields, mode_fields = evaluator.evaluate_field(
            field_results.stress_local,
            materials,
            eval_ply_ids,
            fiber_angles=elem_fiber_angles,
        )
        results.failure_indices = fi_fields
        results.failure_modes = mode_fields
        results.fe_failure_report = _fe_failure_report(
            evaluator, field_results.stress_local, materials, eval_ply_ids,
            mesh.ply_ids, laminate.n_plies, fi_fields, mode_fields,
        )

        # Laminate-level (CLT) evaluation of the pristine laminate at the
        # applied load
        self._evaluate_clt_failure(results, laminate)

    def _failure_eval_inputs(
        self,
        laminate: Laminate,
        mesh: MeshData,
    ) -> tuple[FailureEvaluator, list, np.ndarray, np.ndarray | None]:
        """Resolve the per-element inputs the failure criteria need.

        Returns ``(evaluator, materials, eval_ply_ids, fiber_angles)``,
        where ``fiber_angles`` is always ``None``: see below.
        Shared by :meth:`_evaluate_failure` and the proportional
        load-factor search (issue #275) so both evaluate the field
        through exactly the same material routing and misalignment
        scaling — a second copy of this resolution is how the two would
        drift apart.
        """
        evaluator = FailureEvaluator.default_criteria()

        # Build material list for each ply
        materials = [ply.material for ply in laminate.plies]

        # No per-element misalignment is passed to LaRC05. The FE local
        # stress is already in the wrinkled fibre frame (the static solver
        # rotates it by the same, resin-scaled, wrinkle angle), so the
        # wrinkle reaches the kinking check as tau_13 and its kink-plane
        # search finds it. Passing the angle again rotated already-rotated
        # stresses a second time, in the wrong (in-plane) plane.
        elem_fiber_angles: np.ndarray | None = None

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
            eval_ply_ids = eval_ply_ids.copy()
            for e, idx in mat_index.items():
                eval_ply_ids[e] = idx
        elif mesh.resin_mask is not None and mesh.resin_material is not None:
            resin_idx = len(materials)
            materials = [*materials, mesh.resin_material]
            eval_ply_ids = np.where(
                mesh.resin_mask, resin_idx, mesh.ply_ids
            )

        return evaluator, materials, eval_ply_ids, elem_fiber_angles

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

    def _compute_load_factors(
        self,
        results: AnalysisResults,
        laminate: Laminate,
        flat_field: FieldResults,
        flat_mesh: MeshData,
    ) -> None:
        """Proportional load factors for the wrinkled coupon and baseline.

        See :func:`_proportional_load_factor` for the definition and for
        why scaling the stored field (rather than re-solving) is exact
        here.  Both sides are scaled from fields solved under the *same*
        load state, so the ratio is a like-for-like knockdown.
        """
        assert results.field_results is not None
        wrinkled_mesh = results.mesh
        if wrinkled_mesh is None:
            return

        w_eval, w_mats, w_ids, w_angles = self._failure_eval_inputs(
            laminate, wrinkled_mesh,
        )
        p_eval = FailureEvaluator.default_criteria()
        p_mats = [ply.material for ply in laminate.plies]

        def _max_fi(evaluator, stress, materials, ply_ids, angles):
            def at(lam: float) -> float:
                fields, _modes = evaluator.evaluate_field(
                    lam * stress, materials, ply_ids, fiber_angles=angles,
                )
                best = 0.0
                for arr in fields.values():
                    finite = np.asarray(arr)[np.isfinite(arr)]
                    if finite.size:
                        best = max(best, float(finite.max()))
                return best
            return at

        results.load_state_factor = _proportional_load_factor(
            _max_fi(w_eval, results.field_results.stress_local,
                    w_mats, w_ids, w_angles)
        )
        results.load_state_factor_pristine = _proportional_load_factor(
            _max_fi(p_eval, flat_field.stress_local,
                    p_mats, flat_mesh.ply_ids, None)
        )
        if (
            results.load_state_factor is not None
            and results.load_state_factor_pristine
        ):
            results.load_state_factor_knockdown = (
                results.load_state_factor / results.load_state_factor_pristine
            )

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
        does.  Under displacement control that is a ratio of failure
        *strains*; the ratio of failure stresses is this times the modulus
        retention.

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
            fiber_angles=None,  # no misalignment in pristine laminate
        )
        results.fe_failure_report_pristine = _fe_failure_report(
            evaluator, flat_field.stress_local, materials, flat_mesh.ply_ids,
            flat_mesh.ply_ids, laminate.n_plies,
            flat_fi_fields, flat_mode_fields,
        )

        # Proportional load factors under a general load state (#275).
        # Done here because this is where the pristine field already
        # exists, so the knockdown costs no extra solve.
        if cfg.load_state is not None and results.field_results is not None:
            self._compute_load_factors(
                results, laminate, flat_field, flat_mesh,
            )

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
            fi_p = flat_fi_fields[crit_name]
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
            elif not math.isfinite(lf_p):
                ratio = 0.0
            else:
                ratio = lf_w / lf_p
            retention[crit_name] = min(ratio, 1.0)

            # A pristine baseline that cannot fail makes the ratio
            # meaningless rather than small.  See
            # ``AnalysisResults.retention_degenerate``.
            degenerate[crit_name] = ratio < _RETENTION_DEGENERATE_RATIO

        results.retention_factors = retention
        results.baseline_fi = baseline
        results.retention_degenerate = degenerate

        bad = sorted(name for name, flag in degenerate.items() if flag)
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
        #     the coupon divided by the applied strain.  A local proxy that
        #     over-predicts the retention (issue #328).
        #
        #   modulus_retention_global — GLOBAL reaction response: E_eff =
        #     σ_nominal / ε_applied with σ_nominal = R / A, the total axial
        #     reaction on the loaded (x_max) face over the cross-section
        #     area Ly·Lz.  A true coupon-level stiffness that captures load
        #     redistribution around the wrinkle, so it tracks the measured
        #     modulus knockdown more closely (and is lower than the local
        #     proxy for a wrinkled coupon).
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
                    K=flat_solver._K if reuse else None,
                    field=flat_field if reuse else None,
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
        total axial reaction on the loaded ``x_max`` face divided by the
        cross-section area ``Ly·Lz``.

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
        _Lx, Ly, Lz = mesh.domain_size
        area = Ly * Lz
        if area <= 0.0:
            return None

        u = field.displacement.ravel()
        reaction = float(np.sum((K @ u)[xmax_dofs]))
        sigma_nominal = reaction / area
        E_eff = sigma_nominal / applied_strain
        if not np.isfinite(E_eff):
            return None
        return float(E_eff)
