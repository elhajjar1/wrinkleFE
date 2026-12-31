"""The analysis pipeline: ``WrinkleAnalysis``.

The class's entry points are here: ``run``, the morphology comparison and
the parameter sweep, with the progressive-damage path and the sweep's
helpers.  The rest of a run is in the classes it inherits from, one module
per concern:

- :mod:`~wrinklefe.analysis._czm_path`: the cohesive-zone path;
- :mod:`~wrinklefe.analysis._evaluation`: failure evaluation, load factors
  and retention;
- :mod:`~wrinklefe.analysis._mesh_zones`: the flat mesh and the material
  zones installed in a mesh;
- :mod:`~wrinklefe.analysis._analytical_path`: the closed-form results;
- :mod:`~wrinklefe.analysis._common`: what they share.

Import from :mod:`wrinklefe.analysis`, not from this module.
"""

from __future__ import annotations

import itertools
import logging
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from typing import Any, Literal, cast

import numpy as np

from wrinklefe.analysis._analytical_path import _AnalyticalPathMixin
from wrinklefe.analysis._common import (
    _free_thermal_strain,
    _iterative_solver_kwargs,
    _mechanical_bcs,
    _progressive_ramp_strain,
    _reaction_solve_duplicates_mechanical,
)
from wrinklefe.analysis._config import (
    AnalysisConfig,
    replace_config,
)
from wrinklefe.analysis._czm_path import _CzmPathMixin
from wrinklefe.analysis._results import (
    AnalysisResults,
)
from wrinklefe.analysis._validation import (
    _reject_closed_form_shape_on_fe,
    _reject_fe_only_under_analytical,
)
from wrinklefe.core.laminate import Laminate
from wrinklefe.core.mesh import (
    MeshData,
    MeshShearDiagnostics,
    WrinkleMesh,
    bending_mesh_warning,
)
from wrinklefe.core.morphology import (
    CLOSED_FORM_SHAPES,
    SINGLE_WRINKLE_MODES,
    WrinkleConfiguration,
    WrinklePlacement,
    size_meaning,
)
from wrinklefe.core.wrinkle import (
    GaussianSinusoidal,
    WrinkleProfile,
    WrinkleSurface3D,
)
from wrinklefe.solver.static import StaticSolver

# One logger for the whole package: the name predates the split, and
# log filters and tests address it.
logger = logging.getLogger("wrinklefe.analysis")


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

    Fields derived from *parameter* are derived again unless the user
    pinned them (:func:`~wrinklefe.analysis._config.replace_config`).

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

    Raises
    ------
    ValueError
        If *parameter* is a scalar geometry field that a multi-wrinkle
        configuration ignores.
    """
    overrides: dict[str, Any] = {parameter: value}
    if analytical_only is not None:
        overrides["analytical_only"] = analytical_only
    return replace_config(base_config, **overrides)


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

class WrinkleAnalysis(_CzmPathMixin, _AnalyticalPathMixin):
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

    def _build_wrinkle_config(self) -> WrinkleConfiguration:
        """The wrinkle geometry of the config, centred in the specimen."""
        cfg = self.config
        _reject_closed_form_shape_on_fe(cfg)
        # interface_1 / interface_2 are filled in __post_init__.
        assert cfg.interface_1 is not None and cfg.interface_2 is not None
        # _validate constrained these to the literal sets that
        # WrinkleConfiguration expects.
        amp_profile = cast(
            Literal["constant", "gaussian", "linear"], cfg.amplitude_profile
        )
        amp_axis = cast(Literal["x", "y"], cfg.amplitude_profile_axis)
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
            morphology = cfg.morphology.lower().strip()
            wrinkle_config = WrinkleConfiguration(
                placements,
                decay_mode=(
                    morphology if morphology in ("graded", "uniform")
                    else "default"
                ),
                decay_floor=cfg.decay_floor if morphology == "graded" else 0.0,
                amplitude_profile=amp_profile,
                amplitude_profile_decay_length=cfg.amplitude_profile_decay_length,
                amplitude_profile_axis=amp_axis,
            )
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

        # Through-thickness wrinkle position (item D.5): the graded decay
        # is centred here (0.5 = mid-plane).  Off-mid values place the
        # wrinkle nearer a surface (Li 2025 S-A-2).
        # The wrinkles of a list are centred on their own interfaces.
        if cfg.wrinkles is None:
            wrinkle_config.wrinkle_z_position = float(cfg.wrinkle_z_position)
        wrinkle_config.amplitude_profile_y_center = cfg.domain_width / 2.0
        return wrinkle_config

    def _wrinkle_mesh(
        self, laminate: Laminate, wrinkle_config: WrinkleConfiguration
    ) -> WrinkleMesh:
        """The generator of the wrinkled mesh."""
        cfg = self.config
        return WrinkleMesh(
            laminate=laminate,
            wrinkle_config=wrinkle_config,
            Lx=cfg.domain_length,
            Ly=cfg.domain_width,
            nx=cfg.nx,
            ny=cfg.ny,
            nz_per_ply=cfg.nz_per_ply,
        )

    def mesh_shear_diagnostics(self) -> MeshShearDiagnostics:
        """Whether the wrinkle would invert elements of the FE mesh, and the
        largest amplitude that does not. Builds no mesh and solves nothing."""
        return self._wrinkle_mesh(
            self._build_laminate(), self._build_wrinkle_config()
        ).shear_diagnostics()

    def _warn_if_too_coarse_for_bending(self, mesh: MeshData) -> None:
        """Log :func:`~wrinklefe.core.mesh.bending_mesh_warning`."""
        if self.config.amplitude > 0.0:
            text = bending_mesh_warning(
                self.config.nx, mesh.domain_size[0],
                mesh.loaded_face_area() / mesh.domain_size[1],
            )
            if text is not None:
                logger.warning("%s", text)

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
        else:
            _reject_closed_form_shape_on_fe(cfg)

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

        # 2. Create wrinkle configuration (centered in specimen). None for
        # the shapes that have a closed form only.
        wrinkle_config = (
            None if cfg.morphology in CLOSED_FORM_SHAPES
            else self._build_wrinkle_config()
        )
        results.wrinkle_config = wrinkle_config

        _report("Computing analytical predictions", 0.05)

        # 3. Analytical predictions
        self._compute_analytical(results, wrinkle_config)

        # 3a. Load-path eccentricity and the bending-regime flag (#439),
        # and the eccentric-column bending bound in compression on a
        # whole-thickness wave (#452), a rod, a dent or a hump, which can
        # lower the analytical knockdown set in step 3. Geometry only (the ply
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
        # Only that mode gets here without a wrinkle geometry.
        if analytical_only or wrinkle_config is None:
            _report("Analytical predictions complete", 1.0)
            logger.info(
                "Analysis complete (analytical only): knockdown=%s",
                results.analytical_knockdown,
            )
            return results

        _report("Assembling FE mesh", 0.10)

        # 4. Generate mesh
        mesh = self._wrinkle_mesh(laminate, wrinkle_config).generate()
        self._warn_if_too_coarse_for_bending(mesh)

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
            self._compute_elastic_modulus_retention(results, laminate, mesh)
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
            for each entry in *morphologies*, which all run at its
            amplitude and wavelength.
        morphologies : sequence of str
            Morphology names to compare.
        analytical_only : bool, optional
            If True, skip the FE assembly path for each morphology and
            return only the analytical predictions.  Default ``False``.

        Returns
        -------
        dict[str, AnalysisResults]
            Mapping from morphology name to its results.

        Raises
        ------
        ValueError
            If *base_config* carries a multi-wrinkle ``wrinkles`` list, or
            if the amplitude and the wavelength do not mean the same for
            its morphology and all of *morphologies*: they are the full
            height and twice the length of a rod, a dent and a hump, and
            half the height and the period of a wave.
        """
        if base_config.wrinkles is not None:
            raise ValueError(
                "compare_morphologies varies the named single- or "
                "dual-wrinkle morphology, which a multi-wrinkle 'wrinkles' "
                "list replaces, so every row would describe the same "
                "wrinkles. Drop 'wrinkles' to compare morphologies."
            )
        meant = size_meaning(base_config.morphology)
        for morph in morphologies:
            read_as = size_meaning(str(morph).lower().strip())
            if read_as != meant:
                raise ValueError(
                    "the amplitude and the wavelength do not mean the same "
                    "for the morphologies to compare, so one pair of values "
                    "would describe wrinkles of different sizes. For "
                    f"{base_config.morphology!r}, the morphology of the base "
                    f"configuration, they are {meant}; for {morph!r} they "
                    f"are {read_as}. Compare from a base configuration with "
                    "the morphology and the sizes of the kind of wrinkle "
                    "you compare."
                )
        all_results: dict[str, AnalysisResults] = {}

        for morph in morphologies:
            changes: dict[str, Any] = {"morphology": morph}
            if analytical_only:
                # Build each config on the analytical path too, so an
                # FE-only extra a morphology switches on by itself
                # (tool_flat's surface resin pockets) is not then refused
                # by run(analytical_only=True) (issue #471).
                changes["analytical_only"] = True
            cfg = replace_config(base_config, **changes)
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
        # The ramp brackets fibre failure in the direction of loading
        # (1.8x Xt / E1 in tension, Xc / E1 in compression) unless the
        # config sets its end.
        applied = _progressive_ramp_strain(cfg, laminate)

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

        def _status(run: ProgressiveDamageResult) -> dict:
            stresses = [stress for _strain, stress in run.history]
            # The increment that carried the most (1-based).
            peak_increment = (
                1 + max(range(len(stresses)), key=stresses.__getitem__)
                if stresses else None
            )
            unsettled = [int(i) for i in run.unsettled_increments]
            return {
                "converged": bool(run.converged),
                "unsettled_increments": unsettled,
                "peak_increment": peak_increment,
                # An increment that did not settle after the peak cannot
                # change the strength; one at or before it can.
                "settled_through_peak": not any(
                    peak_increment is None or i <= peak_increment
                    for i in unsettled
                ),
                # False when the load never came down: the ramp ended
                # before the coupon failed.
                "reached_peak": run.reached_peak,
                "failed_at_increment": run.failed_at_increment,
                "n_failed_elements": int(run.n_failed_elements),
            }

        results.progressive_status = {
            "wrinkled": _status(wr), "pristine": _status(pristine),
        }
        for warning in results.progressive_warnings():
            logger.warning("Progressive damage: %s", warning)
        if pristine.peak_stress > 0:
            results.progressive_knockdown = (
                wr.peak_stress / pristine.peak_stress
            )
