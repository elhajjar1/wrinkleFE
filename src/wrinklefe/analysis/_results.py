"""The analysis results: ``AnalysisResults`` and its text summary.

Import from :mod:`wrinklefe.analysis`, not from this module.
"""

from __future__ import annotations

import math
import textwrap
from dataclasses import dataclass

import numpy as np

from wrinklefe.analysis._analytical import NO_ZERO_PLY_BASIS, strength_basis
from wrinklefe.analysis._config import (
    AnalysisConfig,
)
from wrinklefe.core.laminate import Laminate
from wrinklefe.core.mesh import (
    MeshData,
    bending_mesh_warning,
    mesh_resolution_warning,
)
from wrinklefe.core.morphology import (
    CLOSED_FORM_SHAPES,
    WrinkleConfiguration,
    graded_floor_warning,
)
from wrinklefe.core.process import wrap_warning
from wrinklefe.failure.evaluator import LaminateFailureReport
from wrinklefe.solver.czm_history import CzmDamageHistory
from wrinklefe.solver.results import FieldResults

# ======================================================================
# Results
# ======================================================================

def _shape_geometry_lines(cfg: AnalysisConfig) -> list[str]:
    """The same for a rod, a dent, a hump or a strip, whose ``amplitude``
    and ``wavelength`` do not mean what they do for a wave."""
    if cfg.morphology == "strip":
        return [
            f"    Amplitude:       {cfg.amplitude:.3f} mm (half the height)",
            f"    Wavelength:      {cfg.wavelength:.1f} mm (length of the "
            "bump)",
            f"    Strip:           {cfg.strip_plies_above} plies from the "
            f"{cfg.wrinkled_face} face",
            f"    Kept at that face: {cfg.decay_floor:g} of the height",
        ]
    lines = [
        f"    Amplitude:       {cfg.amplitude:.3f} mm (full height)",
        f"    Wavelength:      {cfg.wavelength:.1f} mm (twice the length "
        f"of the bump, {cfg.envelope_width:.2f} mm)",
        f"    Wrinkled face:   {cfg.wrinkled_face}",
    ]
    if cfg.morphology == "rod":
        lines.append(
            f"    Kept at far face: {cfg.decay_floor:g} of the height")
    return lines


def _wrinkle_geometry_lines(cfg: AnalysisConfig) -> list[str]:
    """The wrinkle dimensions a run used, for :meth:`AnalysisResults.summary`.

    A multi-wrinkle run lists its wrinkles; its scalar ``amplitude``,
    ``wavelength`` and ``width`` describe none of them.
    """
    if cfg.morphology in CLOSED_FORM_SHAPES:
        return _shape_geometry_lines(cfg)
    if cfg.wrinkles is None:
        return [
            f"    Amplitude:       {cfg.amplitude:.3f} mm",
            f"    Wavelength:      {cfg.wavelength:.1f} mm",
            f"    Width:           {cfg.width:.1f} mm",
        ]
    lines = [f"    Wrinkles:        {len(cfg.wrinkles)}"]
    lines += [
        f"      {i}: amplitude {spec.amplitude:.3f} mm, wavelength "
        f"{spec.wavelength:.1f} mm, width {spec.width:.1f} mm, "
        f"interface {spec.ply_interface}"
        for i, spec in enumerate(cfg.wrinkles, start=1)
    ]
    return lines


@dataclass
class AnalysisResults:
    """Aggregated results from a complete wrinkle analysis.

    Attributes
    ----------
    config : AnalysisConfig
        The configuration used for this analysis.
    mesh : MeshData
        The generated finite element mesh.
    wrinkle_config : WrinkleConfiguration or None
        The wrinkle configuration object. ``None`` for a shape that has a
        closed form only (``rod``, ``dent``, ``hump``, ``strip``).
    laminate : Laminate
        The laminate definition.
    morphology_factor : float
        Aggregate morphology factor M_f.
    max_angle_rad : float
        Maximum fibre misalignment angle (radians).
    effective_angle_rad : float
        Effective fibre angle theta_eff (radians).
    damage_index : float
        Interlaminar damage index D.
    analytical_knockdown : float
        Analytical combined knockdown factor (the *ultimate* fibre-failure
        KD for tension; the kink-band KD for compression, lowered to the
        eccentric-column bending bound on a whole-thickness wave, a rod, a
        dent or a hump: see ``governing_bound``).
    analytical_onset_knockdown : float or None
        Delamination-onset (first-load-drop) knockdown for tension
        loading, computed from a curved-beam mode I energy criterion
        using ``material.GIc``.  ``None`` when the material does not
        provide both fracture toughnesses or when the loading is
        compression.  Always strictly below
        ``analytical_knockdown``.  **Unvalidated** (issue #463): see
        ``analytical_onset_caveat``.
    analytical_onset_caveat : str or None
        :data:`ONSET_ESTIMATE_CAVEAT` whenever
        ``analytical_onset_knockdown`` is set, else ``None``.
    analytical_strength_MPa : float
        The knockdown times the material's ``Xc`` (compression) or ``Xt``
        (tension), in MPa. ``Xc`` and ``Xt`` are the strengths of a
        0-degree ply, so this is the laminate's failure stress for a
        unidirectional laminate only; see
        :attr:`analytical_strength_basis`. For any other layup, apply
        ``analytical_knockdown`` to the laminate's own pristine strength.
    load_path_eccentricity_mm, load_path_eccentricity_ratio : float or None
        How far the wrinkle moves the laminate's load path: the largest
        offset of the section's axial-stiffness-weighted centroid from
        that of the flat laminate (mm), and that offset over the laminate
        thickness (``e / t``). For a rod, a dent and a hump, the offset of
        the middle of the section. ``None`` for a strip, whose offset is
        not computed. See :mod:`wrinklefe.core.eccentricity`.
    bending_dominated : bool
        ``True`` for a compression analysis whose ``e / t`` is at or above
        :data:`~wrinklefe.core.eccentricity.ECCENTRICITY_REGIME_THRESHOLD`:
        the section bends as well as kinks (issue #439).
    whole_thickness_wave : bool or None
        Whether both outer surfaces follow the load path, i.e. the
        wrinkle is a whole-thickness wave rather than a one-sided trough
        or an embedded wrinkle
        (:attr:`~wrinklefe.core.eccentricity.LoadPathEccentricity.whole_thickness`).
        Geometry, loading-independent (issue #452).
    bending_bound_applied : bool
        ``True`` when the eccentric-column bending bound was compared: a
        compression analysis of a ``whole_thickness_wave``, a rod, a dent
        or a hump, at any eccentricity (issue #565; before it, only when
        ``bending_dominated``). ``analytical_knockdown`` is then
        ``min(kink_band_knockdown, bending_knockdown)``, and
        ``governing_bound`` says which of the two it is. A
        bending-dominated result without it (a ``tool_flat`` trough) keeps
        the advice to run FE on the measured profile (issue #452).
    bending_knockdown : float or None
        The bound, :func:`~wrinklefe.core.eccentricity.bending_knockdown`
        ``= (t_c / t_0) / (1 + 6 e / t_c)``, when it was applied; else
        ``None``.
    kink_band_knockdown : float or None
        The compression knockdown before the bound: the kink-band value,
        or the penetration-gate value when a gate is configured. ``None``
        for tension.
    governing_bound : str or None
        Which compression bound sets ``analytical_knockdown``:
        ``"kink_band"`` or ``"bending"``. ``None`` for tension, which the
        bound does not touch.
    manufacturing_process : str
        The config's ``manufacturing_process`` (issue #445).
    process_out_of_scope, process_scope_caveat : bool, str or None
        Whether that process is outside the validated scope
        (:func:`wrinklefe.core.process.process_in_scope`), and the warning
        that goes with it. Reporting only.
    gate_out_of_scope, gate_scope_caveat : bool, str or None
        Whether a penetration-gate preset is applied outside the material
        system or process it was fitted to, and the warning. Reporting
        only.
    layup_out_of_scope, layup_scope_caveat : bool, str or None
        Whether the closed-form strength models were asked about a wrinkle
        in a layup without a 0-degree ply, for which they return no
        strength loss, and the warning (issue #573). Reporting only.
    field_results : FieldResults or None
        FE solution fields (displacement, stress, strain).
    failure_report : LaminateFailureReport or None
        First-ply failure of the **flat (pristine) laminate** at the
        applied load, by classical lamination theory.  Its failure
        indices and load factors refer to the applied strain (or
        ``load_state``), but not to the wrinkle: the same laminate gives
        the same report for any wrinkle.  ``None`` on an analytical-only
        run without a thermal load.
    fe_failure_report : LaminateFailureReport or None
        First-ply failure of the **wrinkled laminate** from the FE stress
        field at the applied load: for each ply, the largest element
        failure index (the element mean over its Gauss points), its mode,
        and the factor on the applied load at which that ply first fails.
        The smallest of those factors is the laminate's first-ply load
        factor, which ``retention_factors`` is formed from.  This is the per-ply
        answer for the part as modelled.  ``None`` without an FE solve.
    fe_failure_report_pristine : LaminateFailureReport or None
        The same for the flat FE baseline the retention factors are formed
        against, so the two compare like with like: for each criterion the
        ratio of their first-ply load factors, wrinkled over flat, is
        ``retention_factors``.
    failure_indices : dict or None
        Per-criterion FE failure index fields.
    """

    config: AnalysisConfig
    mesh: MeshData | None = None
    wrinkle_config: WrinkleConfiguration | None = None
    laminate: Laminate | None = None

    # Analytical predictions
    morphology_factor: float = 1.0
    max_angle_rad: float = 0.0
    effective_angle_rad: float = 0.0
    mesh_max_angle_rad: float = 0.0  # max fiber angle from FE mesh (accounts for decay)
    damage_index: float = 0.0
    analytical_knockdown: float = 1.0
    analytical_modulus_knockdown: float = 1.0
    """Analytical axial Young's-modulus (stiffness) knockdown
    ``E_x / E_x0`` — a closed-form CLT membrane series-average of the
    off-axis lamina modulus over the wrinkle profile. Populated for
    arbitrary layups and multi-wrinkle layouts: the unidirectional
    single-wrinkle case uses the scalar :func:`_profile_modulus_knockdown`,
    everything else the laminate generalization
    :func:`_laminate_modulus_knockdown` (which reduces to the UD result for
    ``[0]_n``). Stays ``1.0`` only for a degenerate (zero-amplitude)
    wrinkle. Loading-independent; the closed-form companion to the FE
    :attr:`modulus_retention`."""
    analytical_onset_knockdown: float | None = None
    # Issue #463: the onset estimate is unvalidated; this travels with it.
    analytical_onset_caveat: str | None = None
    analytical_strength_MPa: float = 0.0
    # Kink-band strain budget the analytical path used: the layup
    # confinement model, blended towards ``S12 / Xc`` on the peak-angle
    # path as the share of 0-deg plies rises from 40 % to 87.5 % (issues
    # #451, #569), or the gate's ``gamma_Y``.
    gamma_Y_eff: float = 0.02
    # Load-path eccentricity (issue #439): geometry, loading-independent.
    # None for a strip, for which it is not computed.
    load_path_eccentricity_mm: float | None = 0.0
    load_path_eccentricity_ratio: float | None = 0.0
    bending_dominated: bool = False
    # Eccentric-column bending bound (issue #452).
    whole_thickness_wave: bool | None = False
    bending_bound_applied: bool = False
    bending_knockdown: float | None = None
    kink_band_knockdown: float | None = None
    governing_bound: str | None = None
    # Manufacturing-process scope (issue #445): reporting only.
    manufacturing_process: str = "unspecified"
    process_out_of_scope: bool = False
    process_scope_caveat: str | None = None
    gate_out_of_scope: bool = False
    gate_scope_caveat: str | None = None
    layup_out_of_scope: bool = False
    layup_scope_caveat: str | None = None
    # Tension mechanism decomposition (only for tension loading)
    tension_mechanisms: dict | None = None  # {kd_matrix, kd_oop, kd_0, mode, ...}

    # FE results
    field_results: FieldResults | None = None
    failure_report: LaminateFailureReport | None = None
    fe_failure_report: LaminateFailureReport | None = None
    fe_failure_report_pristine: LaminateFailureReport | None = None
    failure_indices: dict | None = None
    failure_modes: dict | None = None  # {criterion: (n_elem, n_gauss) str array}

    #: FE strength retention per criterion: the wrinkled laminate's
    #: first-ply load factor over the flat baseline's, capped at 1.  It
    #: does not depend on the applied strain (issue #503).  Under
    #: displacement control it is a ratio of failure strains; times the
    #: modulus retention it is a ratio of failure stresses.
    retention_factors: dict | None = None  # {criterion_name: float}
    #: The flat baseline's maximum failure index at the applied load.
    baseline_fi: dict | None = None  # {criterion_name: float} pristine max FI
    #: Criteria whose retention factor is **not meaningful** because the
    #: pristine baseline cannot fail under this criterion: its first-ply
    #: load factor is infinite or enormous, so the ratio ``wrinkled /
    #: pristine`` collapses to ~0 -- reading
    #: as "no strength retained" when the truth is "this comparison is
    #: undefined here". The numeric value is still reported (nothing
    #: silently changes shape), but consumers should check this first.
    #: (LaRC05 used to trigger this on unidirectional layups, when its
    #: kinking mode lacked the Xc-calibrated intrinsic misalignment and a
    #: flat UD coupon could not kink; it no longer does.)
    retention_degenerate: dict | None = None  # {criterion_name: bool}

    # Proportional load factor (issue #275).  Populated only when
    # ``AnalysisConfig.load_state`` is set — the general-load-state
    # answer to "how much strength is left".
    load_state_factor: float | None = None
    """Scalar the whole :attr:`AnalysisConfig.load_state` is multiplied by
    to reach first failure on the **wrinkled** coupon: ``max FI(lambda
    sigma) = 1``.  ``lambda > 1`` means the applied state is survivable
    with that much margin; ``lambda < 1`` means it already fails.

    This is the combined-load generalisation of a strength: scaling the
    whole state proportionally is what "how much of this load can it
    take" means when the load is not a single number.  For a uniaxial
    state it reduces to the usual definition.  It is the first-ply load
    factor of :attr:`fe_failure_report`, the smallest over the criteria,
    with any cure stress held fixed.  ``None`` when no load state was
    given, or when no ply can fail.

    NOTE the name: ``load_factor`` alone is already taken in this package
    for the **CLT first-ply-failure** factor (``1 / FI``, see
    ``failure/evaluator.py`` and the top-level ``load_factor`` key of
    ``results_to_dict``).  That is a different quantity computed on a
    different path, so this one is named for what it scales.  Do not
    shorten it back."""

    load_state_factor_pristine: float | None = None
    """The same factor for the flat (no-wrinkle) baseline, solved under
    the identical load state."""

    load_state_factor_knockdown: float | None = None
    """``load_factor / load_state_factor_pristine`` — the strength knockdown
    under the general load state.  Reduces to the uniaxial strength
    knockdown when the state is uniaxial."""

    # Modulus retention (E_wrinkled / E_pristine from FE)
    modulus_retention_failed: bool = False
    """``True`` when the local-σ₁₁ modulus-retention computation raised and
    :attr:`modulus_retention` was forced to the ``1.0`` fallback. Lets callers
    distinguish a genuine no-knockdown ``1.0`` from a failed computation (see
    also the WARNING logged with ``exc_info`` when this fires)."""

    modulus_retention: float = 1.0
    """FE axial-modulus retention from the **local** fibre-direction-stress
    proxy: ``E_eff = <σ₁₁> / ε_applied`` (mean element-frame σ₁₁ over the
    coupon), wrinkled vs pristine.  Because it averages the *local* fibre
    stress rather than the coupon's axial stress, it misses the load carried
    across inclined fibres: within 1 % of the global value on most wrinkles,
    up to 9 % below it on a steep through-thickness wave.  Kept for backward
    compatibility; prefer :attr:`modulus_retention_global` for the
    coupon-level stiffness knockdown.

    Unlike :attr:`modulus_retention_global` — which is solved at
    ``delta_T = 0`` on purpose — this proxy is derived from the single
    thermally loaded stress field, so with ``AnalysisConfig.delta_T != 0``
    both sides of its wrinkled/pristine ratio carry the cure residual
    stress (issue #273 Stage 2).  The offset largely cancels in the ratio
    but not exactly, so the two modulus numbers can move apart under a
    thermal load; the reaction-based one is the stiffness measurement."""

    modulus_retention_global_failed: bool = False
    """``True`` when the global reaction-based modulus-retention computation
    raised and :attr:`modulus_retention_global` was forced to the ``1.0``
    fallback (a WARNING is logged with ``exc_info`` when this fires)."""

    modulus_retention_global: float = 1.0
    """FE axial-modulus retention from the **global** reaction response:
    ``E_eff = σ_nominal / ε_applied`` with
    ``σ_nominal = R / A`` — the total axial reaction on the loaded
    (``x_max``) face over the area of that face — computed
    wrinkled vs pristine to give a true coupon-level ``E_x / E_x0``.

    This reuses the same reaction-based nominal-stress pattern as the
    progressive-damage solver (``reaction = sum((K @ u)[xmax_dofs])`` over
    the loaded-face x-DOFs).  Unlike the local σ₁₁ proxy in
    :attr:`modulus_retention`, it captures load redistribution around the
    wrinkle, so it matches the measured modulus knockdown more closely (and
    is correspondingly lower for a wrinkled coupon)."""

    # ------------------------------------------------------------------
    # Progressive-damage results — populated when
    # AnalysisConfig.enable_progressive_damage = True.
    # ------------------------------------------------------------------
    progressive_strength_MPa: float = 0.0
    """Predicted ultimate compressive strength of the wrinkled coupon
    (peak carried nominal stress over the load history, MPa)."""

    progressive_pristine_strength_MPa: float = 0.0
    """Predicted ultimate strength of the pristine (flat) baseline, MPa."""

    progressive_knockdown: float = 1.0
    """Progressive-damage strength knockdown
    ``progressive_strength_MPa / progressive_pristine_strength_MPa``."""

    progressive_history: list | None = None
    """``(applied_strain, nominal_stress)`` samples for the wrinkled run."""

    progressive_status: dict | None = None
    """How each progressive run ended: ``{"wrinkled": {...}, "pristine":
    {...}}``, each with

    - ``converged`` — the damage iteration settled at every load
      increment.  ``False`` means that at one increment or more
      (``unsettled_increments``), elements were still failing when the
      iteration limit was reached, so the stress recorded there is not an
      equilibrium value;
    - ``settled_through_peak`` — none of those increments is at or before
      ``peak_increment``, the increment that carried the most.  The
      post-peak cascade often does not settle, and that leaves the
      strength as it is; an unsettled increment at or before the peak
      does not;
    - ``reached_peak`` — the load had peaked before the strain ramp ended.
      ``False`` means the largest carried stress is the last sample: the
      "strength" is then the stress at the end of the ramp, not a failure
      load;
    - ``failed_at_increment`` — the increment of the first failure, or
      ``None`` if nothing failed;
    - ``n_failed_elements``.

    ``None`` without a progressive run.  See
    :attr:`progressive_converged`, :attr:`progressive_reached_peak` and
    :meth:`progressive_warnings`."""

    # ------------------------------------------------------------------
    # CZM results — only populated when AnalysisConfig.enable_czm = True.
    # ------------------------------------------------------------------
    czm_damage: np.ndarray | None = None
    """Cohesive damage variable per (interface element, Gauss point).
    Shape ``(n_iface_elems, n_gauss)``."""

    czm_separation: np.ndarray | None = None
    """Displacement jump in the local cohesive frame per (interface
    element, Gauss point, component).  Shape ``(n_iface_elems, n_gauss,
    3)`` with components ``(delta_n, delta_s, delta_t)``."""

    czm_traction: np.ndarray | None = None
    """Cohesive traction in the local frame at each Gauss point.  Shape
    ``(n_iface_elems, n_gauss, 3)``."""

    czm_energy_dissipated: float | None = None
    """Total cohesive energy dissipated across all interfaces (N*mm)."""

    czm_energy_per_interface: dict[int, float] | None = None
    """Per-interface dissipated energy keyed by ply-interface index."""

    czm_crack_length_per_interface: dict[int, float] | None = None
    """Per-interface crack length (in mm) keyed by ply-interface index.
    Computed as the in-plane area of elements with ``damage > 0.99``,
    divided by the mesh width (so the reported quantity has units of
    length along the wrinkle/crack direction)."""

    czm_load_displacement: np.ndarray | None = None
    """``(n_inc, 2)`` array of ``(lambda, ||u||)`` samples from the
    incremental Newton-Raphson run."""

    czm_converged: bool | None = None
    #: Fraction of the applied strain the last converged increment
    #: reached: 1.0 for a completed run, less when it stopped early (the
    #: stresses, displacements and failure indices are those of that
    #: increment). ``None`` without a cohesive-zone solve.
    czm_load_fraction: float | None = None
    """Whether every load increment converged."""

    czm_failure_diagnostics: dict | None = None
    """Diagnostics record for the first load increment that failed to
    converge (``None`` when the CZM solve converged or was not run).  Carries
    the increment index / load fraction, iteration count, final residual /
    BC-violation / step norms, the tail of the residual history, line-search
    status, and a classified ``failure_reason``.  See
    :meth:`wrinklefe.solver.nonlinear.NewtonRaphsonSolver._record_increment_diag`."""

    czm_failure_hint: str | None = None
    """A single actionable tuning hint derived from
    :attr:`czm_failure_diagnostics` (``None`` when converged).  Names the knob
    to reach for — ``czm_n_load_increments``, ``czm_newton_tol``, the applied
    strain, or the Newton iteration cap."""

    czm_interfaces_used: list[int] | None = None
    """Ply-interface indices that actually received cohesive elements."""

    czm_delamination_report: LaminateFailureReport | None = None
    """Delamination failure report shaped like the other failure
    criteria, populated by :mod:`wrinklefe.failure.delamination`."""

    czm_element_centroids: np.ndarray | None = None
    """``(n_iface_elems, 2)`` array of in-plane ``(x, y)`` centroids of the
    cohesive interface elements, in the reference (undeformed) configuration.

    Populated alongside the other ``czm_*`` fields by ``_run_czm_path`` so
    that visualization wrappers (e.g.
    :func:`wrinklefe.viz.czm_overview_figure`) can colour the interface
    plane without needing access to the assembler / cohesive-element list.
    Same row order as ``czm_damage``."""

    czm_damage_history: CzmDamageHistory | None = None
    """Per-load-increment record of the interface damage (issue #453): the
    carried nominal stress, maximum / mean damage, damaged and fully
    separated interface area and the initiation index after every converged
    increment. Its :meth:`~wrinklefe.solver.czm_history.CzmDamageHistory.initiation`
    and :meth:`~wrinklefe.solver.czm_history.CzmDamageHistory.separation`
    give the load at delamination onset. ``None`` unless the CZM path ran."""

    def _first_ply_failure_lines(self) -> list[str]:
        """The summary's first-ply-failure block, or ``[]`` with no report.

        One line per report that exists: the wrinkled laminate and its
        flat baseline from the FE field, then the pristine laminate by
        lamination theory.  Each gives the factor on the applied load at
        which the first ply fails, with the criterion, ply and mode.
        """
        def entry(report: LaminateFailureReport | None) -> str | None:
            if report is None or not report.fpf:
                return None
            criterion = report.critical_criterion or next(iter(report.fpf))
            data = report.fpf.get(criterion, {})
            factor = data.get("load_factor")
            shown = (
                f"{factor:.3f}"
                if factor is not None and math.isfinite(factor)
                else "not reached"
            )
            where = f"{criterion}, ply {data.get('ply', 0)}"
            if data.get("mode"):
                where += f", {data['mode']}"
            return f"{shown}  ({where})"

        rows = [
            (label, text)
            for label, text in (
                ("Wrinkled laminate (FE):", entry(self.fe_failure_report)),
                ("Flat baseline (FE):",
                 entry(self.fe_failure_report_pristine)),
                ("Pristine laminate (CLT):", entry(self.failure_report)),
            )
            if text is not None
        ]
        if not rows:
            return []
        out = ["  First ply failure (factor on the applied load):"]
        out.extend(f"    {label:<25s}{text}" for label, text in rows)
        if self.retention_factors:
            undefined = self.retention_degenerate or {}
            ratios = ", ".join(
                f"{name} undefined" if undefined.get(name)
                else f"{name} {value:.4f}"
                for name, value in self.retention_factors.items()
            )
            out.append(f"    {'FE strength retention:':<25s}{ratios}")
            for warning in self.retention_warnings():
                out.extend(wrap_warning("strength retention", warning))
        if self.fe_failure_report is not None:
            out.extend([
                "    FE strength is indicative, not an allowable: its "
                "accuracy depends on",
                "    the laminate and the loading. See "
                "docs/interpreting_results.md.",
            ])
        return out

    def retention_warnings(self) -> list[str]:
        """Why a strength retention is undefined, in words.

        Empty when every criterion has one. A retention flagged in
        :attr:`retention_degenerate` is reported as 0, which reads as a
        wrinkle that takes all the strength.
        """
        flagged = sorted(
            name for name, flag in (self.retention_degenerate or {}).items()
            if flag
        )
        if not flagged:
            return []
        report = self.fe_failure_report_pristine
        factors = {
            name: float(entry["load_factor"])
            for name, entry in (report.fpf if report else {}).items()
        }
        cured_out = [name for name in flagged if factors.get(name) == 0.0]
        warnings = []
        if cured_out:
            warnings.append(
                f"The cure stress of delta_T = {self.config.delta_T:g} fails "
                "a ply of the flat laminate before any load is applied "
                f"({', '.join(cured_out)}). There is no strength to retain, "
                "so the FE strength retention is undefined, not zero. Check "
                "delta_T and the expansion coefficients."
            )
        rest = [name for name in flagged if name not in cured_out]
        if rest:
            warnings.append(
                "The flat laminate cannot fail under this load by "
                f"{', '.join(rest)}, so its FE strength retention is "
                "undefined, not zero. Use the analytical knockdown (or the "
                "penetration gate for a unidirectional laminate) instead."
            )
        return warnings

    def mesh_warning(self) -> str | None:
        """Whether the elements are too long for this wrinkle, in words.

        ``None`` when they are not, or without a finite-element solution.
        """
        cfg = self.config
        waves = [(s.amplitude, s.wavelength) for s in cfg.wrinkles or ()] or [
            (cfg.amplitude, cfg.wavelength)]
        lengths = [length for height, length in waves if height > 0.0]
        if self.field_results is None or not lengths:
            return None
        return mesh_resolution_warning(
            cfg.nx, cfg.domain_length, lengths
        ) or bending_mesh_warning(
            cfg.nx, cfg.domain_length,
            len(cfg.angles or ()) * cfg.ply_thickness,
        )

    def graded_warning(self) -> str | None:
        """Whether a ``graded`` knockdown is too high for the wave it
        describes (:func:`~wrinklefe.core.morphology.graded_floor_warning`),
        in words."""
        cfg = self.config
        if (
            cfg.wrinkles is not None or cfg.penetration_gate is not None
            or cfg.amplitude <= 0.0
        ):
            return None
        return graded_floor_warning(
            cfg.morphology, cfg.decay_floor, cfg.loading)

    def validity_warnings(self) -> list[str]:
        """What a reader has to know before using the numbers.

        The warnings about this run's inputs that are not about its
        accuracy in general: a layup the closed-form models do not cover, a
        graded wrinkle that is a whole-thickness wave, a mesh too coarse for
        the wrinkle and an undefined strength retention. The NCR summary
        prints them above its numbers.
        """
        named = (
            ("Layup outside the scope of the closed-form models",
             self.layup_scope_caveat),
            ("Graded wrinkle through the whole thickness",
             self.graded_warning()),
            ("Mesh too coarse for this wrinkle", self.mesh_warning()),
            *(("Strength retention undefined", text)
              for text in self.retention_warnings()),
        )
        return [f"{title}: {text}" for title, text in named if text]

    @property
    def analytical_strength_basis(self) -> str:
        """What ``analytical_strength_MPa`` is the strength of.

        ``"laminate"`` for a unidirectional laminate, ``"no 0-degree ply"``
        for a layup without one, ``"0-degree ply"`` for any other layup.
        """
        return strength_basis(self.config.angles)

    @property
    def progressive_converged(self) -> bool | None:
        """Whether the damage iteration settled at every increment up to
        the peak, in both progressive runs: whether the strengths are
        converged values.  Increments after the peak may still be
        unsettled (``progressive_status[run]["converged"]``); they do not
        change the strength.  ``None`` without a progressive run, or for a
        result archived before the status was recorded."""
        return self._progressive_flag("settled_through_peak")

    @property
    def progressive_reached_peak(self) -> bool | None:
        """Whether the load had peaked before the ramp ended, in both
        progressive runs.  ``None`` as for :attr:`progressive_converged`."""
        return self._progressive_flag("reached_peak")

    def _progressive_flag(self, key: str) -> bool | None:
        status = self.progressive_status
        if not status:
            return None
        return all(bool(run.get(key, True)) for run in status.values())

    def progressive_warnings(self) -> list[str]:
        """What is wrong with the progressive-damage numbers, in words.

        Empty when both runs converged and peaked, and when there was no
        progressive run.  Each entry names the run it is about, because
        the remedy differs: an unsettled damage iteration wants more load
        increments, a ramp that ended before the peak wants a larger
        ``progressive_max_strain``.  A wrinkled coupon in tension can go
        on taking load however long the ramp, because failed elements
        keep a residual stiffness; its number is then not a strength
        (see the results guide).
        """
        status = self.progressive_status
        if not status:
            return []
        names = {"wrinkled": "wrinkled run", "pristine": "pristine baseline"}

        def which(key: str) -> list[str]:
            return [
                names.get(run, run) for run, flags in status.items()
                if not bool(flags.get(key, True))
            ]

        warnings: list[str] = []
        unsettled = which("settled_through_peak")
        if unsettled:
            warnings.append(
                "the damage iteration did not settle at an increment at "
                f"or before the peak ({' and '.join(unsettled)}), so the "
                "strength is not a converged value. Use more increments "
                "(progressive_n_increments)."
            )
        rising = which("reached_peak")
        if rising:
            warnings.append(
                "the load was still rising when the strain ramp ended "
                f"({' and '.join(rising)}), so that strength is the "
                "stress at the end of the ramp, not a failure load, and "
                "the knockdown does not compare two strengths. Set "
                "progressive_max_strain beyond the failure strain."
            )
        return warnings

    def summary(self) -> str:
        """Generate a comprehensive text summary.

        Returns
        -------
        str
            Multi-line summary of all analysis results.
        """
        cfg = self.config
        lines = [
            "=" * 65,
            "  WrinkleFE Analysis Results",
            "=" * 65,
            "",
            "  Configuration:",
            f"    Morphology:      {cfg.morphology}",
            *_wrinkle_geometry_lines(cfg),
            f"    Amplitude profile: {cfg.amplitude_profile} "
            f"(d={cfg.amplitude_profile_decay_length}, "
            f"axis={cfg.amplitude_profile_axis})"
            + ("" if cfg.amplitude_profile == "constant"
               else ", shapes the FE mesh only"),
            f"    Loading:         {cfg.loading}",
            f"    Applied strain:  {cfg.applied_strain:.4f}",
            "",
            "  Analytical Predictions:",
            f"    Morphology factor M_f:  {self.morphology_factor:.4f}",
            f"    Max angle theta_max:    {np.degrees(self.max_angle_rad):.2f} deg "
            f"({self.max_angle_rad:.4f} rad)",
            f"    Effective angle:        {np.degrees(self.effective_angle_rad):.2f} deg "
            f"({self.effective_angle_rad:.4f} rad)",
            f"    Damage index D:         {self.damage_index:.4f}",
            f"    Combined knockdown:     {self.analytical_knockdown:.4f}",
            f"    Modulus knockdown:      {self.analytical_modulus_knockdown:.4f}",
            *(
                ["      (from the ply angles, not the changed section; "
                 "untested for this shape)"]
                if cfg.morphology in CLOSED_FORM_SHAPES else []
            ),
            *(
                [f"    Predicted strength:     "
                 f"{self.analytical_strength_MPa:.1f} MPa"]
                if self.analytical_strength_basis == "laminate" else
                ["    Predicted strength:     none (no 0-degree ply)"]
                if self.analytical_strength_basis == NO_ZERO_PLY_BASIS else
                [f"    0-degree ply strength:  "
                 f"{self.analytical_strength_MPa:.1f} MPa",
                 "      (not the laminate's: apply the knockdown to its own "
                 "pristine strength)"]
            ),
            "    Load-path eccentricity: not computed for a strip"
            if self.load_path_eccentricity_ratio is None else
            f"    Load-path eccentricity: e/t = "
            f"{self.load_path_eccentricity_ratio:.3f} "
            f"(e = {self.load_path_eccentricity_mm:.3f} mm)",
        ]
        if self.governing_bound is not None:
            # Issue #452: which compression bound set the knockdown.
            bound = f"    Governing bound:        {self.governing_bound}"
            if self.bending_knockdown is not None:
                bound += (
                    f" (kink-band {self.kink_band_knockdown:.4f}, "
                    f"bending {self.bending_knockdown:.4f})"
                )
            lines.append(bound)
        from wrinklefe.core.eccentricity import bending_caveat

        caveat = bending_caveat(
            self.bending_dominated, self.bending_bound_applied,
            self.governing_bound,
        )
        if caveat is not None:
            if not self.bending_dominated:
                label = "WARNING (bending bound governs): "
            elif self.bending_bound_applied:
                label = "WARNING (bending-dominated, bending bound applied): "
            else:
                label = "WARNING (bending-dominated): "
            lines.extend(textwrap.wrap(
                label + str(caveat),
                width=61, initial_indent="    ", subsequent_indent="    ",
            ))
        if self.manufacturing_process != "unspecified":
            from wrinklefe.core.process import parse_process

            lines.append(
                "    Manufacturing process:  "
                + parse_process(self.manufacturing_process).label
            )
        graded = self.graded_warning()
        if graded:
            lines.extend(wrap_warning("graded wrinkle", graded))
        if self.layup_scope_caveat:
            lines.extend(wrap_warning(
                "layup out of scope", self.layup_scope_caveat,
            ))
        if self.process_scope_caveat or self.gate_scope_caveat:
            if self.process_scope_caveat:
                lines.extend(wrap_warning(
                    "process out of scope", self.process_scope_caveat,
                ))
            if self.gate_scope_caveat:
                lines.extend(wrap_warning(
                    "gate out of scope", self.gate_scope_caveat,
                ))

        # Thermal / cure-residual load (issue #273). Emitted only
        # when a temperature change is set, so the default summary is
        # unchanged. The sign convention is restated inline because a
        # reader who mistakes it flips the residual matrix stress from
        # tension to compression.
        if cfg.delta_T != 0.0:
            sense = "cool-down from" if cfg.delta_T < 0 else "heat-up above"
            lines.extend([
                "",
                "  Thermal / cure-residual load:",
                f"    delta_T: {cfg.delta_T:+.1f} deg C "
                f"({sense} the stress-free/cure state)",
                "    Applied to the CLT ply stresses and first-ply-failure "
                "report,",
                "    and to the FE fields via the element thermal "
                "initial-strain",
                "    load vector (issue #273).  The measured modulus is "
                "solved at",
                "    delta_T = 0 — a residual load offset is not a "
                "stiffness change.",
            ])

        if self.mesh is not None:
            lines.extend([
                "",
                "  Mesh:",
                f"    Nodes:    {self.mesh.n_nodes}",
                f"    Elements: {self.mesh.n_elements}",
                f"    DOFs:     {self.mesh.n_dof}",
            ])

        if self.field_results is not None:
            max_disp, _ = self.field_results.max_displacement()
            lines.extend([
                "",
                "  FE Results:",
                f"    Max displacement: {max_disp:.6e} mm",
                f"    Modulus retention (local σ₁₁):  "
                f"{self.modulus_retention:.4f}"
                + (
                    "  (computation failed — fallback)"
                    if self.modulus_retention_failed
                    else ""
                ),
                f"    Modulus retention (global E_x): "
                f"{self.modulus_retention_global:.4f}"
                + (
                    "  (computation failed — fallback)"
                    if self.modulus_retention_global_failed
                    else ""
                ),
            ])
            coarse = self.mesh_warning()
            if coarse:
                lines.extend(wrap_warning("mesh too coarse", coarse))

        fpf_lines = self._first_ply_failure_lines()
        if fpf_lines:
            lines.extend(["", *fpf_lines])

        if self.progressive_history is not None or self.czm_damage is not None:
            lines.extend([
                "",
                "  RESEARCH OUTPUTS - not design values, see",
                "  docs/interpreting_results.md (Research outputs):",
            ])

        if self.progressive_history is not None:
            lines.extend([
                "",
                "  Progressive Damage (ultimate strength):",
                f"    Wrinkled strength:  {self.progressive_strength_MPa:.1f} MPa",
                f"    Pristine strength:  "
                f"{self.progressive_pristine_strength_MPa:.1f} MPa",
                f"    Strength knockdown: {self.progressive_knockdown:.4f}",
            ])
            for warning in self.progressive_warnings():
                wrapped = textwrap.wrap(
                    f"WARNING: {warning}", width=61,
                    subsequent_indent="  ",
                )
                lines.extend(f"    {line}" for line in wrapped)

        if self.czm_damage is not None:
            max_d = float(np.max(self.czm_damage)) if self.czm_damage.size else 0.0
            mean_d = float(np.mean(self.czm_damage)) if self.czm_damage.size else 0.0
            energy = (
                self.czm_energy_dissipated
                if self.czm_energy_dissipated is not None
                else 0.0
            )
            iface_str = (
                ",".join(str(i) for i in self.czm_interfaces_used)
                if self.czm_interfaces_used else "(none)"
            )
            lines.extend([
                "",
                "  Cohesive Zone Modeling (delamination):",
                f"    Interfaces:        {iface_str}",
                f"    Max damage:        {max_d:.4f}",
                f"    Mean damage:       {mean_d:.4f}",
                f"    Energy dissipated: {energy:.4e} N*mm",
                f"    Converged:         {self.czm_converged}",
            ])
            if self.czm_load_fraction is not None and self.czm_load_fraction < 1.0:
                lines.append(
                    "    Stopped early:     the stresses and failure indices "
                    f"are at {self.czm_load_fraction:.1%} of the applied strain"
                )
            hist = self.czm_damage_history
            onset = hist.initiation() if hist is not None else None
            if hist is not None and onset is not None:
                tag = " (extrapolated past the ramp)" if onset.extrapolated else ""
                lines.append(
                    f"    Damage onset:      {onset.nominal_stress:.1f} MPa "
                    f"at strain {onset.applied_strain:+.5f}{tag}"
                )
                if onset.location is not None:
                    x_rel = (
                        (onset.location[0] - hist.x_min)
                        / (hist.x_max - hist.x_min)
                        if hist.x_max > hist.x_min else float("nan")
                    )
                    lines.append(
                        f"    Onset location:    x/L = {x_rel:.2f}, "
                        f"z = {onset.location[2]:+.3f} mm"
                    )
                if onset.at_loaded_end:
                    # The first point to initiate sits at a loaded end of
                    # the model coupon: the uniform end displacement, not
                    # the wrinkle, set this load (issue #465).
                    gauge = hist.gauge_initiation()
                    gauge_txt = (
                        f"{gauge.nominal_stress:.1f} MPa"
                        if gauge is not None else "not available"
                    )
                    lines.append(
                        "    Note:              the onset is at a loaded end "
                        "of the model (within one laminate thickness), set by "
                        "the end boundary condition, not the wrinkle. "
                        f"Gauge-section onset: {gauge_txt}."
                    )
            # When the solve did not converge, surface the actionable
            # tuning hint right below the convergence flag so a CLI /
            # summary reader learns which knob to turn.
            if self.czm_converged is False and self.czm_failure_hint:
                lines.append(f"    Hint:              {self.czm_failure_hint}")

        lines.append("=" * 65)
        return "\n".join(lines)
