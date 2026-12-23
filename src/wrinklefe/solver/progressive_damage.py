"""Progressive-damage load-stepping solver for wrinkled laminates.

The linear FE path reports a *first-ply* failure index at a single
applied strain — it cannot follow damage past initiation, so its
knockdown is a first-ply retention, not an ultimate-strength ratio.
This module carries the
solve to **ultimate load** by ramping the applied strain in increments
and, at each increment, iterating an equilibrium loop that:

1. assembles and solves the linear system with the *current* (possibly
   degraded) per-element materials,
2. recovers the element stresses and evaluates the LaRC05 failure index,
3. degrades every newly-failed element (ply-discount stiffness
   reduction, by failure-mode family) and re-solves,

until no further elements fail at that strain.  The nominal carried
stress ``sigma = R / A`` (reaction on the loaded face over its area) is
recorded per increment; its **peak over the loading history is the
predicted ultimate strength**.  The wrinkle/resin-pocket knockdown is
then ``sigma_peak(wrinkled) / sigma_peak(pristine)``.

This reuses :class:`~wrinklefe.solver.static.StaticSolver` for each
linear solve and the per-element material override on
:class:`~wrinklefe.core.mesh.MeshData` (so resin-pocket and damaged
materials compose) and degrades via
:class:`~wrinklefe.failure.progressive.PlyDiscount`.

References
----------
- Li, X. et al. (2024). Composites Science and Technology 256, 110762
  (3-D progressive damage of wrinkled UD glass/epoxy).
- Lapczyk, I. & Hurtado, J.A. (2007). Composites Part A 38(11), 2333.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from wrinklefe.core._checks import require_count, require_finite
from wrinklefe.core.laminate import Laminate
from wrinklefe.core.material import OrthotropicMaterial
from wrinklefe.core.mesh import MeshData
from wrinklefe.failure.base import FailureResult
from wrinklefe.failure.evaluator import FailureEvaluator
from wrinklefe.failure.larc05 import UNCONSTRAINED, with_resin
from wrinklefe.failure.load_factors import ply_load_factors
from wrinklefe.failure.progressive import PlyDiscount
from wrinklefe.solver.boundary import BoundaryHandler
from wrinklefe.solver.static import StaticSolver

logger = logging.getLogger(__name__)

#: Crack-band damage of an element whose fibres have failed completely: it
#: keeps this little stiffness so that the system stays solvable.
_CRACK_BAND_FAILED = 0.999

#: An element's loading variable has to pass its stored maximum by this
#: fraction to count as new damage. Without it the equilibrium loop chases
#: changes far below the accuracy of the solution.
_CRACK_BAND_TOL = 1.0e-3


def _mode_family(mode: str) -> str:
    """Collapse a LaRC05 mode label to a degradation family.

    LaRC05 emits ``fiber_kinking`` for compressive fibre failure, which
    :class:`PlyDiscount` does not recognise; map any fibre/kink label to
    ``fiber_compression`` (degrades E1) and pass matrix/shear labels
    through unchanged.
    """
    m = mode.lower()
    if "fiber" in m or "kink" in m:
        # Preserve the tension/compression split where present, else
        # default to the compression family (degrades E1 either way).
        return "fiber_tension" if "tension" in m else "fiber_compression"
    return m


@dataclass
class ProgressiveDamageResult:
    """Outcome of a progressive-damage run.

    Attributes
    ----------
    peak_stress : float
        Predicted ultimate nominal stress (MPa), the peak of the carried
        stress over the loading history (always >= 0).
    history : list[tuple[float, float]]
        ``(applied_strain, nominal_stress)`` samples, one per increment.
    n_failed_elements : int
        Number of elements that received any degradation.
    failed_at_increment : int or None
        Index (1-based) of the first increment in which the failure index
        reached 1 anywhere; ``None`` if nothing failed over the ramp.
    converged : bool
        Whether every increment's equilibrium loop reached a damage-free
        state within ``max_equilibrium_iters``.
    unsettled_increments : list[int]
        The increments (1-based) for which it did not: elements were still
        failing when the loop reached its limit, so the stress recorded
        for that increment is not an equilibrium value.  Empty when
        ``converged`` is true.  An unsettled increment after the peak does
        not change ``peak_stress``; one at or before it can.
    degraded_materials : dict[int, OrthotropicMaterial]
        The material of each element the solve degraded, at the end of the
        ramp, keyed by element index.  The mesh itself is not changed: to
        continue from this state, set it as
        ``mesh.element_material_override``.
    """

    peak_stress: float
    history: list[tuple[float, float]] = field(default_factory=list)
    n_failed_elements: int = 0
    failed_at_increment: int | None = None
    converged: bool = True
    unsettled_increments: list[int] = field(default_factory=list)
    degraded_materials: dict[int, OrthotropicMaterial] = field(
        default_factory=dict
    )

    @property
    def reached_peak(self) -> bool:
        """Whether the load came down before the ramp ended.

        ``peak_stress`` is the larger of the first-failure load and the
        largest stress any increment carried.  If it is no more than the
        last increment's stress, the load was still rising when the ramp
        ended: ``peak_stress`` is then the stress at the end of the ramp,
        not a strength, and it depends on where the ramp ends.
        """
        if not self.history:
            return False
        last = self.history[-1][1]
        return self.peak_stress > last * (1.0 + 1.0e-9)


class ProgressiveDamageSolver:
    """Load-stepping ply-discount progressive-damage solver.

    Parameters
    ----------
    mesh : MeshData
        The (wrinkled, optionally resin-pocketed) hex8 mesh.  It is left
        unchanged: while :meth:`solve` runs,
        ``mesh.element_material_override`` holds a working copy with the
        degraded materials, and the caller's object is restored afterwards.
    laminate : Laminate
        Laminate definition (ply materials / angles).
    applied_strain : float
        Target nominal strain (negative for compression).  Should be
        large enough in magnitude to drive the laminate past its peak
        load (e.g. ``-0.025`` for UD glass with epsilon_f ~ 1.4 %).
    n_increments : int, optional
        Number of equal load steps from 0 to ``applied_strain``.
        Default 12.
    residual_factor : float, optional
        Ply-discount residual stiffness fraction for a failed element.
        Default 0.1.
    max_equilibrium_iters : int, optional
        Maximum re-solve iterations per increment.  Default 10.
    fi_threshold : float, optional
        Failure-index threshold for degradation, finite and positive.
        Default 1.0.
    crack_band : bool, optional
        Soften the dominant fibre-compression mode by crack-band
        regularisation, so the energy dissipated per unit crack area is
        *Gc_fiber* whatever the mesh size.  Default False (ply discount).
    Gc_fiber : float, optional
        Fibre-kink fracture energy (N/mm) for *crack_band*, finite and
        positive.  Default 50.0.
    solver : str, optional
        Linear solver backend (``"direct"`` / ``"iterative"``).
        Default ``"direct"``.
    verbose : bool, optional
        Print per-increment progress.  Default False.
    delta_T : float, optional
        Uniform temperature change from the stress-free (cure) state
        (deg C, negative for a cool-down).  Applies the thermal
        initial-strain load at every increment, so the reported ultimate
        strength includes cure residual stress.  Default ``0.0``.
    thermal_end_strain : float, optional
        The axial strain the coupon takes when it cools freely under
        *delta_T* (the laminate's free thermal strain).  The loaded end is
        held at ``(strain + thermal_end_strain) * length`` at every
        increment, so the ramp starts from the cooled, free coupon and
        ``applied_strain`` is the strain applied to it.  With the default
        ``0.0`` the ends are held at their stress-free length while the
        coupon cools, which restrains the contraction.

    Raises
    ------
    ValueError
        If *applied_strain* is zero or not finite, *delta_T* is not
        finite, *fi_threshold* or *Gc_fiber* is not finite and positive,
        or *n_increments* or *max_equilibrium_iters* is below 1.
    """

    def __init__(
        self,
        mesh: MeshData,
        laminate: Laminate,
        *,
        applied_strain: float,
        n_increments: int = 12,
        residual_factor: float = 0.1,
        max_equilibrium_iters: int = 10,
        fi_threshold: float = 1.0,
        crack_band: bool = False,
        Gc_fiber: float = 50.0,
        solver: str = "direct",
        verbose: bool = False,
        delta_T: float = 0.0,
        thermal_end_strain: float = 0.0,
    ) -> None:
        self.mesh = mesh
        self.laminate = laminate
        self.applied_strain = float(applied_strain)
        # Cure-residual thermal load (issue #273 Stage 2).  The load
        # stepping prescribes displacement, so the thermal term is a
        # constant right-hand-side contribution present from the first
        # increment — exactly how a residual stress field behaves.
        self.delta_T = float(delta_T)
        self.thermal_end_strain = float(thermal_end_strain)
        self.n_increments = int(n_increments)
        self.max_equilibrium_iters = int(max_equilibrium_iters)
        self.fi_threshold = float(fi_threshold)
        # Crack-band regularization (D.1): when enabled, the dominant
        # fibre-compression (kink) mode softens gradually with a slope
        # scaled by the element size so the energy dissipated per unit
        # crack area equals the fibre-kink fracture energy ``Gc_fiber``
        # (N/mm) regardless of mesh — making the predicted strength
        # mesh-objective and replacing the arbitrary ``residual_factor`` +
        # ``nx`` choices with one physical material parameter (Bažant-Oh).
        self.crack_band = bool(crack_band)
        self.Gc_fiber = float(Gc_fiber)
        self.solver = solver
        self.verbose = verbose
        self._discount = PlyDiscount(residual_factor=residual_factor)
        # Combined criteria: LaRC05 captures fibre kinking and matrix /
        # inter-fibre failure at the wrinkle (misalignment-driven), while
        # MaxStress supplies the plain fibre-compression check |sigma_11|
        # >= Xc that LaRC05's kinking criterion does NOT trigger at zero
        # initial misalignment — without it the pristine UD baseline never
        # fails and the knockdown is undefined.
        from wrinklefe.failure.larc05 import LaRC05Criterion
        from wrinklefe.failure.max_stress import MaxStressCriterion
        self._evaluator = FailureEvaluator(
            [MaxStressCriterion(), LaRC05Criterion()]
        )

        require_count("n_increments", self.n_increments, 1)
        require_count("max_equilibrium_iters", self.max_equilibrium_iters, 1)
        # NaN passed the old ``== 0.0`` check and gave a peak stress of 0.
        require_finite("applied_strain", self.applied_strain)
        if self.applied_strain == 0.0:
            raise ValueError("applied_strain must be non-zero")
        require_finite("delta_T", self.delta_T)
        require_finite("thermal_end_strain", self.thermal_end_strain)
        # A NaN threshold failed no element (an elastic "peak"); a
        # non-positive Gc_fiber was silently clamped by the snap-back guard.
        require_finite("fi_threshold", self.fi_threshold, 0.0, strict=True)
        require_finite("Gc_fiber", self.Gc_fiber, 0.0, strict=True)

    # ------------------------------------------------------------------
    def solve(self) -> ProgressiveDamageResult:
        """Run the load-stepping damage analysis.

        The mesh is left as it was given.  The assembler reads each
        element's material through ``mesh.element_material_override``, so
        for the duration of the solve that attribute holds a working copy:
        the caller's own entries plus the materials degraded so far.  The
        caller's object is put back when the solve returns or raises, and
        the degraded materials are returned on the result.

        It used to write the damage into the caller's dict and leave it
        there, so a second solve on the same mesh started damaged.
        """
        mesh = self.mesh
        callers_override = mesh.element_material_override
        override = dict(callers_override or {})
        mesh.element_material_override = override
        try:
            result = self._solve(override)
        finally:
            mesh.element_material_override = callers_override
        result.degraded_materials = {
            elem: material
            for elem, material in override.items()
            if (callers_override or {}).get(elem) is not material
        }
        return result

    def _solve(
        self, override: dict[int, OrthotropicMaterial]
    ) -> ProgressiveDamageResult:
        """The damage analysis, writing degraded materials to *override*
        (the working copy :meth:`solve` has installed on the mesh)."""
        mesh = self.mesh

        # One StaticSolver instance; its assembler caches per-element Ke
        # which we refresh via update_element after each degradation.
        static = StaticSolver(mesh, self.laminate, delta_T=self.delta_T)

        # Loaded-face (x_max) x-DOFs and cross-section area for the
        # reaction-force / nominal-stress computation.
        xmax_nodes = mesh.nodes_on_face("x_max")
        xmax_dofs = 3 * xmax_nodes  # ux DOFs
        area = mesh.loaded_face_area()

        # Crack-band characteristic length per element: the kink crack for
        # fibre compression is a band roughly normal to the fibre (x) axis,
        # so it advances along x and the fracture energy is smeared over the
        # element's x-extent.  Damage state is an irreversible per-element
        # fibre-mode scalar.
        char_len = (
            self._element_x_extent() if self.crack_band else None
        )
        if char_len is not None:
            self._warn_if_elements_snap(char_len)
        # Monotonic max-failure-index history per element (the crack-band
        # loading variable); 1.0 = elastic, > 1 = damaging.
        r_hist = np.ones(mesh.n_elements) if self.crack_band else None
        # Per-element matrix/shear modes already ply-discounted (crack-band
        # path only regularises the fibre mode).
        self._matrix_degraded: dict[int, set[str]] = {}
        # Elements with softened fibres: their material as it would be with
        # the fibres intact (matrix discounts included).
        self._fibre_intact: dict[int, OrthotropicMaterial] = {}
        # The fibre strength each of them failed at (Xc, or Xt in tension).
        self._fibre_strength: dict[int, float] = {}
        # Degraded materials, shared between the elements that degrade
        # the same way (see ``_discounted``).
        self._discount_cache: dict[
            tuple[int, str, bool],
            tuple[OrthotropicMaterial, OrthotropicMaterial],
        ] = {}

        degraded_families: dict[int, set[str]] = {}
        history: list[tuple[float, float]] = []
        # Per-increment pre-degradation (elastic) state for the
        # increment-robust peak: (|strain|, elastic carried stress, global
        # max failure index of the first solve at that strain).
        elastic: list[tuple[float, float, float]] = []
        unsettled: list[int] = []

        def _sigma(field) -> float:
            u = field.displacement.ravel()
            K = static._K  # bare stiffness (keep_stiffness=True)
            assert K is not None
            internal = K @ u
            if self.delta_T != 0.0:
                # ``K u`` balances the thermal load as well as the end
                # reaction; the carried stress is the reaction alone.
                internal = internal - static.assembler.assemble_thermal_force()
            reaction = float(np.sum(internal[xmax_dofs]))
            return abs(reaction) / area if area > 0 else 0.0

        # Until something fails the coupon is linear elastic, so the stress
        # between two increments is known and first failure can be located
        # exactly rather than by interpolating the index.
        exact: float | None = None
        undamaged = self._effective_materials()
        previous: tuple[np.ndarray, float] | None = None

        for i in range(1, self.n_increments + 1):
            eps = self.applied_strain * (i / self.n_increments)
            bcs = BoundaryHandler.compression_bcs(
                mesh, applied_strain=eps + self.thermal_end_strain
            )

            intact = not override
            field = None
            first_sigma = 0.0
            first_fi = 0.0
            for it in range(self.max_equilibrium_iters):
                field = static.solve(
                    bcs, solver=self.solver, keep_stiffness=True,
                    verbose=False,
                )
                elastic_stress = field.stress_local if it == 0 else None
                if self.crack_band:
                    # Both arrays are allocated whenever crack_band is set.
                    assert r_hist is not None and char_len is not None
                    new_failures, max_fi = self._crack_band_update(
                        field, override, r_hist, char_len, static,
                    )
                else:
                    new_failures, max_fi = self._degrade_failed_elements(
                        field.stress_local, override, degraded_families,
                        static,
                    )
                if it == 0:
                    # Pre-(new-)degradation elastic state at this strain.
                    first_sigma = _sigma(field)
                    first_fi = max_fi
                    assert elastic_stress is not None
                    if exact is None and max_fi >= 1.0 and intact:
                        if previous is None:
                            previous = self._unloaded_state(static, elastic_stress)
                        exact = self._first_failure_stress(
                            previous, (elastic_stress, first_sigma), undamaged
                        )
                    previous = (elastic_stress, first_sigma)
                if not new_failures:
                    break
            else:
                unsettled.append(i)

            assert field is not None
            sigma = _sigma(field)
            history.append((eps, sigma))
            elastic.append((abs(eps), first_sigma, first_fi))

            if self.verbose:
                logger.info(
                    "  [inc %d/%d] eps=%.4f sigma=%.1f MPa  fi=%.3f  "
                    "n_failed=%d",
                    i, self.n_increments, eps, sigma, first_fi,
                    len(degraded_families),
                )

        peak, failed_at = self._resolve_peak(elastic, history, exact)

        if self.crack_band:
            assert r_hist is not None
            n_failed = int((r_hist > 1.0).sum())
        else:
            n_failed = len(degraded_families)
        return ProgressiveDamageResult(
            peak_stress=peak,
            history=history,
            n_failed_elements=n_failed,
            failed_at_increment=failed_at,
            converged=not unsettled,
            unsettled_increments=unsettled,
        )

    # ------------------------------------------------------------------
    def _warn_if_elements_snap(self, char_len: np.ndarray) -> None:
        """Say so when an element stores more energy at failure than its
        fracture energy, so it cannot soften and dissipates too much."""
        longest = min(
            2.0 * self.Gc_fiber * ply.material.E1 / ply.material.Xc**2
            for ply in self.laminate.plies
        )
        if float(char_len.max()) > longest:
            logger.warning(
                "Crack band: elements up to %.3g mm long are too long for "
                "Gc_fiber = %.3g N/mm, which needs %.3g mm or less. They "
                "fail at once and the result depends on the mesh; refine it "
                "along x.", float(char_len.max()), self.Gc_fiber, longest,
            )

    def _unloaded_state(
        self, static: StaticSolver, like: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Stress field and carried stress before the first increment:
        zero, or the cure stress when there is a thermal load."""
        if self.delta_T == 0.0:
            return np.zeros_like(like), 0.0
        bcs = BoundaryHandler.compression_bcs(
            self.mesh, applied_strain=self.thermal_end_strain
        )
        field = StaticSolver(
            self.mesh, self.laminate, delta_T=self.delta_T
        ).solve(bcs, solver=self.solver)
        return field.stress_local, 0.0

    def _first_failure_stress(
        self,
        before: tuple[np.ndarray, float],
        after: tuple[np.ndarray, float],
        undamaged: tuple[list[OrthotropicMaterial], np.ndarray, list[dict]],
    ) -> float:
        """Carried stress at which the largest index reaches 1.

        *before* and *after* are the elastic stress field and the carried
        stress at the increments either side of first failure. Kinking is
        not linear in the load: a straight line between the two indices
        overstated the first-failure load by 5 % with two increments.
        """
        from scipy.optimize import brentq

        materials, ids, contexts = undamaged

        def excess(fraction: float) -> float:
            stress = before[0] + fraction * (after[0] - before[0])
            fields, _modes = self._evaluator.evaluate_field(
                stress, materials, ids, contexts=contexts
            )
            return max(
                float(np.nanmax(index)) for index in fields.values()
            ) - 1.0

        if excess(0.0) >= 0.0:
            return before[1]
        fraction = float(brentq(excess, 0.0, 1.0, xtol=1e-6, rtol=1e-6))
        return before[1] + fraction * (after[1] - before[1])

    def _element_x_extent(self) -> np.ndarray:
        """Per-element extent in x (mm) — the crack-band length for the
        fibre-compression kink mode (band normal to the fibre/x axis)."""
        xe = self.mesh.nodes[self.mesh.elements][:, :, 0]  # (n_elem, 8)
        extent: np.ndarray = xe.max(axis=1) - xe.min(axis=1)
        return extent

    def _crack_band_update(
        self,
        field,
        override: dict[int, OrthotropicMaterial],
        r_hist: np.ndarray,
        char_len: np.ndarray,
        static: StaticSolver,
    ) -> tuple[int, float]:
        """Crack-band fibre-failure damage update (Bažant-Oh).

        The loading variable of an element is

            r = 1 / (factor on its **effective** stress at which it fails),

        the largest it has seen.  In the effective stress the fibre stress
        is divided by ``1 - d``: it is what intact fibres would carry at
        that strain, so ``r`` keeps growing with the strain while the
        element sheds load.  The other components are as they are, so
        ``r`` includes the misalignment shear that triggers kinking at a
        wrinkle.
        ``r`` is 1 at failure and, unlike the index, proportional to the
        load.  Damage follows linear softening:

            r_f  = 2 Gc_fiber E1 / (X^2 h),
            d(r) = 1 - (r_f - r) / (r (r_f - 1)),   1 <= r <= r_f,

        with ``h`` the element x-extent and ``X`` the fibre strength (``Xc``,
        or ``Xt`` in tension): a bar in compression then follows
        a straight line from ``Xc`` down to zero and dissipates
        ``Gc_fiber`` per unit area in whichever element fails, however
        long it is.  An element too long for that (``r_f < 1``) fails at
        once and dissipates more; a warning says so.

        Only the fibre modes are regularised so; matrix and shear modes
        get the ply discount once per element.  Returns
        ``(n_newly_damaged, largest index)`` for the peak detection.
        """
        mesh = self.mesh
        materials, eval_ply_ids, contexts = self._effective_materials(
            self._fibre_intact)
        stress = field.stress_local
        if self._fibre_intact:
            stress = stress.copy()
            for e, intact in self._fibre_intact.items():
                stress[e, :, 0] *= intact.E1 / override[e].E1
        with np.errstate(invalid="ignore", divide="ignore"):
            fi_fields, mode_fields = self._evaluator.evaluate_field(
                stress, materials, eval_ply_ids, contexts=contexts,
            )
        n_elem, n_gp = next(iter(fi_fields.values())).shape
        fi_stack = np.stack(list(fi_fields.values()), axis=0)
        mode_stack = np.stack(list(mode_fields.values()), axis=0)
        crit_arg = np.argmax(fi_stack, axis=0)
        ee, gg = np.indices((n_elem, n_gp))
        fi = fi_stack[crit_arg, ee, gg]
        modes = mode_stack[crit_arg, ee, gg]
        gp_max = np.argmax(fi, axis=1)
        elem_fi = fi[np.arange(n_elem), gp_max]

        failing = np.flatnonzero(elem_fi > 1.0)
        fibre = np.array([
            "fiber" in _mode_family(str(modes[e, gp_max[e]])) for e in failing
        ], dtype=bool)

        n_new = 0
        for e in (int(e) for e in failing[~fibre]):
            family = _mode_family(str(modes[e, gp_max[e]]))
            seen = self._matrix_degraded.setdefault(e, set())
            if family in seen:
                continue
            seen.add(family)
            whole = self._fibre_intact.get(
                e, mesh.element_material(e, self._ply_material(e)))
            discounted = self._discount.degrade(
                whole, FailureResult(
                    index=float(elem_fi[e]), mode=family,
                    reserve_factor=1.0 / float(elem_fi[e]),
                    criterion_name="progressive"),
            )
            if e in self._fibre_intact:
                self._fibre_intact[e] = discounted
            override[e] = self._soften_fibres(
                discounted, float(r_hist[e]), float(char_len[e]),
                self._fibre_strength.get(e, discounted.Xc))
            static.assembler.update_element(e)
            n_new += 1

        kinking = failing[fibre]
        if kinking.size:
            factors = np.full(kinking.size, np.inf)
            for criterion in self._evaluator.criteria:
                index = fi_fields[criterion.name][kinking, gp_max[kinking]]
                factors = np.minimum(factors, ply_load_factors(
                    criterion, stress[kinking, gp_max[kinking]][:, None, :],
                    [materials[int(m)] for m in eval_ply_ids[kinking]],
                    np.arange(kinking.size), index,
                    [contexts[int(m)] for m in eval_ply_ids[kinking]],
                ))
            for e, factor in zip(kinking, factors, strict=True):
                e, r = int(e), 1.0 / float(factor)
                if r <= r_hist[e] * (1.0 + _CRACK_BAND_TOL):
                    continue  # no new loading beyond the stored maximum
                r_hist[e] = r
                intact = self._fibre_intact.setdefault(
                    e, mesh.element_material(e, self._ply_material(e)))
                tension = "tension" in _mode_family(str(modes[e, gp_max[e]]))
                strength = self._fibre_strength.setdefault(
                    e, intact.Xt if tension else intact.Xc)
                override[e] = self._soften_fibres(
                    intact, r, float(char_len[e]), strength)
                static.assembler.update_element(e)
                n_new += 1

        return n_new, float(elem_fi.max()) if n_elem else 0.0

    def _soften_fibres(
        self, intact: OrthotropicMaterial, r: float, h: float,
        strength: float,
    ) -> OrthotropicMaterial:
        """*intact* with the fibre damage of loading variable *r* in an
        element *h* long (:meth:`_crack_band_update`)."""
        from dataclasses import replace as _replace

        if r <= 1.0:
            return intact
        r_f = 2.0 * self.Gc_fiber * intact.E1 / (strength**2 * h)
        damage = (
            _CRACK_BAND_FAILED if r >= r_f
            else min(1.0 - (r_f - r) / (r * (r_f - 1.0)), _CRACK_BAND_FAILED)
        )
        return _replace(
            intact,
            E1=(1.0 - damage) * intact.E1,
            nu12=(1.0 - damage) * intact.nu12,
            nu13=(1.0 - damage) * intact.nu13,
            name=f"{intact.name}_cb{damage:.3f}",
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_peak(
        elastic: list[tuple[float, float, float]],
        history: list[tuple[float, float]],
        first_failure_stress: float | None = None,
    ) -> tuple[float, int | None]:
        """Increment-robust ultimate strength.

        Combines two estimates and takes the larger:

        1. **First-failure load** — interpolating the elastic carried
           stress (``elastic`` = ``(|strain|, pre-degradation carried
           stress, global max failure index)`` per increment) to the
           strain where the global failure index first reaches 1.0, or
           *first_failure_stress* where the caller has located it exactly
           (:meth:`_first_failure_stress`).  For a
           uniform (pristine) UD coupon this is the exact compressive
           allowable ``Xc`` and is *independent of the increment count*,
           removing the load-step-alignment artefact that otherwise makes
           the pristine baseline — and hence every knockdown — swing with
           the number of increments.

        2. **Redistributed ultimate** — the largest *post-equilibrium*
           carried stress over the history.  A wrinkled coupon develops a
           stress concentration so one element reaches FI=1 early, but
           progressive degradation redistributes load and the laminate
           carries more before ultimate; this term captures that reserve.

        For pristine UD the first-failure term (``Xc``) dominates; for a
        wrinkled coupon the redistributed ultimate dominates.  The pair is
        consistent across mesh / increment changes because the pristine
        anchor is exact.

        Returns ``(peak_stress, failed_at_increment)``.
        """
        # First-failure load via FI=1 interpolation.
        first_failure = 0.0
        failed_at: int | None = None
        prev_fi = 0.0
        prev_sigma = 0.0
        for k, (_eps, sigma, fi) in enumerate(elastic):
            if fi >= 1.0:
                # The point before the first increment is the unloaded
                # state (index 0, stress 0), so a failure inside the first
                # increment is interpolated like any other. Taking that
                # increment's whole elastic stress instead, as this did,
                # overstates the first-failure load by the factor the
                # index had already passed 1 by.
                frac = (1.0 - prev_fi) / (fi - prev_fi)
                first_failure = (
                    prev_sigma + frac * (sigma - prev_sigma)
                    if first_failure_stress is None else first_failure_stress
                )
                failed_at = k + 1
                break
            prev_fi, prev_sigma = fi, sigma

        # Redistributed ultimate = largest post-equilibrium carried stress.
        redistributed = max((s for _e, s in history), default=0.0)

        return max(first_failure, redistributed), failed_at

    # ------------------------------------------------------------------
    def _degrade_failed_elements(
        self,
        stress_local: np.ndarray,
        override: dict[int, OrthotropicMaterial],
        degraded_families: dict[int, set[str]],
        static: StaticSolver,
    ) -> tuple[int, float]:
        """Detect and degrade newly-failed elements.

        Returns the number of newly-degraded elements and the global
        maximum failure index of the current stress field.

        Evaluates LaRC05 on the current stress field using each element's
        *current* material (override -> resin -> ply), then for every
        element whose peak index reaches ``fi_threshold`` in a not-yet-
        degraded mode family applies a ply-discount degradation and
        refreshes that element's cached stiffness.
        """
        mesh = self.mesh
        materials, eval_ply_ids, contexts = self._effective_materials()

        # Degraded materials can push the LaRC05 in-situ-strength formula
        # (sqrt of a toughness/stiffness ratio) negative on already-failed
        # elements; the resulting NaN is harmless (those elements have
        # already degraded) but noisy — silence it here.
        with np.errstate(invalid="ignore", divide="ignore"):
            fi_fields, mode_fields = self._evaluator.evaluate_field(
                stress_local, materials, eval_ply_ids,
                contexts=contexts,
            )
        # Element-and-GP-wise worst index across all criteria, with the
        # mode label taken from whichever criterion governs.
        n_elem, n_gp = next(iter(fi_fields.values())).shape
        fi_stack = np.stack(list(fi_fields.values()), axis=0)   # (n_crit, E, G)
        mode_stack = np.stack(list(mode_fields.values()), axis=0)
        crit_arg = np.argmax(fi_stack, axis=0)                  # (E, G)
        ee, gg = np.indices((n_elem, n_gp))
        fi = fi_stack[crit_arg, ee, gg]                         # (E, G)
        modes = mode_stack[crit_arg, ee, gg]                    # (E, G)

        # Per-element worst Gauss point.
        gp_max = np.argmax(fi, axis=1)
        elem_max_fi = fi[np.arange(n_elem), gp_max]
        candidates = np.flatnonzero(elem_max_fi >= self.fi_threshold)

        n_new = 0
        for e_np in candidates:
            e = int(e_np)
            family = _mode_family(str(modes[e, gp_max[e]]))
            seen = degraded_families.setdefault(e, set())
            if family in seen:
                continue
            seen.add(family)

            current = mesh.element_material(e, self._ply_material(e))
            override[e] = self._discounted(
                current, family, float(elem_max_fi[e])
            )
            static.assembler.update_element(e)
            n_new += 1

        global_max_fi = float(elem_max_fi.max()) if n_elem else 0.0
        return n_new, global_max_fi

    # ------------------------------------------------------------------
    def _discounted(
        self, current: OrthotropicMaterial, family: str, index: float
    ) -> OrthotropicMaterial:
        """``current`` after a ply-discount in mode ``family``, shared.

        The discount depends on the material and the mode family only
        (and on whether the index reached 1 at all), so every element
        that fails the same way from the same material gets the *same*
        object.  That matters for speed, not for the numbers: the failure
        evaluation groups elements by material object, and a new object
        per failed element made it one LaRC05 call per element.  On a
        multidirectional laminate, where hundreds of elements fail, each
        evaluation then took twenty times longer than the solve.
        """
        key = (id(current), family, index >= 1.0)
        cached = self._discount_cache.get(key)
        if cached is not None:
            return cached[1]
        degraded = self._discount.degrade(
            current,
            FailureResult(
                index=index, mode=family,
                reserve_factor=1.0 / max(index, 1e-12),
                criterion_name="progressive",
            ),
        )
        # ``current`` is kept alongside so its id stays unique for the
        # life of the cache.
        self._discount_cache[key] = (current, degraded)
        return degraded

    def _ply_material(self, elem_idx: int) -> OrthotropicMaterial:
        ply_idx = int(self.mesh.ply_ids[elem_idx])
        return self.laminate.plies[ply_idx].material

    def _effective_materials(
        self,
        instead: dict[int, OrthotropicMaterial] | None = None,
    ) -> tuple[list[OrthotropicMaterial], np.ndarray, list[dict]]:
        """Build the per-element material list + ply-id index.

        Honours, per element, the degradation override, then the resin
        pocket, then the host ply.  Returns a deduplicated material list
        and an index array suitable for ``FailureEvaluator.evaluate_field``.
        The third element gives each entry's context: the thickness and
        position of its ply and its share of pocket resin. No wrinkle angle is
        passed: the local stress is already in the wrinkled fibre frame
        (see ``WrinkleAnalysis._failure_eval_inputs``).

        *instead* replaces the material of the elements it lists. The
        crack band gives softened elements their material with intact
        fibres: the strengths are the same, and one shared material needs
        one criterion call where a softened one each needs one per element.
        """
        mesh = self.mesh
        n_elem = mesh.n_elements
        override = {**(mesh.element_material_override or {}), **(instead or {})}

        plies = self.laminate.in_situ_contexts()
        in_pocket: dict[int, dict] = {}
        if mesh.resin_blend_materials:
            in_pocket = {
                e: with_resin(plies[int(mesh.ply_ids[e])], mesh.resin_fraction(e))
                for e in mesh.resin_blend_materials
            }
        elif mesh.resin_mask is not None:
            in_pocket = dict.fromkeys(
                (int(e) for e in np.flatnonzero(mesh.resin_mask)), UNCONSTRAINED)

        materials: list[OrthotropicMaterial] = []
        contexts: list[dict] = []
        index_of: dict[tuple[int, int], int] = {}
        eval_ply_ids = np.empty(n_elem, dtype=int)
        for e in range(n_elem):
            mat = override.get(e)
            if mat is None:
                mat = mesh.element_material(e, self._ply_material(e))
            context = in_pocket.get(e) or plies[int(mesh.ply_ids[e])]
            key = (id(mat), id(context))
            idx = index_of.get(key)
            if idx is None:
                idx = len(materials)
                index_of[key] = idx
                materials.append(mat)
                contexts.append(context)
            eval_ply_ids[e] = idx
        return materials, eval_ply_ids, contexts
