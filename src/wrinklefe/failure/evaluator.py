"""Multi-criteria failure evaluator for composite laminates.

This module provides :class:`FailureEvaluator`, which runs multiple failure
criteria on the same stress state and produces comprehensive failure reports
including first-ply failure (FPF), the most loaded ply, per-ply failure
indices, and failure envelopes in 2D load space.

The companion :class:`LaminateFailureReport` dataclass collects all results
into a structured container with a human-readable summary.

Typical Usage
-------------
>>> from wrinklefe.failure.evaluator import FailureEvaluator
>>> evaluator = FailureEvaluator.default_criteria()
>>> report = evaluator.evaluate_laminate(laminate, load)  # doctest: +SKIP
>>> print(report.summary())  # doctest: +SKIP

References
----------
- Jones, R.M. (1999). Mechanics of Composite Materials, 2nd ed. Taylor & Francis.
- Reddy, J.N. (2004). Mechanics of Laminated Composite Plates and Shells.
- MIL-HDBK-17-3F (2002). Composite Materials Handbook, Vol. 3.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from wrinklefe.core.laminate import Laminate, LoadState
from wrinklefe.core.material import OrthotropicMaterial
from wrinklefe.failure.base import FailureCriterion, FailureResult
from wrinklefe.failure.load_factors import ply_load_factors

logger = logging.getLogger(__name__)


# Type alias for per-ply context input.  Either a sequence indexable by
# integer ply index, or a mapping from ply index to a context dict.
PlyContexts = Sequence[dict | None] | Mapping[int, dict | None] | None


def _ply_context(ply_contexts: PlyContexts, k: int) -> dict | None:
    """Resolve the context dict for ply *k* from a sequence or mapping.

    Returns ``None`` if no context is provided for ply *k*.  Supports
    list/tuple/ndarray (indexed positionally) and dict (keyed by ply index).
    """
    if ply_contexts is None:
        return None
    if isinstance(ply_contexts, Mapping):
        return ply_contexts.get(k, None)
    # Sequence-like (list, tuple, ndarray of dicts).  Be tolerant of
    # short sequences by returning None when k is out of range.
    try:
        if k < 0 or k >= len(ply_contexts):
            return None
        return ply_contexts[k]
    except TypeError:
        return None


def _bends(laminate: Laminate, load: LoadState) -> bool:
    """Whether *load* curves *laminate* enough to vary the ply stresses.

    Compares the largest bending strain with the largest strain anywhere;
    a symmetric laminate under membrane load gives a curvature of round-off
    size.
    """
    strains = np.asarray(laminate.midplane_strains(load), dtype=float)
    bending = float(np.abs(strains[3:]).max()) * laminate.total_thickness / 2.0
    membrane = float(np.abs(strains[:3]).max())
    return bending > 1.0e-9 * max(membrane, bending)


def _has_fixed_stress(load: LoadState) -> bool:
    """Whether *load* combines resultants with a temperature or moisture
    change, whose stresses do not grow with the resultants."""
    return bool(
        (load.delta_T != 0.0 or load.delta_C != 0.0)
        and np.any(load.to_vector() != 0.0)
    )


@dataclass
class LaminateFailureReport:
    """Complete failure analysis report for a laminate.

    Attributes
    ----------
    fpf : dict[str, dict]
        First-ply failure results for each criterion. Each entry is a dict
        with keys ``"fi"`` (failure index), ``"ply"`` (ply index),
        ``"mode"`` (failure mode string), and ``"load_factor"`` (scaling
        factor to reach FI = 1).
    max_index : dict[str, dict]
        The ply with the highest failure index at the applied load, for
        each criterion. Same structure as *fpf*. It is the same ply as
        *fpf* unless the index is not linear in the load. (This field was
        called ``lpf``, "last-ply failure", which it never was: that needs
        a progressive analysis.)
    ply_failure_indices : dict[str, np.ndarray]
        Per-ply failure indices for each criterion. Each array has shape
        ``(n_plies,)`` and contains the maximum FI at that ply.
    ply_reserve_factors : dict[str, np.ndarray]
        Per-ply reserve factors for each criterion, shape ``(n_plies,)``:
        the factor by which the load can be scaled before that ply fails.
        This is ``1 / FI`` only for a criterion whose index is linear in
        the load.  LaRC05 fibre kinking, Tsai-Wu, Tsai-Hill and Hashin
        matrix compression are not, so read the reserve factor here, not
        from the index.  Empty on a report that was not built by
        :meth:`FailureEvaluator.evaluate_laminate`.
    ply_failure_modes : dict[str, list[str]]
        Per-ply failure mode for each criterion: the mode behind each
        entry of *ply_failure_indices*.  Empty on a report built before
        this field existed.
    critical_ply : int
        Index of the ply that fails first (across all criteria).
    critical_mode : str
        Failure mode of the critical ply.
    critical_criterion : str
        Name of the criterion that predicts the lowest load factor.
    """

    fpf: dict[str, dict] = field(default_factory=dict)
    max_index: dict[str, dict] = field(default_factory=dict)
    ply_failure_indices: dict[str, np.ndarray] = field(default_factory=dict)
    ply_reserve_factors: dict[str, np.ndarray] = field(default_factory=dict)
    ply_failure_modes: dict[str, list[str]] = field(default_factory=dict)
    critical_ply: int = 0
    critical_mode: str = ""
    critical_criterion: str = ""

    def summary(self) -> str:
        """Formatted text summary of the failure analysis.

        Returns
        -------
        str
            Multi-line summary including the first-ply failure and the
            highest-index ply for each criterion,
            the critical ply, mode, and load factor.
        """
        lines = [
            "=" * 65,
            "  Laminate Failure Analysis Report",
            "=" * 65,
        ]

        # Critical result
        lines.append(f"  Critical criterion : {self.critical_criterion}")
        lines.append(f"  Critical ply       : {self.critical_ply}")
        lines.append(f"  Critical mode      : {self.critical_mode}")
        if self.critical_criterion in self.fpf:
            lf = self.fpf[self.critical_criterion].get("load_factor", float("nan"))
            lines.append(f"  FPF load factor    : {lf:.4f}")
        lines.append("")

        # Per-criterion FPF
        lines.append("  First-Ply Failure (FPF):")
        lines.append(f"  {'Criterion':<18s} {'FI':>8s} {'Ply':>5s} {'Mode':<25s} {'LF':>8s}")
        lines.append("  " + "-" * 66)
        for crit_name, data in sorted(self.fpf.items()):
            fi = data.get("fi", 0.0)
            ply = data.get("ply", -1)
            mode = data.get("mode", "")
            lf = data.get("load_factor", float("inf"))
            lines.append(
                f"  {crit_name:<18s} {fi:8.4f} {ply:5d} {mode:<25s} {lf:8.4f}"
            )

        lines.append("")

        # Per-criterion highest index at the applied load
        lines.append("  Highest failure index at the applied load:")
        lines.append(f"  {'Criterion':<18s} {'FI':>8s} {'Ply':>5s} {'Mode':<25s} {'LF':>8s}")
        lines.append("  " + "-" * 66)
        for crit_name, data in sorted(self.max_index.items()):
            fi = data.get("fi", 0.0)
            ply = data.get("ply", -1)
            mode = data.get("mode", "")
            lf = data.get("load_factor", float("inf"))
            lines.append(
                f"  {crit_name:<18s} {fi:8.4f} {ply:5d} {mode:<25s} {lf:8.4f}"
            )

        lines.append("=" * 65)
        return "\n".join(lines)


class FailureEvaluator:
    """Evaluates multiple failure criteria on the same stress state.

    Provides comparison between criteria and identification of the critical
    failure mode, ply, and load factor.

    Parameters
    ----------
    criteria : list[FailureCriterion]
        List of failure criteria to evaluate.  Each criterion must implement
        the :class:`~wrinklefe.failure.base.FailureCriterion` interface.

    Examples
    --------
    >>> import numpy as np
    >>> from wrinklefe.failure.max_stress import MaxStressCriterion
    >>> from wrinklefe.failure.hashin import HashinCriterion
    >>> from wrinklefe.core.material import OrthotropicMaterial
    >>> evaluator = FailureEvaluator([MaxStressCriterion(), HashinCriterion()])
    >>> stress = np.array([-800.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    >>> material = OrthotropicMaterial()
    >>> results = evaluator.evaluate_point(stress, material)
    >>> sorted(results)
    ['hashin', 'max_stress']
    """

    def __init__(self, criteria: list[FailureCriterion]):
        if not criteria:
            raise ValueError("At least one failure criterion must be provided.")
        self.criteria = list(criteria)

    # ------------------------------------------------------------------
    # Point-level evaluation
    # ------------------------------------------------------------------

    def evaluate_point(
        self,
        stress_local: np.ndarray,
        material: OrthotropicMaterial,
        context: dict | None = None,
    ) -> dict[str, FailureResult]:
        """Evaluate all criteria at a single material point.

        Parameters
        ----------
        stress_local : np.ndarray
            Shape ``(6,)`` stress vector in local material coordinates
            ``[sigma_11, sigma_22, sigma_33, tau_23, tau_13, tau_12]``.
        material : OrthotropicMaterial
            Material with strength allowables.
        context : dict, optional
            Element-level data forwarded to each criterion.  See
            :meth:`wrinklefe.failure.base.FailureCriterion.evaluate` for the
            supported keys (e.g. ``'misalignment_angle'``,
            ``'ply_thickness'``).  Defaults to ``None`` for backwards
            compatibility.

        Returns
        -------
        dict[str, FailureResult]
            Mapping from criterion name to its :class:`FailureResult`.
        """
        stress_local = np.asarray(stress_local, dtype=np.float64).ravel()
        if stress_local.shape != (6,):
            raise ValueError(
                f"stress_local must have shape (6,), got {stress_local.shape}"
            )

        results: dict[str, FailureResult] = {}
        for criterion in self.criteria:
            result = criterion.evaluate(stress_local, material, context)
            results[criterion.name] = result
        return results

    # ------------------------------------------------------------------
    # Laminate-level evaluation
    # ------------------------------------------------------------------

    def _ply_results(
        self,
        laminate: Laminate,
        loads: Sequence[LoadState],
        ply_contexts: PlyContexts = None,
    ) -> tuple[
        dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]
    ]:
        """Index, reserve factor and mode of every ply under every load.

        Returns three dicts keyed by criterion name, each holding an
        ``(n_loads, n_plies)`` array. A criterion whose field path is exact
        (:attr:`FailureCriterion.FIELD_PATH_IS_EXACT`) is evaluated in one
        :meth:`~FailureCriterion.evaluate_field` call per material over all
        loads and plies; its per-point :meth:`~FailureCriterion.evaluate`
        can be costly (LaRC05 solves its reserve factors), and the batch
        gives the same numbers. Every other criterion is evaluated point
        by point, exactly as before.

        A load that bends the laminate (a moment, or a membrane load on an
        unsymmetric layup) varies the stress across each ply, so the ply is
        evaluated at both faces and mid-ply and the point with the lowest
        reserve factor is reported. Without curvature the three coincide
        and only mid-ply is evaluated.
        """
        fi, rf, modes = self._ply_results_at(laminate, loads, ply_contexts, "mid")
        bent = [i for i, load in enumerate(loads) if _bends(laminate, load)]
        if not bent:
            return fi, rf, modes
        faces: tuple[Literal["bottom", "top"], ...] = ("bottom", "top")
        for face in faces:
            fi_f, rf_f, modes_f = self._ply_results_at(
                laminate, [loads[i] for i in bent], ply_contexts, face
            )
            for name in fi:
                for row, i in enumerate(bent):
                    worse = rf_f[name][row] < rf[name][i]
                    fi[name][i, worse] = fi_f[name][row, worse]
                    rf[name][i, worse] = rf_f[name][row, worse]
                    modes[name][i, worse] = modes_f[name][row, worse]
        return fi, rf, modes

    def _ply_results_at(
        self,
        laminate: Laminate,
        loads: Sequence[LoadState],
        ply_contexts: PlyContexts,
        position: Literal["top", "mid", "bottom"],
    ) -> tuple[
        dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]
    ]:
        """:meth:`_ply_results` at one through-thickness position."""
        n_plies = laminate.n_plies
        n_loads = len(loads)
        # Full 6-component local stresses. CLT gives [s1, s2, t12]; the
        # out-of-plane components are zero (plane stress).
        stress = np.zeros((n_loads, n_plies, 6), dtype=np.float64)
        for i, load in enumerate(loads):
            for k in range(n_plies):
                s2d = laminate.ply_stresses_local(load, k, position=position)
                stress[i, k, 0] = s2d[0]  # sigma_11
                stress[i, k, 1] = s2d[1]  # sigma_22
                stress[i, k, 5] = s2d[2]  # tau_12
        # Each ply's thickness and position, unless the caller says otherwise.
        in_situ = laminate.in_situ_contexts()
        contexts = [
            {**in_situ[k], **(_ply_context(ply_contexts, k) or {})}
            for k in range(n_plies)
        ]
        materials = [laminate.plies[k].material for k in range(n_plies)]

        fi: dict[str, np.ndarray] = {}
        rf: dict[str, np.ndarray] = {}
        modes: dict[str, np.ndarray] = {}
        # Loads with a cure stress: it stays as it is when the load grows.
        fixed = {
            i: self._fixed_stress(laminate, load, position)
            for i, load in enumerate(loads)
            if _has_fixed_stress(load)
        }
        for criterion in self.criteria:
            name = criterion.name
            fi[name] = np.zeros((n_loads, n_plies))
            rf[name] = np.full((n_loads, n_plies), np.inf)
            modes[name] = np.full((n_loads, n_plies), "", dtype=object)
            if criterion.FIELD_PATH_IS_EXACT:
                groups: dict[int, list[int]] = {}
                for k, mat in enumerate(materials):
                    groups.setdefault(id(mat), []).append(k)
                for plies in groups.values():
                    rows = stress[:, plies, :].reshape(-1, 6)
                    ctx = [contexts[k] for k in plies] * n_loads
                    f, m, r = criterion.evaluate_field(
                        rows, materials[plies[0]], ctx
                    )
                    fi[name][:, plies] = np.reshape(f, (n_loads, len(plies)))
                    rf[name][:, plies] = np.reshape(r, (n_loads, len(plies)))
                    modes[name][:, plies] = np.reshape(
                        np.array([str(x) for x in m], dtype=object),
                        (n_loads, len(plies)),
                    )
                self._hold_fixed_stress(
                    criterion, stress, fixed, materials, contexts, fi, rf)
                continue
            for i in range(n_loads):
                for k in range(n_plies):
                    res = criterion.evaluate(
                        stress[i, k], materials[k], contexts[k]
                    )
                    fi[name][i, k] = res.index
                    rf[name][i, k] = res.reserve_factor
                    modes[name][i, k] = res.mode
            self._hold_fixed_stress(
                criterion, stress, fixed, materials, contexts, fi, rf)
        return fi, rf, modes

    @staticmethod
    def _fixed_stress(
        laminate: Laminate,
        load: LoadState,
        position: Literal["top", "mid", "bottom"],
    ) -> np.ndarray:
        """Local ply stresses of *load* without its force and moment
        resultants, shape ``(n_plies, 6)``."""
        cure = LoadState(delta_T=load.delta_T, delta_C=load.delta_C)
        stress = np.zeros((laminate.n_plies, 6))
        for k in range(laminate.n_plies):
            s2d = laminate.ply_stresses_local(cure, k, position=position)
            stress[k, [0, 1, 5]] = s2d
        return stress

    @staticmethod
    def _hold_fixed_stress(
        criterion: FailureCriterion,
        stress: np.ndarray,
        fixed: dict[int, np.ndarray],
        materials: list[OrthotropicMaterial],
        contexts: list[dict],
        fi: dict[str, np.ndarray],
        rf: dict[str, np.ndarray],
    ) -> None:
        """Replace the reserve factors of the loads in *fixed* by the factor
        on the resultants alone (the criterion's own scales the cure stress
        with them)."""
        plies = np.arange(len(materials))
        for i, cure in fixed.items():
            rf[criterion.name][i] = ply_load_factors(
                criterion, stress[i][:, None, :], materials, plies,
                fi[criterion.name][i], contexts, cure[:, None, :],
            )

    def evaluate_laminate(
        self,
        laminate: Laminate,
        load: LoadState,
        ply_contexts: PlyContexts = None,
    ) -> LaminateFailureReport:
        """Evaluate failure for each ply in the laminate under given load.

        For each ply, this method:

        1. Computes the local stress state using CLT via
           :meth:`~wrinklefe.core.laminate.Laminate.ply_stresses_local`,
           at mid-ply and, when the load bends the laminate, at both ply
           faces; the point that fails first represents the ply.
        2. Evaluates all criteria at that stress state, forwarding the
           ply-specific context dict from *ply_contexts* (if provided).
        3. Tracks the first-ply failure (ply with the minimum load factor
           that would cause FI >= 1) and the ply with the maximum failure
           index at the applied load.

        The load factor is the factor on the force and moment resultants at
        which the index reaches 1.  The stresses of ``delta_T`` and
        ``delta_C`` are there before the load and are held fixed; when the
        load is only ``delta_T`` or ``delta_C``, the factor is on that.  A
        load factor < 1 means the laminate has already failed at the
        current load level.

        Parameters
        ----------
        laminate : Laminate
            Laminate with ply definitions and ABD matrices.
        load : LoadState
            Applied load state (force/moment resultants and environmental
            loads).
        ply_contexts : sequence or mapping of dict, optional
            Per-ply context forwarded to ``criterion.evaluate(..., context)``.
            Either a sequence indexable by integer ply index (e.g. a
            ``list`` of length ``n_plies``) or a ``dict`` keyed by ply
            index.  Use this to flow a known ``misalignment_angle`` (and
            other element-level data such as ``ply_thickness``) into
            physics-based criteria like LaRC05: CLT ply stresses are in the
            unwrinkled ply frame, so here the angle is genuinely additional.
            Missing entries default to ``None``.  Defaults to ``None`` for
            backwards compatibility, in which case the no-wrinkle case is
            evaluated (LaRC05 still kinks at Xc through its intrinsic
            misalignment).  Each ply's ``ply_thickness`` and
            ``ply_position`` come from the laminate
            (:meth:`~wrinklefe.core.laminate.Laminate.in_situ_contexts`)
            unless given here.

        Returns
        -------
        LaminateFailureReport
            Complete failure report for the laminate.

        Examples
        --------
        Pass per-ply misalignment angles from a wrinkle geometry model:

        >>> ply_contexts = [
        ...     {"misalignment_angle": phi_k} for phi_k in misalignments
        ... ]  # doctest: +SKIP
        >>> report = evaluator.evaluate_laminate(
        ...     laminate, load, ply_contexts=ply_contexts
        ... )  # doctest: +SKIP
        """
        fi_all, rf_all, modes_all = self._ply_results(
            laminate, [load], ply_contexts
        )
        ply_fi = {name: fi_all[name][0] for name in fi_all}
        ply_rf = {name: rf_all[name][0] for name in rf_all}
        ply_modes = {name: list(modes_all[name][0]) for name in modes_all}

        # Build the first-ply failure and highest-index entries per criterion
        fpf: dict[str, dict] = {}
        max_index: dict[str, dict] = {}

        for criterion in self.criteria:
            name = criterion.name
            fi_array = ply_fi[name]
            rf_array = ply_rf[name]
            modes = ply_modes[name]

            # FPF: the first ply to fail under proportional load scaling is
            # the one with the smallest reserve factor (load factor to FI=1).
            # For criteria linear in load scale this is equivalent to argmax FI,
            # but for nonlinear criteria (e.g. Tsai-Wu, which is a quadratic
            # polynomial in load scale) it can differ.
            fpf_ply = int(np.argmin(rf_array))
            fpf_fi = float(fi_array[fpf_ply])
            fpf_lf = float(rf_array[fpf_ply])

            fpf[name] = {
                "fi": fpf_fi,
                "ply": fpf_ply,
                "mode": modes[fpf_ply],
                "load_factor": fpf_lf,
            }

            # The ply with the highest index at the applied load.
            top_ply = int(np.argmax(fi_array))
            max_index[name] = {
                "fi": float(fi_array[top_ply]),
                "ply": top_ply,
                "mode": modes[top_ply],
                "load_factor": float(rf_array[top_ply]),
            }

        # Determine the globally critical criterion and ply
        best_crit = ""
        best_lf = float("inf")
        best_ply = 0
        best_mode = ""

        for crit_name, data in fpf.items():
            lf = data["load_factor"]
            if lf < best_lf:
                best_lf = lf
                best_crit = crit_name
                best_ply = data["ply"]
                best_mode = data["mode"]

        return LaminateFailureReport(
            fpf=fpf,
            max_index=max_index,
            ply_failure_indices=ply_fi,
            ply_reserve_factors=ply_rf,
            ply_failure_modes={
                name: [str(m) for m in modes]
                for name, modes in ply_modes.items()
            },
            critical_ply=best_ply,
            critical_mode=best_mode,
            critical_criterion=best_crit,
        )

    # ------------------------------------------------------------------
    # Field-level evaluation (FE post-processing)
    # ------------------------------------------------------------------

    def evaluate_field(
        self,
        stress_local_field: np.ndarray,
        materials: list[OrthotropicMaterial],
        ply_ids: np.ndarray,
        fiber_angles: np.ndarray | None = None,
        contexts: Sequence[dict | None] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Evaluate criteria over an FE stress field.

        Loops over every element and Gauss point, selecting the material
        from *materials* using the element's ply ID from *ply_ids*.

        Parameters
        ----------
        stress_local_field : np.ndarray
            Shape ``(n_elements, n_gauss, 6)`` local stresses at each
            Gauss point.
        materials : list[OrthotropicMaterial]
            List of materials, one per unique ply.  Indexed by *ply_ids*.
        ply_ids : np.ndarray
            Shape ``(n_elements,)`` integer array giving the ply index for
            each element.
        fiber_angles : np.ndarray or None, optional
            Shape ``(n_elements,)`` per-element *additional* fibre
            misalignment (radians), passed to criteria via the ``context``
            dict as ``misalignment_angle``. Leave it ``None`` for FE local
            stresses: they are already in the wrinkled fibre frame, so the
            wrinkle is in the stress state and passing its angle again
            double-counts it (which is what ``WrinkleAnalysis`` used to do).
        contexts : sequence of dict or None, optional
            One context per entry of *materials*, forwarded to the
            criteria for that entry's elements: the ply thickness and
            position from
            :meth:`~wrinklefe.core.laminate.Laminate.in_situ_contexts`.
            Without it LaRC05 takes every ply for a thin embedded one.

        Returns
        -------
        fi_fields : dict[str, np.ndarray]
            Mapping from criterion name to a ``(n_elements, n_gauss)``
            array of failure index values.
        mode_fields : dict[str, np.ndarray]
            Mapping from criterion name to a ``(n_elements, n_gauss)``
            array of failure mode strings.
        """
        stress_local_field = np.asarray(stress_local_field, dtype=np.float64)
        ply_ids = np.asarray(ply_ids, dtype=int)

        if stress_local_field.ndim != 3 or stress_local_field.shape[2] != 6:
            raise ValueError(
                "stress_local_field must have shape (n_elements, n_gauss, 6), "
                f"got {stress_local_field.shape}"
            )

        n_elements, n_gauss, _ = stress_local_field.shape

        if ply_ids.shape != (n_elements,):
            raise ValueError(
                f"ply_ids must have shape ({n_elements},), got {ply_ids.shape}"
            )

        # Pre-allocate output arrays
        fi_fields: dict[str, np.ndarray] = {
            c.name: np.zeros((n_elements, n_gauss), dtype=np.float64)
            for c in self.criteria
        }
        mode_fields: dict[str, np.ndarray] = {
            c.name: np.empty((n_elements, n_gauss), dtype="U32")
            for c in self.criteria
        }

        # Group elements by ply (material) id so each criterion can be
        # evaluated with a single vectorised call per (criterion, material)
        # pair.  This routes through ``FailureCriterion.evaluate_field``,
        # which scalar criteria implement as a Python loop and vectorised
        # criteria (max_stress, max_strain, hashin, tsai_wu, tsai_hill)
        # implement with NumPy broadcasting.
        unique_ply_ids = np.unique(ply_ids)

        for pid in unique_ply_ids:
            mat = materials[int(pid)]
            elem_mask = ply_ids == pid
            n_e_group = int(elem_mask.sum())
            if n_e_group == 0:
                continue

            # Slice stress for this material group and flatten over
            # (elements_in_group, gauss) -> (n_e_group * n_gauss, 6)
            group_stress = stress_local_field[elem_mask]  # (n_e_g, n_gauss, 6)
            stress_flat = group_stress.reshape(n_e_group * n_gauss, 6)

            # Per-point contexts: misalignment angle is per-element, so
            # repeat each element's value n_gauss times to align with the
            # flattened (element, gauss) ordering.
            shared = contexts[int(pid)] if contexts is not None else None
            if fiber_angles is not None:
                angles_group = np.asarray(fiber_angles, dtype=np.float64)[elem_mask]
                # Repeat each element's angle across its Gauss points
                angles_flat = np.repeat(angles_group, n_gauss)
                points: list | None = [
                    {**(shared or {}), "misalignment_angle": float(a)}
                    for a in angles_flat
                ]
            else:
                points = (
                    None if shared is None
                    else [shared] * (n_e_group * n_gauss)
                )

            for criterion in self.criteria:
                # Reserve factors are not used here; skipping them saves
                # LaRC05's per-point kinking root-find on every FE field.
                indices, modes = criterion.evaluate_field_indices(
                    stress_flat, mat, points
                )
                fi_fields[criterion.name][elem_mask] = indices.reshape(
                    n_e_group, n_gauss
                )
                mode_fields[criterion.name][elem_mask] = modes.reshape(
                    n_e_group, n_gauss
                )

        if logger.isEnabledFor(logging.INFO):
            peaks = ", ".join(
                f"{name}={float(arr.max()):.3f}" if arr.size else f"{name}=n/a"
                for name, arr in fi_fields.items()
            )
            logger.info(
                "Evaluated %d criteria over %d elements x %d Gauss points "
                "(max FI: %s)",
                len(self.criteria), n_elements, n_gauss, peaks,
            )

        return fi_fields, mode_fields

    # ------------------------------------------------------------------
    # Failure envelope
    # ------------------------------------------------------------------

    def strength_ratio_envelope(
        self,
        laminate: Laminate,
        load_type: str = "Nx-Ny",
        n_points: int = 360,
        ply_contexts: PlyContexts = None,
    ) -> dict[str, np.ndarray]:
        """Compute failure envelope in 2D load space.

        Sweeps the angle theta from 0 to 2*pi in *n_points* steps. At each
        angle, a unit load vector is constructed in the plane defined by
        *load_type*, and the laminate is evaluated to find the strength ratio
        (minimum reserve factor across all plies).  The failure envelope
        point is the unit load scaled by that ratio.

        Parameters
        ----------
        laminate : Laminate
            Laminate definition.
        load_type : str, optional
            Load plane for the envelope sweep.  Supported values:

            - ``"Nx-Ny"`` : in-plane biaxial (force resultants)
            - ``"Nx-Nxy"`` : axial + in-plane shear
            - ``"Mx-My"`` : biaxial bending moments
            - ``"Nx-Mx"`` : axial force + bending moment

            Default is ``"Nx-Ny"``.
        n_points : int, optional
            Number of points around the envelope.  Default is 360.
        ply_contexts : sequence or mapping of dict, optional
            Per-ply context forwarded to
            :meth:`evaluate_laminate` at every angular sample.  Use this
            to include wrinkle-driven ``misalignment_angle`` (or other
            element-level data) in every point of the envelope.
            Defaults to ``None`` (no per-ply context).

        Returns
        -------
        dict[str, np.ndarray]
            Mapping from criterion name to a ``(n_points, 2)`` array of
            ``[load1, load2]`` coordinates on the failure surface.

        Raises
        ------
        ValueError
            If *load_type* is not one of the supported options.
        """
        valid_types = ("Nx-Ny", "Nx-Nxy", "Mx-My", "Nx-Mx")
        if load_type not in valid_types:
            raise ValueError(
                f"load_type must be one of {valid_types}, got {load_type!r}"
            )

        angles = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)

        # Map load_type to LoadState field indices
        # LoadState.to_vector() returns [Nx, Ny, Nxy, Mx, My, Mxy]
        index_map = {
            "Nx-Ny": (0, 1),
            "Nx-Nxy": (0, 2),
            "Mx-My": (3, 4),
            "Nx-Mx": (0, 3),
        }
        idx1, idx2 = index_map[load_type]

        envelopes: dict[str, np.ndarray] = {
            c.name: np.zeros((n_points, 2), dtype=np.float64)
            for c in self.criteria
        }

        loads = []
        for theta in angles:
            # Construct unit load in the chosen plane
            load_vec = np.zeros(6, dtype=np.float64)
            load_vec[idx1] = np.cos(theta)
            load_vec[idx2] = np.sin(theta)
            loads.append(LoadState.from_vector(load_vec))

        # Every angle in one batch: the same per-ply results
        # evaluate_laminate would compute angle by angle.
        _, rf_all, _ = self._ply_results(laminate, loads, ply_contexts)

        for criterion in self.criteria:
            name = criterion.name
            # Strength ratio = the smallest per-ply load scale R that
            # drives any ply to its failure surface, i.e. the FPF
            # load_factor. For criteria linear in load scale this equals
            # 1/FI_max; for nonlinear criteria (e.g. Tsai-Wu, quadratic in
            # R) it does not, and the reserve factor encodes the root.
            sr = rf_all[name].min(axis=1)
            sr = np.where(np.isfinite(sr), sr, 1.0e12)
            envelopes[name][:, 0] = sr * np.cos(angles)
            envelopes[name][:, 1] = sr * np.sin(angles)

        return envelopes

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def default_criteria(cls) -> FailureEvaluator:
        """Create an evaluator with the LaRC04/05 criterion.

        Returns an evaluator containing
        :class:`~wrinklefe.failure.larc05.LaRC05Criterion`, which is the
        primary failure criterion for wrinkle analysis as it accounts for
        fibre kinking via misalignment-frame stress rotation.

        To drive the LaRC05 fibre-kinking model with wrinkle-derived
        misalignment angles, pass per-ply context dicts to
        :meth:`evaluate_laminate` (or :meth:`strength_ratio_envelope`) via
        the ``ply_contexts`` argument, for example::

            ply_contexts = [
                {"misalignment_angle": phi_k} for phi_k in misalignments
            ]
            report = evaluator.evaluate_laminate(lam, load, ply_contexts=ply_contexts)

        Without ``ply_contexts``, LaRC05 evaluates with no additional
        misalignment: the no-wrinkle case, in which a ply still kinks at
        ``-Xc`` through LaRC05's intrinsic, Xc-calibrated misalignment.

        Returns
        -------
        FailureEvaluator
            Evaluator with LaRC05 criterion.
        """
        from wrinklefe.failure.larc05 import LaRC05Criterion

        return cls([LaRC05Criterion()])
