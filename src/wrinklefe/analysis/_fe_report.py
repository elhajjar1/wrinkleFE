"""Per-ply failure report from an FE stress field.

The factor on the applied load at which each ply first fails, found by
scaling the stored field, and the report built from it for the wrinkled
laminate and its flat baseline.

Import from :mod:`wrinklefe.analysis`, not from this module.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from wrinklefe.core.material import OrthotropicMaterial
from wrinklefe.failure.base import FailureCriterion
from wrinklefe.failure.evaluator import FailureEvaluator, LaminateFailureReport

#: What a numerical step is allowed to fail with before the analysis
#: falls back: arithmetic errors, a solver's ``RuntimeError`` (a singular
#: factorisation), ``ValueError``, and ``numpy.linalg.LinAlgError``, named
#: on its own because it is a ``ValueError`` only from NumPy 2. Anything
#: else (``TypeError``, ``AttributeError``, ``KeyError``...) is a
#: programming error and propagates (issue #511).
_NUMERICAL_ERRORS = (
    ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError,
)


def _proportional_load_factor(
    max_fi_at: Callable[[float], float],
    *,
    max_factor: float = 1.0e6,
    min_factor: float = 1.0e-9,
) -> float | None:
    """Scalar the whole load state is multiplied by to reach first failure.

    Solves ``max FI(lambda * sigma) = 1`` for ``lambda`` (issue #275).
    Because the FE solve is linear the stress field is linear in
    ``lambda``, so the search scales the *stored* field instead of
    re-solving — a root-find over a handful of vectorised criterion
    evaluations.

    .. warning::
       With a thermal load the field is *affine*
       (``sigma = sigma_th + lambda sigma_mech``), so *max_fi_at* must
       scale the mechanical part only, as
       ``WrinkleAnalysis._compute_load_factors`` does.

    For a uniaxial state this reduces to the usual strength definition:
    the load is scaled until the coupon first fails.

    Parameters
    ----------
    max_fi_at : callable
        ``lambda -> max failure index`` over the field and all criteria.
    max_factor, min_factor : float
        Bracket limits.  ``None`` is returned when no root lies inside
        them (an unloaded field, or one that cannot be driven to failure).

    Returns
    -------
    float or None
        The critical load factor, or ``None`` if it could not be bracketed.
    """
    from scipy.optimize import brentq

    def residual(lam: float) -> float:
        return float(max_fi_at(lam)) - 1.0

    fi_unit = max_fi_at(1.0)
    if not math.isfinite(fi_unit) or fi_unit <= 0.0:
        return None

    if residual(1.0) > 0.0:
        # Already past first failure at the applied load: lambda < 1.
        hi = 1.0
        lo = 0.5
        while lo > min_factor and residual(lo) > 0.0:
            hi = lo
            lo *= 0.5
        if residual(lo) > 0.0:
            return None
    else:
        lo = 1.0
        hi = 2.0
        while hi < max_factor and residual(hi) < 0.0:
            lo = hi
            hi *= 2.0
        if residual(hi) < 0.0:
            return None

    try:
        return float(brentq(residual, lo, hi, rtol=1.0e-6))
    except (ValueError, RuntimeError):
        return None


#: Elements per ply whose load factor is root-found first for the FE
#: per-ply report: the highest-index ones at the applied load, plus the
#: highest of each failure mode.  A starting set only: the result is
#: checked against every element (:func:`_fe_failure_report`).
_FE_REPORT_CANDIDATES = 8

#: How many times the candidate set may be widened before the search
#: falls back to every element of the plies still in question.
_FE_REPORT_WIDENINGS = 4

#: An element counts as failing before its ply's load factor when its
#: index there exceeds 1 by more than this.  The factor itself is found to
#: about 1e-7, so the candidates sit at 1 to well within it.
_FE_REPORT_FAILED_TOL = 1.0e-6


def _ply_load_factors(
    criterion: FailureCriterion,
    stress: np.ndarray,
    element_materials: Sequence[OrthotropicMaterial],
    element_ply: np.ndarray,
    ply_fi: np.ndarray,
    element_contexts: Sequence[dict | None] | None = None,
) -> np.ndarray:
    """Factor on a stress field at which each ply's first element fails.

    Solves, for every ply at once, ``max over the ply's elements of the
    element-mean index at (factor * stress) = 1``.  Each ply has its own
    factor, so one batched criterion evaluation serves all plies per
    step; a root-find per ply would cost many small evaluations instead.

    Parameters
    ----------
    criterion : FailureCriterion
        The criterion to evaluate.
    stress : np.ndarray
        Shape ``(n, n_gauss, 6)``: the candidate elements' local stresses.
    element_materials : sequence of OrthotropicMaterial
        Each candidate element's material.
    element_ply : np.ndarray
        Shape ``(n,)``: each candidate element's ply.
    ply_fi : np.ndarray
        Shape ``(n_plies,)``: each ply's index at the applied load (the
        starting guess is its inverse).  A ply at or below zero is skipped.
    element_contexts : sequence of dict or None, optional
        Each candidate element's context for the criterion (its ply's
        thickness and position).

    Returns
    -------
    np.ndarray
        Shape ``(n_plies,)``, relative accuracy about 1e-7 or better.
        ``inf`` for an unloaded ply, or one the search cannot bracket.
    """
    n_plies = ply_fi.size
    n_gauss = stress.shape[1]
    factors = np.full(n_plies, np.inf)
    active = np.isfinite(ply_fi) & (ply_fi > 0.0)
    if not active.any() or stress.shape[0] == 0:
        return factors

    # One evaluation per distinct material and context, not per element.
    contexts = element_contexts or [None] * len(element_materials)
    positions: dict[tuple[int, int], list[int]] = {}
    for pos, material in enumerate(element_materials):
        positions.setdefault((id(material), id(contexts[pos])), []).append(pos)
    groups = [
        (
            element_materials[members[0]], np.asarray(members, dtype=int),
            [contexts[members[0]]] * (len(members) * n_gauss),
        )
        for members in positions.values()
    ]

    def residual(lam: np.ndarray) -> np.ndarray:
        scale = lam[element_ply]
        worst = np.zeros(n_plies)
        for material, members, points in groups:
            indices, _ = criterion.evaluate_field_indices(
                (scale[members, None, None] * stress[members]).reshape(-1, 6),
                material, points,
            )
            means = indices.reshape(members.size, n_gauss).mean(axis=1)
            np.maximum.at(
                worst, element_ply[members],
                np.where(np.isfinite(means), means, 0.0),
            )
        return worst - 1.0

    def log_index(log_lam: np.ndarray) -> np.ndarray:
        worst = residual(np.exp(log_lam)) + 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(worst > 0.0, np.log(worst), -np.inf)

    # The index is close to a power of the load (exactly linear for most
    # modes), so a secant search in log-log space converges in a few
    # evaluations.  The applied load is a known point: log(index) =
    # log(ply_fi) at log(factor) = 0.
    x_prev = np.zeros(n_plies)
    y_prev = np.log(np.where(active, ply_fi, 1.0))
    slope = np.ones(n_plies)
    x = -y_prev
    done = ~active
    for _ in range(12):
        y = log_index(x)
        done = ~active | (np.abs(y) <= 1.0e-9)
        if done.all():
            break
        step = x - x_prev
        usable = (np.abs(step) > 1.0e-12) & np.isfinite(y)
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = np.where(usable, (y - y_prev) / step, slope)
        slope = np.clip(np.nan_to_num(slope, nan=1.0), 0.25, 4.0)
        x_prev, y_prev = x, y
        x = np.where(done | ~np.isfinite(y), x, x - y / slope)
    converged = active & done
    factors[converged] = np.exp(x[converged])

    # Anything left (an index that is not a smooth power of the load):
    # bracket around the linear estimate and bisect.
    rest = active & ~converged
    if not rest.any():
        return factors
    guess = 1.0 / np.where(rest, ply_fi, 1.0)
    lo, hi = 0.5 * guess, 2.0 * guess
    f_lo, f_hi = residual(lo), residual(hi)
    for _ in range(40):
        widen_lo = rest & (f_lo > 0.0)
        widen_hi = rest & (f_hi < 0.0)
        if not (widen_lo.any() or widen_hi.any()):
            break
        if widen_lo.any():
            lo = np.where(widen_lo, 0.5 * lo, lo)
            f_lo = residual(lo)
        if widen_hi.any():
            hi = np.where(widen_hi, 2.0 * hi, hi)
            f_hi = residual(hi)
    bracketed = rest & (f_lo <= 0.0) & (f_hi >= 0.0)
    if not bracketed.any():
        return factors
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        below = residual(mid) < 0.0
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
        if np.all((hi - lo)[bracketed] <= 1.0e-7 * hi[bracketed]):
            break
    factors[bracketed] = 0.5 * (lo + hi)[bracketed]
    return factors


def _elements_failed_at(
    criterion: FailureCriterion,
    stress_local: np.ndarray,
    materials: list[OrthotropicMaterial],
    material_ids: np.ndarray,
    ply_ids: np.ndarray,
    ply_factors: np.ndarray,
    consider: np.ndarray,
    contexts: Sequence[dict | None] | None = None,
) -> np.ndarray:
    """Element-mean index of the elements in question at their own ply's
    load factor.

    Parameters
    ----------
    criterion : FailureCriterion
        The criterion to evaluate.
    stress_local : np.ndarray
        Shape ``(n_elements, n_gauss, 6)`` local stresses at the applied
        load.
    materials, material_ids
        As for :func:`_fe_failure_report`.
    ply_ids : np.ndarray
        Shape ``(n_elements,)``: the ply each element belongs to.
    ply_factors : np.ndarray
        Shape ``(n_plies,)``: the factor each ply's stresses are scaled
        by.  A non-finite factor (an unloaded ply) is treated as zero.
    consider : np.ndarray
        Shape ``(n_elements,)`` of bool: the elements to evaluate.  The
        criterion is the expensive part, so the caller leaves out those
        that cannot have failed.
    contexts : sequence of dict or None, optional
        One per entry of *materials*.

    Returns
    -------
    np.ndarray
        Shape ``(n_elements,)``; 0 for an element left out, and for a
        non-finite index.
    """
    n_elements, n_gauss = stress_local.shape[:2]
    scale = np.where(np.isfinite(ply_factors), ply_factors, 0.0)[ply_ids]
    means = np.zeros(n_elements)
    for material_id in np.unique(material_ids[consider]):
        members = np.flatnonzero((material_ids == material_id) & consider)
        indices, _ = criterion.evaluate_field_indices(
            (scale[members, None, None] * stress_local[members]).reshape(-1, 6),
            materials[int(material_id)],
            None if contexts is None
            else [contexts[int(material_id)]] * (members.size * n_gauss),
        )
        member_means = indices.reshape(members.size, n_gauss).mean(axis=1)
        means[members] = np.where(np.isfinite(member_means), member_means, 0.0)
    return means


def _fe_failure_report(
    evaluator: FailureEvaluator,
    stress_local: np.ndarray,
    materials: list[OrthotropicMaterial],
    material_ids: np.ndarray,
    ply_ids: np.ndarray,
    n_plies: int,
    fi_fields: dict[str, np.ndarray],
    mode_fields: dict[str, np.ndarray],
    contexts: Sequence[dict | None] | None = None,
    elements: np.ndarray | None = None,
) -> LaminateFailureReport:
    """Per-ply first-ply failure from an FE stress field.

    The element measure is the mean failure index over its Gauss points,
    as in the retention factors, so the largest per-ply value here is the
    maximum those are formed from.

    For each criterion and ply:

    - ``ply_failure_indices``: the largest element index in the ply.
    - ``ply_failure_modes``: the mode at that element's most loaded Gauss
      point.
    - ``ply_reserve_factors``: the factor on the stored stress field at
      which the ply's first element reaches an index of 1.  It is found by
      scaling the field (:func:`_ply_load_factors`), not as ``1 / FI``,
      because LaRC05 fibre kinking is not linear in the load.  ``inf`` for
      an unloaded ply.

    The element that fails first is not always among the most loaded at
    the applied load: indices that are not linear in the load grow at
    different rates, so the ranking changes with the load.  The search
    therefore starts from the ply's :data:`_FE_REPORT_CANDIDATES` highest
    elements plus the highest of each failure mode, then evaluates every
    element at the factor found.  Any element already past an index of 1
    there fails earlier, so it joins the candidates and the search
    repeats, until none is.  The factor is then the load at which the
    ply's first element fails, whatever the applied load was, provided
    each element's index rises with the load.

    With a thermal load the stored field includes the residual stress, so
    the factor scales the combined state, as the laminate-level report's
    does.

    Parameters
    ----------
    evaluator : FailureEvaluator
        The criteria the fields were evaluated with.
    stress_local : np.ndarray
        Shape ``(n_elements, n_gauss, 6)`` local stresses.
    materials : list of OrthotropicMaterial
        Indexed by *material_ids*.
    material_ids : np.ndarray
        Shape ``(n_elements,)``: each element's entry in *materials* (its
        ply, or a resin-pocket material appended after the plies).
    ply_ids : np.ndarray
        Shape ``(n_elements,)``: the ply each element belongs to.
    n_plies : int
        Number of plies in the laminate.
    fi_fields, mode_fields : dict
        ``FailureEvaluator.evaluate_field`` output for *stress_local*.
    contexts : sequence of dict or None, optional
        One per entry of *materials*, as given to ``evaluate_field``.
    elements : np.ndarray or None, optional
        Boolean mask of the elements to report on; the gauge section
        (:meth:`~wrinklefe.core.mesh.MeshData.gauge_elements`). ``None``
        takes them all.

    Returns
    -------
    LaminateFailureReport
        Same layout as the laminate-level (CLT) report.
    """
    stress_local = np.asarray(stress_local, dtype=np.float64)
    material_ids = np.asarray(material_ids, dtype=int)
    ply_ids = np.asarray(ply_ids, dtype=int)
    if elements is not None:
        stress_local = stress_local[elements]
        material_ids, ply_ids = material_ids[elements], ply_ids[elements]
        fi_fields = {k: np.asarray(v)[elements] for k, v in fi_fields.items()}
        mode_fields = {
            k: np.asarray(v)[elements] for k, v in mode_fields.items()
        }
    ply_elements = [np.flatnonzero(ply_ids == k) for k in range(n_plies)]

    report = LaminateFailureReport()
    best_factor = math.inf
    for criterion in evaluator.criteria:
        name = criterion.name
        fi = np.asarray(fi_fields[name], dtype=np.float64)
        elem_fi = fi.mean(axis=-1)
        ranked_fi = np.where(np.isfinite(elem_fi), elem_fi, -np.inf)
        rows = np.arange(fi.shape[0])
        elem_mode = np.asarray(mode_fields[name])[rows, fi.argmax(axis=-1)]

        ply_fi = np.zeros(n_plies)
        ply_mode = [""] * n_plies
        candidates: list[np.ndarray] = []
        for k, elements in enumerate(ply_elements):
            if elements.size == 0:
                continue
            order = elements[np.argsort(-ranked_fi[elements], kind="stable")]
            order = order[np.isfinite(ranked_fi[order])]
            if order.size == 0:
                continue
            ply_fi[k] = float(elem_fi[order[0]])
            ply_mode[k] = str(elem_mode[order[0]])
            modes_in_order = elem_mode[order]
            first_of_each_mode = [
                order[int(np.argmax(modes_in_order == m))]
                for m in np.unique(modes_in_order)
            ]
            candidates.append(np.unique(np.concatenate(
                [order[:_FE_REPORT_CANDIDATES], first_of_each_mode]
            )).astype(int))

        chosen = (
            np.concatenate(candidates) if candidates
            else np.empty(0, dtype=int)
        )
        for widening in range(_FE_REPORT_WIDENINGS + 2):
            ply_rf = _ply_load_factors(
                criterion,
                stress_local[chosen],
                [materials[int(m)] for m in material_ids[chosen]],
                ply_ids[chosen],
                ply_fi,
                None if contexts is None
                else [contexts[int(m)] for m in material_ids[chosen]],
            )
            if chosen.size == 0:
                break
            # Does any element fail before its ply's factor?  Then the
            # candidates missed the one that fails first.  Where the factor
            # is below 1 the load is being scaled down, so an element at
            # or below an index of 1 at the applied load cannot have
            # failed and need not be evaluated.
            scaled_down = np.where(np.isfinite(ply_rf), ply_rf, 1.0)[ply_ids] < 1.0
            consider = ~(scaled_down & (elem_fi <= 1.0))
            at_factor = _elements_failed_at(
                criterion, stress_local, materials, material_ids, ply_ids,
                ply_rf, consider, contexts,
            )
            early = np.flatnonzero(at_factor > 1.0 + _FE_REPORT_FAILED_TOL)
            early = np.setdiff1d(early, chosen)
            if early.size == 0:
                break
            if widening < _FE_REPORT_WIDENINGS:
                # The worst few of each ply still in question.
                added = []
                for k in np.unique(ply_ids[early]):
                    members = early[ply_ids[early] == k]
                    worst = members[np.argsort(-at_factor[members], kind="stable")]
                    added.append(worst[:_FE_REPORT_CANDIDATES])
                chosen = np.union1d(chosen, np.concatenate(added)).astype(int)
            else:
                # Still not settled: take every element of those plies.
                everything = np.flatnonzero(
                    np.isin(ply_ids, np.unique(ply_ids[early]))
                )
                chosen = np.union1d(chosen, everything).astype(int)

        report.ply_failure_indices[name] = ply_fi
        report.ply_reserve_factors[name] = ply_rf
        report.ply_failure_modes[name] = ply_mode
        first = int(np.argmin(ply_rf)) if np.isfinite(ply_rf).any() else (
            int(np.argmax(ply_fi))
        )
        last = int(np.argmax(ply_fi))
        report.fpf[name] = {
            "fi": float(ply_fi[first]), "ply": first,
            "mode": ply_mode[first], "load_factor": float(ply_rf[first]),
        }
        report.max_index[name] = {
            "fi": float(ply_fi[last]), "ply": last,
            "mode": ply_mode[last], "load_factor": float(ply_rf[last]),
        }
        if float(ply_rf[first]) < best_factor:
            best_factor = float(ply_rf[first])
            report.critical_criterion = name
            report.critical_ply = first
            report.critical_mode = ply_mode[first]
    return report
