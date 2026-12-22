"""The load at which a stress state first fails.

Shared by the laminate-level report (:mod:`wrinklefe.failure.evaluator`)
and the finite-element one, so that a load factor means the same in both:
the factor on the applied load, with any cure stress held fixed.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from wrinklefe.core.material import OrthotropicMaterial
from wrinklefe.failure.base import FailureCriterion


def scaled_stress(
    stress: np.ndarray,
    fixed_stress: np.ndarray | None,
    scale: np.ndarray,
    members: np.ndarray,
) -> np.ndarray:
    """Stress of *members* with the load multiplied by each one's *scale*.

    *stress* is the total at the applied load and *fixed_stress* the part
    of it that does not grow with the load.
    """
    factor = scale[members, None, None]
    if fixed_stress is None:
        return np.asarray(factor * stress[members])
    fixed = fixed_stress[members]
    return np.asarray(fixed + factor * (stress[members] - fixed))


def ply_load_factors(
    criterion: FailureCriterion,
    stress: np.ndarray,
    element_materials: Sequence[OrthotropicMaterial],
    element_ply: np.ndarray,
    ply_fi: np.ndarray,
    element_contexts: Sequence[dict | None] | None = None,
    fixed_stress: np.ndarray | None = None,
) -> np.ndarray:
    """Factor on a load at which each ply's first element fails.

    Solves, for every ply at once, ``max over the ply's elements of the
    element-mean index at (factor * stress) = 1``.  With *fixed_stress*
    the stress searched is ``fixed + factor * (stress - fixed)``: a cure
    stress does not grow with the load.  Each ply has its own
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
    fixed_stress : np.ndarray, optional
        Same shape as *stress*: the part of it that is there without the
        load.

    Returns
    -------
    np.ndarray
        Shape ``(n_plies,)``, relative accuracy about 1e-7 or better.
        ``inf`` for an unloaded ply, or one the search cannot bracket; 0
        for a ply that *fixed_stress* alone has already failed.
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
                scaled_stress(stress, fixed_stress, scale, members).reshape(-1, 6),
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

    if fixed_stress is not None:
        spent = active & (residual(np.zeros(n_plies)) >= 0.0)
        factors[spent] = 0.0
        active &= ~spent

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
