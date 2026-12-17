"""Base classes for composite failure criteria.

This module defines the abstract interface that all failure criteria must
implement, along with the :class:`FailureResult` data container returned by
every evaluation.

Stress Convention
-----------------
All criteria operate on a 6-component stress vector in **local material
coordinates** using Voigt notation::

    stress_local = [sigma_11, sigma_22, sigma_33, tau_23, tau_13, tau_12]

where:
- sigma_11 : fibre-direction normal stress
- sigma_22 : in-plane transverse normal stress
- sigma_33 : through-thickness normal stress
- tau_23   : transverse shear stress (2-3 plane)
- tau_13   : interlaminar shear stress (1-3 plane)
- tau_12   : in-plane shear stress (1-2 plane)

Failure Index Convention
------------------------
A **failure index** (FI) >= 1.0 indicates failure.  The **reserve factor**
(RF) is the factor by which the applied load can be scaled before failure
occurs: scaling the stress by RF puts the failure index at exactly 1.

RF equals ``1 / FI`` only when the index is linear in the load (maximum
stress, maximum strain, Puck).  Tsai-Wu, Tsai-Hill, Hashin matrix
compression and LaRC05 (fibre kinking, and matrix failure under
compression) are not, and those criteria return the load factor itself,
so read ``reserve_factor`` rather than inverting the index.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from wrinklefe.core.material import OrthotropicMaterial

logger = logging.getLogger(__name__)


@dataclass
class FailureResult:
    """Result from evaluating a failure criterion at a single integration point.

    Attributes
    ----------
    index : float
        Failure index (FI).  FI >= 1.0 means the material has failed
        according to the criterion.
    mode : str
        Dominant failure mode label, e.g. ``"fiber_tension"``,
        ``"matrix_compression"``, ``"shear_12"``.
    reserve_factor : float
        Factor by which the applied load can be scaled before failure.
        It is ``1 / FI`` only for an index linear in the load (see the
        module docstring).  Values > 1.0 indicate a positive margin of
        safety; values <= 1.0 indicate failure.  ``float('inf')`` when
        the load cannot cause failure, as at zero stress.
    criterion_name : str
        Name of the criterion that produced this result (e.g.
        ``"max_stress"``, ``"hashin"``, ``"tsai_wu"``).
    """

    index: float
    mode: str
    reserve_factor: float
    criterion_name: str
    detail: dict = field(default_factory=dict)


class FailureCriterion(ABC):
    """Abstract base class for composite failure criteria.

    All concrete criteria must implement :meth:`evaluate`, which takes a
    single stress state in local material coordinates and returns a
    :class:`FailureResult`.

    The convenience method :meth:`evaluate_field` loops over an array of
    stress states and can be overridden for vectorised implementations.

    Subclasses should set the class attribute :attr:`name` to a short
    identifier string (e.g. ``"max_stress"``).
    """

    name: str = "base"

    @abstractmethod
    def evaluate(
        self,
        stress_local: np.ndarray,
        material: OrthotropicMaterial,
        context: dict[str, Any] | None = None,
    ) -> FailureResult:
        """Evaluate the failure criterion at a single material point.

        Parameters
        ----------
        stress_local : np.ndarray
            Shape ``(6,)`` stress vector in local material coordinates::

                [sigma_11, sigma_22, sigma_33, tau_23, tau_13, tau_12]

            Units must be consistent with the material strength values
            (typically MPa).
        material : OrthotropicMaterial
            Orthotropic material providing strength allowables
            (Xt, Xc, Yt, Yc, Zt, Zc, S12, S13, S23).
        context : dict, optional
            Element-level geometric data for physics-based criteria.
            Supported keys:

            - ``'misalignment_angle'`` (float): local fibre misalignment
              angle in radians (used by LaRC04/05 for the kinking frame).
            - ``'ply_thickness'`` (float): ply thickness in mm (used for
              in-situ strength corrections).

            Criteria that do not need context simply ignore this parameter.

        Returns
        -------
        FailureResult
            Contains the failure index, dominant failure mode, reserve
            factor, and criterion name.
        """

    #: True when :meth:`evaluate_field` is pinned bit-identical to the
    #: per-point :meth:`evaluate` (index, mode and reserve factor), so a
    #: caller may batch points through it without changing any result.
    #: :meth:`FailureEvaluator.evaluate_laminate` does that for such
    #: criteria; the others it evaluates point by point.
    FIELD_PATH_IS_EXACT: bool = False

    def evaluate_field(
        self,
        stress_field: np.ndarray,
        material: OrthotropicMaterial,
        contexts: list | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate the failure criterion over an array of stress states.

        This default implementation loops over rows of *stress_field*,
        calling :meth:`evaluate` on each point.  Subclasses should override
        with a vectorised NumPy implementation when the underlying maths is
        elementwise — see e.g. :class:`MaxStressCriterion.evaluate_field`.
        The :class:`~wrinklefe.failure.evaluator.FailureEvaluator` calls this
        method once per (criterion, material) pair, so a vectorised override
        eliminates the Python-level per-Gauss-point loop entirely.

        Parameters
        ----------
        stress_field : np.ndarray
            Shape ``(N, 6)`` array where each row is a local stress state.
        material : OrthotropicMaterial
            Orthotropic material with strength properties.
        contexts : list of dict, optional
            Per-point context dicts (same length as stress_field).
            If ``None``, each point gets ``None`` context.

        Returns
        -------
        indices : np.ndarray
            Shape ``(N,)`` array of failure index values, one per row.
        modes : np.ndarray
            Shape ``(N,)`` string array of dominant failure mode labels.
        reserve_factors : np.ndarray
            Shape ``(N,)`` array of reserve factors (1/FI for linear-in-load
            criteria; the quadratic-root reserve factor for criteria whose
            FI is nonlinear in the applied load).
        """
        stress_field = np.asarray(stress_field, dtype=np.float64)
        n = stress_field.shape[0]
        logger.debug(
            "Criterion %r has no vectorised evaluate_field override; "
            "falling back to a Python loop over %d points.",
            self.name, n,
        )
        indices = np.empty(n, dtype=np.float64)
        modes = np.empty(n, dtype="U32")
        reserve_factors = np.empty(n, dtype=np.float64)
        for i in range(n):
            ctx = contexts[i] if contexts is not None else None
            r = self.evaluate(stress_field[i], material, ctx)
            indices[i] = r.index
            modes[i] = r.mode
            reserve_factors[i] = r.reserve_factor
        return indices, modes, reserve_factors

    def evaluate_field_indices(
        self,
        stress_field: np.ndarray,
        material: OrthotropicMaterial,
        contexts: list | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`evaluate_field` returning only ``(indices, modes)``.

        For callers that do not need reserve factors (the FE failure
        fields). The default simply drops them; a criterion whose reserve
        factor is expensive (LaRC05's kinking root-find) overrides this to
        skip computing it. Indices and modes are always identical to
        :meth:`evaluate_field`'s.
        """
        indices, modes, _ = self.evaluate_field(stress_field, material, contexts)
        return indices, modes
