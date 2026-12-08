"""Budiansky-Fleck kink-band model and interlaminar damage model.

This module provides two classes from the existing dual-wrinkle analytical
model:

1. **BudianskyFleckKinkBand** -- Kink-band compression failure combined
   with interlaminar damage.  The kink-band knockdown function::

       KD = 1 / (1 + theta_eff / gamma_Y)

   is *convex* in theta_eff, so angle scatter alone raises the mean
   knockdown slightly and shows its risk in the low percentiles.  The
   concave, fat-left-tailed response measured by Elhajjar (2025) lives in
   the wrinkle depth ratio D/T, which this angle-only law does not see
   (see the class Notes).

2. **InterlaminarDamage** -- Analytical damage index model calibrated
   against Jin et al. FE simulations::

       D = D0 * (A/A1)^1.5 * (1 + beta * max(theta - theta_c, 0)) * M_f

   and the damage-to-strength conversion::

       sigma/sigma_0 = (1 - D)^1.5

Combined Knockdown
------------------
The master equation for compression strength with both mechanisms::

    sigma / sigma_0 = (1 - D)^1.5 / (1 + theta_eff / gamma_Y)
                    = KD_delamination * KD_kinkband

References
----------
- Budiansky, B. & Fleck, N. A. (1993). J. Mech. Phys. Solids, 41(1), 183-211.
- Elhajjar, R. (2025). Scientific Reports, 15:25977 (fat-tail statistics).
- Jin, L. et al. (2026). Thin-Walled Structures, 219:114237 (wrinkle geometry).
"""

from __future__ import annotations

import numpy as np

from wrinklefe.core._checks import require_finite
from wrinklefe.core.material import OrthotropicMaterial
from wrinklefe.failure.base import FailureCriterion, FailureResult


class BudianskyFleckKinkBand(FailureCriterion):
    """Kink-band compression failure model with interlaminar damage.

    The failure index is evaluated as::

        FI = |sigma_11| / (sigma_c * combined_knockdown)

    where ``sigma_c`` is the pristine compressive strength (``material.Xc``)
    and the combined knockdown factor accounts for both fibre misalignment
    (kink-band theory) and interlaminar damage.

    Parameters
    ----------
    theta_eff : float
        Effective fibre misalignment angle in radians, finite and
        non-negative.  This is the
        wrinkle-induced angle modified by the morphology factor::

            theta_eff = theta_max * M_f(phi, loading)

    damage_index : float
        Interlaminar damage index D in [0, 1).  Computed from
        :class:`InterlaminarDamage` or set directly.

    Raises
    ------
    ValueError
        If *theta_eff* is negative or not finite, or *damage_index* is
        outside [0, 1) (NaN included).

    Attributes
    ----------
    name : str
        ``"budiansky_fleck"``

    Notes
    -----
    The kink-band knockdown ``1 / (1 + theta / gamma_Y)`` is a **convex**
    function of the misalignment angle
    (``d^2 KD / d theta^2 = 2 / (gamma_Y^2 (1 + theta/gamma_Y)^3) > 0``).
    By Jensen's inequality, for a random angle theta::

        E[f(theta)] >= f(E[theta])

    so the knockdown at the mean angle slightly *underestimates* the mean
    knockdown.  The gap is small: +0.002 to +0.006 for 20 % angle scatter.
    What scatter does do is pull the low percentiles down (the 5th
    percentile sits 0.01-0.06 below the mean-angle value), so read
    percentiles, not the mean.  ``tests/test_failure/test_kinkband_jensen.py``
    pins both.

    Elhajjar (2025) measures strength as *concave* in the wrinkle depth
    ratio D/T, which gives the opposite sign and a fat left tail.  That is
    a depth effect an angle-only law cannot produce; the penetration gate
    (:mod:`wrinklefe.core.penetration_gate`) is concave in D/T below its
    threshold and does.
    """

    name = "budiansky_fleck"
    # evaluate_field is pinned bit-identical to evaluate (issue #299,
    # tests/test_failure/test_vectorized_field_issue299.py).
    FIELD_PATH_IS_EXACT = True

    def __init__(
        self,
        theta_eff: float = 0.0,
        damage_index: float = 0.0,
    ) -> None:
        # Written so that NaN fails both checks: it used to pass, and the
        # criterion then reported failure at zero load.
        if not 0.0 <= damage_index < 1.0:
            raise ValueError(
                f"damage_index must be in [0, 1), got {damage_index}"
            )
        require_finite("theta_eff", theta_eff, 0.0)
        self.theta_eff = theta_eff
        self.damage_index = damage_index

    # ------------------------------------------------------------------
    # Knockdown factors
    # ------------------------------------------------------------------

    def knockdown(
        self,
        gamma_Y: float | None = None,
        material: OrthotropicMaterial | None = None,
    ) -> float:
        """Kink-band knockdown factor.

        .. math::

            KD_{\\text{kink}} = \\frac{1}{1 + \\theta_{\\text{eff}} / \\gamma_Y}

        Parameters
        ----------
        gamma_Y : float, optional
            Matrix yield shear strain.  If *None*, taken from *material*.
        material : OrthotropicMaterial, optional
            Material providing ``gamma_Y`` if not given directly.

        Returns
        -------
        float
            Knockdown factor in (0, 1].
        """
        if gamma_Y is None:
            if material is None:
                raise ValueError("Provide gamma_Y or material")
            gamma_Y = material.gamma_Y
        if gamma_Y <= 0.0:
            raise ValueError(
                f"gamma_Y must be strictly positive, got {gamma_Y}"
            )
        return 1.0 / (1.0 + self.theta_eff / gamma_Y)

    def delamination_knockdown(self) -> float:
        """Damage-based knockdown factor.

        .. math::

            KD_{\\text{delam}} = (1 - D)^{1.5}

        Returns
        -------
        float
            Knockdown factor in (0, 1].
        """
        return float((1.0 - self.damage_index) ** 1.5)

    def combined_knockdown(
        self,
        gamma_Y: float | None = None,
        material: OrthotropicMaterial | None = None,
    ) -> float:
        """Combined kink-band and delamination knockdown.

        .. math::

            KD = \\frac{(1 - D)^{1.5}}{1 + \\theta_{\\text{eff}} / \\gamma_Y}

        Parameters
        ----------
        gamma_Y : float, optional
            Matrix yield shear strain.
        material : OrthotropicMaterial, optional
            Material providing ``gamma_Y`` if not given directly.

        Returns
        -------
        float
            Combined knockdown factor in (0, 1].
        """
        return self.knockdown(gamma_Y, material) * self.delamination_knockdown()

    # ------------------------------------------------------------------
    # FailureCriterion interface
    # ------------------------------------------------------------------

    def evaluate(
        self,
        stress_local: np.ndarray,
        material: OrthotropicMaterial,
        context=None,
    ) -> FailureResult:
        """Evaluate kink-band criterion at a single material point.

        The failure index is::

            FI = |sigma_11| / (Xc * combined_knockdown)

        Only the fibre-direction normal stress is used.  The combined
        knockdown incorporates the effective misalignment and damage
        stored in this instance.

        Parameters
        ----------
        stress_local : np.ndarray
            Shape ``(6,)`` stress vector in local material coordinates.
        material : OrthotropicMaterial
            Material with ``Xc`` (compressive strength) and ``gamma_Y``.

        Returns
        -------
        FailureResult
            Failure index, mode (``"kink_band"``), reserve factor, and
            criterion name.
        """
        stress_local = np.asarray(stress_local, dtype=np.float64)
        s1 = stress_local[0]

        # Kink-banding is a compression-only mechanism (Xc allowable).
        # In tension, this criterion does not apply; tensile fibre failure
        # is handled by a separate tension criterion.
        if s1 >= 0.0:
            return FailureResult(
                index=0.0,
                mode="kinkband (compression only — N/A in tension)",
                reserve_factor=float("inf"),
                criterion_name=self.name,
            )

        kd = self.combined_knockdown(material=material)
        allowable = material.Xc * kd

        fi = abs(s1) / allowable if allowable > 0 else float("inf")

        mode = "kink_band"
        rf = 1.0 / fi if fi > 0 else float("inf")

        return FailureResult(
            index=float(fi),
            mode=mode,
            reserve_factor=rf,
            criterion_name=self.name,
        )

    _MODE_TENSION = "kinkband (compression only — N/A in tension)"

    def evaluate_field(
        self,
        stress_field: np.ndarray,
        material: OrthotropicMaterial,
        contexts=None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorised kink-band evaluation across an array of stress states.

        Identical results to per-point :meth:`evaluate` (issue #299): the
        knockdown is a per-instance scalar, so the whole field reduces to
        one elementwise expression on ``sigma_11``.

        Parameters
        ----------
        stress_field : np.ndarray
            Shape ``(N, 6)`` array of local stress vectors.
        material : OrthotropicMaterial
            Material with ``Xc`` and ``gamma_Y``; shared by all N points.
        contexts : list, optional
            Ignored — the effective angle and damage live on the instance.

        Returns
        -------
        indices, modes, reserve_factors : np.ndarray
            Shape ``(N,)`` arrays matching :meth:`evaluate` per point.
        """
        s = np.asarray(stress_field, dtype=np.float64)
        if s.ndim != 2 or s.shape[1] != 6:
            raise ValueError(
                f"stress_field must have shape (N, 6), got {s.shape}"
            )
        s1 = s[:, 0]
        n = s1.shape[0]

        kd = self.combined_knockdown(material=material)
        allowable = material.Xc * kd

        compressive = s1 < 0.0
        indices = np.zeros(n, dtype=np.float64)
        if allowable > 0:
            indices[compressive] = np.abs(s1[compressive]) / allowable
        else:
            indices[compressive] = np.inf

        modes = np.where(
            compressive, "kink_band", self._MODE_TENSION
        ).astype("U64")

        reserve_factors = np.full(n, np.inf, dtype=np.float64)
        positive = indices > 0
        reserve_factors[positive] = 1.0 / indices[positive]
        return indices, modes, reserve_factors


class InterlaminarDamage:
    """Analytical interlaminar damage model from the dual-wrinkle repository.

    Computes a damage index D that captures the combined effect of wrinkle
    amplitude, fibre misalignment angle, and morphology on interlaminar
    integrity.

    Damage Index
    ------------
    ::

        D = D0 * (A / A1)^1.5 * (1 + beta * max(theta - theta_c, 0)) * M_f

    where:
    - ``D0``   = base damage coefficient (default 0.15)
    - ``A``    = wrinkle amplitude [mm]
    - ``A1``   = reference amplitude (1 ply thickness, default 0.183 mm)
    - ``beta`` = angle sensitivity parameter (default 3.0)
    - ``theta``= maximum fibre misalignment angle [rad]
    - ``theta_c`` = critical angle below which no angle-driven damage (default 0.1 rad)
    - ``M_f``  = morphology factor (from phase offset and loading)

    Damage-to-Strength Conversion
    ------------------------------
    ::

        sigma / sigma_0 = (1 - D)^1.5

    Parameters
    ----------
    D0 : float
        Base damage coefficient (default 0.15).
    beta_angle : float
        Angle sensitivity parameter (default 3.0).
    theta_crit : float
        Critical misalignment angle in radians (default 0.1).

    All three must be finite and non-negative; a ``ValueError`` is raised
    otherwise.

    Examples
    --------
    >>> dmg = InterlaminarDamage()
    >>> D = dmg.damage_index(amplitude=0.366, theta=0.15, morphology_factor=1.0)
    >>> dmg.damage_to_strength(D)  # returns (1-D)^1.5
    0.36646076482133927
    """

    def __init__(
        self,
        D0: float = 0.15,
        beta_angle: float = 3.0,
        theta_crit: float = 0.1,
    ) -> None:
        require_finite("D0", D0, 0.0)
        require_finite("beta_angle", beta_angle, 0.0)
        require_finite("theta_crit", theta_crit, 0.0)
        self.D0 = D0
        self.beta_angle = beta_angle
        self.theta_crit = theta_crit

    def damage_index(
        self,
        amplitude: float,
        theta: float,
        morphology_factor: float,
        A1: float = 0.183,
    ) -> float:
        """Compute the interlaminar damage index D.

        Parameters
        ----------
        amplitude : float
            Wrinkle amplitude A [mm].
        theta : float
            Maximum fibre misalignment angle [rad].
        morphology_factor : float
            Morphology factor M_f from phase offset and loading mode.
        A1 : float
            Reference amplitude (1 ply thickness) [mm].  Default 0.183.

        Returns
        -------
        float
            Damage index D in [0, 1).  Clamped to [0, 0.999] for
            numerical safety.
        """
        amplitude_term = (amplitude / A1) ** 1.5
        angle_excess = max(theta - self.theta_crit, 0.0)
        angle_term = 1.0 + self.beta_angle * angle_excess

        D = self.D0 * amplitude_term * angle_term * morphology_factor
        return float(np.clip(D, 0.0, 0.999))

    def damage_to_strength(self, D: float) -> float:
        """Convert damage index to strength retention ratio.

        Parameters
        ----------
        D : float
            Damage index in [0, 1).

        Returns
        -------
        float
            Strength ratio ``(1 - D)^1.5`` in (0, 1].
        """
        return float((1.0 - D) ** 1.5)
