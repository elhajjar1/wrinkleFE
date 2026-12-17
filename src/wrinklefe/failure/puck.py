"""Puck action-plane failure criterion for orthotropic composite laminates.

Implements the Puck criterion with separate fibre failure (FF) and
inter-fibre failure (IFF) evaluations.  The IFF check searches over
fracture plane angles to find the critical orientation.

Fibre Failure (FF) -- Simplified
--------------------------------
Tension (sigma_1 >= 0)::

    FI_FF = sigma_1 / Xt

Compression (sigma_1 < 0)::

    FI_FF = -sigma_1 / Xc

(The full Puck FF includes stress magnification factors from transverse
stresses; this implementation uses the simplified form.)

Inter-Fibre Failure (IFF) -- Action-Plane Search
-------------------------------------------------
The fracture plane is defined by the angle theta measured from the
2-direction.  Stresses resolved on the fracture plane::

    sigma_n(theta)  = s2*cos^2(theta) + s3*sin^2(theta) + 2*t23*sin(theta)*cos(theta)
    tau_nt(theta)   = (s3-s2)*sin(theta)*cos(theta) + t23*(cos^2(theta) - sin^2(theta))
    tau_n1(theta)   = t12*cos(theta) + t13*sin(theta)

The stress exposure on a plane at angle theta is Puck's 3D action-plane
criterion (Puck & Schurmann 2002; VDI 2014), which is linear in the
load::

    sigma_n >= 0:
        f_E = sqrt( ((1/Yt - P_t) * sigma_n)^2
                    + (tau_nt / R_tt)^2 + (tau_n1 / S12)^2 )
              + P_t * sigma_n

    sigma_n < 0:
        f_E = sqrt( (tau_nt / R_tt)^2 + (tau_n1 / S12)^2
                    + (P_c * sigma_n)^2 )
              + P_c * sigma_n

with the action-plane transverse shear strength
``R_tt = Yc / (2 * (1 + p_perp_psi_c))`` and the inclination terms
interpolated between the two shear directions on the plane::

    P = p_perp_psi / R_tt * cos^2(psi) + p_perp_par / S12 * sin^2(psi),
    cos^2(psi) = tau_nt^2 / (tau_nt^2 + tau_n1^2)

(``p_perp_psi_t`` / ``p_perp_par_t`` in ``P_t``, the ``_c`` pair in
``P_c``).  The criterion recovers the strengths it is built from: pure
``sigma_22 = Yt`` and pure ``tau_12 = S12`` give ``f_E = 1`` on the
``theta = 0`` plane, and pure ``sigma_22 = -Yc`` gives ``f_E = 1`` on the
inclined plane ``cos^2(theta) = 1 / (2 (1 + p_perp_psi_c))`` (about 51
degrees for the default parameter).  ``S23`` is not an input: Puck
derives the transverse shear resistance from ``Yc``.

The search sweeps theta from -90 deg to +90 deg (``n_theta`` planes,
1 deg apart by default) and returns the largest ``f_E``.  The mode is
labelled from the critical plane:

- ``iff_mode_a``: the plane is in tension (``sigma_n >= 0``).
- ``iff_mode_b``: the plane is compressed and carries no transverse
  shear ``tau_nt``, so it fails by longitudinal shear.
- ``iff_mode_c``: the plane is compressed and carries transverse shear.

In plane stress these are Puck's modes A, B and C: B fractures on the
``theta = 0`` plane and C on an inclined one.

Because ``f_E`` is linear in the load, the reserve factor is ``1 / FI``
exactly.

Default Puck Inclination Parameters
------------------------------------
- p_perp_par_t  = 0.30  (p_perp_parallel, tension)
- p_perp_par_c  = 0.25  (p_perp_parallel, compression)
- p_perp_psi_t  = 0.20  (Puck's p_perp_perp, tension)
- p_perp_psi_c  = 0.25  (Puck's p_perp_perp, compression)

References
----------
- Puck, A. & Schurmann, H. (1998). Composites Science and Technology, 58.
- Puck, A. & Schurmann, H. (2002). Composites Science and Technology, 62.
"""

from __future__ import annotations

import numpy as np

from wrinklefe.core._checks import require_count, require_finite
from wrinklefe.core.material import OrthotropicMaterial
from wrinklefe.failure.base import FailureCriterion, FailureResult


class PuckCriterion(FailureCriterion):
    """Puck action-plane failure criterion for 3-D orthotropic composites.

    Evaluates both fibre failure (FF) and inter-fibre failure (IFF).
    The overall failure index is the maximum of the two.

    Parameters
    ----------
    p_perp_par_t : float
        Inclination parameter p_perp_parallel for tension (default 0.30).
    p_perp_par_c : float
        Inclination parameter p_perp_parallel for compression (default 0.25).
    p_perp_psi_t : float
        Inclination parameter for transverse shear, Puck's
        ``p_perp_perp``, for tension (default 0.20).
    p_perp_psi_c : float
        The same for compression (default 0.25).  It also sets the
        action-plane transverse shear strength
        ``R_tt = Yc / (2 * (1 + p_perp_psi_c))``.
    n_theta : int
        Number of fracture-plane angles to search over [-90, 90] degrees
        (default 181, i.e. 1-degree increments).  At least 2.

    The four inclination parameters must be finite and non-negative; they
    enter as ``1 + p``, ``sqrt(1 + 2p)`` and ``S + p * sigma_n``.

    Raises
    ------
    ValueError
        If an inclination parameter is negative or not finite, or
        *n_theta* is below 2.
    TypeError
        If *n_theta* is not an integer.

    Attributes
    ----------
    name : str
        ``"puck"``
    """

    name = "puck"
    # evaluate_field is pinned bit-identical to evaluate (issue #299,
    # tests/test_failure/test_vectorized_field_issue299.py).
    FIELD_PATH_IS_EXACT = True

    def __init__(
        self,
        p_perp_par_t: float = 0.30,
        p_perp_par_c: float = 0.25,
        p_perp_psi_t: float = 0.20,
        p_perp_psi_c: float = 0.25,
        n_theta: int = 181,
    ) -> None:
        for name, p in (
            ("p_perp_par_t", p_perp_par_t),
            ("p_perp_par_c", p_perp_par_c),
            ("p_perp_psi_t", p_perp_psi_t),
            ("p_perp_psi_c", p_perp_psi_c),
        ):
            require_finite(name, p, 0.0)
        require_count("n_theta", n_theta, 2)
        self.p_perp_par_t = p_perp_par_t
        self.p_perp_par_c = p_perp_par_c
        self.p_perp_psi_t = p_perp_psi_t
        self.p_perp_psi_c = p_perp_psi_c
        self.n_theta = n_theta

    # ------------------------------------------------------------------
    # Fibre failure
    # ------------------------------------------------------------------

    @staticmethod
    def _fibre_failure(
        s1: float, Xt: float, Xc: float
    ) -> tuple[float, str]:
        """Evaluate simplified fibre failure.

        Parameters
        ----------
        s1 : float
            Fibre-direction stress sigma_11.
        Xt, Xc : float
            Tensile and compressive fibre strengths.

        Returns
        -------
        fi : float
            Fibre failure index.
        mode : str
            ``"fiber_tension"`` or ``"fiber_compression"``.
        """
        if s1 >= 0:
            return s1 / Xt, "fiber_tension"
        else:
            return -s1 / Xc, "fiber_compression"

    # ------------------------------------------------------------------
    # Inter-fibre failure (action-plane search)
    # ------------------------------------------------------------------

    def _iff_kernel(
        self,
        s: np.ndarray,
        material: OrthotropicMaterial,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Action-plane search for ``N`` stress states at once.

        The one implementation of the inter-fibre criterion: the scalar
        :meth:`evaluate` calls it with ``N = 1`` and :meth:`evaluate_field`
        with blocks of rows, so the two paths agree bitwise (issue #299).

        Parameters
        ----------
        s : np.ndarray
            Shape ``(N, 6)`` local stress vectors.
        material : OrthotropicMaterial
            Supplies ``Yt``, ``Yc`` and ``S12``.

        Returns
        -------
        fi : np.ndarray
            Shape ``(N,)`` largest stress exposure over the planes.
        mode_code : np.ndarray
            Shape ``(N,)``: 0, 1 or 2 for modes A, B and C.
        theta : np.ndarray
            Shape ``(N,)`` critical plane angle (radians).
        """
        s2 = s[:, 1][:, None]
        s3 = s[:, 2][:, None]
        t23 = s[:, 3][:, None]
        t13 = s[:, 4][:, None]
        t12 = s[:, 5][:, None]

        R_par = material.S12
        R_tt = material.Yc / (2.0 * (1.0 + self.p_perp_psi_c))

        thetas = np.linspace(-np.pi / 2, np.pi / 2, self.n_theta)
        cos_t = np.cos(thetas)[None, :]
        sin_t = np.sin(thetas)[None, :]

        sigma_n = s2 * cos_t * cos_t + s3 * sin_t * sin_t + 2.0 * t23 * sin_t * cos_t
        tau_nt = (s3 - s2) * sin_t * cos_t + t23 * (cos_t * cos_t - sin_t * sin_t)
        tau_n1 = t12 * cos_t + t13 * sin_t

        # Direction of the resultant shear on the plane.  A plane with no
        # shear takes cos^2(psi) = 1.
        nt_sq = tau_nt * tau_nt
        n1_sq = tau_n1 * tau_n1
        tau_sq = nt_sq + n1_sq
        with np.errstate(invalid="ignore"):
            cos2psi = nt_sq / tau_sq
        cos2psi[tau_sq == 0.0] = 1.0

        # P = p_tt / R_tt * cos^2(psi) + p_par / S12 * sin^2(psi)
        t_par = self.p_perp_par_t / R_par
        c_par = self.p_perp_par_c / R_par
        pt_sn = (t_par + (self.p_perp_psi_t / R_tt - t_par) * cos2psi) * sigma_n
        pc_sn = (c_par + (self.p_perp_psi_c / R_tt - c_par) * cos2psi) * sigma_n

        shear = nt_sq / (R_tt * R_tt) + n1_sq / (R_par * R_par)
        a = sigma_n / material.Yt - pt_sn
        tension = sigma_n >= 0.0
        fi_grid = np.where(
            tension,
            np.sqrt(a * a + shear) + pt_sn,
            np.sqrt(shear + pc_sn * pc_sn) + pc_sn,
        )

        rows = np.arange(s.shape[0])
        idx = np.argmax(fi_grid, axis=1)
        theta = thetas[idx]
        # Mode B: a compressed critical plane with no transverse shear,
        # i.e. normal to a principal direction of (s2, s3, t23).  tau_nt
        # varies as radius * sin(2 * offset) about that direction, so
        # "none" means within three quarters of a grid step of it.
        radius = np.sqrt(0.25 * (s2 - s3) * (s2 - s3) + t23 * t23)[:, 0]
        step = np.pi / (self.n_theta - 1)
        no_transverse_shear = (
            np.abs(tau_nt[rows, idx]) <= radius * np.sin(1.5 * step)
        )
        mode_code = np.where(
            tension[rows, idx], 0, np.where(no_transverse_shear, 1, 2)
        )
        return fi_grid[rows, idx], mode_code, theta

    def _inter_fibre_failure(
        self,
        stress_local: np.ndarray,
        material: OrthotropicMaterial,
    ) -> tuple[float, str, float]:
        """Inter-fibre failure at one point: ``(f_E, mode, theta_fp)``."""
        s = np.asarray(stress_local, dtype=np.float64).reshape(1, 6)
        fi, code, theta = self._iff_kernel(s, material)
        return float(fi[0]), str(self._IFF_MODE_LABELS[code[0]]), float(theta[0])

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def evaluate(
        self,
        stress_local: np.ndarray,
        material: OrthotropicMaterial,
        context=None,
    ) -> FailureResult:
        """Evaluate the Puck criterion at a single material point.

        The overall failure index is the maximum of fibre failure (FF) and
        inter-fibre failure (IFF).

        Parameters
        ----------
        stress_local : np.ndarray
            Shape ``(6,)`` stress vector in local material coordinates.
        material : OrthotropicMaterial
            Material with strength allowables and inclination parameters.

        Returns
        -------
        FailureResult
            Contains the governing failure index, mode, reserve factor,
            and criterion name.
        """
        stress_local = np.asarray(stress_local, dtype=np.float64)

        fi_ff, mode_ff = self._fibre_failure(
            stress_local[0], material.Xt, material.Xc
        )
        fi_iff, mode_iff, _ = self._inter_fibre_failure(stress_local, material)

        if fi_ff >= fi_iff:
            fi, mode = fi_ff, mode_ff
        else:
            fi, mode = fi_iff, mode_iff

        rf = 1.0 / fi if fi > 0 else float("inf")

        return FailureResult(
            index=fi,
            mode=mode,
            reserve_factor=rf,
            criterion_name=self.name,
        )

    # ------------------------------------------------------------------
    # Vectorised field evaluation (issue #299)
    # ------------------------------------------------------------------

    _IFF_MODE_LABELS = np.array(
        ["iff_mode_a", "iff_mode_b", "iff_mode_c"], dtype="U32"
    )

    # Rows per block for the (N, n_theta) action-plane grid. Small enough
    # that a block's ~10 temporaries (block x n_theta float64) stay cache
    # resident — measured ~3x faster than materialising the full grid on
    # an 80k-point field.
    _FIELD_CHUNK = 2048

    def evaluate_field(
        self,
        stress_field: np.ndarray,
        material: OrthotropicMaterial,
        contexts=None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorised Puck evaluation across an array of stress states.

        Broadcasts the action-plane search over a ``(N, n_theta)`` grid —
        the fracture-plane resolution of stresses is pure elementwise
        math — and takes the per-point argmax over the angle axis,
        reproducing per-point :meth:`evaluate` exactly (same expressions,
        same first-maximum tie-breaking). Rows are processed in blocks of
        :attr:`_FIELD_CHUNK` so the angle-grid temporaries stay cache
        resident; chunking does not change any per-element arithmetic.

        Parameters
        ----------
        stress_field : np.ndarray
            Shape ``(N, 6)`` array of local stress vectors.
        material : OrthotropicMaterial
            Material with strength allowables; shared by all N points.
        contexts : list, optional
            Ignored — Puck has no context dependence.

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
        n = s.shape[0]
        indices = np.empty(n, dtype=np.float64)
        modes = np.empty(n, dtype="U32")
        reserve_factors = np.empty(n, dtype=np.float64)
        for start in range(0, n, self._FIELD_CHUNK):
            block = slice(start, min(start + self._FIELD_CHUNK, n))
            fi_b, mode_b, rf_b = self._evaluate_field_block(s[block], material)
            indices[block] = fi_b
            modes[block] = mode_b
            reserve_factors[block] = rf_b
        return indices, modes, reserve_factors

    def _evaluate_field_block(
        self,
        s: np.ndarray,
        material: OrthotropicMaterial,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One cache-sized block of the vectorised evaluation."""
        s1 = s[:, 0]
        fi_iff, mode_code, _ = self._iff_kernel(s, material)
        modes_iff = self._IFF_MODE_LABELS[mode_code]

        # Fibre failure (simplified): tension vs compression on sigma_11.
        fi_ff = np.where(s1 >= 0, s1 / material.Xt, -s1 / material.Xc)
        modes_ff = np.where(
            s1 >= 0, "fiber_tension", "fiber_compression"
        ).astype("U32")

        ff_governs = fi_ff >= fi_iff
        indices = np.where(ff_governs, fi_ff, fi_iff)
        modes = np.where(ff_governs, modes_ff, modes_iff).astype("U32")

        with np.errstate(divide="ignore"):
            reserve_factors = np.where(
                indices > 0,
                1.0 / np.where(indices > 0, indices, 1.0),
                np.inf,
            )
        return indices, modes, reserve_factors
