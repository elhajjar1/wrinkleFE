"""Closed-form knockdown models and their calibration constants.

The analytical side of :mod:`wrinklefe.analysis`: the kink-band and
confinement terms, the profile-proportional strength and modulus
knockdowns, and the wavelength estimate.  Nothing here builds a mesh or
solves a system.

Import from :mod:`wrinklefe.analysis`, not from this module.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from wrinklefe.core.material import OrthotropicMaterial
from wrinklefe.core.transforms import rotate_stiffness_3d

#: Why ``analytical_onset_knockdown`` must not be relied on (issue #463).
#: Reported with the value in the results JSON, on the critical-value
#: search when it targets ``onset_knockdown``, and in the CLI.
ONSET_ESTIMATE_CAVEAT = (
    "The analytical delamination-onset estimate is unvalidated. Against "
    "the measured damage onset of one study's tension coupons it was "
    "above the measurement on all nine multidirectional coupons, by up "
    "to about 260%, and 94% to 98% below it on the unidirectional ones: "
    "its notional interface flaw spans the whole block of adjacent 0-deg "
    "plies, which on a unidirectional laminate is the full thickness. Do "
    "not use it to set an acceptance limit (issue #463)."
)

# Analytical damage model constants (Section 6 of CLAUDE.md)
_D0 = 0.15       # Base damage coefficient
_BETA_ANGLE = 3.0  # Angle sensitivity
_THETA_CRIT = 0.1  # Critical angle (rad)
_A_REF = 0.183    # Reference amplitude (1 ply thickness, mm)

# Number of x points of the modulus knockdown's series average.
_N_PROFILE_PTS = 500

# Number of x points of the profile-proportional strength knockdown,
# integrated with the trapezoid rule over a window of three wavelengths.
# The local angle has a kink at every crest and trough, so the average
# converges slowly: a plain mean of 500 points was up to 1.2e-3 off, and
# 6001 points (2000 steps per wavelength) are within about 2e-6 on the
# validation cases and 3e-5 on extreme ones.
_N_STRENGTH_PTS = 6001

# Confinement model constants
# Rounded values, chosen by comparison with compression strengths of the
# laminates of Elhajjar (2025), T700/2510, and Mukhopadhyay (2015), a
# blocked layup. No fit is documented, and they have not been set again
# since the data of both were corrected (docs/model_parameters.md).
_GAMMA_Y_UD = 0.032   # UD matrix yield strain (no confinement)
_ALPHA_CONF = 0.050   # confinement boost coefficient (per off-axis-neighbour score)

# Block-size penalty: each additional 0-deg ply in a consecutive run beyond
# the first reduces gamma_Y_eff by this amount. Captures the empirical
# observation that blocked layups such as Mukhopadhyay's [0_2] (effectively
# [0_4] across the symmetry plane) kink more easily than the neighbour-
# counting confinement score alone predicts: inner 0-deg faces of a block
# are bracketed by another 0-deg ply that does not constrain lateral
# expansion of the kink band. Only applied when at least one off-axis ply
# exists so pure UD ([0]_n) remains at 0.032. Chosen to lower the error on
# the three compression strengths of that laminate.
_BETA_BLOCK = 0.010   # per-extra-ply block penalty on gamma_Y_eff

# Lower bound on gamma_Y_eff so a long 0-deg block cannot drive it negative
# or arbitrarily close to zero (which would otherwise produce a degenerate
# Budiansky-Fleck knockdown).
_GAMMA_Y_FLOOR = _GAMMA_Y_UD / 2.0  # = 0.016 (UD half-strain floor)

#: Issue #451: a laminate whose 0-deg plies make up at least this fraction
#: of the plies is *UD-dominated*. Until issue #569 this was also where
#: the peak-angle kink-band knockdown switched to the material-anchored
#: strain budget ``S12 / Xc`` (:func:`_ud_kink_strain_budget`); the budget
#: is now blended in over a range (:data:`_UD_BLEND_START`), and this
#: fraction only classifies a laminate, for the scope check of the
#: penetration gate.
#: Every multidirectional validation layup sits at or below 40 % 0-deg
#: plies (A, B, M-MD 37.5 %; C and J-QI 25 %; D, H-MD 40 %; I 36 %) and
#: Pilato's near-UD laminate (Dataset K, 0/90 woven sub-plies) at 89 %,
#: so any cut in (0.40, 0.89] separates them. At 0.75 most 0-deg plies
#: sit next to another 0-deg ply, where the confinement model's
#: off-axis-neighbour argument no longer applies.
_UD_DOMINATED_FRACTION = 0.75


#: Issue #569: the range of 0-deg ply fraction over which the kink-band
#: strain budget passes, linearly, from the layup confinement model to
#: the unidirectional value (:func:`_ud_blend_weight`). It replaces two
#: switches: the block penalty that was skipped for pure UD only, so one
#: off-axis ply halved the budget of a UD laminate, and the
#: material-anchored budget that started at 75 % 0-deg plies, where the
#: predicted retention tripled from one ply to the next.
#:
#: The two numbers are set by a gap in the validation data. They are not
#: fitted to data. Every multidirectional validation layup has at most
#: 40 % 0-deg plies, and the only near-UD one (Pilato, 16 of 18 sub-plies)
#: has 88.9 %; nothing between the two has been tested against these
#: models. The blend starts where the multidirectional data end and ends
#: at 7 of 8 plies, just short of Pilato, so every validation case keeps
#: the budget it had, bit for bit. Between the two a budget is an
#: interpolation that no measurement checks: the straight line is the
#: simplest choice, and any other monotonic curve across the gap would
#: fit the validation set equally well.
_UD_BLEND_START = 0.40
_UD_BLEND_END = 0.875


def _ud_blend_weight(angles: Sequence[float], tol: float = 5.0) -> float:
    """Weight of the unidirectional strain budget, 0 to 1 (issue #569).

    ``0`` up to :data:`_UD_BLEND_START` of 0-deg plies (the layup
    confinement model alone), ``1`` from :data:`_UD_BLEND_END` (the
    unidirectional budget alone), linear in the 0-deg ply fraction in
    between. Exactly 0 or 1 on every validation layup.
    """
    f0 = _zero_ply_fraction(angles, tol)
    w = (f0 - _UD_BLEND_START) / (_UD_BLEND_END - _UD_BLEND_START)
    return min(max(w, 0.0), 1.0)


def _confined_fraction(angles: list[float], tol: float = 5.0) -> float:
    """Weighted confinement fraction for 0-degree plies.

    Each 0-degree ply is scored by how many of its neighbors are off-axis:
        - Both neighbors off-axis (or free surface): score = 1.0
        - One neighbor off-axis, one neighbor 0-deg:  score = 0.5
        - Both neighbors 0-deg (block interior):      score = 0.0

    This partial-confinement model correctly handles both dispersed
    layups (e.g., [0/45/90/-45]) and blocked layups (e.g., [0_2/90_2]).

    Used to compute the effective matrix yield strain:
        gamma_Y_eff = gamma_Y_UD + alpha * f_confined

    Values, before the block penalty of :func:`_layup_gamma_Y`:
        - UD [0]_n:       f=0.000, gamma_Y=0.032
        - Mukhopadhyay (2015): f=0.417, gamma_Y=0.053  (blocked [0_2])
        - Elhajjar (2025): f=0.833, gamma_Y=0.074  (dispersed)
    """
    n_0 = sum(1 for a in angles if abs(a) < tol)
    if n_0 == 0:
        return 0.0
    score = 0.0
    for i, a in enumerate(angles):
        if abs(a) < tol:
            left_ok = (abs(angles[i - 1]) > tol) if i > 0 else True
            right_ok = (abs(angles[i + 1]) > tol) if i < len(angles) - 1 else True
            if left_ok and right_ok:
                score += 1.0
            elif left_ok or right_ok:
                score += 0.5
            # else: both neighbors are 0-deg → score += 0.0
    return score / n_0


def _effective_gamma_Y(angles: list[float]) -> float:
    """Layup strain budget with the block penalty faded out towards UD.

    The budget of the profile-averaged compression path (``graded``,
    ``rod``, ``dent``, ``hump``), and the one a tension run reports.
    Issue #569: :func:`_layup_gamma_Y`, raised towards ``gamma_Y_UD``
    where it is below it, in proportion to :func:`_ud_blend_weight`::

        gamma_Y_eff = gamma_Y_layup + w * max(gamma_Y_UD - gamma_Y_layup, 0)

    The block penalty used to switch off at pure UD only, so ``[0_7/90]``
    sat on the 0.016 floor where ``[0]_8`` had 0.032. A budget above the
    UD value (a dispersed layup) is left alone. Up to 40 % 0-deg plies
    this is :func:`_layup_gamma_Y` exactly, which covers every
    multidirectional validation layup; pure UD keeps 0.032. In between
    it is an interpolation with no test behind it (see
    :data:`_UD_BLEND_START`).
    """
    gamma_Y = _layup_gamma_Y(angles)
    w = _ud_blend_weight(angles)
    return gamma_Y + w * max(_GAMMA_Y_UD - gamma_Y, 0.0)


def _peak_angle_gamma_Y(
    angles: list[float], material: OrthotropicMaterial
) -> float:
    """Strain budget of the peak-angle compression path (issue #569).

    The layup confinement model, blended into the material-anchored
    unidirectional budget ``g = S12 / Xc``
    (:func:`_ud_kink_strain_budget`, issue #451) as the 0-deg ply
    fraction rises::

        gamma_Y_eff = (1 - w) * gamma_Y_layup + w * g

    with ``w`` from :func:`_ud_blend_weight`. Until issue #569 ``g``
    switched on at 75 % 0-deg plies: 14 of 20 plies at 0 deg kept 12 %
    of the strength and 15 of 20 kept 36 %. At ``w = 0`` this is
    :func:`_layup_gamma_Y` and at ``w = 1`` it is ``g``, exactly, so no
    validation case moves. In between it is an interpolation with no
    test behind it (see :data:`_UD_BLEND_START`).
    """
    w = _ud_blend_weight(angles)
    if w <= 0.0:
        return _layup_gamma_Y(angles)
    g = _ud_kink_strain_budget(material)
    if w >= 1.0:
        return g
    return (1.0 - w) * _layup_gamma_Y(angles) + w * g


def _layup_gamma_Y(angles: list[float]) -> float:
    """Compute layup-dependent effective matrix yield strain.

    Three-parameter model::

        gamma_Y_eff = max(
            gamma_Y_UD + alpha_conf * f_confined
                       - beta_block * max(n_block_max - 1, 0),
            gamma_Y_floor,
        )

    where:

    * ``f_confined`` is the weighted confinement fraction of 0-degree
      plies (0 = unconfined, 1 = fully interspersed; see
      :func:`_confined_fraction`).  The linear ``alpha_conf`` term
      captures the constraint that off-axis plies impose on kink-band
      lateral expansion in multidirectional laminates.
    * ``n_block_max`` is the longest run of consecutive 0-degree plies
      (see :func:`_max_consecutive_zero_plies`).  The ``beta_block``
      term penalises long 0-deg blocks: each additional ply inside a
      block beyond the first contributes another increment of
      lateral-expansion freedom that the neighbour-counting confinement
      score does not capture.  Inner 0-deg faces of a block are
      bracketed by another 0-deg ply that does not constrain kink-band
      lateral expansion, so the matrix yields at a lower applied shear
      strain in blocked layups than in dispersed layups with the same
      ``f_confined``.

    The block penalty is only applied when at least one off-axis ply
    exists in the layup.  Pure UD ``[0]_n`` would otherwise be driven
    below that value by the penalty term; with the guard, UD
    retains ``gamma_Y_eff = gamma_Y_UD = 0.032`` regardless of ``n``.

    The result is floored at ``_GAMMA_Y_FLOOR`` (= gamma_Y_UD / 2) so
    very thick 0-blocks cannot drive ``gamma_Y_eff`` arbitrarily close
    to zero, which would otherwise produce a degenerate Budiansky-Fleck
    knockdown.

    With CLT-weighted compression (``KD_lam = f0 * KD_BF + (1 - f0)``),
    the confinement effect is separated from load redistribution.

    Values on the layups it was set on (beta_block = 0.010):

    ======================================  =======  ===============  ==========
    Layup                                   ``f``    ``n_block_max``  ``gamma_Y``
    ======================================  =======  ===============  ==========
    UD ``[0]_n``                            ~0.13    n (guard skips)  0.032
    Mukhopadhyay ``[..../0_2]_3s``          ~0.42    4 (block of 4    ~0.023
                                                     at symmetry
                                                     plane)
    Elhajjar ``[0/45/90/-45/0/45/-45/0]_s`` ~0.83    2 (only at the   ~0.064
                                                     symmetry plane)
    ======================================  =======  ===============  ==========

    This is the layup model alone, with the guard that skips the block
    penalty for pure UD only. Above 40 % 0-deg plies neither path takes
    it as it stands (issue #569): the profile-averaged path goes through
    :func:`_effective_gamma_Y`, which fades the block penalty out
    towards UD, and the peak-angle compression path through
    :func:`_peak_angle_gamma_Y`, which blends into ``S12 / Xc`` from
    the material card (issue #451, :func:`_ud_kink_strain_budget`).
    """
    fc = _confined_fraction(angles)
    # Guard: pure UD has no off-axis plies; the block penalty would
    # otherwise drive its gamma_Y below the UD value.
    n_off_axis = sum(1 for a in angles if abs(a) >= 5.0)
    if n_off_axis == 0:
        return _GAMMA_Y_UD
    n_block_max = _max_consecutive_zero_plies(angles)
    block_penalty = _BETA_BLOCK * max(n_block_max - 1, 0)
    gamma_Y = _GAMMA_Y_UD + _ALPHA_CONF * fc - block_penalty
    return max(gamma_Y, _GAMMA_Y_FLOOR)


def _check_closed_form_angles(angles: Sequence[float]) -> None:
    """Refuse a layup the closed-form strength models have no rule for.

    The models know three kinds of ply: 0 (less than 5 degrees off),
    +/-45 (more than 40 and less than 50) and 90 (more than 85). Any
    other angle used to be left out of the axial-stiffness share ``f_0``
    without a message, so ``[5/90/90/5]`` reported no strength loss where
    ``[4.9/90/90/4.9]`` lost 18 %. Such a layup is now refused.

    Raises
    ------
    ValueError
        If a ply is none of the three.
    """
    unsupported = sorted({
        a for a in angles
        if not (abs(a) < 5.0 or 40.0 < abs(a) < 50.0 or abs(a) > 85.0)
    })
    if unsupported:
        listed = ", ".join(f"{a:g}" for a in unsupported)
        raise ValueError(
            "The closed-form strength models support plies at 0 (less than 5 "
            "degrees off), +/-45 (between 40 and 50) and 90 (more than 85) "
            "only, the limits not included; this layup "
            f"also has plies at {listed} degrees. They were calibrated and "
            "validated on such layups, and have no rule for how much load "
            "another ply carries or whether it kinks."
        )


def _zero_ply_fraction(angles: Sequence[float], tol: float = 5.0) -> float:
    """Fraction of plies that are 0-degree (axial) plies within ``tol``.

    0 and 180 degrees are the same fibre direction (the convention of
    :func:`_is_unidirectional`). An empty layup has no 0-degree plies.
    """
    if not angles:
        return 0.0
    n_0 = 0
    for a in angles:
        off = abs(float(a)) % 180.0
        if min(off, 180.0 - off) <= tol:
            n_0 += 1
    return n_0 / len(angles)


def _is_ud_dominated(angles: Sequence[float], tol: float = 5.0) -> bool:
    """True when at least :data:`_UD_DOMINATED_FRACTION` of the plies are 0-deg.

    A classification, used by the scope check of the penetration gate.
    It no longer selects the kink-band strain budget, which is blended
    over a range of 0-deg ply fraction instead (issue #569,
    :func:`_peak_angle_gamma_Y`).
    Pure UD ``[0]_n`` qualifies, and so does a near-UD laminate with a
    few transverse plies (Pilato 2022, 16 of 18 sub-plies at 0 deg);
    quasi-isotropic and other multidirectional layups (at most 40 % 0-deg
    plies in the validation set) do not.
    """
    return _zero_ply_fraction(angles, tol) >= _UD_DOMINATED_FRACTION


def _zero_ply_stiffness_share(
    angles: Sequence[float], material: OrthotropicMaterial
) -> float:
    """Share of the laminate's axial stiffness the 0-degree plies carry.

    The weight ``f_0`` of the closed-form strength models: only the
    0-degree plies lose strength to the waviness, so the laminate keeps
    ``f_0 * KD_0 + (1 - f_0)``. A 0-degree ply counts with ``E1``, a
    90-degree ply with ``E2`` and a 45-degree ply with its transformed
    plane-stress stiffness::

        Qbar11(45) = (Q11 + Q22) / 4 + Q12 / 2 + Q66

    where ``Q11 = E1 / (1 - nu12 nu21)``, ``Q22 = E2 / (1 - nu12 nu21)``,
    ``Q12 = nu12 Q22`` and ``Q66 = G12``. ``1.0`` when no ply is at one
    of these angles.
    """
    n_0 = sum(1 for a in angles if abs(a) < 5)
    n_45 = sum(1 for a in angles if 40 < abs(a) < 50)
    n_90 = sum(1 for a in angles if abs(a) > 85)
    E1, E2, nu12 = material.E1, material.E2, material.nu12
    reduced = 1.0 / (1.0 - nu12 ** 2 * E2 / E1)
    qbar_45 = (
        reduced * ((E1 + E2) / 4.0 + nu12 * E2 / 2.0) + material.G12
    )
    total = n_0 * E1 + n_45 * qbar_45 + n_90 * E2
    return float(n_0 * E1 / total) if total > 0 else 1.0


def _ud_kink_strain_budget(material: OrthotropicMaterial) -> float:
    """Material-anchored kink-band strain budget ``g = S12 / Xc`` (issue #451).

    Budiansky-Fleck kinking with an intrinsic misalignment ``phi_0``
    gives ``sigma_c = tau_Y / (gamma_Y + phi_0 + theta)`` for an extra
    misalignment ``theta``. At ``theta = 0`` this is the pristine
    strength, ``Xc = tau_Y / (gamma_Y + phi_0)``, so the wrinkled
    retention is::

        KD = (gamma_Y + phi_0) / (gamma_Y + phi_0 + theta) = g / (g + theta),
        g = tau_Y / Xc ~ S12 / Xc

    -- the existing law ``1 / (1 + theta / gamma_Y)`` with the strain
    budget read from the material card instead of fitted. The same
    anchoring (``S12`` against ``Xc``) sets LaRC05's intrinsic
    misalignment. The cards in the validation set give 0.069 (T800 of
    Wang 2021) to 0.107 (T700GC/2510), against the layup model's 0.032 for
    UD and its 0.016 floor. Independent check: re-fitting the
    penetration gate's ``gamma_Y`` to one wrinkled test at a time
    (``validation/gate_transfer_study.py``) gives 0.041-0.066 on Thor
    (IM7/8552, S12/Xc = 0.077) and 0.060-0.089 on Pilato (S12/Xc =
    0.102), the same order as the card values.
    """
    return float(material.S12) / float(material.Xc)


def _profile_proportional_kd(
    amplitude: float,
    wavelength: float,
    width: float,
    domain_length: float,
    ply_thickness: float,
    n_plies: int,
    gamma_Y: float,
    theta_max: float,
    *,
    morphology_factor: float = 1.0,
    through_thickness_decay: bool = True,
    z_position_fraction: float = 0.5,
    decay_scale: float | None = None,
    decay_floor: float = 0.0,
    kink_band_quadratic_coeff: float = 0.0,
) -> float:
    """Budiansky-Fleck knockdown averaged over the wrinkle profile.

    Instead of applying a single peak-angle knockdown to all plies,
    this function computes the local fibre angle at every (x, z) point
    in the laminate and averages the Budiansky-Fleck response:

        KD_lam = (1/N) * sum_p [ (1/L_s) * int KD(x, z_p) dx ]

    where the local angle at position (x, z_p) is:

        theta(x, z_p) = |dz_w/dx| * M_f * Phi(z_p)

    with:
        |dz_w/dx|  = slope of the GaussianSinusoidal wrinkle profile
        M_f        = morphology factor (accounts for dual-wrinkle interaction)
        Phi(z_p)   = exp(-(z_p - z_c)^2 / (2 * sigma^2))  (through-thickness
                     decay, standard Gaussian convention with sigma =
                     ``decay_scale``).  This differs from the legacy form
                     ``exp(-(z_p - T/2)^2 / A^2)`` (no factor of 2 — implicit
                     ``sqrt(2)*A`` scale): the new form makes the decay
                     scale an explicit standard deviation.
        z_c        = z_position_fraction * T (laminate thickness)

    The decay scale defaults to ``max(wavelength / 2, amplitude)`` when
    not provided.  The wrinkle's longitudinal extent (set by the
    wavelength) is the physical scale over which a buried wrinkle
    perturbs the through-thickness fibre orientation field: a short-
    wavelength wrinkle decays through only a few plies; a long-wavelength
    wrinkle reaches further.  The legacy ``A``-based scale almost always
    falls inside this default for the calibrated datasets, but for thick
    UD laminates with long wavelengths (e.g. Li 2024) the legacy form
    confined the wrinkle effect to just the midplane plies, leaving
    the laminate KD near 1 even at high amplitudes.

    When *through_thickness_decay* is False, Phi(z_p) = 1 for all plies
    (all plies see the same longitudinal profile).  This is appropriate
    for dual-wrinkle morphologies (stack/convex/concave) where the wrinkle
    extends through the full thickness.

    The per-point knockdown uses the Argon-Fleck quadratic extension of
    the Budiansky-Fleck closed form::

        r = theta_eff / gamma_Y
        KD = 1.0 / (1.0 + r + c_AF * r^2)

    With ``c_AF = 0`` (default) the legacy linear form is recovered.
    Non-zero ``c_AF`` improves the high-angle response (theta > ~20 deg)
    where the linear form systematically over-predicts strength.

    Parameters
    ----------
    amplitude : float
        Wrinkle amplitude A [mm].
    wavelength : float
        Full sinusoidal wavelength lambda [mm].
    width : float
        Gaussian envelope half-width w [mm].
    domain_length : float
        Length L_s of the averaging window [mm], centred on the wrinkle.
        The average rises towards 1 as the window grows, because more of
        it is straight, so the window is part of the model and not a
        property of the coupon. ``WrinkleAnalysis`` passes
        :data:`~wrinklefe.core.wrinkle.CLOSED_FORM_WINDOW_WAVELENGTHS`
        wavelengths whatever its ``AnalysisConfig.domain_length`` (issue
        #564); a direct caller chooses the window, and only that value
        was calibrated.
    ply_thickness : float
        Ply thickness [mm].
    n_plies : int
        Total number of plies.
    gamma_Y : float
        Effective matrix yield shear strain.
    theta_max : float
        Maximum unattenuated fibre angle [rad].
    morphology_factor : float
        Morphology factor M_f that scales the effective angle to account
        for dual-wrinkle interaction (convex < 1.0, concave > 1.0,
        stack = 1.0, graded = 1.0).  Default 1.0.
    through_thickness_decay : bool
        If True (default), apply Gaussian through-thickness decay centred
        at ``z_position_fraction * T`` with scale ``decay_scale`` (see
        below).  If False, all plies see the full wrinkle angle profile
        (Phi = 1).
    z_position_fraction : float
        Fraction of the laminate thickness at which the wrinkle through-
        thickness decay is centred.  ``0.5`` (default) centres the decay
        at the midplane, reproducing the legacy behaviour; ``0.0`` and
        ``1.0`` place the decay centre at the bottom and top surfaces,
        respectively.  Only consulted when ``through_thickness_decay`` is
        True.
    decay_scale : float or None
        Through-thickness Gaussian standard deviation [mm].  When None
        (default) the auto formula ``max(wavelength / 2, amplitude)`` is
        used.  Must be strictly positive when provided.
    decay_floor : float
        Minimum fraction of the wrinkle angle retained at any ply
        (issue #254): the through-thickness term becomes
        ``decay_floor + (1 - decay_floor) * raw`` with ``raw`` the
        Gaussian above — the same floor semantics the tension graded
        path applies, so a sign-flipped load sees the same envelope.
        ``0.0`` (default) reproduces the legacy pure-Gaussian decay
        bit-for-bit; ``1.0`` disables the decay (every ply sees the
        full angle).  Caller is responsible for the [0, 1] range
        (``AnalysisConfig`` validates it).
    kink_band_quadratic_coeff : float
        Argon-Fleck quadratic coefficient ``c_AF`` (dimensionless).
        Default 0.0 (legacy linear BF).  Must be >= 0.

    Returns
    -------
    float
        Profile-averaged BF knockdown factor (0, 1].
    """
    T = n_plies * ply_thickness
    z_center = z_position_fraction * T
    L_s = domain_length

    # Resolve the through-thickness decay scale.  The auto default uses
    # the wrinkle's longitudinal extent (lambda / 2) so long-wavelength
    # wrinkles reach further through the thickness; falls back to A so
    # short-wavelength wrinkles do not collapse to an unphysically small
    # decay scale.
    if decay_scale is None:
        sigma = max(wavelength / 2.0, amplitude)
    else:
        sigma = float(decay_scale)
    sigma_sq2 = 2.0 * sigma * sigma
    c_AF = float(kink_band_quadratic_coeff)

    # Longitudinal profile: compute |dz/dx| at each x-point
    x = np.linspace(-L_s / 2.0, L_s / 2.0, _N_STRENGTH_PTS)

    # z(x) = A * exp(-x^2/w^2) * cos(2*pi*x/lambda)
    gauss_env = np.exp(-(x ** 2) / (width ** 2))
    cos_term = np.cos(2.0 * np.pi * x / wavelength)

    # Slope via analytical derivative (more accurate than np.gradient)
    sin_term = np.sin(2.0 * np.pi * x / wavelength)
    dz_dx = amplitude * gauss_env * (
        (-2.0 * x / (width ** 2)) * cos_term
        - (2.0 * np.pi / wavelength) * sin_term
    )
    theta_x = np.abs(np.arctan(dz_dx)) * morphology_factor  # M_f-scaled angle

    # Average over plies and x-positions, with the trapezoid rule along x.
    weights = np.ones(x.size)
    weights[[0, -1]] = 0.5
    kd_sum = 0.0
    for p in range(n_plies):
        z_p = (p + 0.5) * ply_thickness
        if through_thickness_decay:
            raw_p = np.exp(-((z_p - z_center) ** 2) / sigma_sq2)
            phi_p = decay_floor + (1.0 - decay_floor) * raw_p
        else:
            phi_p = 1.0
        theta_xz = theta_x * phi_p  # local angle at (x, z_p)
        r = theta_xz / gamma_Y
        kd_xz = 1.0 / (1.0 + r + c_AF * r * r)
        kd_sum += float(np.dot(weights, kd_xz)) / (x.size - 1)

    return kd_sum / n_plies


def _is_unidirectional(angles: Sequence[float], tol: float = 5.0) -> bool:
    """True when every ply is a 0-degree (axial) ply within ``tol`` degrees.

    0 and 180 degrees are equivalent fibre directions. Used to dispatch
    the analytical modulus knockdown to its scalar unidirectional fast path
    (:func:`_profile_modulus_knockdown`); multidirectional layups take the
    laminate generalization (:func:`_laminate_modulus_knockdown`) instead.
    """
    if not angles:
        return False
    for a in angles:
        off = abs(float(a)) % 180.0
        if min(off, 180.0 - off) > tol:
            return False
    return True


#: :func:`strength_basis` of a layup without a 0-degree ply: its MPa
#: value is the strength of a ply it does not have.
NO_ZERO_PLY_BASIS = "no 0-degree ply"

#: Attached to the closed-form knockdown of a wrinkle in such a layup.
NO_ZERO_PLY_CAVEAT = (
    "This layup has no 0-degree ply. The closed-form strength models only "
    "weigh what a wrinkle costs the 0-degree plies, so for this layup only "
    "the bending of the section in compression can lower the "
    "knockdown, however severe the wrinkle. That is not a prediction: do "
    "not use the knockdown. Run the finite elements, or test the laminate."
)

#: Printed under an MPa strength that is not the laminate's.
PLY_STRENGTH_NOTE = (
    "MPa values are the knockdown times the 0-degree ply strength (Xc or "
    "Xt), not the laminate's strength. Apply the knockdown to the "
    "laminate's own pristine strength."
)


def strength_basis(angles: Sequence[float] | None) -> str:
    """What the closed-form MPa strength of a layup is the strength of.

    The models multiply the knockdown by the material's ``Xc`` or ``Xt``,
    which are the strengths of a 0-degree ply: ``"laminate"`` when every
    ply is one, :data:`NO_ZERO_PLY_BASIS` when none is, else
    ``"0-degree ply"``.
    """
    if not angles:
        return "0-degree ply"
    if _zero_ply_fraction(angles) == 0.0:
        return NO_ZERO_PLY_BASIS
    return "laminate" if _is_unidirectional(angles) else "0-degree ply"


def _profile_modulus_knockdown(
    amplitude: float,
    wavelength: float,
    width: float,
    domain_length: float,
    ply_thickness: float,
    n_plies: int,
    E1: float,
    E2: float,
    G12: float,
    nu12: float,
    *,
    morphology_factor: float = 1.0,
    through_thickness_decay: bool = True,
    z_position_fraction: float = 0.5,
    decay_scale: float | None = None,
    decay_floor: float = 0.0,
) -> float:
    r"""Axial Young's-modulus knockdown ``E_x / E_x0`` for a wavy UD laminate.

    A Classical-Lamination-Theory series-average of the off-axis lamina
    modulus over the wrinkle profile — the same off-axis-compliance
    integration as Hsiao & Daniel (1996, Compos. Sci. Technol. 56:581).
    At every ``(x, z_p)`` the local fibre tilt is the same field used by
    :func:`_profile_proportional_kd`,
    ``theta(x, z_p) = |dz_w/dx| * M_f * Phi(z_p)``, and the off-axis axial
    modulus of a 0-degree ply tilted by ``theta`` is::

        1/E_x(theta) = cos^4/E1 + (1/G12 - 2 nu12/E1) cos^2 sin^2 + sin^4/E2

    The plies share the membrane strain, so the section modulus at a
    station is the through-thickness mean
    ``E_sec(x) = <E_x(theta(x, z_p))>_p``; along the load direction the
    compliances add, so the effective modulus is the series (harmonic)
    average ``E_eff = 1 / <1/E_sec(x)>_x``. The knockdown is
    ``E_eff / E1`` (the pristine UD axial modulus is ``E1``).

    Linear-elastic, hence loading-independent. This closed form assumes a
    0-degree base ply, so it covers single-wrinkle **unidirectional** axial
    layups exactly (see :func:`_is_unidirectional`). Multidirectional and
    multi-wrinkle configurations are handled by the laminate generalization
    :func:`_laminate_modulus_knockdown`, which reduces to this result for
    ``[0]_n``; this scalar form is retained as the UD fast path so the
    pinned UD baselines stay numerically identical.

    Returns
    -------
    float
        Axial-modulus knockdown in ``(0, 1]``.
    """
    T = n_plies * ply_thickness
    z_center = z_position_fraction * T
    L_s = domain_length
    if decay_scale is None:
        sigma = max(wavelength / 2.0, amplitude)
    else:
        sigma = float(decay_scale)
    sigma_sq2 = 2.0 * sigma * sigma

    # Same longitudinal angle field as the strength profile-average.
    x = np.linspace(-L_s / 2.0, L_s / 2.0, _N_PROFILE_PTS)
    gauss_env = np.exp(-(x ** 2) / (width ** 2))
    cos_term = np.cos(2.0 * np.pi * x / wavelength)
    sin_term = np.sin(2.0 * np.pi * x / wavelength)
    dz_dx = amplitude * gauss_env * (
        (-2.0 * x / (width ** 2)) * cos_term
        - (2.0 * np.pi / wavelength) * sin_term
    )
    theta_x = np.abs(np.arctan(dz_dx)) * morphology_factor

    shear_coupling = 1.0 / G12 - 2.0 * nu12 / E1
    Ex_sum = np.zeros_like(x)
    for p in range(n_plies):
        z_p = (p + 0.5) * ply_thickness
        if through_thickness_decay:
            raw_p = np.exp(-((z_p - z_center) ** 2) / sigma_sq2)
            phi_p = decay_floor + (1.0 - decay_floor) * raw_p
        else:
            phi_p = 1.0
        theta = theta_x * phi_p
        c2 = np.cos(theta) ** 2
        s2 = np.sin(theta) ** 2
        inv_Ex = c2 * c2 / E1 + shear_coupling * c2 * s2 + s2 * s2 / E2
        Ex_sum += 1.0 / inv_Ex
    E_sec = Ex_sum / n_plies              # through-thickness mean at each x
    E_eff = 1.0 / np.mean(1.0 / E_sec)    # series-average along x
    return float(E_eff / E1)


def _plane_stress_qbar_tilted(
    stiffness_3d: np.ndarray, phi_rad: float, theta_rad: float
) -> np.ndarray:
    """Plane-stress reduced stiffness for a ply rotated in-plane *and* tilted.

    The ply's full 3D stiffness ``[C]`` (material axes) is rotated by the
    in-plane orientation ``phi`` about the through-thickness ``z`` axis and
    by the out-of-plane wrinkle tilt ``theta`` about the transverse ``y``
    axis (the combination of the ply angle with the local wrinkle slope is
    a composition of these two principal-axis rotations,
    :func:`wrinklefe.core.transforms.rotate_stiffness_3d`). The rotated 3D
    stiffness is then statically condensed to plane stress
    (``sigma_33 = tau_23 = tau_13 = 0``) onto the in-plane Voigt indices
    ``(11, 22, 12)`` so it can enter the laminate membrane (A) matrix like a
    standard ``Q-bar``.

    For ``theta = 0`` this returns the ordinary CLT ``Q-bar(phi)`` and for
    ``phi = 0`` the axial term ``1/inv(Q-bar)[0, 0]`` equals the off-axis
    formula used by :func:`_profile_modulus_knockdown`, so the laminate
    knockdown reduces exactly to the UD scalar result for ``[0]_n``.
    """
    c_rot = rotate_stiffness_3d(stiffness_3d, phi_rad, axis="z")
    c_rot = rotate_stiffness_3d(c_rot, theta_rad, axis="y")
    # Voigt split: in-plane (11, 22, 12) vs out-of-plane (33, 23, 13).
    ip = [0, 1, 5]
    op = [2, 3, 4]
    c_ii = c_rot[np.ix_(ip, ip)]
    c_io = c_rot[np.ix_(ip, op)]
    c_oi = c_rot[np.ix_(op, ip)]
    c_oo = c_rot[np.ix_(op, op)]
    return np.asarray(c_ii - c_io @ np.linalg.solve(c_oo, c_oi))


def _laminate_modulus_knockdown(
    slope_field: np.ndarray,
    ply_decays: np.ndarray,
    angles: Sequence[float],
    stiffness_3d: np.ndarray,
    ply_thickness: float,
    E_x0: float,
) -> float:
    r"""Axial-modulus knockdown ``E_x / E_x0`` for an arbitrary wavy laminate.

    Generalizes :func:`_profile_modulus_knockdown` from a single 0-degree
    base ply to an arbitrary stacking sequence and to an already-composed
    multi-wrinkle slope field, via a CLT membrane (A-matrix) series-average
    — the laminate form of the Hsiao & Daniel (1996) off-axis-compliance
    integration.

    At every longitudinal station ``x`` each ply ``p`` carries a local fibre
    tilt ``theta(x, z_p) = arctan|sum_w (dz_w/dx) Phi_w(z_p)|`` (the composed
    slope field, decayed through the thickness exactly as the FE composes it
    in :meth:`WrinkleConfiguration.fiber_angles_at_nodes` — "compose then
    differentiate"). The ply's plane-stress stiffness is rotated to its
    in-plane angle ``phi_p`` plus that tilt
    (:func:`_plane_stress_qbar_tilted`) and summed into the membrane
    stiffness ``A(x) = sum_p Q-bar_p(phi_p, theta) * t``. The plies share the
    membrane strain, so the section axial modulus is
    ``E_x_section(x) = 1 / (a11(x) * T)`` with ``a11 = inv(A)[0, 0]`` and
    ``T`` the total thickness; along ``x`` the compliances add, giving the
    series (harmonic) average ``E_eff = 1 / <1/E_x_section(x)>_x``.

    The knockdown is ``E_eff / E_x0`` where ``E_x0`` is the **flat** laminate
    axial modulus (``Laminate.Ex``). Because the flat-laminate A-matrix is
    recovered exactly when every tilt is zero, the knockdown is exactly
    ``1.0`` for a degenerate (zero-amplitude) wrinkle and lies in ``(0, 1]``
    otherwise. Off-axis plies, already carrying little axial load, are
    insensitive to the axial misalignment, so a multidirectional layup is
    knocked down less than the same wrinkle in pure UD.

    Linear-elastic, hence loading-independent.

    The per-ply tilt is built as ``sum_w slope_field[w] * ply_decays[p, w]``
    — the signed per-wrinkle slopes, each scaled by that wrinkle's
    through-thickness decay, summed *before* the angle is taken. A single
    wrinkle is just the one-entry (``N_w == 1``) case of this composition.

    Parameters
    ----------
    slope_field : np.ndarray
        Shape ``(N_w, N_x)`` per-wrinkle longitudinal slope ``dz_w/dx``
        *before* the through-thickness decay, evaluated along the wrinkle.
    ply_decays : np.ndarray
        Shape ``(n_plies, N_w, N_x)`` through-thickness decay ``Phi_w(z_p)``
        applied to each wrinkle's slope for each ply.
    angles : Sequence[float]
        Ply in-plane orientations ``phi_p`` in **degrees**.
    stiffness_3d : np.ndarray
        The common ply ``6x6`` 3D stiffness ``[C]`` (material axes).
    ply_thickness : float
        Uniform ply thickness [mm].
    E_x0 : float
        Pristine flat-laminate axial modulus ``Laminate.Ex`` [MPa].

    Returns
    -------
    float
        Axial-modulus knockdown in ``(0, 1]``.
    """
    phis = [math.radians(float(a)) for a in angles]
    n_plies = len(phis)
    total_thickness = n_plies * ply_thickness

    # Compose the per-wrinkle slopes (each decayed for this ply) then
    # take the local tilt angle: theta(p, x) = arctan|sum_w dz_w/dx * Phi_w|.
    slope_px = np.einsum("wx,pwx->px", slope_field, ply_decays)
    theta_px = np.arctan(np.abs(slope_px))  # (n_plies, n_x)

    # The in-plane (z-axis) rotation depends only on the ply angle, so
    # rotate the base stiffness once per ply; the wrinkle tilt (y-axis)
    # rotation and the plane-stress condensation are batched over the
    # whole (ply, x) grid (issue #301: the previous per-(ply, x) Python
    # loop made every multidirectional analytical run take seconds).
    c_phi = np.stack(
        [rotate_stiffness_3d(stiffness_3d, phi, axis="z") for phi in phis]
    )  # (n_plies, 6, 6)

    # Batched y-axis stress-transformation matrices T_sigma(theta) and
    # the engineering-strain counterparts T_eps = R T_sigma R^-1
    # (row/column Reuter scaling), mirroring
    # wrinklefe.core.transforms.stress/strain_transformation_3d.
    def _tsigma_y(cos_t: np.ndarray, sin_t: np.ndarray) -> np.ndarray:
        c2, s2, sc = cos_t * cos_t, sin_t * sin_t, sin_t * cos_t
        t = np.zeros(cos_t.shape + (6, 6), dtype=float)
        t[..., 0, 0] = c2
        t[..., 0, 2] = s2
        t[..., 0, 4] = -2.0 * sc
        t[..., 1, 1] = 1.0
        t[..., 2, 0] = s2
        t[..., 2, 2] = c2
        t[..., 2, 4] = 2.0 * sc
        t[..., 3, 3] = cos_t
        t[..., 3, 5] = sin_t
        t[..., 4, 0] = sc
        t[..., 4, 2] = -sc
        t[..., 4, 4] = c2 - s2
        t[..., 5, 3] = -sin_t
        t[..., 5, 5] = cos_t
        return t

    cos_t = np.cos(theta_px)
    sin_t = np.sin(theta_px)
    t_sig = _tsigma_y(cos_t, sin_t)
    # Rotation transformations invert by angle negation:
    # T_sigma(theta)^-1 == T_sigma(-theta) — a matmul instead of a
    # batched 6x6 solve.
    t_sig_inv = _tsigma_y(cos_t, -sin_t)
    reuter = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    t_eps = t_sig * (reuter[:, None] / reuter[None, :])

    # C_rot = T_sigma^-1 @ C_phi @ T_eps, batched over (ply, x).
    c_rot = t_sig_inv @ (c_phi[:, None, :, :] @ t_eps)

    # Plane-stress condensation onto the in-plane Voigt indices
    # (11, 22, 12): Q-bar = C_ii - C_io @ C_oo^-1 @ C_oi.
    ip = np.array([0, 1, 5])
    op = np.array([2, 3, 4])
    c_ii = c_rot[..., ip[:, None], ip[None, :]]
    c_io = c_rot[..., ip[:, None], op[None, :]]
    c_oi = c_rot[..., op[:, None], ip[None, :]]
    c_oo = c_rot[..., op[:, None], op[None, :]]
    q_bar = c_ii - c_io @ np.linalg.solve(c_oo, c_oi)

    # Membrane A(x) = sum_p Q-bar_p * t; shared membrane strain gives
    # E_section(x) = 1 / (inv(A)[0,0] * T).
    a_mat = q_bar.sum(axis=0) * ply_thickness  # (n_x, 3, 3)
    inv_E_section = np.linalg.inv(a_mat)[:, 0, 0] * total_thickness

    # E_section(x) = 1 / inv_E_section; series-average the compliance.
    e_eff = 1.0 / float(np.mean(inv_E_section))
    return float(e_eff / E_x0)


def _max_consecutive_zero_plies(angles: list[float], tol: float = 5.0) -> int:
    """Find maximum number of consecutive 0-degree plies in a layup.

    Used by the tension OOP model to determine the effective curved-beam
    thickness h_eff = n_adj × t_ply for interlaminar stress prediction.

    Returns the true maximum consecutive count, which is ``0`` when the
    layup contains no 0-degree plies.  Callers must guard against the
    zero case (e.g. for the curved-beam OOP path, ``n_adj == 0`` means
    there is no continuous 0-degree block to develop interlaminar stress).
    """
    max_count = 0
    count = 0
    for a in angles:
        if abs(a) < tol:
            count += 1
            max_count = max(max_count, count)
        else:
            count = 0
    return max_count


# ======================================================================
# Public helper: amplitude → wavelength estimation
# ======================================================================

def estimate_wavelength_from_amplitude(
    amplitude: float,
    *,
    K_lambda: float = 19.9,
    lambda_min: float = 8.2,
    lambda_ref: float = 0.366,
    scaling: str = "sqrt",
) -> float:
    """Estimate wrinkle wavelength from amplitude when lambda is not measured.

    Some validation datasets report only the wrinkle amplitude ``A`` and
    require an external rule to recover the wavelength ``lambda`` needed
    by the Budiansky-Fleck peak-fibre-angle model
    ``theta_max = arctan(2*pi*A/lambda)``.  Two scaling rules are
    supported:

    Neither rests on a recorded measurement, so treat the result as a
    placeholder and measure the wavelength where you can. For the wrinkles
    of Elhajjar (2025), whose length the paper does not report, the
    validation ledger now uses a relation fitted to measured wrinkles
    instead (length = 3.77 height**0.52 mm for a wrinkle over a rod).

    * ``"linear"`` (legacy):
        ``lambda = K_lambda * A``.  Reproduces the original convention
        of the early validation harnesses.  Because ``theta_max`` reduces to
        ``arctan(2*pi/K_lambda)``, the predicted peak fibre angle is
        *constant* in ``A`` under this rule.  That is unphysical for
        severe wrinkles, where larger amplitudes produce steeper local
        fibre rotations and stronger compressive knockdowns.

    * ``"sqrt"`` (default, recommended):
        ``lambda = K_lambda * sqrt(A * lambda_ref)``.  At the reference
        amplitude ``A = lambda_ref`` the sqrt rule matches the legacy
        linear rule exactly (``lambda = K_lambda * lambda_ref``).  For
        ``A > lambda_ref`` the wavelength grows sub-linearly with
        amplitude, so ``theta_max = arctan(2*pi*A/lambda)`` increases
        monotonically with ``A``.

    Both rules are clamped from below at ``lambda_min`` so that tiny
    amplitudes do not produce vanishingly small wavelengths.

    Parameters
    ----------
    amplitude : float
        Wrinkle amplitude *A* [mm].  Must be non-negative.
    K_lambda : float, optional
        Slope coefficient. Defaults to ``19.9``, the value of the early
        validation harness; no source is recorded for it.
    lambda_min : float, optional
        Lower clamp on the returned wavelength [mm].  Defaults to
        ``8.2`` mm, from the same harness.
    lambda_ref : float, optional
        Reference amplitude [mm] at which the sqrt scaling is anchored
        to the legacy linear rule.  Defaults to ``0.366`` mm (two ply
        thicknesses in the Elhajjar T700/2510 layup).  Ignored when
        ``scaling == "linear"``.
    scaling : {"sqrt", "linear"}, optional
        Scaling rule selector.  Defaults to ``"sqrt"``.

    Returns
    -------
    float
        Wavelength ``lambda`` in mm, lower-bounded by ``lambda_min``.

    Raises
    ------
    ValueError
        If ``scaling`` is not one of ``"sqrt"`` or ``"linear"``.

    Examples
    --------
    Legacy linear rule (constant peak angle):

    >>> estimate_wavelength_from_amplitude(0.5, scaling="linear")
    9.95

    Sub-linear sqrt rule (default):  at the reference amplitude the
    raw rule matches the legacy linear rule exactly
    (``K_lambda * lambda_ref = 19.9 * 0.366 = 7.2834``), which then
    clamps to ``lambda_min = 8.2``:

    >>> estimate_wavelength_from_amplitude(0.366)
    8.2
    """
    if scaling not in ("sqrt", "linear"):
        raise ValueError(
            f"estimate_wavelength_from_amplitude: scaling must be "
            f"'sqrt' or 'linear', got {scaling!r}"
        )
    if scaling == "linear":
        lam = K_lambda * amplitude
    else:  # "sqrt"
        # lambda = K_lambda * sqrt(A * lambda_ref) -- matches linear at
        # A = lambda_ref, grows sub-linearly for A > lambda_ref.  Guard
        # against negative amplitude reaching the sqrt.
        lam = K_lambda * math.sqrt(max(amplitude, 0.0) * lambda_ref)
    return max(lam, lambda_min)
