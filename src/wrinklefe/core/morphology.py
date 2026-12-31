"""Wrinkle morphology configuration and multi-wrinkle aggregate mechanics.

This module implements the wrinkle morphology configuration system for
composite laminates with fiber waviness defects. It manages multi-wrinkle
setups and computes morphology factors based on the physics-based model
from wavy plate theory.

The morphology factor M_f quantifies how the relative phase offset between
adjacent wrinkles amplifies or attenuates compression strength knockdown.
For dual-wrinkle configurations, the three canonical morphologies are:

- **Stack** (phi = 0): Aligned peaks/troughs, M_f = 1.0 (baseline)
- **Convex** (phi = pi/2): Outward bulge, M_f < 1 (best for compression)
- **Concave** (phi = -pi/2): Inward pinch, M_f > 1 (worst for compression)

The concave morphology is most critical because the inward pinching
amplifies kink-band formation under compression loading.

References
----------
- Jin, L. et al. (2026). Interlaminar damage analysis of dual-wrinkled
  composite laminates under multidirectional static loading. Thin-Walled
  Structures, 219, 114237.
- Elhajjar, R. (2025). Fat-tailed failure strength distributions and
  manufacturing defects in advanced composites. Scientific Reports, 15, 25977.
- Budiansky, B. & Fleck, N.A. (1993). Compressive failure of fibre
  composites. J. Mech. Phys. Solids, 41(1), 183-211.
- Timoshenko, S. & Woinowsky-Krieger, S. (1959). Theory of Plates and Shells.
  McGraw-Hill.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from wrinklefe.core.wrinkle import WrinkleProfile, WrinkleSurface3D

# ======================================================================
# Predefined morphology phases
# ======================================================================

MORPHOLOGY_PHASES: dict[str, float] = {
    "stack": 0.0,
    "convex": np.pi / 2,
    "concave": -np.pi / 2,
}

# Single-wrinkle morphology types (not phase-based)
SINGLE_WRINKLE_MODES = {"uniform", "graded", "tool_flat"}
"""Canonical dual-wrinkle morphology phase offsets (radians).

- ``'stack'``: phi = 0 -- peaks and troughs aligned vertically.
- ``'convex'``: phi = pi/2 -- interface bulges outward (best under compression).
- ``'concave'``: phi = -pi/2 -- interface pinches inward (worst under compression).

These values correspond to the morphology classifications in Jin et al. (2026)
Table 3 and the analytical model in Elhajjar (2025) Eq. 8.
"""

#: Wrinkles that are one bump at one face of the laminate. Their
#: ``amplitude`` is the full height of the bump and their ``wavelength``
#: twice its length.
#:
#: - ``'rod'``: plies laid over a rod on the tool. A resin pocket fills the
#:   space beside the rod, so the ply section is thinner there.
#: - ``'dent'``: a dent in one face, the section thinner by its depth.
#: - ``'hump'``: a hump on one face, the section thicker by its height.
SINGLE_BUMP_SHAPES = ("rod", "dent", "hump")

#: The shapes that have a closed-form knockdown and no mesh geometry:
#: the single bumps, and ``'strip'``, plies lifted by a strip of extra plies
#: inside the laminate. They are in neither :data:`MORPHOLOGY_PHASES` nor
#: :data:`SINGLE_WRINKLE_MODES`, which name the shapes a
#: :class:`WrinkleConfiguration` can build.
CLOSED_FORM_SHAPES = (*SINGLE_BUMP_SHAPES, "strip")

#: The morphologies whose single wrinkle has a ``decay_floor``: the share of
#: the amplitude left at the outer surfaces (``graded``), at the far face
#: (``rod``) or at the wrinkled face (``strip``).
DECAY_FLOOR_MORPHOLOGIES = ("graded", "rod", "strip")


def size_meaning(morphology: str) -> str:
    """What ``amplitude`` and ``wavelength`` measure for *morphology*.

    In words, for messages. Two morphologies with the same text can take
    the same pair of sizes; with another text the same numbers describe a
    wrinkle of another size.
    """
    if morphology in SINGLE_BUMP_SHAPES:
        return "the full height of the bump and twice its length"
    if morphology in CLOSED_FORM_SHAPES:
        return "half the height of the bump and its length"
    return "half the height of the wave and its period"


def closed_form_envelope(morphology: str, wavelength: float) -> float:
    """Envelope length *w* (mm) of a shape of :data:`CLOSED_FORM_SHAPES`.

    The length of the bump: half the *wavelength* of a rod, a dent and a
    hump, and the *wavelength* of a strip.
    """
    if morphology in SINGLE_BUMP_SHAPES:
        return wavelength / 2.0
    if morphology in CLOSED_FORM_SHAPES:
        return wavelength
    raise ValueError(
        f"closed_form_envelope: morphology must be one of "
        f"{list(CLOSED_FORM_SHAPES)}, got {morphology!r}"
    )


def closed_form_ply_weights(
    morphology: str,
    loading: str,
    n_plies: int,
    ply_thickness: float,
    *,
    wavelength: float,
    amplitude: float,
    decay_floor: float = 0.0,
    wrinkled_face: str = "top",
    strip_plies_above: int | None = None,
    decay_scale: float | None = None,
) -> np.ndarray:
    """Share of the wrinkle's angle and height each ply has, bottom ply first.

    For the shapes of :data:`CLOSED_FORM_SHAPES`, read at the mid-height of
    each ply. With ``z`` the distance of the ply from the wrinkled face,
    ``T`` the laminate thickness, ``f`` the *decay_floor* and ``s`` the
    *decay_scale* (``max(wavelength / 2, amplitude)`` unless given):

    - ``rod`` and ``dent`` in tension: ``f + (1 - f) max(0, 1 - z / min(s,
      T))``, a straight fade that ends at the far face at the latest;
    - ``hump`` in tension: the same, ending at half the thickness at the
      latest;
    - ``rod``, ``dent`` and ``hump`` in compression: ``f + (1 - f)
      exp(-z**2 / (2 s**2))``;
    - ``strip``, either loading: rising from ``f`` at the wrinkled face to 1
      at the strip, ``f + (1 - f) z / z_strip``, and 0 below it.

    Parameters
    ----------
    morphology : str
        One of :data:`CLOSED_FORM_SHAPES`.
    loading : str
        ``'tension'`` or ``'compression'``.
    n_plies : int
        Number of plies.
    ply_thickness, wavelength, amplitude : float
        Lengths (mm), as in ``AnalysisConfig``.
    decay_floor : float
        Fraction kept at the far face (``rod``) or at the wrinkled face
        (``strip``), in [0, 1].
    wrinkled_face : str
        ``'top'`` or ``'bottom'``: the face *z* is measured from.
    strip_plies_above : int or None
        Plies between the strip and the wrinkled face. Needed for
        ``strip``.
    decay_scale : float or None
        The length *s* (mm).

    Returns
    -------
    np.ndarray
        Shape ``(n_plies,)``.
    """
    if morphology not in CLOSED_FORM_SHAPES:
        raise ValueError(
            f"closed_form_ply_weights: morphology must be one of "
            f"{list(CLOSED_FORM_SHAPES)}, got {morphology!r}"
        )
    # Distance of each ply centre from the wrinkled face, in plies,
    # counted from that face.
    depth = np.arange(n_plies, dtype=float) + 0.5
    if morphology == "strip":
        if strip_plies_above is None:
            raise ValueError(
                "closed_form_ply_weights: 'strip' needs strip_plies_above"
            )
        weights = np.where(
            depth < strip_plies_above,
            decay_floor + (1.0 - decay_floor) * depth / strip_plies_above,
            0.0,
        )
    else:
        scale = (
            max(wavelength / 2.0, amplitude) if decay_scale is None
            else float(decay_scale)
        )
        z = depth * ply_thickness
        if loading == "tension":
            total = n_plies * ply_thickness
            reach = min(scale, 0.5 * total if morphology == "hump" else total)
            raw = np.maximum(0.0, 1.0 - z / reach)
        else:
            raw = np.exp(-(z ** 2) / (2.0 * scale ** 2))
        weights = decay_floor + (1.0 - decay_floor) * raw
    return np.asarray(weights if wrinkled_face == "bottom" else weights[::-1])


# ======================================================================
# tool_flat element-inversion bounds
# ======================================================================

#: Fraction of the element height a ``tool_flat`` decay step may consume
#: before the amplitude is rejected (the margin the #371 spike verified).
TOOL_FLAT_SAFE_FRACTION = 0.8


def gaussian_sinusoid_trough_fraction(wavelength: float, width: float) -> float:
    """Depth of the Gaussian-sinusoid's deepest trough, as a fraction of *A*.

    The profile ``A exp(-x^2/w^2) cos(2 pi x / lambda)`` peaks at ``A`` on
    its centreline and dips to ``-tau A`` in the two trough lobes beside
    it. The first lobe is the deepest (every later lobe sits under a
    smaller envelope), so ``tau`` is its minimum, found by sampling
    ``lambda/4 <= x <= 3 lambda/4``. It is between 0 and 1: about 0.29 to
    0.47 for the rod-made wrinkles of Dataset M, and close to 1 when the
    envelope is much wider than the wavelength.
    """
    lam = float(wavelength)
    w = float(width)
    if not (lam > 0.0 and w > 0.0):
        return 1.0
    x = np.linspace(0.25 * lam, 0.75 * lam, 4097)
    z = np.exp(-((x / w) ** 2)) * np.cos(2.0 * np.pi * x / lam)
    return float(min(1.0, max(0.0, -float(z.min()))))


def graded_floor_warning(
    morphology: str, decay_floor: float, loading: str
) -> str | None:
    """Warn that a ``graded`` wrinkle is really a whole-thickness wave.

    ``None`` unless *morphology* is ``graded``, the load is compression and
    *decay_floor* is at least 0.9.
    """
    if (
        morphology.lower().strip() != "graded" or loading == "tension"
        or decay_floor < 0.9
    ):
        return None
    return (
        f"morphology='graded' with decay_floor={decay_floor:.2g} is a wave "
        "through the whole thickness, but its kink-band knockdown is "
        "averaged over the wrinkle and comes out too high for one. Use "
        "morphology='uniform'."
    )


def tool_flat_amplitude_bounds(
    *,
    tool_side: str,
    surface_transition_plies: int,
    ply_thickness: float,
    nz_per_ply: int,
    wavelength: float,
    width: float,
    n_plies: int | None = None,
    free_face_fraction: float = 1.0,
) -> tuple[float, float]:
    """Largest ``tool_flat`` amplitudes that keep every element positive.

    The decay changes by a step between neighbouring plies, and that step
    falls across one element of height ``ply_thickness / nz_per_ply``. Where
    the decay falls going up the laminate, the element over the wrinkle
    crest is squeezed by ``A * step``; where it rises, the crest element is
    stretched and the one over the deepest trough is squeezed by
    ``tau * A * step``, with ``tau`` from
    :func:`gaussian_sinusoid_trough_fraction`. Each bound keeps that
    squeeze to :data:`TOOL_FLAT_SAFE_FRACTION` of the element height.

    Returns ``(ramp_bound, core_bound)`` in mm.

    - ``ramp_bound``: the transition next to a pinned face. A top pinned
      face (``"top"`` or ``"both"``) ramps down going up, so its crest is
      squeezed: ``A <= 0.8 s t / nz``. A bottom-only pin ramps up, so only
      the trough lobe is squeezed: ``tau A <= 0.8 s t / nz`` (issue #469).
    - ``core_bound``: the core's decay toward the free face when
      ``free_face_fraction`` ``f < 1``, a step of ``(1 - f) / (n - 1 - s)``
      per ply. Infinite when ``f == 1`` (a flat core). It needs
      ``n_plies``.
    """
    s = int(surface_transition_plies)
    h_el = float(ply_thickness) / max(int(nz_per_ply), 1)
    tau = gaussian_sinusoid_trough_fraction(wavelength, width)
    ramp_factor = tau if tool_side == "bottom" else 1.0
    ramp = (
        TOOL_FLAT_SAFE_FRACTION * s * h_el / ramp_factor
        if ramp_factor > 0 else float("inf")
    )
    core = float("inf")
    f = float(free_face_fraction)
    if f < 1.0 and n_plies is not None and tool_side in ("top", "bottom"):
        n_core = int(n_plies) - 1 - s
        if n_core <= 0:
            core = 0.0
        else:
            # Bottom pin: the core decays going up, squeezing the crest.
            # Top pin: it rises going up, squeezing the trough lobe.
            core_factor = (1.0 if tool_side == "bottom" else tau) * (1.0 - f)
            core = (
                TOOL_FLAT_SAFE_FRACTION * n_core * h_el / core_factor
                if core_factor > 0 else float("inf")
            )
    return float(ramp), float(core)


def _profile_at_half_amplitude(
    profile: WrinkleProfile | WrinkleSurface3D,
) -> WrinkleProfile | WrinkleSurface3D:
    """Return a deep copy of *profile* carrying half its amplitude.

    Used by :meth:`WrinkleConfiguration.dual_wrinkle` so that two in-phase
    ``A/2`` wrinkles compose (sum) to the configured amplitude ``A`` in the
    generated mesh rather than to ``2A`` (issue #305). The original
    *profile* is left untouched.

    For a :class:`~wrinklefe.core.wrinkle.WrinkleSurface3D` the amplitude
    lives on the wrapped ``profile`` attribute; for a bare
    :class:`~wrinklefe.core.wrinkle.WrinkleProfile` it lives directly on the
    object. Either way the displacement field scales linearly with
    ``amplitude``, so halving it halves each constituent's contribution.
    """
    scaled = copy.deepcopy(profile)
    inner = scaled.profile if isinstance(scaled, WrinkleSurface3D) else scaled
    inner.amplitude = inner.amplitude / 2.0
    return scaled


# ======================================================================
# Loading-dependent model parameters
# ======================================================================

_LOADING_PARAMS: dict[str, dict[str, float]] = {
    "compression": {"alpha_asym": 0.288, "alpha_offset": 0.0},
    "tension": {"alpha_asym": 0.033, "alpha_offset": 0.183},
}
"""Morphology factor parameters, attributed to wavy plate theory since
version 1.0. Neither a derivation nor a fit is documented
(docs/model_parameters.md).

For compression loading, the asymmetry parameter alpha_asym = 0.288 captures the
pinch/bulge asymmetry in kink-band formation. The offset parameter is zero because
kink-band initiation depends primarily on the asymmetric curvature interaction.

For tension loading, alpha_asym = 0.033 (weak asymmetry) and alpha_offset = 0.183
captures the stress-concentration and delamination-driven failure mode where
misaligned plies (phi != 0, pi) are penalised by the offset term.
"""


# ======================================================================
# WrinklePlacement
# ======================================================================

@dataclass
class WrinklePlacement:
    """A single wrinkle placed at a specific ply interface.

    Parameters
    ----------
    profile : WrinkleProfile or WrinkleSurface3D
        The wrinkle geometry profile defining out-of-plane displacement.
        A :class:`WrinkleProfile` provides a 1D cross-section z(x), while
        a :class:`WrinkleSurface3D` extends this to z(x, y).
    ply_interface : int
        Interface index between ply *i* and ply *i+1* where the wrinkle
        is located (dimensionless integer). For a laminate with *N*
        plies, valid indices are 0 through N-2 (inclusive).
    phase_offset : float
        Phase offset phi in **radians** relative to a reference wrinkle,
        in the range that maps naturally to ``[-pi, pi]``. The first
        wrinkle in a configuration typically uses phi = 0. Canonical
        dual-wrinkle morphologies: phi = 0 (stack, aligned crests),
        phi = +pi/2 (convex), phi = -pi/2 (concave). Sign convention
        follows :data:`MORPHOLOGY_PHASES`.

    Notes
    -----
    The phase offset is the key parameter that determines the dual-wrinkle
    morphology. It is a pure angle (radians) that relates to a *geometric*
    longitudinal offset Delta_x (mm) between wrinkle centres by:

        phi = 2 * pi * Delta_x / lambda      (radians)

    where lambda is the wrinkle wavelength (mm) (Jin et al., 2026, Eq. 4).
    Equivalently Delta_x = phi * lambda / (2 * pi) (mm). Because both
    Delta_x and lambda are in millimetres, phi is dimensionless.
    """

    profile: WrinkleProfile | WrinkleSurface3D
    ply_interface: int
    phase_offset: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.profile, (WrinkleProfile, WrinkleSurface3D)):
            raise TypeError(
                "WrinklePlacement.profile must be a WrinkleProfile or a "
                f"WrinkleSurface3D, got {type(self.profile).__name__}"
            )
        if isinstance(self.ply_interface, bool) or not isinstance(
            self.ply_interface, (int, np.integer)
        ):
            raise TypeError(
                "WrinklePlacement.ply_interface must be an int, got "
                f"{type(self.ply_interface).__name__}"
            )
        # The upper limit (N - 2) depends on the laminate, which is not
        # known here; a negative index is wrong for any laminate.
        if self.ply_interface < 0:
            raise ValueError(
                "WrinklePlacement.ply_interface must be >= 0, got "
                f"{self.ply_interface}"
            )
        if isinstance(self.phase_offset, bool) or not isinstance(
            self.phase_offset, (int, float, np.integer, np.floating)
        ):
            raise TypeError(
                "WrinklePlacement.phase_offset must be a real number, got "
                f"{type(self.phase_offset).__name__}"
            )
        if not math.isfinite(self.phase_offset):
            raise ValueError(
                "WrinklePlacement.phase_offset must be finite, got "
                f"{self.phase_offset}"
            )


# ======================================================================
# WrinkleConfiguration
# ======================================================================

class WrinkleConfiguration:
    """Manages a set of wrinkles and computes aggregate morphology effects.

    This class is the central object for multi-wrinkle analysis. It stores
    one or more :class:`WrinklePlacement` instances and provides methods
    to compute:

    - Pairwise and aggregate morphology factors
    - Effective fiber misalignment angles
    - Mesh deformation fields for FE analysis
    - Local fiber angle distributions

    A configuration is characterised by *two* independent choices: the
    set of :class:`WrinklePlacement` instances (one or two wrinkles, each
    at its own ply interface and phase) and the ``decay_mode`` /
    ``decay_floor`` pair that shapes the through-thickness amplitude
    envelope. The five named morphologies exposed via
    :meth:`from_morphology_name` map onto these two axes as follows:

    - ``"stack"``: dual-wrinkle, φ = 0, ``decay_mode="default"``
      (linear taper from the interface plies to zero at the outer
      surfaces). M_f = 1.0 dual-wrinkle baseline.
    - ``"convex"``: dual-wrinkle, φ = +π/2, ``decay_mode="default"``.
    - ``"concave"``: dual-wrinkle, φ = −π/2, ``decay_mode="default"``.
    - ``"uniform"``: single wrinkle, ``decay_mode="uniform"`` (every
      ply carries the full profile, *no* through-thickness decay).
      Differs from ``"stack"`` in both the wrinkle count and the
      through-thickness envelope even though both have M_f = 1.0.
    - ``"graded"``: single wrinkle, ``decay_mode="graded"`` (linear
      decay from mid-ply to surfaces, modulated by ``decay_floor``).
    - ``"tool_flat"``: single wrinkle, ``decay_mode="tool_flat"``
      (uniform-amplitude core, a linear transition over
      ``surface_transition_plies`` plies, and an exactly-flat pinned
      surface on the ``tool_side`` face(s)).  The interior carries the
      full amplitude like ``"uniform"`` — so it shares uniform's
      M_f = 1.0 and analytical knockdown — but the pinned flat surface
      makes the trough gap ≈ the full amplitude, producing *significant*
      surface resin pockets (issue #371). With one face pinned,
      ``free_face_fraction < 1`` lets the core decay toward the free face
      instead (issue #469).

    The aggregate morphology factor for N wrinkles uses the geometric-mean
    normalisation from the N-wrinkle extension (Eq. 12)::

        M_f_agg = (prod_{i=1}^{N-1} M_f(phi_i))^{1/(N-1)}

    where phi_i is the phase offset between wrinkle *i* and wrinkle *i+1*.

    Parameters
    ----------
    wrinkles : list of WrinklePlacement
        One or more wrinkle placements sorted by ply interface. At least
        one wrinkle is required.
    decay_mode : str, optional
        Through-thickness amplitude distribution. ``"default"`` (linear
        decay from the wrinkle interface to the laminate surfaces),
        ``"uniform"`` (full amplitude at every ply), ``"graded"``
        (linear decay from mid-ply to surfaces), or ``"tool_flat"``
        (uniform-amplitude core with a linear transition over
        ``surface_transition_plies`` plies to an exactly-flat pinned
        surface on the ``tool_side`` face(s)). Default ``"default"``.
    tool_side : {"top", "bottom", "both"}, optional
        ``"tool_flat"`` mode only: which outer surface(s) are pinned
        exactly flat (cured against rigid tooling / a caul sheet).
        Default ``"top"``.
    surface_transition_plies : int, optional
        ``"tool_flat"`` mode only: number of plies over which the
        amplitude ramps linearly from the full-amplitude core to zero at
        the pinned surface. Must be >= 1. Default 2.
    free_face_fraction : float, optional
        ``"tool_flat"`` mode with one pinned face only: the fraction of
        the amplitude left at the free (unpinned) face. ``1.0`` (default)
        keeps the full-amplitude core. Below 1 the core decays linearly
        from full amplitude at the end of the transition to this fraction
        at the free face: waviness sharpest next to the flat, pinned face
        and a gentler bump on the other, as in a wrinkle formed over a
        rod against the tool (issue #469). Must be in ``[0, 1]``.
    decay_floor : float, optional
        Dimensionless fraction in ``[0, 1]`` used only by the ``"graded"``
        decay mode: the minimum fraction of the wrinkle amplitude retained
        at the surface plies. ``0.0`` means full decay to zero amplitude
        at the surfaces (pure graded); ``1.0`` means no decay (the shape of
        uniform). Values outside ``[0, 1]`` are clamped. Default 0.0.
    amplitude_profile : {"constant", "gaussian", "linear"}, optional
        Spatially varying in-plane amplitude modulation applied on top of
        the wrinkle's own longitudinal envelope. ``"constant"`` (default)
        preserves the legacy behaviour -- the amplitude *A* set on the
        wrinkle profile is used uniformly across the in-plane domain.
        ``"gaussian"`` multiplies *A* by ``exp(-(s/d)**2)`` where *s* is the
        coordinate (relative to the wrinkle centre) along the chosen axis
        and *d* is the decay length. ``"linear"`` multiplies *A* by
        ``max(0, 1 - |s|/d)`` (clipped at zero).
    amplitude_profile_decay_length : float, optional
        Length scale *d* (mm) controlling the Gaussian sigma or the
        linear-decay extent. When ``None`` (default) the helper falls back
        to the wrinkle profile's own ``width``, which is the natural choice
        because users typically want the amplitude to taper on the same
        length scale as the envelope. Must be positive when provided.
    amplitude_profile_axis : {"x", "y"}, optional
        In-plane axis along which the amplitude modulation runs. Default
        ``"x"``. NOTE: the existing longitudinal envelope (e.g. the
        Gaussian in :class:`GaussianSinusoidal`) already runs on *x*, so
        choosing ``amplitude_profile_axis="x"`` with ``"gaussian"`` will
        effectively square the Gaussian on *x*; this is a degenerate but
        allowed configuration -- pick ``"y"`` (transverse axis) to obtain
        an independent in-plane tapering of *A*.

    Raises
    ------
    ValueError
        If the wrinkle list is empty, the amplitude profile name is
        unknown, or the decay length is non-positive.

    Notes
    -----
    The wrinkle ``amplitude`` carried by each placement's
    :class:`~wrinklefe.core.wrinkle.WrinkleProfile` is the
    **half-amplitude** *A* (mm): the peak displacement of the wrinkled
    mid-surface from the flat reference, so
    ``z(x) = A * cos(2*pi*(x - x0) / lambda)`` (modulated by the
    envelope) and the peak-to-trough height is ``2A``. For a measured
    wrinkle, ``A = (z_max - z_min) / 2``.

    Examples
    --------
    Create a dual-wrinkle concave configuration::

        >>> from wrinklefe.core.wrinkle import GaussianSinusoidal
        >>> profile = GaussianSinusoidal(amplitude=0.366, wavelength=16.0, width=12.0)
        >>> config = WrinkleConfiguration.from_morphology_name(
        ...     "concave", profile, interface1=10, interface2=13
        ... )
        >>> config.n_wrinkles()
        2
        >>> config.aggregate_morphology_factor("compression")  # doctest: +ELLIPSIS
        1.333...

    References
    ----------
    - Jin et al. (2026), Thin-Walled Structures 219:114237, Eq. 2-6.
    - Elhajjar (2025), Scientific Reports 15:25977, Eq. 7-12.
    """

    _VALID_AMPLITUDE_PROFILES = ("constant", "gaussian", "linear")
    _VALID_AMPLITUDE_PROFILE_AXES = ("x", "y")

    def __init__(
        self,
        wrinkles: list[WrinklePlacement],
        decay_mode: str = "default",
        decay_floor: float = 0.0,
        amplitude_profile: Literal["constant", "gaussian", "linear"] = "constant",
        amplitude_profile_decay_length: float | None = None,
        amplitude_profile_axis: Literal["x", "y"] = "x",
        tool_side: Literal["top", "bottom", "both"] = "top",
        surface_transition_plies: int = 2,
        free_face_fraction: float = 1.0,
    ) -> None:
        if not wrinkles:
            raise ValueError("At least one WrinklePlacement is required.")
        # Store sorted by ply interface for consistent ordering
        self.wrinkles: list[WrinklePlacement] = sorted(
            wrinkles, key=lambda w: w.ply_interface
        )
        # Decay mode for through-thickness amplitude distribution:
        #   "default"   — standard linear decay from wrinkle interface
        #   "uniform"   — full amplitude at all plies (no decay)
        #   "graded"    — linear decay from mid-ply to surfaces
        #   "tool_flat" — uniform-amplitude core, a short linear transition
        #                 over ``surface_transition_plies`` plies, and an
        #                 exactly-flat pinned surface (decay = 0) on the
        #                 ``tool_side`` face(s).  Reproduces a wrinkle cured
        #                 against rigid tooling: the wave is confined to the
        #                 interior and the mismatch collects as surface resin
        #                 pockets over the troughs (issue #371).
        self.decay_mode: str = decay_mode
        # Tool-flat parameters (consulted only by decay_mode == "tool_flat").
        # ``tool_side`` selects which surface(s) are pinned flat;
        # ``surface_transition_plies`` (>= 1) is the number of plies over
        # which the amplitude ramps linearly from the full-amplitude core to
        # zero at the pinned surface.
        if surface_transition_plies < 1:
            raise ValueError(
                "surface_transition_plies must be >= 1, got "
                f"{surface_transition_plies}"
            )
        if tool_side not in ("top", "bottom", "both"):
            raise ValueError(
                f"tool_side must be 'top', 'bottom' or 'both', got {tool_side!r}"
            )
        self.tool_side: str = tool_side
        self.surface_transition_plies: int = int(surface_transition_plies)
        # ``free_face_fraction`` (tool_flat, one pinned face): amplitude
        # fraction left at the free face; 1.0 keeps the flat-top core.
        if not (0.0 <= float(free_face_fraction) <= 1.0):
            raise ValueError(
                "free_face_fraction must be in [0, 1], got "
                f"{free_face_fraction}"
            )
        if (
            decay_mode == "tool_flat"
            and float(free_face_fraction) < 1.0
            and tool_side == "both"
        ):
            raise ValueError(
                "free_face_fraction < 1 needs one free face; "
                "tool_side='both' pins both"
            )
        self.free_face_fraction: float = float(free_face_fraction)
        # Decay floor for graded mode: minimum fraction of amplitude at
        # surface plies (0.0 = full decay to zero, 1.0 = uniform).
        # Physically: surface plies retain some waviness even far from
        # the wrinkle core. Interpolates between graded (0) and uniform (1).
        self.decay_floor: float = max(0.0, min(1.0, decay_floor))

        # Through-thickness centre of the graded decay. ``None`` centres
        # each wrinkle's decay on its own ply interface. A number is one
        # centre for every wrinkle, as a fraction of the thickness (0 =
        # bottom surface, 0.5 = mid-plane, 1 = top surface): the
        # single-wrinkle ``graded`` morphology sets 0.5, and off-mid values
        # place the wrinkle nearer a surface (Li 2025 S-A-2 "Above"
        # position, item D.5). The decay tapers to each surface.
        self.wrinkle_z_position: float | None = None

        # Spatially varying in-plane amplitude profile (issue #3). This is
        # a SEPARATE multiplicative modulation applied on top of the
        # wrinkle's own longitudinal envelope -- it lets a single wrinkle
        # be modelled with a tapered or localised amplitude.
        if amplitude_profile not in self._VALID_AMPLITUDE_PROFILES:
            raise ValueError(
                f"Unknown amplitude_profile '{amplitude_profile}'. "
                f"Choose from: {list(self._VALID_AMPLITUDE_PROFILES)}"
            )
        if amplitude_profile_axis not in self._VALID_AMPLITUDE_PROFILE_AXES:
            raise ValueError(
                f"Unknown amplitude_profile_axis '{amplitude_profile_axis}'. "
                f"Choose from: {list(self._VALID_AMPLITUDE_PROFILE_AXES)}"
            )
        if (
            amplitude_profile_decay_length is not None
            and amplitude_profile_decay_length <= 0.0
        ):
            raise ValueError(
                "amplitude_profile_decay_length must be positive, "
                f"got {amplitude_profile_decay_length}"
            )
        self.amplitude_profile: str = amplitude_profile
        self.amplitude_profile_decay_length: float | None = (
            amplitude_profile_decay_length
        )
        self.amplitude_profile_axis: str = amplitude_profile_axis
        #: Where across the width (mm) a ``"y"`` amplitude profile has its
        #: peak, for profiles without a width of their own. An analysis
        #: sets it to the middle of the laminate.
        self.amplitude_profile_y_center: float = 0.0

    # ------------------------------------------------------------------
    # Phase & Morphology (static methods)
    # ------------------------------------------------------------------

    @staticmethod
    def phase_from_offset(delta_x: float, wavelength: float) -> float:
        """Convert a geometric longitudinal offset to a phase angle.

        Parameters
        ----------
        delta_x : float
            Longitudinal offset between wrinkle centres [mm]. Must be finite.
        wavelength : float
            Wrinkle wavelength lambda [mm]. Must be positive and finite.

        Returns
        -------
        float
            Phase offset phi = 2 * pi * delta_x / lambda [radians].

        Raises
        ------
        ValueError
            If wavelength is not positive and finite, or delta_x is not
            finite.

        Notes
        -----
        This relation follows directly from the sinusoidal wrinkle profile
        z(x) = A * exp(...) * cos(2*pi*x / lambda). A shift of delta_x in
        the argument of the cosine produces a phase shift of 2*pi*delta_x/lambda.
        See Jin et al. (2026), Eq. 4.
        """
        if not (math.isfinite(wavelength) and wavelength > 0.0):
            raise ValueError(
                f"Wavelength must be positive and finite, got {wavelength}"
            )
        if not math.isfinite(delta_x):
            raise ValueError(f"delta_x must be finite, got {delta_x}")
        return 2.0 * np.pi * delta_x / wavelength

    @staticmethod
    def morphology_factor_analytical(phi: float, loading: str = "compression") -> float:
        """Physics-based morphology factor from wavy plate theory.

        Computes the morphology factor M_f that modifies the effective fiber
        misalignment angle based on the relative phase between adjacent
        wrinkles and the loading mode.

        Parameters
        ----------
        phi : float
            Phase offset between adjacent wrinkles [radians].
        loading : str
            Loading mode, either ``'compression'`` or ``'tension'``.

        Returns
        -------
        float
            Morphology factor M_f. Values < 1 indicate stabilisation
            (reduced knockdown), values > 1 indicate amplification.

        Raises
        ------
        ValueError
            If *loading* is not ``'compression'`` or ``'tension'``.

        Notes
        -----
        The morphology factor is defined as (Elhajjar, 2025, Eq. 8):

        .. math::

            M_f(\\phi, \\text{loading}) = \\exp\\bigl(
                -\\alpha_{\\text{asym}} \\sin(\\phi)
                - \\alpha_{\\text{offset}} (1 - |\\cos(\\phi)|)
            \\bigr)

        where the loading-dependent parameters are:

        +-------------+----------------+------------------+-----------------------------------+
        | Loading     | alpha_asym     | alpha_offset     | Physical Mechanism                |
        +=============+================+==================+===================================+
        | compression | 0.288          | 0.0              | Kink-band (pinch/bulge asymmetry) |
        +-------------+----------------+------------------+-----------------------------------+
        | tension     | 0.033          | 0.183            | Stress concentration + delam      |
        +-------------+----------------+------------------+-----------------------------------+

        The phase offset determines the morphology:

        - phi = 0 : Stack (aligned peaks/troughs), M_f = 1.0
        - phi = pi/2 : Convex (bulges outward), M_f < 1 (BEST for compression)
        - phi = -pi/2 : Concave (pinches inward), M_f > 1 (WORST for compression)

        The model derives from curved-beam interaction mechanics under axial
        load (Timoshenko & Gere, 1961) applied to the wavy plate interface.
        """
        if loading not in _LOADING_PARAMS:
            raise ValueError(
                f"Unsupported loading mode '{loading}'. "
                f"Choose from: {list(_LOADING_PARAMS.keys())}"
            )
        params = _LOADING_PARAMS[loading]
        alpha_asym = params["alpha_asym"]
        alpha_offset = params["alpha_offset"]

        mf = np.exp(
            -alpha_asym * np.sin(phi)
            - alpha_offset * (1.0 - np.abs(np.cos(phi)))
        )
        return float(mf)

    @staticmethod
    def curvature_correlation(phi: float) -> float:
        """Interface curvature correlation between adjacent wrinkled plies.

        Parameters
        ----------
        phi : float
            Phase offset between adjacent wrinkles [radians].

        Returns
        -------
        float
            Correlation C(phi) = cos(phi). Ranges from +1 (stack, perfectly
            correlated curvatures) to 0 (convex/concave, uncorrelated)
            to -1 (anti-stack, anti-correlated).

        Notes
        -----
        The curvature correlation quantifies the degree to which adjacent ply
        curvatures reinforce or cancel. It enters the interface normal stress
        calculation in the wavy plate theory framework (Timoshenko &
        Woinowsky-Krieger, 1959, adapted in Elhajjar, 2025, Eq. 6).
        """
        return float(np.cos(phi))

    # ------------------------------------------------------------------
    # Multi-wrinkle aggregate properties
    # ------------------------------------------------------------------

    def n_wrinkles(self) -> int:
        """Number of wrinkles in the configuration.

        Returns
        -------
        int
        """
        return len(self.wrinkles)

    def pairwise_phases(self) -> list[float]:
        """Phase offsets between adjacent wrinkle pairs.

        Computes the phase difference phi_{i+1} - phi_i for each consecutive
        pair of wrinkles, ordered by ply interface.

        Returns
        -------
        list of float
            Length N-1 list of pairwise phase offsets [radians].
            Empty list if only one wrinkle is present.
        """
        phases: list[float] = []
        for i in range(len(self.wrinkles) - 1):
            dphi = self.wrinkles[i + 1].phase_offset - self.wrinkles[i].phase_offset
            phases.append(dphi)
        return phases

    def pairwise_morphology_factors(self, loading: str = "compression") -> list[float]:
        """Morphology factors for each adjacent wrinkle pair.

        Parameters
        ----------
        loading : str
            Loading mode (``'compression'`` or ``'tension'``).

        Returns
        -------
        list of float
            Length N-1 list of M_f values, one per adjacent pair.
            Empty list if only one wrinkle is present.
        """
        return [
            self.morphology_factor_analytical(dphi, loading)
            for dphi in self.pairwise_phases()
        ]

    def aggregate_morphology_factor(self, loading: str = "compression") -> float:
        """Aggregate morphology factor for the full multi-wrinkle configuration.

        For N wrinkles there are N-1 pairwise interactions. The aggregate
        factor uses a geometric-mean normalisation so that the result is
        independent of the number of wrinkle pairs (Eq. 12 from the
        N-wrinkle extension):

        .. math::

            M_{f,\\text{agg}} = \\left(
                \\prod_{i=1}^{N-1} M_f(\\phi_i)
            \\right)^{1/(N-1)}

        Special cases:

        - Single wrinkle (N=1): returns 1.0 (no pairwise interaction).
        - Dual wrinkle (N=2): returns the single pairwise M_f directly.

        Parameters
        ----------
        loading : str
            Loading mode (``'compression'`` or ``'tension'``).

        Returns
        -------
        float
            Aggregate morphology factor M_f_agg.
        """
        if self.n_wrinkles() < 2:
            return 1.0

        mf_values = self.pairwise_morphology_factors(loading)
        n_pairs = len(mf_values)

        # Geometric mean: (prod M_f_i)^(1/(N-1))
        product = 1.0
        for mf in mf_values:
            product *= mf

        return float(product ** (1.0 / n_pairs))

    def max_angle(self) -> float:
        """Maximum fiber misalignment angle across all wrinkles.

        Calls ``max_angle()`` on each wrinkle profile and returns the
        largest value. This is the raw geometric angle before morphology
        correction.

        Returns
        -------
        float
            Maximum misalignment angle theta_max [radians].
        """
        angles = []
        for w in self.wrinkles:
            profile = w.profile
            if isinstance(profile, WrinkleSurface3D):
                profile = profile.profile
            angles.append(profile.max_angle())
        return max(angles)

    def effective_angle(self, loading: str = "compression") -> float:
        """Effective fiber misalignment angle accounting for morphology.

        The effective angle combines the geometric maximum angle with
        the aggregate morphology factor:

        .. math::

            \\theta_{\\text{eff}} = \\theta_{\\max} \\times M_{f,\\text{agg}}

        This is the angle that enters the Budiansky-Fleck kink-band
        equation for compression strength prediction.

        Parameters
        ----------
        loading : str
            Loading mode (``'compression'`` or ``'tension'``).

        Returns
        -------
        float
            Effective misalignment angle theta_eff [radians].

        Notes
        -----
        The effective angle is the key input to the strength knockdown
        equation (Budiansky & Fleck, 1993):

        .. math::

            \\sigma / \\sigma_0 = 1 / (1 + \\theta_{\\text{eff}} / \\gamma_Y)

        For the concave morphology, M_f > 1 amplifies the angle and
        reduces strength. For convex, M_f < 1 attenuates the angle.
        """
        return self.max_angle() * self.aggregate_morphology_factor(loading)

    # ------------------------------------------------------------------
    # Mesh deformation
    # ------------------------------------------------------------------

    def _amplitude_scale(
        self,
        wrinkle: WrinklePlacement,
        x: float,
        y: float,
    ) -> float:
        """In-plane scale factor for the spatially varying amplitude profile.

        Returns a dimensionless multiplicative factor in ``[0, 1]`` that
        modulates the wrinkle's *A* in addition to the wrinkle's own
        longitudinal envelope. The factor depends on the coordinate
        *s* (along the chosen axis) relative to the wrinkle centre:

        - ``"constant"`` (default) -> ``1.0`` (legacy behaviour).
        - ``"gaussian"`` -> ``exp(-(s / d) ** 2)``.
        - ``"linear"`` -> ``max(0, 1 - |s| / d)`` (clipped at zero).

        The decay length *d* defaults to the wrinkle profile's own
        ``width`` when :attr:`amplitude_profile_decay_length` is ``None``.

        Parameters
        ----------
        wrinkle : WrinklePlacement
            The wrinkle whose centre defines *s = coord - centre*. For
            the x-axis the centre is ``profile.center + delta_x`` (so the
            phase-offset shift is respected). For the y-axis the centre is
            ``span_y / 2`` for a :class:`WrinkleSurface3D` (matching the
            transverse modes' convention) and
            ``amplitude_profile_y_center`` for a plain 1-D profile (which
            has no y-extent of its own).
        x, y : float
            World-frame coordinates of the node.

        Returns
        -------
        float
            Multiplicative scale factor applied on top of the wrinkle's
            own profile.displacement / profile.slope output. Both
            :meth:`apply_to_nodes` and :meth:`fiber_angles_at_nodes`
            call this helper so the displacement and angle fields stay
            mutually consistent (#18 invariant).

        Notes
        -----
        The new modulation stacks multiplicatively with the wrinkle's
        own longitudinal envelope. Choosing ``amplitude_profile_axis="x"``
        with ``"gaussian"`` therefore squares the Gaussian along *x* (the
        existing envelope plus this new one) -- a degenerate but allowed
        configuration. Pick the transverse axis (``"y"``) to get a
        decoupled tapering of *A*.
        """
        if self.amplitude_profile == "constant":
            return 1.0

        profile = wrinkle.profile
        # Resolve the per-wrinkle base profile and centre.
        if isinstance(profile, WrinkleSurface3D):
            base_profile = profile.profile
            y_center = profile.span_y / 2.0
        else:
            base_profile = profile
            y_center = self.amplitude_profile_y_center

        # Longitudinal centre in the world frame includes the phase shift.
        delta_x = wrinkle.phase_offset * base_profile.wavelength / (2.0 * np.pi)
        x_center = base_profile.center + delta_x

        if self.amplitude_profile_axis == "x":
            s = x - x_center
        else:  # "y" -- validated in __init__
            s = y - y_center

        d = self.amplitude_profile_decay_length
        if d is None:
            d = base_profile.width

        if self.amplitude_profile == "gaussian":
            return float(np.exp(-((s / d) ** 2)))
        # "linear" -- validated in __init__
        return float(max(0.0, 1.0 - abs(s) / d))

    @staticmethod
    def _ply_decay(p: int, k: int, n_plies: int) -> float:
        """Through-thickness linear decay factor for the default mode.

        The decay is 1.0 at the wrinkle interface plies (``p == k`` and
        ``p == k + 1``), 0.0 at the laminate outer surfaces (``p == 0``
        and ``p == n_plies - 1``), and interpolates linearly in between.
        Specifically:

        - For ``p <= k``: ``decay = p / k`` (so ``p=0 -> 0``, ``p=k -> 1``).
        - For ``p > k``:  ``decay = (n_plies - 1 - p) / ((n_plies - 1) - (k + 1))``
          (so ``p=k+1 -> 1``, ``p=n_plies-1 -> 0``).

        Both call sites (:meth:`apply_to_nodes` and
        :meth:`fiber_angles_at_nodes`) MUST use this helper so the
        displacement field and the local fibre-angle field share one
        through-thickness profile (issues #17, #18).

        Degenerate edge cases:

        - If ``n_plies <= 1`` the helper returns 1.0 (single-ply laminate).
        - If ``k == 0`` (wrinkle at the bottom outer surface) the ``p <= k``
          branch collapses to ``1.0 at p=0``; the ``p > k`` side uses the
          normal top ramp ``(n_plies - 1 - p) / ((n_plies - 1) - 1)``.
        - If ``k + 1 == n_plies - 1`` (wrinkle at the top outer surface)
          the ``p > k`` branch collapses to ``1.0 at p=k+1``; the ``p <= k``
          side uses the normal bottom ramp ``p / k``.
        """
        if n_plies <= 1:
            return 1.0

        if p <= k:
            # Bottom side: p=0 -> 0, p=k -> 1
            if k <= 0:
                # Wrinkle is at the bottom outer surface
                return 1.0 if p == k else 0.0
            return p / k
        else:
            # Top side: p=k+1 -> 1, p=n_plies-1 -> 0
            denom = (n_plies - 1) - (k + 1)
            if denom <= 0:
                # Wrinkle is at the top outer surface
                return 1.0 if p == k + 1 else 0.0
            return (n_plies - 1 - p) / denom

    def _amplitude_scale_vec(
        self,
        wrinkle: WrinklePlacement,
        x: np.ndarray,
        y: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorised counterpart of :meth:`_amplitude_scale`.

        Returns a float array with the same shape as ``x`` / ``y``
        containing the in-plane amplitude-profile scale factor at every
        node, and its derivative along x (1/mm), zero for a profile along
        y. Mirrors the scalar implementation exactly so the legacy
        and vectorised mesh-deformation paths stay numerically identical.
        The linear profile has a corner at its centre, where the
        derivative is the mean of the two sides, zero.
        """
        if self.amplitude_profile == "constant":
            return np.ones_like(x, dtype=np.float64), np.zeros_like(
                x, dtype=np.float64)

        profile = wrinkle.profile
        if isinstance(profile, WrinkleSurface3D):
            base_profile = profile.profile
            y_center = profile.span_y / 2.0
        else:
            base_profile = profile
            y_center = self.amplitude_profile_y_center

        delta_x = wrinkle.phase_offset * base_profile.wavelength / (2.0 * np.pi)
        x_center = base_profile.center + delta_x

        if self.amplitude_profile_axis == "x":
            s = x - x_center
        else:  # "y"
            s = y - y_center

        d = self.amplitude_profile_decay_length
        if d is None:
            d = base_profile.width

        if self.amplitude_profile == "gaussian":
            scale = np.exp(-((s / d) ** 2))
            gradient = -2.0 * s / d**2 * scale
        else:  # "linear"
            scale = np.maximum(0.0, 1.0 - np.abs(s) / d)
            gradient = np.where(np.abs(s) < d, -np.sign(s) / d, 0.0)
        if self.amplitude_profile_axis == "y":
            gradient = np.zeros_like(scale)
        return scale, gradient

    def _through_thickness_decay(
        self,
        ply_ids: np.ndarray,
        k: int,
        n_plies: int,
    ) -> np.ndarray:
        """Vectorised through-thickness decay for every node in ``ply_ids``.

        Implements the same branching logic as :meth:`_ply_decay` plus
        the ``"uniform"`` and ``"graded"`` decay modes used inside
        :meth:`apply_to_nodes` / :meth:`fiber_angles_at_nodes`, returning
        a ``(N,)`` float array.

        *ply_ids* are positions counted in plies, with ply ``p`` centred
        at ``p``; they need not be whole numbers. A node on the boundary
        between plies ``p`` and ``p + 1`` is at ``p + 0.5``.
        """
        p = np.asarray(ply_ids, dtype=np.float64)

        if self.decay_mode == "uniform":
            return np.ones(p.shape, dtype=np.float64)

        if self.decay_mode == "tool_flat":
            # Uniform-amplitude core (decay = 1), a linear ramp over the
            # ``surface_transition_plies`` transition plies, and an exactly
            # flat pinned surface (decay = 0) on the chosen ``tool_side``.
            # The trough gap between the flat surface and the outermost
            # undulating (core) ply is therefore the full amplitude, so the
            # surface resin pockets are significant (issue #371) — unlike the
            # sub-quarter-ply gap the linear-decay modes leave.
            if n_plies <= 1:
                return np.ones(p.shape, dtype=np.float64)
            s_trans = float(self.surface_transition_plies)
            pf = p.astype(np.float64)
            top_ply = float(n_plies - 1)
            if self.tool_side in ("top", "both"):
                # decay = 0 at the top surface ply, ramping to 1 across the
                # top ``s_trans`` plies (and clipped to 1 in the core).
                top = np.clip((top_ply - pf) / s_trans, 0.0, 1.0)
            else:
                top = np.ones_like(pf)
            if self.tool_side in ("bottom", "both"):
                bot = np.clip(pf / s_trans, 0.0, 1.0)
            else:
                bot = np.ones_like(pf)
            # "both" pins each surface; the min keeps the core at 1 while
            # each face ramps to 0 independently.
            decay = np.minimum(top, bot)
            f = self.free_face_fraction
            n_core = top_ply - s_trans
            if f < 1.0 and self.tool_side != "both" and n_core > 0:
                # One pinned face and a free one (issue #469): the core
                # decays linearly from 1 at the end of the transition to
                # ``f`` at the free face, so the waviness is sharpest next
                # to the flat face and a gentler bump remains on the other.
                depth = pf - s_trans if self.tool_side == "bottom" else (
                    top_ply - s_trans - pf
                )
                core = 1.0 - (1.0 - f) * np.clip(depth / n_core, 0.0, 1.0)
                decay = np.minimum(decay, core)
            return np.asarray(decay)

        if self.decay_mode == "graded":
            if n_plies <= 1:
                return np.ones(p.shape, dtype=np.float64)
            # Centre the decay at ``wrinkle_z_position`` (fraction of the
            # thickness), or at the wrinkle's own interface, tapering
            # linearly to zero at each surface — so an off-mid wrinkle
            # (item D.5) decays asymmetrically: steeply toward the near
            # surface, gradually toward the far one.  At the middle this
            # reduces to the symmetric ``1 - |p - p_mid|/p_mid``.
            p_c = (
                k + 0.5 if self.wrinkle_z_position is None
                else float(self.wrinkle_z_position) * (n_plies - 1)
            )
            # A centre inside a ply gives the whole ply the full amplitude.
            # The mesh has nodes on the ply boundaries, so a peak in the
            # middle of a ply reached 75 % of its amplitude in 5 plies with
            # one element per ply, and all of it with two (issue #594).
            low = high = p_c
            if abs(p_c + 0.5 - round(p_c + 0.5)) > 1e-9:
                low = max(math.floor(p_c + 0.5) - 0.5, 0.0)
                high = min(math.floor(p_c + 0.5) + 0.5, n_plies - 1.0)
            pf = p.astype(np.float64)
            below = low if low > 0 else 1.0          # distance to bottom
            above = (n_plies - 1 - high) or 1.0      # distance to top
            raw = np.minimum(np.where(
                pf <= low,
                1.0 - (low - pf) / below,
                1.0 - (pf - high) / above,
            ), 1.0)
            decay = self.decay_floor + (1.0 - self.decay_floor) * raw
            return np.asarray(np.maximum(0.0, decay))

        # Default per-ply linear decay shared with ``_ply_decay``.
        if n_plies <= 1:
            return np.ones(p.shape, dtype=np.float64)

        # Bottom side: p <= k  -> p / k    (or {1 if p==k else 0} when k<=0)
        if k <= 0:
            bottom = np.where(np.abs(p - k) <= 0.5, 1.0, 0.0)
        else:
            bottom = p / float(k)

        # Top side: p > k  -> (n_plies-1-p) / ((n_plies-1)-(k+1))
        denom = (n_plies - 1) - (k + 1)
        if denom <= 0:
            top = np.where(np.abs(p - (k + 1)) <= 0.5, 1.0, 0.0)
        else:
            top = (n_plies - 1 - p) / float(denom)

        # Between the two interface plies ``top`` would exceed 1: the
        # wrinkle has its full amplitude there.
        return np.minimum(np.where(p <= k, bottom, top), 1.0)

    def apply_to_nodes(
        self,
        nodes: np.ndarray,
        ply_ids: np.ndarray,
        n_plies: int,
    ) -> np.ndarray:
        """Deform mesh nodes according to the wrinkle configuration.

        Each wrinkle displaces nodes at and above its ply interface.
        The displacement decays linearly through plies above and below
        the wrinkle centre, reaching zero at the laminate surfaces.

        Parameters
        ----------
        nodes : np.ndarray
            Shape (N, 3) array of node coordinates [x, y, z].
        ply_ids : np.ndarray
            Shape (N,) position of each node counted in plies: ``p`` at
            the centre of ply ``p``, ``p + 0.5`` on the boundary above
            it. Values range from 0 to ``n_plies - 1``.
        n_plies : int
            Total number of plies in the laminate.

        Returns
        -------
        np.ndarray
            Shape (N, 3) array of deformed node coordinates with
            z-values modified by the wrinkle displacement field.

        Notes
        -----
        The decay function ensures displacement continuity through the
        thickness. For a wrinkle at interface *k* (between ply *k* and
        *k+1*), the decay factor at ply *p* is:

        - For p <= k: decay = p / k
        - For p > k:  decay = (n_plies - 1 - p) / (n_plies - 1 - (k + 1))

        This produces unit displacement at the two interface plies
        (p = k and p = k + 1) and zero at the laminate outer surfaces
        (p = 0 and p = n_plies - 1), with linear interpolation in
        between. Degenerate cases (wrinkle interface coincident with an
        outer surface) collapse to 1.0 on the interface ply only.

        The implementation is fully vectorised over nodes (issue #185):
        each wrinkle contributes a single NumPy expression over the
        whole node array rather than a Python ``for`` loop. Profile
        ``displacement`` methods already accept ``ndarray`` input, so
        broadcasting carries the work down to C-level loops.
        """
        deformed = nodes.copy()
        x = nodes[:, 0]
        # ``y`` is always present in the (N, 3) node array; fall back to
        # zeros only if the user passes a thinner array.
        y = nodes[:, 1] if nodes.shape[1] >= 2 else np.zeros(len(nodes))

        for wrinkle in self.wrinkles:
            k = wrinkle.ply_interface
            profile = wrinkle.profile

            # φ = 2π·Δx/λ  →  Δx = φ·λ/(2π)
            if isinstance(profile, WrinkleSurface3D):
                wavelength = profile.profile.wavelength
            else:
                wavelength = profile.wavelength
            delta_x = wrinkle.phase_offset * wavelength / (2.0 * np.pi)
            x_shifted = x - delta_x

            if isinstance(profile, WrinkleSurface3D):
                dz = profile.displacement(x_shifted, y)
            else:
                dz = profile.displacement(x_shifted)

            dz = dz * self._amplitude_scale_vec(wrinkle, x, y)[0]
            dz = dz * self._through_thickness_decay(ply_ids, k, n_plies)

            deformed[:, 2] += dz

        return np.asarray(deformed)

    def fiber_angles_at_nodes(
        self,
        nodes: np.ndarray,
        ply_ids: np.ndarray,
        n_plies: int | None = None,
    ) -> np.ndarray:
        """Compute local fiber misalignment angle at each node.

        The angle is the slope of the **composed** displacement field —
        the same field :meth:`apply_to_nodes` applies to the mesh
        (issue #252, "compose then differentiate"): per-wrinkle signed
        slopes, scaled by the same through-thickness decay and amplitude
        modulation as the displacement, are summed and the angle is
        ``arctan(dz_total/dx)`` — signed, so the two flanks of a
        wrinkle carry opposite handedness. Nodes outside every wrinkle
        zone receive angle = 0. (Before the sign fix the field was
        ``arctan|dz/dx|``, which rotated the material frame the same way
        on both flanks; the stiffness rotation is odd in the angle, so
        one flank of every wrinkle was mis-handed.)

        Because displacement and angle derive from one field, two
        coincident half-amplitude wrinkles are exactly equivalent to a
        single full-amplitude wrinkle, and phase-opposed wrinkles cancel
        consistently in both fields. (The pre-#252 convention combined
        per-wrinkle *angles* root-sum-square and scaled the angle — not
        the slope — by the decay, which broke that identity and let the
        angle field disagree with the geometry the mesh actually sees.)

        Parameters
        ----------
        nodes : np.ndarray
            Shape (N, 3) array of node coordinates [x, y, z].
        ply_ids : np.ndarray
            Shape (N,) position of each node counted in plies, as for
            :meth:`apply_to_nodes`.
        n_plies : int, optional
            Total number of plies in the laminate. This is the same
            authoritative count that :meth:`apply_to_nodes` takes, and
            it sets the through-thickness decay basis. It MUST be passed
            (matching the value given to :meth:`apply_to_nodes`) whenever
            ``ply_ids`` does not span the full laminate, otherwise the
            displacement and angle decay fields desynchronise (issue
            #146). When omitted it falls back to ``ply_ids.max() + 1``,
            which is only correct when ``ply_ids`` reaches the top ply.

        Returns
        -------
        np.ndarray
            Shape (N,) array of **signed** fiber misalignment angles
            [radians]: positive where the fibre tilts toward +z
            (``dz/dx > 0``), negative on the opposite flank. Report a
            severity with ``np.abs()`` (Jin et al., 2026, Eq. 3 defines
            the misalignment *magnitude*); the FE consumes the sign.

        Notes
        -----
        The fiber angle at a point is the signed slope of the deformed
        surface the node actually sits on:

        .. math::

            \\theta(x) = \\arctan\\frac{dz_{total}}{dx},
            \\qquad
            \\frac{dz_{total}}{dx}
            = \\sum_w \\Phi_w(p) \\left( \\frac{dz_w}{dx}\\,s_w(x, y)
            + z_w \\frac{\\partial s_w}{\\partial x} \\right)

        with :math:`\\Phi_w` the through-thickness decay and :math:`s_w`
        the in-plane amplitude modulation — the identical factors used
        by the displacement composition in :meth:`apply_to_nodes`. The
        second term is the slope of the modulation itself. It is zero
        unless ``amplitude_profile`` runs along x, and was left out before
        issue #595: a linear taper over 4 mm gave 3.3 degrees where the
        plies of the mesh slope by 8.
        """
        n_nodes = len(nodes)
        if n_plies is None:
            # Backward-compatible fallback: only correct when ply_ids
            # spans the full laminate. Callers with a partial ply_ids
            # array must pass the explicit n_plies (the same value given
            # to apply_to_nodes) so both decay fields stay synced (#146).
            n_plies = int(np.ceil(ply_ids.max())) + 1 if len(ply_ids) > 0 else 1
        slope_total = np.zeros(n_nodes, dtype=np.float64)

        x = nodes[:, 0]
        y = nodes[:, 1] if nodes.shape[1] >= 2 else np.zeros(n_nodes)

        for wrinkle in self.wrinkles:
            profile = wrinkle.profile
            k = wrinkle.ply_interface

            # Convert phase offset to geometric longitudinal shift
            if isinstance(profile, WrinkleSurface3D):
                wavelength = profile.profile.wavelength
            else:
                wavelength = profile.wavelength
            delta_x = wrinkle.phase_offset * wavelength / (2.0 * np.pi)
            x_shifted = x - delta_x

            # 1-D profile slope is broadcast over all nodes in C; a 3-D
            # surface contributes the x-gradient of its own displacement
            # field (mirrors the apply_to_nodes composition).
            if isinstance(profile, WrinkleSurface3D):
                slope = profile.gradient(x_shifted, y)[0]
                height = profile.displacement(x_shifted, y)
            else:
                slope = profile.slope(x_shifted)
                height = profile.displacement(x_shifted)

            scale, scale_slope = self._amplitude_scale_vec(wrinkle, x, y)
            decay = self._through_thickness_decay(ply_ids, k, n_plies)

            slope_total += slope * (decay * scale) + height * decay * scale_slope

        return np.arctan(slope_total)

    # ------------------------------------------------------------------
    # Convenience constructors
    # ------------------------------------------------------------------

    @classmethod
    def dual_wrinkle(
        cls,
        profile: WrinkleProfile | WrinkleSurface3D,
        interface1: int,
        interface2: int,
        phase: float = 0.0,
        amplitude_profile: Literal["constant", "gaussian", "linear"] = "constant",
        amplitude_profile_decay_length: float | None = None,
        amplitude_profile_axis: Literal["x", "y"] = "x",
    ) -> WrinkleConfiguration:
        """Create a standard dual-wrinkle configuration.

        Both wrinkles share the same profile geometry but are placed at
        different ply interfaces with a specified phase offset.

        Parameters
        ----------
        profile : WrinkleProfile or WrinkleSurface3D
            Wrinkle geometry (shared by both wrinkles).
        interface1 : int
            Ply interface index for the first (reference) wrinkle.
        interface2 : int
            Ply interface index for the second wrinkle.
        phase : float
            Phase offset of the second wrinkle relative to the first
            [radians]. Shortcut morphology presets:

            - ``phase=0`` : Stack
            - ``phase=np.pi/2`` : Convex
            - ``phase=-np.pi/2`` : Concave
        amplitude_profile, amplitude_profile_decay_length, amplitude_profile_axis
            Forwarded verbatim to :class:`WrinkleConfiguration`. See the
            class docstring for the full semantics; the defaults preserve
            the legacy ``"constant"`` behaviour.

        Returns
        -------
        WrinkleConfiguration
            Configuration with two wrinkles.

        Examples
        --------
        Create a convex dual-wrinkle at interfaces 11 and 12::

            >>> import numpy as np
            >>> from wrinklefe.core.wrinkle import GaussianSinusoidal
            >>> profile = GaussianSinusoidal(amplitude=0.366, wavelength=16.0, width=12.0)
            >>> config = WrinkleConfiguration.dual_wrinkle(
            ...     profile, interface1=11, interface2=12, phase=np.pi/2
            ... )
            >>> config.aggregate_morphology_factor("compression")  # doctest: +ELLIPSIS
            0.749...
        """
        # Amplitude contract (issue #305): the configured amplitude ``A`` is
        # the peak deflection of the *composed* dual wrinkle, not of each
        # constituent. ``apply_to_nodes`` sums the two decayed displacement
        # fields, so two full-amplitude in-phase profiles would build a ``2A``
        # mesh — doubling the geometry, the fibre angle, and the knockdown
        # relative to the analytical model. Placing an ``A/2`` clone at each
        # interface makes the in-phase (stack) sum equal exactly ``A`` and
        # keeps the phase-offset (convex/concave) morphologies self-consistent
        # with the amplitude the caller asked for.
        half = _profile_at_half_amplitude(profile)
        w1 = WrinklePlacement(
            profile=half,
            ply_interface=interface1,
            phase_offset=0.0,
        )
        w2 = WrinklePlacement(
            profile=half,
            ply_interface=interface2,
            phase_offset=phase,
        )
        return cls(
            [w1, w2],
            amplitude_profile=amplitude_profile,
            amplitude_profile_decay_length=amplitude_profile_decay_length,
            amplitude_profile_axis=amplitude_profile_axis,
        )

    @classmethod
    def from_morphology_name(
        cls,
        name: str,
        profile: WrinkleProfile | WrinkleSurface3D,
        interface1: int,
        interface2: int,
        decay_floor: float = 0.0,
        amplitude_profile: Literal["constant", "gaussian", "linear"] = "constant",
        amplitude_profile_decay_length: float | None = None,
        amplitude_profile_axis: Literal["x", "y"] = "x",
        tool_side: Literal["top", "bottom", "both"] = "top",
        surface_transition_plies: int = 2,
        free_face_fraction: float = 1.0,
    ) -> WrinkleConfiguration:
        """Create a dual-wrinkle configuration from a morphology name.

        Maps the morphology name to a phase offset using the
        :data:`MORPHOLOGY_PHASES` dictionary and delegates to
        :meth:`dual_wrinkle`.

        Parameters
        ----------
        name : str
            Morphology name: ``'stack'``, ``'convex'``, ``'concave'``,
            ``'uniform'``, ``'graded'``, or ``'tool_flat'``.
            Case-insensitive.  The single-wrinkle modes (``'uniform'``,
            ``'graded'``, ``'tool_flat'``) place one wrinkle at the mid
            interface; ``'tool_flat'`` additionally consults ``tool_side``,
            ``surface_transition_plies`` and ``free_face_fraction``.
        profile : WrinkleProfile or WrinkleSurface3D
            Wrinkle geometry (shared by both wrinkles).
        interface1 : int
            Ply interface index for the first (reference) wrinkle.
        interface2 : int
            Ply interface index for the second wrinkle.

        Returns
        -------
        WrinkleConfiguration
            Dual-wrinkle configuration with the corresponding phase offset.

        Raises
        ------
        ValueError
            If *name* is not a recognised morphology.

        Examples
        --------
        ::

            >>> from wrinklefe.core.wrinkle import GaussianSinusoidal
            >>> profile = GaussianSinusoidal(amplitude=0.366, wavelength=16.0, width=12.0)
            >>> config = WrinkleConfiguration.from_morphology_name(
            ...     "concave", profile, interface1=11, interface2=12
            ... )
            >>> config.n_wrinkles()
            2
        """
        key = name.lower().strip()

        # Single-wrinkle morphologies: one wrinkle at midplane
        if key in SINGLE_WRINKLE_MODES:
            mid_interface = (interface1 + interface2) // 2
            placement = WrinklePlacement(
                profile=profile,
                ply_interface=mid_interface,
                phase_offset=0.0,
            )
            config = cls(
                [placement],
                decay_mode=key,
                decay_floor=decay_floor,
                amplitude_profile=amplitude_profile,
                amplitude_profile_decay_length=amplitude_profile_decay_length,
                amplitude_profile_axis=amplitude_profile_axis,
                tool_side=tool_side,
                surface_transition_plies=surface_transition_plies,
                free_face_fraction=(
                    free_face_fraction if key == "tool_flat" else 1.0
                ),
            )
            config.wrinkle_z_position = 0.5
            return config

        # Dual-wrinkle morphologies: phase-offset pair
        if key not in MORPHOLOGY_PHASES:
            all_names = list(MORPHOLOGY_PHASES.keys()) + list(SINGLE_WRINKLE_MODES)
            raise ValueError(
                f"Unknown morphology '{name}'. "
                f"Choose from: {all_names}"
            )
        phase = MORPHOLOGY_PHASES[key]
        return cls.dual_wrinkle(
            profile,
            interface1,
            interface2,
            phase,
            amplitude_profile=amplitude_profile,
            amplitude_profile_decay_length=amplitude_profile_decay_length,
            amplitude_profile_axis=amplitude_profile_axis,
        )

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        n = self.n_wrinkles()
        interfaces = [w.ply_interface for w in self.wrinkles]
        phases = [f"{w.phase_offset:.3f}" for w in self.wrinkles]
        return (
            f"WrinkleConfiguration(n_wrinkles={n}, "
            f"interfaces={interfaces}, phases=[{', '.join(phases)}])"
        )
