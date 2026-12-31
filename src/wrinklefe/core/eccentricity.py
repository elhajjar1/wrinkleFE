"""Load-path eccentricity of a wrinkled laminate (issues #439, #452).

A wrinkle that moves the laminate's outer surfaces moves its load path:
the axial-stiffness-weighted centroid of the section at the wrinkle sits
off the centroid of the flat laminate, where the load is introduced, so an
axial load also bends the section there. A whole-thickness wave offsets it
by its amplitude, and a one-sided surface trough by roughly half its
depth. An embedded wrinkle with flat outer surfaces barely offsets it
at all: it misaligns fibres, which is what the kink-band model
represents, but it leaves the load path where it was.

The validation study behind issue #439
(``docs/internal/BENDING_MODE_INVESTIGATION.md``) compared the measured
compression cases with this offset, as a fraction ``e / t`` of the
laminate thickness, and found that the angle-based knockdown alone misses
on the unsafe side where the wrinkle moves the load path. The ratio is
therefore reported with every analysis, and compression analyses at or
above :data:`ECCENTRICITY_REGIME_THRESHOLD` are flagged as
bending-dominated.

The wrinkled section is then treated as an eccentric column (issue #452):
the outer fibres carry ``sigma * (t_0 / t_c) * (1 + 6 e / t_c)``, so they
reach the pristine strength at :func:`bending_knockdown`, and the
analytical compression knockdown is the lower of the kink-band value and
that bound, at any eccentricity. The bound covers

- a wave through the whole thickness, where both outer surfaces follow the
  load path (:attr:`LoadPathEccentricity.whole_thickness`). Its offset is
  measured on the modelled geometry (:func:`load_path_eccentricity`);
- a wrinkle over a rod, a dent and a hump, whose section follows from their
  height (:func:`single_bump_section`).

It does not cover a ``tool_flat`` wrinkle (one surface pinned flat by the
tool), whose kink-band value takes the peak angle through the whole
thickness and was already below the measured strength on most of them. That
morphology keeps the warning and the advice to run FE.

The measurement reads the geometry the user modelled, not the specimen
(issue #461). ``graded`` with ``decay_floor=0`` keeps both outer surfaces
flat, which is what an embedded wrinkle is. On a UD laminate the centroid
of such a section is exactly midway between its flat surfaces, so ``e``
is zero at any amplitude. On a multidirectional one only the stiffness
redistribution moves it (``e / t`` at most 0.04 on Shi's dents). A
one-sided surface wrinkle modelled as ``graded`` therefore gets no
warning. Its inputs are those of an embedded wrinkle: measured embedded
wrinkles reach the same amplitude-to-thickness ratio, peak angle and
amplitude-to-wavelength ratio as Shi's dents. So nothing detects it,
and :data:`ONE_SIDED_TROUGH_ADVICE` steers users to the one-sided shapes
instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from wrinklefe.core.morphology import SINGLE_BUMP_SHAPES

if TYPE_CHECKING:
    from wrinklefe.core.laminate import Laminate
    from wrinklefe.core.morphology import WrinkleConfiguration

#: ``e / t`` at and above which a compression wrinkle is flagged as
#: bending-dominated (issue #439). A reporting flag: the bending bound is
#: compared on every wrinkle it covers, above and below it (issue #565).
#: The value is the one the study of issue #439 chose, where the angle-based
#: knockdown alone began to miss on the unsafe side by more than 15 %.
ECCENTRICITY_REGIME_THRESHOLD = 0.10

#: Height of a hump, as a fraction of the laminate thickness, at which its
#: bending bound ``(1 + d)**2 / (1 + 4 d)`` is lowest (0.75). A higher hump
#: keeps that value (:func:`single_bump_bending_knockdown`): beyond it the
#: extra section would count for more than the extra eccentricity.
HUMP_BOUND_HEIGHT = 0.5

#: Fraction of the load-path offset ``e`` that EACH outer surface must
#: itself move, in the same direction and at the same section, for the
#: wave to count as whole-thickness (issue #452). A whole-thickness wave
#: moves both surfaces by about ``e`` (ratio ~1); a one-sided trough pins
#: one surface flat (ratio 0 on that side). The midpoint separates them.
WHOLE_THICKNESS_SURFACE_FRACTION = 0.5

#: Warning for a bending-dominated result the eccentric-column bound does
#: NOT cover (a ``tool_flat`` trough, or any listed wave whose outer
#: surfaces do not both follow the load path). Shown wherever such a result
#: is reported
#: (text summary, app, NCR summary), so they cannot disagree.
BENDING_REGIME_CAVEAT = (
    "This wrinkle moves the laminate's load path (load-path eccentricity "
    f"e/t at or above {ECCENTRICITY_REGIME_THRESHOLD:.2f}), so the section "
    "bends as well as kinks, but it is not a whole-thickness wave (one "
    "outer surface does not follow the load path, as over a flat tool "
    "face), so the eccentric-column bending bound is not applied. On the "
    "measured one-sided troughs of this kind the kink-band knockdown "
    "ranged from about 70% conservative to 10% unsafe, so it is usually "
    "excessively conservative here, for two reasons. It applies the "
    "trough's peak misalignment angle to the whole cross-section, although "
    "the misalignment fades to nothing toward the flat face. And it does "
    "not credit the straighter plies near that face with the load the "
    "wavy plies shed. It is not always conservative: on the deepest "
    "multidirectional trough it was 10% unsafe. First-ply FE on the measured "
    "geometry resolves both effects and came closer, from about 40% "
    "conservative to 15% unsafe. Prefer FE on the measured wrinkle profile, "
    "with margin, or model the wrinkle as 'dent', 'hump' or 'rod', whose "
    "closed form includes the bending bound (issues #439, #452, #461)."
)

#: Warning for a bending-dominated wrinkle the bound covers (a
#: whole-thickness wave, a rod, a dent or a hump), where the analytical
#: knockdown is the lower of the kink-band value and the eccentric-column
#: bound (issue #452). The bound is compared at any eccentricity (issue
#: #565); this warning goes with the flag.
BENDING_BOUND_CAVEAT = (
    "This wrinkle moves the laminate's load path, through its whole "
    "thickness or at one face (load-path eccentricity e/t at or above "
    f"{ECCENTRICITY_REGIME_THRESHOLD:.2f}), so the section bends as well "
    "as kinks. The analytical knockdown is therefore the lower of the "
    "kink-band knockdown and an eccentric-column bending bound, "
    "(t_c/t_0) / (1 + 6 e/t_c). On the 10 measured cases in this regime "
    "where the bound governed, the prediction ranged from 23% conservative "
    "to 20% unsafe; the kink-band knockdown alone was 13% to 119% unsafe "
    "on them. It is a screening bound, not a validated allowable: check "
    "it against FE on the measured wrinkle profile (issue #452)."
)


#: Warning for a wrinkle BELOW the flag threshold whose knockdown is
#: nevertheless set by the eccentric-column bound (issue #565): a small
#: bump at one face, or a long, shallow wave, whose kink-band knockdown is
#: mild.
BENDING_BOUND_BELOW_FLAG_CAVEAT = (
    "This wrinkle moves the laminate's load path, and the eccentric-column "
    "bending bound, (t_c/t_0) / (1 + 6 e/t_c), is lower than the kink-band "
    "knockdown, so the bound sets the analytical knockdown although the "
    "load-path eccentricity e/t is below "
    f"{ECCENTRICITY_REGIME_THRESHOLD:.2f}. On the 26 measured cases of this "
    "kind, 24 of them small wrinkles over a rod and none a whole-thickness "
    "wave, the prediction ranged from 13% conservative to 53% unsafe, and "
    "it was more than 20% unsafe on 9. Treat the result as a screening "
    "value and check it against FE on the measured wrinkle profile (issue "
    "#565)."
)


#: Which morphology to pick for a one-sided wrinkle (issue #461).
#: The load-path eccentricity measures the modelled geometry, and
#: ``graded`` (decay floor 0) models flat outer surfaces, so it cannot
#: see one. Shown where the morphology is chosen (the app's
#: morphology selector and the CLI's ``--morphology`` help), so they
#: cannot disagree. Plain text with no ``%``, because argparse
#: %-formats help strings.
ONE_SIDED_TROUGH_ADVICE = (
    "Model a one-sided wrinkle (one outer surface follows it, the other is "
    "flat) as 'dent', 'hump' or 'rod' for the closed-form knockdown, which "
    "then includes the bending of the section. For the finite-element model "
    "use 'tool_flat', pinning only the tool face (surface_pocket_side 'top' "
    "or 'bottom', not 'both'). "
    "Do not model it as 'graded'. 'graded' with decay floor 0 keeps both "
    "outer surfaces flat, which is an embedded wrinkle. The load-path "
    "eccentricity check then sees no offset, so a trough deep enough to "
    "bend the section gets no bending-dominated warning (issue #461)."
)


def bending_caveat(
    bending_dominated: bool,
    bound_applied: bool,
    governing_bound: str | None = None,
) -> str | None:
    """The bending warning that goes with a result, or ``None``.

    For a bending-dominated result: :data:`BENDING_BOUND_CAVEAT` when the
    eccentric-column bound was compared (a whole-thickness wave, a rod, a
    dent or a hump),
    :data:`BENDING_REGIME_CAVEAT` when the bound does not cover it. Below
    the flag threshold: :data:`BENDING_BOUND_BELOW_FLAG_CAVEAT` when
    *governing_bound* is ``"bending"`` (the bound set the knockdown all
    the same, issue #565), ``None`` otherwise.
    """
    if bending_dominated:
        return BENDING_BOUND_CAVEAT if bound_applied else BENDING_REGIME_CAVEAT
    if governing_bound == "bending":
        return BENDING_BOUND_BELOW_FLAG_CAVEAT
    return None


def bending_regime(bending_dominated: bool, governing_bound: str | None) -> bool:
    """Whether a result belongs to the bending regime of the validation
    margins: flagged bending-dominated, or set by the eccentric-column
    bound below the flag threshold (issue #565)."""
    return bool(bending_dominated) or governing_bound == "bending"


#: x samples per shortest wavelength when measuring the offset.
_SAMPLES_PER_WAVELENGTH = 16
#: Bounds on the number of x samples.
_MIN_X_SAMPLES = 200
_MAX_X_SAMPLES = 4000
#: y samples (an odd count includes the domain centre line, where
#: transverse amplitude envelopes peak).
_Y_SAMPLES = 5


@dataclass(frozen=True)
class LoadPathEccentricity:
    """The largest offset of the load path from the flat laminate's.

    Attributes
    ----------
    e_mm : float
        Largest offset (mm) of the section's axial-stiffness-weighted
        centroid from the centroid of the flat laminate
        (:func:`load_path_eccentricity`).
    ratio : float
        ``e_mm`` over the laminate thickness: the regime metric.
    thickness_mm : float
        Far-field laminate thickness (mm).
    x_mm : float
        Longitudinal position of the largest offset (mm).
    section_thickness_mm : float
        Laminate thickness at that position (mm); below ``thickness_mm``
        where the wrinkle thins the section (a one-sided trough).
    top_surface_offset_mm, bottom_surface_offset_mm : float
        How far each outer surface is itself displaced at that position
        (mm), from its height in the flat laminate, signed positive in
        the direction of the load-path offset (issue #452). A
        whole-thickness wave moves both by ``e_mm``; a surface pinned
        flat by the tool gives 0; a negative value means the surface
        moved the other way.
    """

    e_mm: float
    ratio: float
    thickness_mm: float
    x_mm: float
    section_thickness_mm: float
    top_surface_offset_mm: float = 0.0
    bottom_surface_offset_mm: float = 0.0

    @property
    def whole_thickness(self) -> bool:
        """Whether both outer surfaces follow the load path (issue #452).

        ``True`` when the load path is offset at all and each outer
        surface moves, in the same direction at the same section, by at
        least :data:`WHOLE_THICKNESS_SURFACE_FRACTION` of that offset:
        the section is displaced bodily, as an eccentric column, rather
        than thinned or thickened on one side (a one-sided trough) or
        only misaligned inside flat surfaces (an embedded wrinkle).
        Measured on the generated ply boundaries, so it holds for every
        morphology, decay setting and multi-wrinkle layout alike.
        """
        if self.e_mm <= 0.0:
            return False
        least = min(self.top_surface_offset_mm, self.bottom_surface_offset_mm)
        return bool(least >= WHOLE_THICKNESS_SURFACE_FRACTION * self.e_mm)


def bending_knockdown(ecc: LoadPathEccentricity) -> float:
    """Eccentric-column bending knockdown of a wrinkled section (#452).

    The far-field load ``P = sigma * t_0`` acts along the load line, a
    distance ``e`` from the centroid of the section at the wrinkle, whose
    thickness is ``t_c``. The outer fibres there carry::

        P / t_c * (1 + 6 e / t_c)

    (axial plus ``M / Z`` with ``M = P e`` and ``Z = t_c**2 / 6`` per unit
    width), so they reach the pristine strength at::

        KD_bend = (t_c / t_0) / (1 + 6 e / t_c)

    Homogeneous-section beam theory, with no ``P``-delta amplification:
    it is meant as a screening bound alongside the kink-band knockdown,
    not as a column-stability check. ``1.0`` for a zero offset.
    """
    t_0 = float(ecc.thickness_mm)
    t_c = float(ecc.section_thickness_mm)
    if t_0 <= 0.0 or t_c <= 0.0:
        return 1.0
    return (t_c / t_0) / (1.0 + 6.0 * float(ecc.e_mm) / t_c)


def single_bump_section(
    shape: str,
    amplitude: float,
    thickness: float,
    kept: float = 0.0,
    wrinkled_face: str = "top",
) -> LoadPathEccentricity:
    """The section at the middle of a single bump, from its size alone.

    For the shapes of
    :data:`~wrinklefe.core.morphology.SINGLE_BUMP_SHAPES`, which have no
    mesh geometry to measure. With ``h`` the full height of the bump,
    ``t_0`` the laminate thickness and ``f`` the fraction of ``h`` the far
    face moves by, the plies at the crest occupy a thickness ``t_c`` whose
    middle is ``e`` away from the middle of the flat laminate:

    ========  =====================  ===================
    shape     ``t_c``                ``e``
    ========  =====================  ===================
    rod       ``t_0 - (1 - f) h``    ``(1 + f) h / 2``
    dent      ``t_0 - h``            ``h / 2``
    hump      ``t_0 + h``            ``h / 2``
    ========  =====================  ===================

    The resin pocket beside a rod is not counted as section. The plies'
    different moduli are not either: this is the middle of the section and
    not its stiffness-weighted centroid.

    Parameters
    ----------
    shape : str
        ``'rod'``, ``'dent'`` or ``'hump'``.
    amplitude : float
        Full height ``h`` of the bump (mm).
    thickness : float
        Laminate thickness ``t_0`` (mm).
    kept : float
        ``f``, for a rod (``AnalysisConfig.decay_floor``). It must be 0
        for the other two.
    wrinkled_face : str
        ``'top'`` or ``'bottom'``: the face with the bump.

    Returns
    -------
    LoadPathEccentricity
        ``x_mm`` is 0, the middle of the bump.
    """
    h, t_0, f = float(amplitude), float(thickness), float(kept)
    if shape not in SINGLE_BUMP_SHAPES:
        raise ValueError(
            f"single_bump_section: shape must be one of "
            f"{list(SINGLE_BUMP_SHAPES)}, got {shape!r}"
        )
    if shape != "rod" and f != 0.0:
        raise ValueError(
            f"single_bump_section: the far face of a {shape} is flat, so "
            f"'kept' must be 0, got {kept}"
        )
    t_c = t_0 + h if shape == "hump" else t_0 - (1.0 - f) * h
    e = (1.0 + f) * h / 2.0
    near, far = h, f * h
    return LoadPathEccentricity(
        e_mm=e,
        ratio=e / t_0 if t_0 > 0.0 else 0.0,
        thickness_mm=t_0,
        x_mm=0.0,
        section_thickness_mm=t_c,
        top_surface_offset_mm=near if wrinkled_face == "top" else far,
        bottom_surface_offset_mm=far if wrinkled_face == "top" else near,
    )


def single_bump_bending_knockdown(
    shape: str, amplitude: float, thickness: float, kept: float = 0.0,
) -> float:
    """:func:`bending_knockdown` of a single bump, from its size alone.

    That of :func:`single_bump_section`, except for a hump higher than
    :data:`HUMP_BOUND_HEIGHT` of the laminate thickness. The formula
    treats the plies of a hump as sound, load-bearing section, so above
    that height it rises again and passes 1 at twice the thickness. A
    higher hump is no better than a lower one, so the bound stays at its
    lowest value. The highest hump measured is a fifth of the thickness.
    """
    if shape == "hump":
        amplitude = min(float(amplitude), HUMP_BOUND_HEIGHT * float(thickness))
    return bending_knockdown(
        single_bump_section(shape, amplitude, thickness, kept=kept))


def _axial_modulus(material, angle_deg: float) -> float:
    """In-plane axial modulus ``E_x`` of a ply at ``angle_deg`` (CLT)."""
    c = math.cos(math.radians(angle_deg))
    s = math.sin(math.radians(angle_deg))
    compliance = (
        c**4 / material.E1
        + (1.0 / material.G12 - 2.0 * material.nu12 / material.E1)
        * s**2 * c**2
        + s**4 / material.E2
    )
    return 1.0 / float(compliance)


def _shortest_wavelength(wrinkle_config: WrinkleConfiguration) -> float:
    lengths = []
    for w in getattr(wrinkle_config, "wrinkles", ()) or ():
        inner = getattr(w.profile, "profile", w.profile)
        lam = float(getattr(inner, "wavelength", 0.0))
        if lam > 0.0:
            lengths.append(lam)
    return min(lengths) if lengths else 0.0


def load_path_eccentricity(
    laminate: Laminate,
    wrinkle_config: WrinkleConfiguration | None,
    domain_length: float,
    domain_width: float,
    window_length: float | None = None,
) -> LoadPathEccentricity:
    """Measure the load-path offset of a wrinkled laminate.

    The wrinkle displaces the ply boundaries exactly as the FE mesh does
    (:meth:`wrinklefe.core.mesh.WrinkleMesh.deformed_nodes`), sampled on a
    fine x grid and a few y lines, without building or solving a mesh.
    For each (x, y) column the plies' mid-heights are weighted by their
    thickness and their CLT axial modulus to give the centroid; the result
    is the largest offset of that centroid from the centroid of the same
    laminate without the wrinkle. The two outer surfaces are measured the
    same way, at that section, so the caller can tell a whole-thickness
    wave from a one-sided trough
    (:attr:`LoadPathEccentricity.whole_thickness`).

    The reference is the flat laminate and not a line between two end
    sections. The load enters a coupon where it is flat, so a wave of
    amplitude ``A`` through the whole thickness gives ``e = A`` whatever
    its envelope and wherever the model is cut. A line through the ends
    of a wave that has not faded there sat on a side lobe instead, which
    gave 1.1 ``A`` for an envelope as long as the wavelength and up to
    2 ``A`` for a wave with no envelope (issue #564).

    ``window_length`` therefore only sets the stretch of x that is
    searched for the largest offset. ``WrinkleAnalysis`` passes
    :data:`~wrinklefe.core.wrinkle.CLOSED_FORM_WINDOW_WAVELENGTHS`
    wavelengths for a single wrinkle, so its result does not depend on
    ``domain_length``, and ``None`` (the whole domain) for a multi-wrinkle
    layout (``AnalysisConfig.wrinkles``), whose wrinkles have their own
    wavelengths and stations along the model.

    Parameters
    ----------
    laminate : Laminate
        The laminate (ply angles, materials, thicknesses).
    wrinkle_config : WrinkleConfiguration or None
        The wrinkle geometry. ``None`` gives a zero offset.
    domain_length, domain_width : float
        The analysis domain (mm), as used by the FE mesh. The wrinkle
        configuration is laid out in the coordinates of this domain.
    window_length : float or None
        Length (mm) of the window that is searched, centred on the
        middle of the domain, where a single wrinkle sits. ``None``
        (the default) is the whole domain. The window is not limited to
        the domain: where it is longer, the wrinkle's profile is read
        beyond the ends of the model, so the result describes the
        wrinkle as specified and not the part of it the model holds.

    Returns
    -------
    LoadPathEccentricity
    """
    from wrinklefe.core.mesh import WrinkleMesh

    thickness = float(laminate.total_thickness)
    if wrinkle_config is None or not getattr(wrinkle_config, "wrinkles", ()):
        return LoadPathEccentricity(0.0, 0.0, thickness, 0.0, thickness)

    length = domain_length if window_length is None else float(window_length)
    lam_min = _shortest_wavelength(wrinkle_config)
    nx = _MIN_X_SAMPLES
    if lam_min > 0.0:
        nx = int(math.ceil(_SAMPLES_PER_WAVELENGTH * length / lam_min))
    nx = min(max(nx, _MIN_X_SAMPLES), _MAX_X_SAMPLES)
    # An even count puts a station on the middle of the window, on the
    # crest of a single wrinkle.
    nx += nx % 2
    ny = _Y_SAMPLES - 1
    n_plies = laminate.n_plies
    # The window is centred on the middle of the domain, in the domain's
    # own coordinates: with no window this is the FE grid itself.
    x_origin = 0.5 * (domain_length - length)
    moduli = np.array(
        [_axial_modulus(p.material, p.angle) for p in laminate.plies]
    )[:, None, None]

    def _boundaries_and_centroid(
        config: WrinkleConfiguration | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Stations x, the ply boundaries z(k, y, x) and the centroid."""
        nodes, _ = WrinkleMesh(
            laminate=laminate, wrinkle_config=config,
            Lx=length, Ly=domain_width, nx=nx, ny=ny, nz_per_ply=1,
        ).deformed_nodes(x_origin=x_origin)
        # Node order is k (z, slowest) -> j (y) -> i (x, fastest).
        z = nodes[:, 2].reshape(n_plies + 1, ny + 1, nx + 1)
        weight = moduli * np.diff(z, axis=0)
        mid = 0.5 * (z[1:] + z[:-1])
        centroid = np.sum(weight * mid, axis=0) / np.sum(weight, axis=0)
        return nodes[: nx + 1, 0], z, np.asarray(centroid)

    x, z, centroid = _boundaries_and_centroid(wrinkle_config)
    # The same sums on the same grid, so a flat laminate gives exactly 0.
    _, z_flat, centroid_flat = _boundaries_and_centroid(None)

    signed = centroid - centroid_flat
    offset = np.abs(signed)
    j, i = np.unravel_index(int(np.argmax(offset)), offset.shape)
    e = float(offset[j, i])
    # Each outer surface at the same section, positive in the direction
    # the load path moved (issue #452).
    direction = float(np.sign(signed[j, i]))
    top = direction * float(z[-1, j, i] - z_flat[-1, j, i])
    bottom = direction * float(z[0, j, i] - z_flat[0, j, i])
    return LoadPathEccentricity(
        e_mm=e,
        ratio=e / thickness if thickness > 0.0 else 0.0,
        thickness_mm=thickness,
        x_mm=float(x[i]),
        section_thickness_mm=float(z[-1, j, i] - z[0, j, i]),
        top_surface_offset_mm=top,
        bottom_surface_offset_mm=bottom,
    )
