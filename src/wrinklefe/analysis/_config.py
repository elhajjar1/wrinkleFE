"""The analysis configuration: ``AnalysisConfig`` and its validation.

Also ``WrinkleSpec``, the helpers that turn a material and a penetration
gate into JSON and back for ``to_dict`` / ``from_dict``, and the table of
features that need an FE solve.

Import from :mod:`wrinklefe.analysis`, not from this module.
"""

from __future__ import annotations

import json
import logging
import math
import reprlib
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np

from wrinklefe.analysis._validation import validate_config
from wrinklefe.analysis._wrinkle_spec import WrinkleSpec
from wrinklefe.core.laminate import LoadState
from wrinklefe.core.material import MaterialLibrary, OrthotropicMaterial
from wrinklefe.core.morphology import (
    CLOSED_FORM_SHAPES,
    closed_form_envelope,
    size_meaning,
)
from wrinklefe.core.penetration_gate import (
    GATE_PRESETS,
    GateParameters,
)

# One logger for the whole package: the name predates the split, and
# log filters and tests address it.
logger = logging.getLogger("wrinklefe.analysis")




# ======================================================================
# Configuration
# ======================================================================



#: Schema version stamped into :meth:`AnalysisConfig.to_dict` output and
#: verified by :meth:`AnalysisConfig.from_dict`.  Bump this whenever the
#: serialised config layout changes in a non-round-trippable way so old
#: files fail loudly rather than load into a mismatched schema.
CONFIG_VERSION = 1


def _material_to_jsonable(mat: OrthotropicMaterial | None) -> dict | None:
    """Serialise a material as a library-preset reference or inline custom.

    A material equal (field-for-field) to the like-named library preset is
    written as ``{"preset": name}`` so the file stays compact and tracks
    library updates; any other material — including one that reuses a
    library name but tweaks a property — is written as
    ``{"custom": material.to_dict()}`` so no information is lost.
    """
    if mat is None:
        return None
    try:
        preset = MaterialLibrary().get(mat.name)
    except KeyError:
        preset = None
    if preset is not None and preset.to_dict() == mat.to_dict():
        return {"preset": mat.name}
    return {"custom": mat.to_dict()}


#: Properties a custom material in a configuration must state. The others
#: (toughnesses, expansion coefficients, and so on) keep their defaults.
_REQUIRED_MATERIAL_KEYS = (
    "E1", "E2", "E3", "G12", "G13", "G23", "nu12", "nu13", "nu23",
    "Xt", "Xc", "Yt", "Yc", "Zt", "Zc", "S12", "S13", "S23",
)


def _brief(value: Any) -> str:
    """*value* for an error message, cut to a readable length."""
    shown = reprlib.Repr()
    shown.maxlevel, shown.maxstring, shown.maxother = 2, 80, 80
    return shown.repr(value)


def _material_from_jsonable(
    value: dict | None, *, field: str
) -> OrthotropicMaterial | None:
    """Inverse of :func:`_material_to_jsonable`."""
    if value is None:
        return None
    if (
        not isinstance(value, dict)
        or len(value) != 1
        or next(iter(value)) not in ("preset", "custom")
    ):
        raise ValueError(
            f"AnalysisConfig.from_dict: {field} must be null, "
            f"{{'preset': name}}, or {{'custom': {{...}}}}, got {_brief(value)}"
        )
    if "preset" in value:
        try:
            return MaterialLibrary().get(value["preset"])
        except KeyError as exc:
            raise ValueError(
                f"AnalysisConfig.from_dict: {field} references unknown "
                f"material preset {_brief(value['preset'])}"
            ) from exc
    custom = value["custom"]
    if not isinstance(custom, dict):
        raise ValueError(
            f"AnalysisConfig.from_dict: {field} 'custom' must be an object "
            f"of material properties, got {_brief(custom)}"
        )
    # The dataclass defaults are the IM7/8552 card, so a misspelt or
    # missing property would silently take that material's value ("XC" for
    # "Xc" ran a 700 MPa material at 1200 MPa).
    known = {f.name for f in fields(OrthotropicMaterial)}
    unknown = sorted(set(custom) - known)
    if unknown:
        raise ValueError(
            f"AnalysisConfig.from_dict: {field} has unknown material "
            f"propert{'y' if len(unknown) == 1 else 'ies'} {unknown}; "
            f"valid names are {sorted(known)}"
        )
    missing = [name for name in _REQUIRED_MATERIAL_KEYS if name not in custom]
    if missing:
        raise ValueError(
            f"AnalysisConfig.from_dict: {field} is missing material "
            f"propert{'y' if len(missing) == 1 else 'ies'} {missing}. A "
            "custom material must state its elastic constants and strengths."
        )
    return OrthotropicMaterial.from_dict(custom)


def _gate_to_jsonable(gate: GateParameters | None) -> dict | None:
    """Serialise a penetration gate as a registered-preset reference.

    Only the calibrated presets in
    :data:`wrinklefe.core.penetration_gate.GATE_PRESETS` are serialisable
    (the parameters are material-realization specific and are not meant to
    be hand-authored inline).  An unregistered custom gate raises so the
    lossy write surfaces loudly instead of silently dropping data.
    """
    if gate is None:
        return None
    preset = GATE_PRESETS.get(gate.name)
    if preset is not None and preset == gate:
        return {"preset": gate.name}
    raise ValueError(
        f"AnalysisConfig.to_dict: penetration_gate {gate.name!r} is not a "
        f"registered preset and inline custom gates are not serialisable; "
        f"use one of {sorted(GATE_PRESETS)} or None"
    )


def _gate_from_jsonable(value: dict | None) -> GateParameters | None:
    """Inverse of :func:`_gate_to_jsonable`."""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"preset"}:
        raise ValueError(
            "AnalysisConfig.from_dict: penetration_gate must be null or "
            f"{{'preset': name}}, got {_brief(value)}"
        )
    name = value["preset"]
    if name not in GATE_PRESETS:
        raise ValueError(
            f"AnalysisConfig.from_dict: unknown penetration_gate preset "
            f"{_brief(name)}; available {sorted(GATE_PRESETS)}"
        )
    return GATE_PRESETS[name]


#: Magnitude of the default applied strain; the sign follows ``loading``.
_DEFAULT_STRAIN_MAGNITUDE = 0.01


class _UnsetStrain(float):
    """Marks an ``applied_strain`` the caller never set.

    A plain ``-0.01`` default made ``AnalysisConfig(loading="tension")``
    solve the FE in *compression* while the analytical path reported
    tension. With this marker, ``__post_init__`` can tell "never set"
    from an explicit ``-0.01`` and resolve the default from ``loading``
    (``-0.01`` compression, ``+0.01`` tension). After resolution the
    attribute is a plain ``float``.
    """


@dataclass
class AnalysisConfig:
    """Configuration for a wrinkle analysis run.

    Collects all user-specified parameters in a single object that
    can be serialised, compared, and passed to :class:`WrinkleAnalysis`.

    Parameters
    ----------
    amplitude : float
        Wrinkle half-amplitude *A* [mm]: the peak displacement of the
        wrinkled mid-surface from the flat (unwrinkled) reference plane,
        so ``z(x) = A * cos(2*pi*(x - x0) / lambda)`` (modulated by the
        envelope) and the peak-to-trough height is ``2A``. For a
        measured wrinkle, ``A = (z_max - z_min) / 2``. Units: mm.
        Default 0.366 (two ply thicknesses).

        For a single bump at one face (morphology ``'rod'``, ``'dent'`` or
        ``'hump'``) there is no trough: *A* is the full height of the
        bump.

        Effect on knockdown: A enters the maximum fibre misalignment
        angle through the closed-form ``theta_max = arctan(2*pi*A /
        lambda)`` used in ``_compute_analytical``, so for small A/lambda
        the peak fibre angle scales nearly linearly with A and amplifies
        the Budiansky-Fleck compressive knockdown.
    wavelength : float
        Spatial period of the cosine carrier *lambda* [mm]: the
        crest-to-crest distance of the underlying
        ``cos(2*pi*(x - x0) / lambda)`` carrier along the longitudinal
        x-direction.  The wavenumber is ``k = 2*pi/lambda`` (1/mm).
        Default 16.0.  Must be > 0.  For ``'rod'``, ``'dent'`` and
        ``'hump'`` it is twice the length of the bump; for ``'strip'`` it
        is the length of the bump.
    width : float
        Longitudinal envelope decay length *w* [mm] about the wrinkle
        centre ``x0``.  Exact meaning is profile-dependent: Gaussian
        1/e length scale in ``exp(-(x - x0)**2 / w**2)``, tapered
        flat-top extent (``|x - x0| < w/2``), or triangular half-base
        (``|x - x0| < w``).  It does not limit the wrinkle across the
        specimen width (y): *transverse_mode* does that, or an
        *amplitude_profile* along y, whose decay length falls back to
        *width*.  Default 12.0.  Must be > 0.  Not used for
        ``'rod'``, ``'dent'``, ``'hump'`` and ``'strip'``, whose envelope
        follows from *wavelength* (:attr:`envelope_width`).
    morphology : str
        Morphology name. The first three below are *dual-wrinkle* modes
        distinguished by phase, the next three are *single-wrinkle* modes
        distinguished by their through-thickness amplitude profile, and
        the last four have a closed-form knockdown only
        (``analytical_only=True``), because no mesh geometry has their
        shape:

        - ``'stack'`` (default) — two aligned wrinkles, φ = 0. Linear
          through-thickness decay from the interface plies to zero at
          the outer surfaces. M_f = 1.0 (dual-wrinkle baseline).
        - ``'convex'`` — two wrinkles, φ = +π/2 (interface bulges
          outward). Same through-thickness decay. M_f < 1, least
          damaging in compression.
        - ``'concave'`` — two wrinkles, φ = −π/2 (interface pinches
          inward). Same through-thickness decay. M_f > 1, most
          damaging in compression.
        - ``'uniform'`` — *one* wrinkle, full amplitude on every ply
          (no through-thickness decay). M_f = 1.0 because there is no
          pairwise interaction, but the deformed mesh and per-ply
          fibre-angle field differ from ``'stack'``: every ply
          (including the outer surfaces) carries the full profile.
        - ``'graded'`` — one wrinkle, linear decay from mid-ply to the
          surfaces with the ``decay_floor`` knob (0 = full decay to
          zero, 1 = the shape of ``'uniform'``, but not its compression
          knockdown).
        - ``'tool_flat'`` — one wrinkle, full amplitude in the core and
          a linear ramp over ``surface_transition_plies`` plies to an
          exactly flat face on ``surface_pocket_side`` (cured against
          the tool).
        - ``'rod'`` — a wrinkle over a rod on the tool, with a resin
          pocket at that face (``wrinkled_face``). Largest at that face,
          fading to ``decay_floor`` times the height at the other.
        - ``'dent'`` — a dent in ``wrinkled_face``; the section is
          thinner by its depth.
        - ``'hump'`` — a hump on ``wrinkled_face``; the section is
          thicker by its height.
        - ``'strip'`` — plies lifted by a strip inside the laminate,
          with ``strip_plies_above`` plies between it and
          ``wrinkled_face``. Largest at the strip, ``decay_floor`` of it
          at the face, none below the strip. Tension only.

        In compression, ``'rod'``, ``'dent'``, ``'hump'`` and
        ``'uniform'`` move the laminate's load path, so their knockdown is
        the lower of the kink-band value and the eccentric-column bending
        bound (:mod:`wrinklefe.core.eccentricity`).

        Pick by what the outer surfaces do. Use ``'graded'`` (or a
        dual-wrinkle mode) when both stay flat, as over an embedded
        wrinkle, and ``'uniform'`` when both are wavy. When one is flat
        and the other follows the wrinkle, use ``'dent'``, ``'hump'`` or
        ``'rod'`` for the closed form, and ``'tool_flat'``, with
        ``surface_pocket_side`` set to the tool face, for the
        finite-element model. A trough modelled as ``'graded'`` gets no
        bending-dominated warning: ``'graded'`` keeps both surfaces flat,
        and the load-path eccentricity measures the modelled geometry
        (issue #461).
    phase : float or None
        Explicit dual-wrinkle phase offset phi [radians] between the two
        wrinkle centrelines.  When ``None`` (default), the phase is
        derived from ``morphology`` via :data:`MORPHOLOGY_PHASES`
        (stack=0, convex=+pi/2, concave=-pi/2).  When set to a float, it
        overrides the named-morphology phase, allowing arbitrary
        dual-wrinkle phase offsets to be analysed or swept (e.g.
        between 0 and pi).  Ignored for single-wrinkle morphologies
        (``'uniform'``, ``'graded'``).  Must be finite when set.
    decay_floor : float
        Graded morphology, with other meanings for ``rod`` and ``strip``
        below (dimensionless, in ``[0, 1]``): minimum
        fraction of the wrinkle amplitude retained at the laminate outer
        surfaces.  ``0.0`` (default) means full decay to zero amplitude
        at the surfaces (pure graded); ``1.0`` means no decay
        (the shape of ``uniform``, but not its compression knockdown,
        which *graded* averages over the wrinkle: use ``uniform`` for a
        wave through the whole thickness).  Values outside ``[0, 1]`` are
        rejected by ``__post_init__``.  In the closed-form tension model
        the zero is at the laminate surface, so with a floor of 0 an
        outer ply, evaluated at its centre, keeps ``1 / n`` of a
        mid-plane wrinkle (issue #567).  ``rod`` reads it as the fraction
        of the height left at the far face and ``strip`` as the fraction
        at ``wrinkled_face``; it must be 0 for ``dent`` and ``hump``,
        whose far face is flat.
    wrinkle_z_position : float
        Through-thickness position of the (single-wrinkle) decay centre,
        expressed as a fraction of the laminate thickness *T*.  ``0.0``
        places the wrinkle at the bottom surface, ``0.5`` (default) at
        the midplane (legacy behaviour), and ``1.0`` at the top surface.
        Used by the graded morphology path to shift the Gaussian through-
        thickness decay centre off the midplane and to bias the linear
        per-ply tension grading; mirrors the Above / Middle / Below
        wrinkle locations of Li et al. (2025) Dataset F.

        **Also consulted by the penetration gate, on every morphology.**
        When ``penetration_gate`` is set, this value drives the gate's
        position factor ``P(z) = (2 min(z, 1-z))**position_q`` regardless
        of morphology — with ``GATE_LI2025_VACBAG`` (``position_q=5.26``)
        that is a steep dependence, and moving off the midplane makes the
        prediction *less* conservative.  It is ignored only for the
        ``stack``, ``convex``, ``concave`` and ``uniform`` morphologies
        **when no gate is set**, their through-thickness behaviour being
        fixed by the morphology itself or by the ``interface_1`` /
        ``interface_2`` indices.
        Must be a finite float in ``[0.0, 1.0]``.  ``rod``, ``dent``,
        ``hump`` and ``strip`` refuse a value other than the default:
        ``wrinkled_face`` places them.
    wrinkled_face : {"top", "bottom"}
        ``rod``, ``dent``, ``hump`` and ``strip`` only: the face with the
        bump, or the face the plies above a strip are counted from.
        Default ``"top"``, the last ply of ``angles``.  It matters for an
        unsymmetric layup only.  The other morphologies refuse
        ``"bottom"``: ``surface_pocket_side`` names the flat face of
        ``tool_flat``, and ``wrinkle_z_position`` places ``graded``.
    strip_plies_above : int or None
        ``strip`` only, and required for it: the number of plies between
        the strip and ``wrinkled_face``, from 1 to one less than the
        number of plies.  For strips at several depths, run each and take
        the lowest knockdown.
    amplitude_profile : {"constant", "gaussian", "linear"}
        Spatially varying in-plane amplitude modulation applied on top
        of the wrinkle's own longitudinal envelope (see
        :class:`~wrinklefe.core.morphology.WrinkleConfiguration`).
        ``"constant"`` (default) preserves the legacy behaviour --
        the wrinkle amplitude *A* is used uniformly across the in-plane
        domain.  ``"gaussian"`` multiplies *A* by ``exp(-(s/d)**2)`` and
        ``"linear"`` by ``max(0, 1 - |s|/d)`` (clipped), where *s* is
        the in-plane coordinate (relative to the wrinkle centre) along
        ``amplitude_profile_axis`` and *d* is
        ``amplitude_profile_decay_length``.  It shapes the finite-element
        mesh.  The closed-form knockdowns use the full *A*: the taper
        leaves the crest of the wrinkle, where the load-path eccentricity
        is largest, at *A*.  Only the crests of a ``wrinkles`` list that
        a ``phase_offset`` moves off the centre are lowered.
    amplitude_profile_decay_length : float or None
        Length scale *d* (mm) controlling the Gaussian sigma or the
        linear-decay extent.  ``None`` (default) falls back to the
        wrinkle profile's own ``width``, so the amplitude tapers on the
        same length scale as the envelope.  Must be positive when
        provided.  Ignored when ``amplitude_profile == "constant"``.
    amplitude_profile_axis : {"x", "y"}
        In-plane axis along which the amplitude modulation runs.
        Default ``"x"``.  Pick ``"y"`` (transverse axis, with the peak
        in the middle of the width) for an
        independent in-plane tapering of *A* that does not stack with
        the existing longitudinal envelope on *x*.
    transverse_mode : {"uniform", "gaussian_decay", "sinusoidal_y", "elliptical"}
        Through-width (transverse *y*) wrinkle-surface envelope (#300).
        Default ``"uniform"`` builds the bare x-only wrinkle exactly as
        before (bit-identical). The non-uniform modes wrap the profile in
        a :class:`~wrinklefe.core.wrinkle.WrinkleSurface3D` so the
        amplitude varies across the specimen width: ``"gaussian_decay"``
        decays it toward the edges, ``"sinusoidal_y"`` ripples it across
        the width, and ``"elliptical"`` confines it to a mid-width patch.
        FE-only — a non-uniform mode requires ``analytical_only=False`` and
        is not combinable with ``wrinkles`` (multi-wrinkle) or
        ``enable_czm`` (both rejected at construction).
    transverse_span : float or None
        Specimen width ``span_y`` (mm) seen by the transverse envelope.
        ``None`` (default) tracks ``domain_width`` so the envelope always
        spans the meshed y-extent. Must be > 0 when set. Ignored when
        ``transverse_mode == "uniform"``.
    transverse_width : float or None
        Transverse localization half-width ``width_y`` (mm): the Gaussian
        1/e length for ``"gaussian_decay"`` and the ellipse half-width for
        ``"elliptical"`` (ignored by ``"uniform"``/``"sinusoidal_y"``).
        ``None`` (default) resolves to ``span_y / 4`` — a localized
        mid-width patch. Must be > 0 when set.
    loading : str
        Loading mode: ``'compression'`` or ``'tension'``.
        Default is ``'compression'``.
    material : OrthotropicMaterial or None
        Composite material.  ``None`` uses the default IM7/8552.
    angles : list[float] or None
        Ply angles in degrees.  ``None`` uses a quasi-isotropic
        ``[0/45/-45/90]_3s`` layup (24 plies).
    interface_1 : int or None
        Ply interface for the first wrinkle.  ``None`` (default) auto-
        derives an interior interface from the resolved layup so small
        laminates (< 13 plies) work out of the box: ``interface_1 =
        max(0, n_plies // 2 - 1)``.  For the default 24-ply layup this
        resolves to ``11`` (backwards-compatible).
    interface_2 : int or None
        Ply interface for the second wrinkle.  ``None`` (default) auto-
        derives ``interface_2 = min(n_plies - 1, n_plies // 2)``.  For
        the default 24-ply layup this resolves to ``12``
        (backwards-compatible).
    nx : int
        Mesh divisions in x.  Default 36, twelve per wavelength in the
        default domain.  Bending of the wrinkled plies needs them: at the
        former default of 12 the strength retention of a graded wrinkle
        in a unidirectional laminate read 0.67, against 0.52 converged.
    ny : int
        Mesh divisions in y.  Default 4: little varies across the width
        unless ``transverse_mode`` or a ``y`` amplitude profile makes it,
        which needs more.
    nz_per_ply : int
        Mesh divisions per ply in z.  Default 1.
    domain_length : float
        Model length in x [mm].  Default ``3 * wavelength``.  It is the
        length of the FE mesh and the gauge length of the closed-form
        modulus knockdown, which tends to 1 as the model grows around
        one wrinkle.  It no longer sets the closed-form strength of a
        single wrinkle: the ``graded`` average and the load-path
        eccentricity are measured on a window of three wavelengths about
        the wrinkle, whatever this length (issue #564).  A multi-wrinkle
        layout (``wrinkles``) is still measured between the ends of the
        model for its eccentricity.
    domain_width : float
        Domain width in y [mm].  Default 20.0.
    applied_strain : float
        Applied nominal strain for displacement-controlled loading.
        Default: 1 % in the direction ``loading`` names — ``-0.01`` for
        compression, ``+0.01`` for tension. An explicit value must agree
        in sign with ``loading`` (zero is allowed, e.g. thermal-only);
        a contradiction raises ``ValueError``, because the FE solves in
        the direction of the strain while the analytical path follows
        ``loading``. Not checked when ``load_state`` is set (the legacy
        pair is then ignored).
    delta_T : float
        Uniform temperature change **from the stress-free (cure)
        state**, in deg C.  Default ``0.0`` (no thermal load).

        **Sign convention** — ``delta_T`` is *T_service - T_stress_free*,
        so a cure cool-down is **negative**: a 177 deg C cure taken to a
        22 deg C service temperature is ``delta_T = -155``.  A positive
        value means the laminate is *hotter* than its stress-free state.
        Getting this sign backwards flips the residual matrix stress from
        tension to compression, so state it explicitly whenever the value
        is reported.

        Both solution paths honour the temperature (issue #273).  The
        CLT / analytical path adds the thermal resultants to the ABD
        solve and recovers ply stresses from the mechanical strain
        (Stage 1); the FE path assembles the element thermal
        initial-strain load vector ``int B^T C eps_th dV`` and subtracts
        the thermal strain during stress recovery (Stage 2), so the
        reported FE stresses, failure indices and retention factors are
        residual-stress inclusive.  The retention baseline is solved at
        the same ``delta_T``, so the retention factor compares like with
        like; the measured-modulus solve deliberately runs at
        ``delta_T = 0`` because a thermal offset in the reaction force
        would corrupt a stiffness measurement.  Must be finite with
        ``|delta_T| <= 1000``.

        **``applied_strain`` is applied to the cooled, free laminate**
        (issue #505): the coupon cools with its ends free, then the
        strain is applied.  The FE therefore displaces the loaded end by
        ``applied_strain`` on top of the flat laminate's free thermal
        strain, and a flat laminate's FE ply stresses match lamination
        theory with the temperature set.  The linear, progressive-damage
        and cohesive-zone paths all start from that state.  The wrinkled
        coupon is given the same end displacement as its flat baseline;
        its own free contraction differs only through the fibre angle
        over the wrinkle.  Under a general ``load_state`` the load is a
        force, so the laminate contracts freely there as well.
    load_state : LoadState or None
        General CLT load state (issue #275).  ``None`` (default) keeps
        the legacy ``loading`` / ``applied_strain`` pair as the entire
        load vocabulary and leaves every result bit-identical.

        When set, its resultants define the FE mechanical load directly,
        so biaxial (``Ny``) and in-plane-shear (``Nxy``) states become
        reachable — the states whose transverse and shear components
        drive the matrix failure modes, and which a uniaxial-only surface
        cannot express.  ``applied_strain`` then no longer sets the FE
        boundary conditions; it still drives the separate uniaxial probe
        that measures modulus retention, which is a stiffness property
        and deliberately load-state-independent.

        **Membrane components only.**  ``Mx``/``My``/``Mxy`` are
        rejected: a wrinkled laminate under a moment has not been checked
        against anything.  ``Qx``/``Qy`` have no
        mapping at all.  ``delta_T`` must be zero on the load state — set
        the temperature on :attr:`delta_T` instead, so one quantity has
        one owner.

        Strength under a combined state is reported as a **proportional
        load factor** (:attr:`AnalysisResults.load_state_factor`): the scalar
        the whole state is multiplied by to reach first failure.  That
        reduces to the usual definition for a uniaxial state.
    solver : str
        Linear solver: ``'direct'`` or ``'iterative'``.  Default ``'direct'``.
    iterative_rtol : float
        Relative-residual convergence tolerance for the iterative
        solver.  Default ``1e-10``.  Must be > 0.  Ignored on the direct
        path.
    iterative_maxiter : int
        Maximum iterations for the iterative solver.  Default
        ``10000``.  Must be >= 1.  Ignored on the direct path.
    ilu_drop_tol : float
        Drop tolerance for the ILU preconditioner (``scipy`` ``spilu``);
        the main preconditioner quality/memory knob.  Default ``1e-4``.
        Must be >= 0.  Ignored unless ``preconditioner='ilu'``.
    ilu_fill_factor : float or None
        Upper bound on the ILU fill (``spilu``'s ``fill_factor``).
        ``None`` (default) leaves SciPy's own default in place and is
        only forwarded when set.  Must be >= 1 when given.  Ignored
        unless ``preconditioner='ilu'``.
    preconditioner : str
        Preconditioner for the iterative solver: ``'ilu'`` (default,
        incomplete-LU), ``'jacobi'`` (diagonal — much lower memory for
        very large meshes), or ``'none'`` (unpreconditioned CG).  Ignored
        on the direct path.
    verbose : bool
        Print progress information.  Default ``False``.
    through_thickness_decay_scale : float or None
        Optional override (mm) for the through-thickness Gaussian
        standard deviation used by the graded morphology's profile-
        proportional KD path and the tension graded-averaging block.
        ``None`` (default) triggers the auto formula
        ``max(wavelength / 2, amplitude)``.  Must be > 0 when set.
    kink_band_quadratic_coeff : float
        Argon-Fleck quadratic coefficient ``c_AF`` (dimensionless) in
        the extended Budiansky-Fleck closed form
        ``KD = 1 / (1 + r + c_AF * r**2)`` with
        ``r = theta_eff / gamma_Y_eff``.  Default ``0.0`` recovers the
        legacy linear BF response.  Must be >= 0.
    """

    # Wrinkle geometry
    amplitude: float = 0.366
    wavelength: float = 16.0
    width: float = 12.0

    # Morphology
    morphology: str = "stack"
    # Explicit dual-wrinkle phase offset phi [rad]. None → derive from
    # `morphology` (stack=0, convex=+pi/2, concave=-pi/2). A float
    # overrides the named-morphology phase so arbitrary phases can be
    # analysed/swept. Ignored for single-wrinkle modes (uniform/graded).
    phase: float | None = None
    # graded: min amplitude fraction at the surfaces; rod: fraction at the
    # far face; strip: fraction at the wrinkled face (0–1)
    decay_floor: float = 0.0
    # Single-wrinkle through-thickness position as a fraction of the laminate
    # thickness (0 = bottom surface, 0.5 = midplane, 1 = top surface). Only
    # consulted by the graded morphology path; ignored for stack/convex/
    # concave/uniform.
    wrinkle_z_position: float = 0.5
    # Closed-form shapes only (rod, strip, dent, hump): the face the bump
    # is on, or the face the plies above a strip are counted from.
    wrinkled_face: str = "top"
    # ``strip`` only: number of plies between the strip and that face.
    strip_plies_above: int | None = None

    # Spatially varying in-plane amplitude profile (#178 follow-up). Defaults
    # mirror WrinkleConfiguration so the legacy "constant" behaviour is
    # preserved when callers leave them unset.
    amplitude_profile: str = "constant"
    amplitude_profile_decay_length: float | None = None
    amplitude_profile_axis: str = "x"

    # Through-width (transverse / y-direction) wrinkle surface (#300).
    # Selects a WrinkleSurface3D transverse envelope f(y) so the wrinkle
    # amplitude can vary across the specimen width instead of being uniform
    # across it (the default). ``"uniform"`` builds the bare, x-only
    # GaussianSinusoidal exactly as before (bit-identical), so the default
    # path is untouched. The non-uniform modes decay the amplitude toward
    # the edges (``"gaussian_decay"``), ripple it across the width
    # (``"sinusoidal_y"``), or confine it to a mid-width elliptical patch
    # (``"elliptical"``) — matching real, localized manufacturing wrinkles.
    # FE-only: the transverse variation only manifests in the mesh, so a
    # non-uniform mode requires the FE path (analytical_only=False) and is
    # not yet combinable with multi-wrinkle (``wrinkles``) or ``enable_czm``
    # (rejected at validation; see __post_init__). CLI/app exposure is a
    # deliberate follow-up.
    transverse_mode: str = "uniform"
    # Total specimen width span_y (mm) seen by the transverse envelope.
    # ``None`` (default) tracks the mesh width ``domain_width`` so the
    # envelope always spans the meshed y-extent. Must be > 0 when set.
    transverse_span: float | None = None
    # Transverse localization half-width width_y (mm): the Gaussian 1/e
    # length scale for ``"gaussian_decay"`` and the ellipse half-width for
    # ``"elliptical"`` (ignored by ``"uniform"`` / ``"sinusoidal_y"``).
    # ``None`` (default) resolves to ``span_y / 4`` — a localized mid-width
    # patch whose amplitude has fallen to exp(-4) ≈ 0.018 of the crest at the
    # edges (gaussian_decay) or that occupies the central half of the width
    # (elliptical). Must be > 0 when set.
    transverse_width: float | None = None

    # Loading
    loading: str = "compression"

    # Material & laminate
    material: OrthotropicMaterial | None = None
    angles: list[float] | None = None

    # Ply thickness
    ply_thickness: float = 0.183  # mm (1 ply thickness for CYCOM X850/T800)

    # Wrinkle placement. ``None`` triggers auto-derivation in
    # ``__post_init__`` from ``len(angles)`` so small laminates work out
    # of the box (issues #154/#156). For the default 24-ply layup the
    # auto-derived pair is (11, 12), preserving backwards compatibility.
    interface_1: int | None = None
    interface_2: int | None = None

    # Multi-wrinkle override. When non-empty, this overrides the named
    # single/dual-wrinkle dispatch in WrinkleAnalysis.run, allowing
    # arbitrary N-wrinkle configurations (Li et al. 2025 Dataset F).
    # Each spec contributes one WrinklePlacement. ``graded`` centres each on
    # its own ply interface; under ``uniform`` each is a wave through the
    # whole thickness. Not combinable with ``tool_flat``.
    wrinkles: list[WrinkleSpec] | None = None

    # Mesh
    nx: int = 36
    ny: int = 4
    nz_per_ply: int = 1
    domain_length: float = 0.0  # 0 → auto = 3 * wavelength
    domain_width: float = 20.0

    # Loading parameters (an unset strain follows ``loading``)
    applied_strain: float = _UnsetStrain(-_DEFAULT_STRAIN_MAGNITUDE)

    # Thermal / cure-residual loading (issue #273).
    #
    # ``delta_T`` is the uniform temperature change FROM the stress-free
    # (cure) state, in deg C: ``T_service - T_stress_free``.  Cool-down
    # from cure is therefore NEGATIVE — a 177 C cure taken to 22 C is
    # ``delta_T = -155``.  Default 0.0 leaves every result bit-identical.
    #
    # Consumed by both paths since #273 Stage 2: the CLT path through
    # ``Laminate.thermal_resultants`` -> ``midplane_strains`` -> ply
    # stress recovery, and the FE path through the element thermal
    # initial-strain load vector ``int B^T C eps_th dV``.
    delta_T: float = 0.0

    # General load state (issue #275).  ``None`` (default) keeps the
    # legacy ``loading`` / ``applied_strain`` pair as the whole load
    # vocabulary and leaves every result bit-identical.  When set, the
    # CLT resultants it carries define the FE mechanical load directly
    # (via ``BoundaryHandler.load_state_to_bcs``), which is the only way
    # to reach biaxial and in-plane-shear states — exactly the ones whose
    # transverse/shear components drive the matrix failure modes.
    #
    # Membrane components only for now: ``Mx``/``My`` are rejected
    # because the BC mapping cannot superpose a prescribed-displacement
    # curvature with membrane tractions, and ``Qx``/``Qy`` have no
    # mapping at all.  ``delta_T`` stays on this config rather than on
    # the load state, so temperature has exactly one owner.
    load_state: LoadState | None = None

    # Solver
    solver: str = "direct"

    # Iterative-solver controls (issue #265). Only consulted on the
    # ``solver="iterative"`` path; inert (but validated) for the direct
    # solver. Defaults reproduce the previously hardcoded values in
    # ``StaticSolver._solve_iterative`` bit-for-bit, so the default
    # iterative solve is unchanged.
    #
    # ``iterative_rtol``   — relative-residual convergence tolerance.
    # ``iterative_maxiter``— iteration cap.
    # ``ilu_drop_tol``     — ILU drop tolerance (the main preconditioner
    #                        quality/memory knob; larger = sparser/cheaper
    #                        factor, weaker preconditioner).
    # ``ilu_fill_factor``  — ILU fill upper bound; ``None`` leaves SciPy's
    #                        ``spilu`` default (only forwarded when set).
    # ``preconditioner``   — ``"ilu"`` (default), ``"jacobi"`` (diagonal,
    #                        low memory for huge meshes), or ``"none"``.
    iterative_rtol: float = 1e-10
    iterative_maxiter: int = 10000
    ilu_drop_tol: float = 1e-4
    ilu_fill_factor: float | None = None
    preconditioner: str = "ilu"

    # Analytical-only mode (skip FE assembly)
    analytical_only: bool = False

    # Verbosity
    verbose: bool = False

    # Through-thickness Gaussian decay scale [mm] used by the graded
    # morphology's profile-proportional KD path.  ``None`` (default)
    # triggers the auto formula ``max(wavelength / 2, amplitude)`` so the
    # decay scale tracks the wrinkle's longitudinal extent rather than
    # its (much smaller) amplitude.  Provide an explicit positive float
    # to pin the decay scale (e.g. to reproduce the pre-PR amplitude-
    # based behaviour for regression testing).  Must be > 0 when set.
    through_thickness_decay_scale: float | None = None

    # Argon-Fleck quadratic coefficient ``c_AF`` (dimensionless) for the
    # extended Budiansky-Fleck closed form ``KD = 1/(1 + r + c_AF*r^2)``
    # where ``r = theta_eff / gamma_Y_eff``.  Default 0.0 recovers the
    # legacy linear BF response; positive values are required to match
    # the high-angle response of thick UD wrinkled coupons (Li 2024 /
    # Li 2025 high-amplitude cases) where the linear form systematically
    # over-predicts strength.  Must be >= 0.
    kink_band_quadratic_coeff: float = 0.0

    # ------------------------------------------------------------------
    # Two-parameter (theta, D/T) penetration-gate knockdown (item D.3).
    # ------------------------------------------------------------------
    # When set, the analytical knockdown is computed from the
    # penetration-gate model instead of the Budiansky-Fleck kink-band
    # path: KD = 1 - (1 - KD_angle(theta)) * min(1, (D/T / dt0)**p), which
    # reproduces both the angle and the through-thickness penetration
    # dependence the Li UD grids expose (E MAE 2.8 %, F MAE 6.0 % vs the
    # angle-only/FE models' ~20-30 %).  On a 'uniform' wave in compression
    # the eccentric bending bound still applies and the lower of the two is
    # reported.  Material-realization specific —
    # use ``wrinklefe.core.penetration_gate.GATE_LI2024_MOULDED`` /
    # ``GATE_LI2025_VACBAG`` or calibrate your own.  UD-scoped: do NOT set
    # for multidirectional/blocked laminates.
    penetration_gate: GateParameters | None = None

    # ------------------------------------------------------------------
    # Manufacturing process (issue #445).
    # ------------------------------------------------------------------
    # How the laminate was made: one of the
    # ``wrinklefe.core.process.ManufacturingProcess`` values
    # ("prepreg_autoclave", "prepreg_press", "prepreg_vacuum_bag", "rtm",
    # "infusion", "wet_layup", "other", "unspecified"). Reporting only:
    # a process outside the validated scope (wet lay-up today) sets
    # ``AnalysisResults.process_out_of_scope`` and attaches a warning;
    # no knockdown changes. Also checked against a penetration-gate
    # preset's fitted process. Stored as the plain string value.
    manufacturing_process: str = "unspecified"

    # ------------------------------------------------------------------
    # Resin-pocket material zone (Li et al. 2024/2025 UD glass datasets).
    # ------------------------------------------------------------------
    # When ``enable_resin_pocket`` is True, the FE path tags the hex
    # elements inside the cosine resin lens at the wrinkle crest and
    # assigns them an isotropic epoxy material (``resin_pocket_material``,
    # default the built-in ``EPOXY_S6C10`` card) instead of the host ply's
    # fibre-direction material, with the fibre-misalignment angle zeroed.
    # This captures the soft, fibre-free inclusion the machined cosine
    # insert leaves at the crest — a real compressive-knockdown mechanism
    # the homogenised-ply mesh otherwise misses.  No effect on the
    # analytical path or when ``analytical_only=True``.
    enable_resin_pocket: bool = False
    resin_pocket_material: OrthotropicMaterial | None = None
    # Graded transition (default): the pocket modulus blends smoothly from
    # neat resin at the lens centre to the host fibre material at the
    # boundary, and the fibre-misalignment angle is scaled by (1 - weight),
    # so the wrinkle defect is counted once.  A binary fibre/resin jump
    # (``False``) over-weakens via a spurious stress concentration that
    # double-counts the misaligned-fibre crest knockdown.
    resin_pocket_graded: bool = True
    # Crest half-height of the lens as a multiple of the wrinkle
    # half-amplitude A (mm at center, tapering to 0 at the longitudinal
    # edges).  Must be > 0 when the pocket is enabled.
    resin_pocket_height_scale: float = 1.0
    # Longitudinal half-extent of the lens as a multiple of wavelength/2
    # (the cosine insert support).  Must be > 0 when enabled.
    resin_pocket_length_scale: float = 1.0

    # ------------------------------------------------------------------
    # Surface resin pockets (tool-flat outer surface; issue #361).
    # ------------------------------------------------------------------
    # Parts cured against rigid tooling / a caul sheet have perfectly flat
    # outer surfaces: the fibre undulation is confined to the interior and
    # the wrinkle troughs fill with neat resin just under the flat surface.
    # When ``enable_surface_resin_pockets`` is True the FE path tags, in the
    # chosen outer band(s), the transition element that stretches to span
    # the gap between the flat surface and the outermost undulating ply, and
    # blends in the isotropic resin card by the excess-stretch fraction
    # (fibre-free, misalignment angle suppressed).  This is the *complement*
    # of the crest lens (surface-bonded, trough-following) and reuses
    # ``resin_pocket_material`` / ``resin_pocket_graded`` for the material
    # and blend behaviour.  FE-only effect (``modulus_retention_global`` and
    # FPF in the resin zone); no analytical-path change.  Requires a
    # tool-flat morphology whose decay reaches 0 at the chosen surface
    # (``stack``/``convex``/``concave`` or ``graded`` with
    # ``decay_floor == 0``); ``uniform`` and ``graded`` with a floor leave
    # wavy surfaces and are rejected.
    enable_surface_resin_pockets: bool = False
    # Which tool-flat surface(s) to tag: "top" (+z), "bottom" (-z), "both".
    # For the ``tool_flat`` morphology this doubles as ``tool_side`` — the
    # surface(s) pinned exactly flat by the tooling.
    surface_pocket_side: str = "top"
    # Absolute gap (mm) below which an element is treated as flat, so
    # numerically-flat regions do not produce resin "dust".  ``None`` uses
    # the ply-thickness-scaled default (0.01 * ply_thickness).
    surface_pocket_min_gap: float | None = None
    # ``tool_flat`` morphology only: number of plies over which the wrinkle
    # amplitude ramps linearly from the full-amplitude core to zero at the
    # pinned surface.  A short transition concentrates the full-amplitude
    # trough mismatch into a thin surface band (significant pockets), but the
    # crest-side transition elements compress by ``amplitude /
    # surface_transition_plies`` — so the amplitude is bounded (see
    # ``_validate``): ``A <= 0.8 * surface_transition_plies * ply_thickness /
    # nz_per_ply``.  With only the bottom face pinned the ramp squeezes the
    # trough lobe instead of the crest, so ``A`` there becomes the trough
    # depth ``tau * A`` (issue #469).  Must be >= 1.  Default 2.
    surface_transition_plies: int = 2
    # ``tool_flat`` morphology with one pinned face only: the fraction of the
    # amplitude left at the free (unpinned) face.  ``1.0`` (default) keeps
    # the full-amplitude core.  Below 1 the core decays linearly from full
    # amplitude at the end of the transition to this fraction at the free
    # face: waviness sharpest next to the flat face and a gentler bump on
    # the other, as in a wrinkle formed over a rod against the tool (issue
    # #469).  FE geometry only: the analytical path reads the peak angle.
    # In [0, 1].
    tool_flat_free_face_fraction: float = 1.0

    # ------------------------------------------------------------------
    # Compaction-driven fibre-volume-fraction gradient (issue #379).
    # ------------------------------------------------------------------
    # A wrinkle constrained by rigid tooling does not keep a constant ply
    # thickness: resin is squeezed out of the compacted regions and pools
    # where the geometry opens up.  When ``enable_vf_gradient`` is True the
    # FE path derives a per-element local fibre volume fraction from the
    # deformed element height (``Vf_local = vf_nominal * h0 / h``, fibre
    # content conserved) and installs per-element materials obtained by
    # scaling the preset card with the micromechanics ``Vf`` ratio
    # (:mod:`~wrinklefe.core.compaction`): stiffnesses and CTEs move,
    # Poisson ratios and ALL strengths stay at the preset values (the
    # mixing rules do not predict strengths — documented limitation).
    #
    # Opt-in and FE-only.  v1 requires ``morphology="tool_flat"``, whose
    # flat outer envelope makes the per-column thickness (and therefore the
    # resin mass) conserved by construction; ``surface_pocket_side="both"``
    # is the two-caul-plate case.  When enabled, the gradient SUPERSEDES the
    # binary surface-pocket tagging (it is the continuous generalization of
    # it — the resin-rich trough is the low-Vf end of the same field), while
    # the machined crest resin lens (``enable_resin_pocket``) composes
    # unchanged.
    enable_vf_gradient: bool = False
    # Fibre volume fraction the preset material card represents (the ratio
    # anchor).  ``None`` resolves from
    # :data:`~wrinklefe.core.compaction.CONSTITUENT_DEFAULTS` for the
    # documented library systems; supply it for any other card.
    vf_nominal: float | None = None
    # Constituent presets used for the ``Vf`` ratio.  ``None`` resolves from
    # ``CONSTITUENT_DEFAULTS``; explicit values always win.  ``vf_fiber`` is
    # a :data:`~wrinklefe.core.micromechanics.FIBER_PRESETS` key,
    # ``vf_matrix`` a ``MATRIX_PRESETS`` key or an isotropic material-library
    # card name.
    vf_fiber: str | None = None
    vf_matrix: str | None = None
    # Upper clamp on the local fibre volume fraction (default 0.75, just
    # under square packing).  Elements compacted past it saturate, which is
    # counted and warned once: the rule carries no lateral resin flow.
    vf_max: float = 0.75

    # ------------------------------------------------------------------
    # Progressive-damage FE path (load-stepping ply-discount to ultimate
    # load).  When ``enable_progressive_damage`` is True the FE solve runs
    # the :class:`~wrinklefe.solver.progressive_damage.ProgressiveDamageSolver`
    # on the wrinkled mesh and a pristine baseline, populating
    # ``progressive_strength_MPa`` and ``progressive_knockdown`` on the
    # result.  This is the only FE path that follows damage past
    # first-ply failure to an ultimate load.  No effect on
    # ``analytical_only`` runs; not combinable with ``enable_czm``.
    enable_progressive_damage: bool = False
    progressive_n_increments: int = 15
    progressive_residual_factor: float = 0.1
    # Target nominal strain magnitude for the load-stepping ramp.  ``None``
    # auto-sizes it to 1.8x the fibre failure strain in the direction of
    # loading (Xt / E1 in tension, Xc / E1 in compression) so the ramp
    # brackets the peak load.  Must be > 0 when set.
    progressive_max_strain: float | None = None

    # ------------------------------------------------------------------
    # Cohesive zone modelling (delamination prediction).
    # ------------------------------------------------------------------
    # v1: bilinear intrinsic CZM with Benzeggagh-Kenane mode-mixity.
    # Off by default; when ``enable_czm=True`` the FE solve switches
    # from :class:`StaticSolver` (linear) to
    # :class:`NewtonRaphsonSolver` and inserts zero-thickness cohesive
    # elements at the requested ply interfaces.  None of the other
    # czm_* fields have any effect when ``enable_czm=False``.
    enable_czm: bool = False
    # Which ply interfaces to insert cohesive elements at:
    #   * ``"all"`` — every interior ply interface,
    #   * ``"near_crest"`` — for a scalar (named-morphology) config, the
    #     single interface whose z-coordinate is closest to the wrinkle
    #     peak; for a multi-wrinkle config (``wrinkles`` set), the
    #     interface nearest *each* wrinkle, deduplicated — wrinkles
    #     sharing an interface index get one continuous cohesive
    #     surface, enabling crest-to-crest delamination link-up
    #     (issue #283),
    #   * ``list[int]`` — explicit list of interface indices in
    #     ``[0, n_plies-1)`` (0 = bottom-most interior interface).
    czm_interfaces: list[int] | str = "near_crest"
    czm_law: str = "bilinear"
    czm_GIc: float | None = None      # N/mm; None -> material default
    czm_GIIc: float | None = None
    czm_sigma_max: float | None = None  # MPa; None -> material default
    czm_tau_max: float | None = None
    czm_penalty: float = 1.0e6           # N/mm^3 initial interface stiffness
    czm_BK_eta: float = 1.45
    # Default bumped 20 -> 100 after the Phase 7 NASA TM DCB validation
    # showed that the original 20-increment default was too coarse for
    # accurate post-peak crack-propagation tracking; coarse increments
    # also amplified the cohesive law's d=1 corner artefact (post-peak
    # see-saw oscillations) by ~33 %.  100 fixed equal increments lands
    # the predicted peak load within experimental scatter and integrated
    # energy within 7 % for the IM7/8552 DCB benchmark.  Users who need
    # faster turnaround can lower this; users running publication-grade
    # validations should bump to 200.
    czm_n_load_increments: int = 100
    czm_newton_tol: float = 1.0e-4

    def __post_init__(self) -> None:
        # Store the canonical spelling. Validation accepts any case and
        # surrounding spaces, but the pipeline compares with ``==``, so
        # ``loading="Tension"`` used to pass and then run compression.
        for name in (
            "loading", "solver", "preconditioner", "morphology",
            "amplitude_profile", "amplitude_profile_axis", "wrinkled_face",
        ):
            value = getattr(self, name)
            if isinstance(value, str):
                setattr(self, name, value.lower().strip())
        if type(self.applied_strain) is _UnsetStrain:
            tension = self.loading == "tension"
            self.applied_strain = (
                _DEFAULT_STRAIN_MAGNITUDE if tension
                else -_DEFAULT_STRAIN_MAGNITUDE
            )
        if self.domain_length <= 0:
            if self.wrinkles:
                # Multi-wrinkle: size the domain from the union of the
                # wrinkle extents (per-spec center offset from its phase
                # plus the 3*width Gaussian support), not from the
                # scalar wavelength field. The 3*wavelength floor keeps
                # a single centred spec consistent with the scalar path.
                half_span = max(
                    abs(s.phase_offset) * s.wavelength / (2.0 * math.pi)
                    + 3.0 * s.width
                    for s in self.wrinkles
                )
                self.domain_length = max(
                    2.0 * half_span, 3.0 * self.wavelength
                )
            else:
                self.domain_length = 3.0 * self.wavelength
        if self.material is None:
            self.material = MaterialLibrary().get("IM7_8552")
        if self.angles is None:
            # Quasi-isotropic [0/45/-45/90]_3s → 24 plies
            base: list[float] = [0, 45, -45, 90]
            self.angles = (base * 3) + list(reversed(base * 3))

        # Auto-derive interior interface indices when the user did not
        # specify them. The two interfaces sit symmetrically about the
        # mid-thickness, so for the default 24-ply layup this resolves
        # to (11, 12) — i.e. backwards-compatible with the previous
        # hard-coded dataclass defaults. For small layups (< 13 plies)
        # it picks valid in-range indices instead of crashing in
        # ``_validate`` (issues #154 / #156).
        n_plies = len(self.angles) if self.angles is not None else 0
        if n_plies > 0:
            lower, upper = _mid_interfaces(n_plies)
            if self.interface_1 is None:
                self.interface_1 = lower
            if self.interface_2 is None:
                self.interface_2 = upper

        # Surface resin pockets ARE the physics of the ``tool_flat``
        # morphology (the flat pinned surface would otherwise silently
        # stretch the fibre elements over the troughs — the old #371 bug).
        # Auto-enable them on the FE path.  Skipped for analytical_only,
        # where the pocket has no effect and the run equals ``uniform``.
        morph_name = (
            self.morphology.lower().strip()
            if isinstance(self.morphology, str)
            else self.morphology
        )
        if (
            morph_name == "tool_flat"
            and not self.analytical_only
            and not self.enable_surface_resin_pockets
        ):
            logger.warning(
                "Surface resin pockets auto-enabled for the 'tool_flat' "
                "morphology (they are its defining physics: the flat pinned "
                "surface fills the wrinkle troughs with neat resin). Set "
                "enable_surface_resin_pockets=True to silence this message."
            )
            self.enable_surface_resin_pockets = True

        self._validate()

    def _validate(self) -> None:
        """Fail fast on physically invalid configuration.

        Called from :meth:`__post_init__` after defaults (``domain_length``,
        ``material``, ``angles``) have been resolved.  Each check raises a
        :class:`ValueError` naming the offending field and value (a
        :class:`TypeError` for a material field that does not hold a
        material card) so that misconfiguration surfaces at construction
        time rather than as an obscure traceback deep in the solver/mesh
        path.
        """
        validate_config(self)

    @property
    def envelope_width(self) -> float:
        """Envelope length *w* (mm) the closed-form knockdowns use.

        :attr:`width`, except for the shapes that have a closed form only.
        Those are one bump of a known length, so their envelope follows
        from :attr:`wavelength`: the length of the bump,
        ``wavelength / 2``, for ``rod``, ``dent`` and ``hump``, and
        ``wavelength`` for ``strip``. :attr:`width` is not used for them.
        """
        if self.morphology in CLOSED_FORM_SHAPES:
            return closed_form_envelope(self.morphology, self.wavelength)
        return self.width

    # ------------------------------------------------------------------
    # Serialisation (round-trippable save / load) — issue #259
    # ------------------------------------------------------------------
    #: Object-valued fields serialised through dedicated encoders rather
    #: than emitted as-is.  Every remaining field is a JSON-native scalar
    #: or list, so this list plus the plain fields covers the dataclass in
    #: full — the completeness guard in the test-suite pins that invariant.
    _NON_PRIMITIVE_FIELDS = frozenset(
        {"material", "resin_pocket_material", "angles", "wrinkles",
         "penetration_gate"}
    )

    def to_dict(self) -> dict:
        """Serialise this config to a plain, JSON-round-trippable dict.

        The dict carries a ``config_version`` key and one entry per
        dataclass field.  Non-primitive fields are handled explicitly:
        materials become ``{"preset": name}`` or ``{"custom": {...}}``,
        ``angles`` the resolved ply list, ``wrinkles`` a list of plain
        dicts, and ``penetration_gate`` a ``{"preset": name}`` reference.
        Because the values are the *resolved* ones (post ``__post_init__``),
        the file is self-contained and ``load`` -> ``to_dict`` is
        idempotent.

        See Also
        --------
        from_dict : Inverse constructor.
        save_json, load_json : File helpers.
        """
        out: dict = {"config_version": CONFIG_VERSION}
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name in ("material", "resin_pocket_material"):
                out[f.name] = _material_to_jsonable(value)
            elif f.name == "wrinkles":
                out[f.name] = (
                    None if value is None else [asdict(s) for s in value]
                )
            elif f.name == "load_state":
                out[f.name] = None if value is None else asdict(value)
            elif f.name == "penetration_gate":
                out[f.name] = _gate_to_jsonable(value)
            elif f.name == "angles":
                out[f.name] = (
                    None if value is None else [float(a) for a in value]
                )
            elif isinstance(value, np.ndarray):
                out[f.name] = value.tolist()
            elif isinstance(value, (list, tuple)):
                out[f.name] = [
                    float(v) if isinstance(v, (np.integer, np.floating)) else v
                    for v in value
                ]
            elif isinstance(value, np.integer):
                out[f.name] = int(value)
            elif isinstance(value, np.floating):
                out[f.name] = float(value)
            else:
                out[f.name] = value
        return out

    @classmethod
    def from_dict(cls, data: dict) -> AnalysisConfig:
        """Reconstruct an :class:`AnalysisConfig` from :meth:`to_dict` output.

        The ``config_version`` must match :data:`CONFIG_VERSION` and every
        remaining key must name a dataclass field — an unknown key or a
        version mismatch raises :class:`ValueError` naming the offender
        rather than being silently ignored.  Construction runs the normal
        ``__post_init__`` / ``_validate`` path, so a malformed file fails
        with the same messages a bad in-code config would.

        Raises
        ------
        ValueError
            On version mismatch, unknown keys, or invalid field values.
        """
        if not isinstance(data, dict):
            raise ValueError(
                f"AnalysisConfig.from_dict expects a dict, got "
                f"{type(data).__name__}"
            )
        payload = dict(data)
        version = payload.pop("config_version", None)
        if version != CONFIG_VERSION:
            raise ValueError(
                f"AnalysisConfig.from_dict: unsupported config_version "
                f"{_brief(version)} (expected {CONFIG_VERSION})"
            )
        valid = {f.name for f in fields(cls)}
        unknown = set(payload) - valid
        if unknown:
            raise ValueError(
                f"AnalysisConfig.from_dict: unknown key(s) "
                f"{sorted(unknown)}; valid fields are {sorted(valid)}"
            )
        kwargs = dict(payload)
        for mkey in ("material", "resin_pocket_material"):
            if mkey in kwargs:
                kwargs[mkey] = _material_from_jsonable(kwargs[mkey], field=mkey)
        if kwargs.get("load_state") is not None:
            raw = kwargs["load_state"]
            if not isinstance(raw, dict):
                raise ValueError(
                    "AnalysisConfig.from_dict: load_state must be null or "
                    f"an object, got {type(raw).__name__}"
                )
            valid_ls = {f.name for f in fields(LoadState)}
            unknown_ls = set(raw) - valid_ls
            if unknown_ls:
                raise ValueError(
                    f"AnalysisConfig.from_dict: unknown load_state key(s) "
                    f"{sorted(unknown_ls)}; valid fields are "
                    f"{sorted(valid_ls)}"
                )
            kwargs["load_state"] = LoadState(**raw)
        if kwargs.get("wrinkles") is not None:
            specs = kwargs["wrinkles"]
            if not isinstance(specs, list):
                raise ValueError(
                    "AnalysisConfig.from_dict: wrinkles must be null or a "
                    f"list, got {type(specs).__name__}"
                )
            rebuilt: list[WrinkleSpec] = []
            for i, entry in enumerate(specs):
                if not isinstance(entry, dict):
                    raise ValueError(
                        f"AnalysisConfig.from_dict: wrinkles[{i}] must be a "
                        f"dict, got {type(entry).__name__}"
                    )
                spec_fields = {f.name for f in fields(WrinkleSpec)}
                extra = set(entry) - spec_fields
                if extra:
                    raise ValueError(
                        f"AnalysisConfig.from_dict: wrinkles[{i}] has "
                        f"unknown key(s) {sorted(extra)}"
                    )
                rebuilt.append(WrinkleSpec(**entry))
            kwargs["wrinkles"] = rebuilt
        if "penetration_gate" in kwargs:
            kwargs["penetration_gate"] = _gate_from_jsonable(
                kwargs["penetration_gate"]
            )
        return cls(**kwargs)

    def to_json(self) -> str:
        """Return the config as a deterministic JSON string."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    def save_json(self, path: str | Path) -> None:
        """Write the config to ``path`` as JSON (parent dirs created)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> AnalysisConfig:
        """Load a config from a JSON file written by :meth:`save_json`."""
        text = Path(path).read_text(encoding="utf-8")
        return cls.from_dict(json.loads(text))

    def save_yaml(self, path: str | Path) -> None:
        """Write the config as YAML.

        Optional: requires PyYAML (not a hard dependency).  Raises
        :class:`ImportError` with an actionable message when it is absent.
        """
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as exc:  # pragma: no cover - env-dependent
            raise ImportError(
                "PyYAML is required for YAML config I/O; install it "
                "(`pip install pyyaml`) or use the JSON helpers."
            ) from exc
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            yaml.safe_dump(self.to_dict(), sort_keys=True), encoding="utf-8"
        )

    @classmethod
    def load_yaml(cls, path: str | Path) -> AnalysisConfig:
        """Load a config from a YAML file (requires PyYAML)."""
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as exc:  # pragma: no cover - env-dependent
            raise ImportError(
                "PyYAML is required for YAML config I/O; install it "
                "(`pip install pyyaml`) or use the JSON helpers."
            ) from exc
        text = Path(path).read_text(encoding="utf-8")
        return cls.from_dict(yaml.safe_load(text))

    def save(self, path: str | Path) -> None:
        """Save the config, dispatching to YAML for ``.yaml`` / ``.yml``."""
        if Path(path).suffix.lower() in (".yaml", ".yml"):
            self.save_yaml(path)
        else:
            self.save_json(path)

    @classmethod
    def load(cls, path: str | Path) -> AnalysisConfig:
        """Load a config, dispatching to YAML for ``.yaml`` / ``.yml``."""
        if Path(path).suffix.lower() in (".yaml", ".yml"):
            return cls.load_yaml(path)
        return cls.load_json(path)


#: Scalar geometry fields that describe no wrinkle once ``wrinkles`` is set.
_UNUSED_WITH_WRINKLES = (
    "amplitude", "wavelength", "width", "phase", "wrinkle_z_position",
)


def _mid_interfaces(n_plies: int) -> tuple[int, int]:
    """The interface pair ``AnalysisConfig`` derives for ``n_plies``."""
    mid = n_plies // 2
    return max(0, mid - 1), min(n_plies - 1, mid)


def check_field_in_use(
    config: AnalysisConfig, name: str, *, morphology: str | None = None
) -> None:
    """Refuse to vary a geometry field that the configuration ignores.

    *morphology* is the shape the varied configuration will have, when it
    is not the one of *config*.

    Raises
    ------
    ValueError
        If ``config.wrinkles`` is set and *name* is one of the scalar
        geometry fields, or *name* is ``width`` and the shape has its
        envelope from the wavelength. A sweep of one returned the same
        result on every row, and a Monte Carlo run reported no scatter.
    """
    shape = str(morphology or config.morphology).lower().strip()
    if name == "width" and shape in CLOSED_FORM_SHAPES:
        raise ValueError(
            f"AnalysisConfig.width is ignored for morphology={shape!r}: its "
            "envelope follows from the length of the bump, so changing width "
            "would change nothing. Change wavelength instead."
        )
    if config.wrinkles is not None and name in _UNUSED_WITH_WRINKLES:
        raise ValueError(
            f"AnalysisConfig.{name} is ignored when 'wrinkles' is set: each "
            f"WrinkleSpec carries its own geometry, so changing {name} "
            "would change nothing. Edit the 'wrinkles' list, or drop it to "
            "use the single-wrinkle fields."
        )


def replace_config(base: AnalysisConfig, **overrides: Any) -> AnalysisConfig:
    """Copy *base* with *overrides*, re-deriving what they invalidate.

    ``dataclasses.replace`` copies fields that ``__post_init__`` filled in,
    so a new wavelength kept the old domain length and a new layup kept the
    old mid-plane interfaces. Every place that varies a configuration (the
    command line, sweeps, goal seek, Monte Carlo) uses this instead, so
    they give the same answer as a configuration written from scratch.

    A value the user pinned is kept: only a ``domain_length`` or an
    interface pair equal to the derived one is derived again.

    A new *morphology* for which the amplitude or the wavelength means
    something else (:func:`~wrinklefe.core.morphology.size_meaning`) is
    logged as a warning when that size is not given with it: the number is
    kept, and the wrinkle it describes is another one.

    Raises
    ------
    ValueError
        If an override names a field that *base* ignores
        (:func:`check_field_in_use`), or the result is not valid.
    """
    if "wrinkles" not in overrides:
        for name in overrides:
            check_field_in_use(
                base, name, morphology=overrides.get("morphology"))
    changes = dict(overrides)
    if (
        "wavelength" in changes
        and "domain_length" not in changes
        and base.domain_length == 3.0 * base.wavelength
    ):
        changes["domain_length"] = 0.0
    if "angles" in changes and base.angles is not None:
        derived = _mid_interfaces(len(base.angles))
        if (
            (base.interface_1, base.interface_2) == derived
            and "interface_1" not in changes
            and "interface_2" not in changes
        ):
            changes["interface_1"] = None
            changes["interface_2"] = None
    if (
        str(changes.get("morphology", base.morphology)).lower().strip()
        != "tool_flat"
        and base.morphology == "tool_flat"
        and "enable_surface_resin_pockets" not in changes
    ):
        # Switched on by the tool_flat morphology, and refused by the others.
        changes["enable_surface_resin_pockets"] = False
    if (
        str(changes.get("morphology", base.morphology)).lower().strip()
        != "strip"
        and base.morphology == "strip"
        and "strip_plies_above" not in changes
    ):
        # Needed by the strip morphology, and refused by the others.
        changes["strip_plies_above"] = None
    morphology = str(changes.get("morphology", base.morphology)).lower().strip()
    if (
        morphology not in CLOSED_FORM_SHAPES
        and base.morphology in CLOSED_FORM_SHAPES
        and "wrinkled_face" not in changes
    ):
        # Refused by the others too.
        changes["wrinkled_face"] = "top"
    was, now = size_meaning(base.morphology), size_meaning(morphology)
    kept = [
        f"{name} = {getattr(base, name):g}"
        for name in ("amplitude", "wavelength") if name not in changes
    ]
    if now != was and kept:
        logger.warning(
            "morphology changed from %r to %r with %s kept. The amplitude "
            "and the wavelength were %s and are now read as %s: give the "
            "new sizes with the morphology.",
            base.morphology, morphology, " and ".join(kept), was, now,
        )
    return replace(base, **changes)
