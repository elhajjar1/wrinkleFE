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
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from wrinklefe.core.laminate import LoadState
from wrinklefe.core.layup import validate_ply_angle
from wrinklefe.core.material import MaterialLibrary, OrthotropicMaterial
from wrinklefe.core.morphology import (
    MORPHOLOGY_PHASES,
    SINGLE_WRINKLE_MODES,
    tool_flat_amplitude_bounds,
)
from wrinklefe.core.penetration_gate import (
    GATE_PRESETS,
    GateParameters,
)
from wrinklefe.core.process import parse_process
from wrinklefe.core.wrinkle import (
    WrinkleSurface3D,
)

# One logger for the whole package: the name predates the split, and
# log filters and tests address it.
logger = logging.getLogger("wrinklefe.analysis")


# Sanity bound on the cure-residual temperature change (deg C, issue
# #273).  ``delta_T`` is a *change from the stress-free state*, not an
# absolute temperature, so realistic magnitudes are O(100-200 deg C);
# anything past this is almost always an absolute temperature typed into
# the wrong field.
_DELTA_T_MAX = 1000.0


# ======================================================================
# Configuration
# ======================================================================

@dataclass
class WrinkleSpec:
    """Single-wrinkle specification used to assemble multi-wrinkle configs.

    A list of :class:`WrinkleSpec` instances passed to
    :class:`AnalysisConfig` via the ``wrinkles`` field overrides the
    single/dual-wrinkle dispatch in :meth:`WrinkleAnalysis.run`, allowing
    arbitrary N-wrinkle layouts at arbitrary ply interfaces with arbitrary
    phase offsets to be analysed (see Dataset F / Li et al. 2025).

    Parameters
    ----------
    amplitude : float
        Wrinkle half-amplitude *A* [mm], strictly positive.
    wavelength : float
        Wavelength lambda [mm], strictly positive.
    width : float
        Gaussian envelope half-width *w* [mm], strictly positive.
    ply_interface : int
        Ply interface index passed to :class:`WrinklePlacement`. For a
        laminate with *N* plies valid indices are 0 through N-2 inclusive.
    phase_offset : float, optional
        Phase offset phi [rad] relative to the reference wrinkle.
        Default 0.0.
    """

    amplitude: float
    wavelength: float
    width: float
    ply_interface: int
    phase_offset: float = 0.0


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
            f"{{'preset': name}}, or {{'custom': {{...}}}}, got {value!r}"
        )
    if "preset" in value:
        try:
            return MaterialLibrary().get(value["preset"])
        except KeyError as exc:
            raise ValueError(
                f"AnalysisConfig.from_dict: {field} references unknown "
                f"material preset {value['preset']!r}"
            ) from exc
    return OrthotropicMaterial.from_dict(value["custom"])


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
            f"{{'preset': name}}, got {value!r}"
        )
    name = value["preset"]
    if name not in GATE_PRESETS:
        raise ValueError(
            f"AnalysisConfig.from_dict: unknown penetration_gate preset "
            f"{name!r}; available {sorted(GATE_PRESETS)}"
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
        Default 16.0.  Must be > 0.
    width : float
        Longitudinal envelope decay length *w* [mm] about the wrinkle
        centre ``x0``.  Exact meaning is profile-dependent: Gaussian
        1/e length scale in ``exp(-(x - x0)**2 / w**2)``, tapered
        flat-top extent (``|x - x0| < w/2``), or triangular half-base
        (``|x - x0| < w``).  Also used as the transverse (y-direction)
        extent of the wrinkle in the 3-D dual-wrinkle / graded mesh
        deformation.  Default 12.0.  Must be > 0.
    morphology : str
        Morphology name. Six values are accepted; the first three are
        *dual-wrinkle* modes distinguished by phase, the last three are
        *single-wrinkle* modes distinguished by their through-thickness
        amplitude profile:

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
          zero, 1 = same as ``'uniform'``).
        - ``'tool_flat'`` — one wrinkle, full amplitude in the core and
          a linear ramp over ``surface_transition_plies`` plies to an
          exactly flat face on ``surface_pocket_side`` (cured against
          the tool).

        Pick by what the outer surfaces do. Use ``'graded'`` (or a
        dual-wrinkle mode) when both stay flat, as over an embedded
        wrinkle, and ``'uniform'`` when both are wavy. Use
        ``'tool_flat'``, with ``surface_pocket_side`` set to the tool
        face, when one is flat on the tool and the other follows the
        wrinkle (a one-sided surface trough). A trough modelled as
        ``'graded'`` gets no bending-dominated warning: ``'graded'``
        keeps both surfaces flat, and the load-path eccentricity
        measures the modelled geometry (issue #461).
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
        Graded morphology only (dimensionless, in ``[0, 1]``): minimum
        fraction of the wrinkle amplitude retained at the laminate outer
        surfaces.  ``0.0`` (default) means full decay to zero amplitude
        at the surfaces (pure graded); ``1.0`` means no decay
        (equivalent to ``uniform``).  Values outside ``[0, 1]`` are
        rejected by ``__post_init__``.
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
        Must be a finite float in ``[0.0, 1.0]``.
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
        ``amplitude_profile_decay_length``.
    amplitude_profile_decay_length : float or None
        Length scale *d* (mm) controlling the Gaussian sigma or the
        linear-decay extent.  ``None`` (default) falls back to the
        wrinkle profile's own ``width``, so the amplitude tapers on the
        same length scale as the envelope.  Must be positive when
        provided.  Ignored when ``amplitude_profile == "constant"``.
    amplitude_profile_axis : {"x", "y"}
        In-plane axis along which the amplitude modulation runs.
        Default ``"x"``.  Pick ``"y"`` (transverse axis) for an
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
        Mesh divisions in x.  Default 12.
    ny : int
        Mesh divisions in y.  Default 6.
    nz_per_ply : int
        Mesh divisions per ply in z.  Default 1.
    domain_length : float
        Domain length in x [mm].  Default ``3 * wavelength``.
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
        rejected: the BC mapping applies curvature as a prescribed
        displacement on the same faces a membrane state loads with
        traction, so the two cannot be superposed.  ``Qx``/``Qy`` have no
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
        Relative-residual convergence tolerance for the iterative (CG)
        solver.  Default ``1e-10``.  Must be > 0.  Ignored on the direct
        path.
    iterative_maxiter : int
        Maximum CG iterations for the iterative solver.  Default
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
    decay_floor: float = 0.0  # graded mode: min amplitude fraction at surfaces (0–1)
    # Single-wrinkle through-thickness position as a fraction of the laminate
    # thickness (0 = bottom surface, 0.5 = midplane, 1 = top surface). Only
    # consulted by the graded morphology path; ignored for stack/convex/
    # concave/uniform.
    wrinkle_z_position: float = 0.5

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
    # Each spec contributes one WrinklePlacement; FE solve is currently
    # out of scope for this path (set analytical_only=True).
    wrinkles: list[WrinkleSpec] | None = None

    # Mesh
    nx: int = 12
    ny: int = 6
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
    # ``iterative_rtol``   — CG relative-residual convergence tolerance.
    # ``iterative_maxiter``— CG iteration cap.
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
    # angle-only/FE models' ~20-30 %).  Material-realization specific —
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
    # auto-sizes it to ~1.8x the fibre failure strain (Xc / E1) so the
    # ramp brackets the peak load.  Must be > 0 when set.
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
        if type(self.applied_strain) is _UnsetStrain:
            tension = str(self.loading).lower().strip() == "tension"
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
            mid = n_plies // 2
            if self.interface_1 is None:
                self.interface_1 = max(0, mid - 1)
            if self.interface_2 is None:
                self.interface_2 = min(n_plies - 1, mid)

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
        # ``angles`` is filled in __post_init__ before _validate runs.
        assert self.angles is not None
        # --- Material cards -------------------------------------------
        # A preset name (or anything else) where a card belongs used to be
        # accepted here and then fail inside run() with "'str' object has
        # no attribute 'E1'". The card's own values are validated when the
        # card is built (OrthotropicMaterial.validate).
        for name in ("material", "resin_pocket_material"):
            card = getattr(self, name)
            if card is None or isinstance(card, OrthotropicMaterial):
                continue
            hint = (
                f"; for a library preset use MaterialLibrary().get({card!r})"
                if isinstance(card, str) else ""
            )
            raise TypeError(
                f"AnalysisConfig.{name} must be an OrthotropicMaterial"
                f"{' or None' if name == 'resin_pocket_material' else ''}, "
                f"got {type(card).__name__}{hint}"
            )
        # --- Ply angles ------------------------------------------------
        # Enforce the canonical fibre-angle range (|angle| <= 90) using
        # the shared parser rule so a mis-typed layup (e.g. 900°) fails
        # loudly at construction instead of flowing into CLT trig and
        # being silently mis-classified by the tension-mechanism heuristic.
        for i, angle in enumerate(self.angles):
            validate_ply_angle(
                float(angle), context=f"AnalysisConfig.angles[{i}] = "
            )
        # --- Wrinkle geometry -----------------------------------------
        # amplitude == 0 is a legitimate "no wrinkle" (flat) case: the
        # mid-surface profile z(x) = A * envelope reduces to 0, so the
        # closed-form misalignment angle arctan(2*pi*A/lambda) is 0.
        # Only a negative amplitude is physically meaningless.
        # Every geometry value must also be finite: ``A < 0`` is False for
        # NaN, so a NaN amplitude used to pass and return a NaN knockdown,
        # and an infinite domain length crashed the mesher with an
        # OverflowError. ``WrinkleSpec`` already rejects non-finite values;
        # the scalar fields now match it.
        if not (math.isfinite(self.amplitude) and self.amplitude >= 0):
            raise ValueError(
                f"AnalysisConfig.amplitude must be finite and >= 0 "
                f"(0 = flat / no wrinkle), got {self.amplitude}"
            )
        if not (math.isfinite(self.wavelength) and self.wavelength > 0):
            # Strictly positive: lambda divides into the closed-form
            # slope (2*pi*A/lambda) and the auto-derived domain_length.
            raise ValueError(
                f"AnalysisConfig.wavelength must be finite and > 0, "
                f"got {self.wavelength}"
            )
        if not (math.isfinite(self.width) and self.width > 0):
            raise ValueError(
                f"AnalysisConfig.width must be finite and > 0, "
                f"got {self.width}"
            )
        if not (math.isfinite(self.domain_length) and self.domain_length > 0):
            raise ValueError(
                f"AnalysisConfig.domain_length must be finite and > 0, "
                f"got {self.domain_length}"
            )
        if not (math.isfinite(self.domain_width) and self.domain_width > 0):
            raise ValueError(
                f"AnalysisConfig.domain_width must be finite and > 0, "
                f"got {self.domain_width}"
            )
        if not (math.isfinite(self.ply_thickness) and self.ply_thickness > 0):
            raise ValueError(
                f"AnalysisConfig.ply_thickness must be finite and > 0, "
                f"got {self.ply_thickness}"
            )

        # --- Morphology / phase ---------------------------------------
        # run() resolves morphology by name (possibly lower/strip'd) via
        # WrinkleConfiguration.from_morphology_name; an explicit numeric
        # ``phase`` overrides the named-morphology phase for dual-wrinkle
        # modes but the name is still consumed (single-wrinkle modes and
        # the from_morphology_name fallback both require a known name).
        valid_morphologies = sorted(
            set(MORPHOLOGY_PHASES) | set(SINGLE_WRINKLE_MODES)
        )
        if (
            not isinstance(self.morphology, str)
            or self.morphology.lower().strip() not in valid_morphologies
        ):
            raise ValueError(
                f"AnalysisConfig.morphology must be one of "
                f"{valid_morphologies}, got {self.morphology!r}"
            )
        if self.phase is not None and not math.isfinite(float(self.phase)):
            raise ValueError(
                f"AnalysisConfig.phase must be finite when set, "
                f"got {self.phase}"
            )
        if not (0.0 <= self.decay_floor <= 1.0):
            raise ValueError(
                f"AnalysisConfig.decay_floor must be in [0, 1], "
                f"got {self.decay_floor}"
            )

        # Single-wrinkle through-thickness position as a fraction of T.
        # Must be a finite float in [0, 1]; NaN and infinities are rejected
        # so they cannot silently shift the decay centre off the laminate.
        try:
            wz_value = float(self.wrinkle_z_position)
        except (TypeError, ValueError):
            raise ValueError(
                f"AnalysisConfig.wrinkle_z_position must be a finite float "
                f"in [0, 1], got {self.wrinkle_z_position!r}"
            ) from None
        if not math.isfinite(wz_value) or not (0.0 <= wz_value <= 1.0):
            raise ValueError(
                f"AnalysisConfig.wrinkle_z_position must be a finite float "
                f"in [0, 1], got {self.wrinkle_z_position!r}"
            )

        # --- Amplitude profile (spatially varying A modulation) -------
        valid_amplitude_profiles = ("constant", "gaussian", "linear")
        if (
            not isinstance(self.amplitude_profile, str)
            or self.amplitude_profile.lower().strip() not in valid_amplitude_profiles
        ):
            raise ValueError(
                f"AnalysisConfig.amplitude_profile must be one of "
                f"{list(valid_amplitude_profiles)}, got {self.amplitude_profile!r}"
            )
        valid_amplitude_profile_axes = ("x", "y")
        if (
            not isinstance(self.amplitude_profile_axis, str)
            or self.amplitude_profile_axis.lower().strip()
            not in valid_amplitude_profile_axes
        ):
            raise ValueError(
                f"AnalysisConfig.amplitude_profile_axis must be one of "
                f"{list(valid_amplitude_profile_axes)}, "
                f"got {self.amplitude_profile_axis!r}"
            )
        if self.amplitude_profile_decay_length is not None and not (
            self.amplitude_profile_decay_length > 0.0
            and math.isfinite(self.amplitude_profile_decay_length)
        ):
            raise ValueError(
                f"AnalysisConfig.amplitude_profile_decay_length must be "
                f"a finite positive float when set, "
                f"got {self.amplitude_profile_decay_length}"
            )

        # --- Through-width (transverse) wrinkle surface (#300) --------
        # Reuse WrinkleSurface3D's own mode set so the two never drift.
        if (
            not isinstance(self.transverse_mode, str)
            or self.transverse_mode not in WrinkleSurface3D._VALID_MODES
        ):
            raise ValueError(
                f"AnalysisConfig.transverse_mode must be one of "
                f"{sorted(WrinkleSurface3D._VALID_MODES)}, "
                f"got {self.transverse_mode!r}"
            )
        # span_y / width_y overrides must be positive and finite when set;
        # ``None`` resolves to domain_width and span_y/4 at build time and is
        # therefore always valid.
        if self.transverse_span is not None and not (
            self.transverse_span > 0.0 and math.isfinite(self.transverse_span)
        ):
            raise ValueError(
                f"AnalysisConfig.transverse_span must be a finite positive "
                f"float when set, got {self.transverse_span}"
            )
        if self.transverse_width is not None and not (
            self.transverse_width > 0.0 and math.isfinite(self.transverse_width)
        ):
            raise ValueError(
                f"AnalysisConfig.transverse_width must be a finite positive "
                f"float when set, got {self.transverse_width}"
            )
        if self.transverse_mode != "uniform":
            # The transverse envelope only manifests in the FE mesh, so it is
            # meaningless on the x-only analytical path — fail fast instead of
            # silently ignoring the requested surface.
            # Multi-wrinkle FE and CZM composition with a 3-D surface are out
            # of scope for this first cut — reject the combination up front
            # (issue #300) rather than surprising the user mid-solve.
            if self.wrinkles is not None:
                raise NotImplementedError(
                    "AnalysisConfig.transverse_mode="
                    f"{self.transverse_mode!r} is not yet supported together "
                    "with a multi-wrinkle 'wrinkles' list. Use a single-"
                    "wrinkle config (wrinkles=None) or transverse_mode="
                    "'uniform'."
                )
            if self.enable_czm:
                raise NotImplementedError(
                    "AnalysisConfig.transverse_mode="
                    f"{self.transverse_mode!r} is not yet supported together "
                    "with enable_czm=True. Disable CZM or use "
                    "transverse_mode='uniform'."
                )

        # --- Loading --------------------------------------------------
        valid_loadings = ("compression", "tension")
        if (
            not isinstance(self.loading, str)
            or self.loading.lower().strip() not in valid_loadings
        ):
            raise ValueError(
                f"AnalysisConfig.loading must be one of "
                f"{list(valid_loadings)}, got {self.loading!r}"
            )
        if not math.isfinite(self.applied_strain):
            raise ValueError(
                f"AnalysisConfig.applied_strain must be finite, "
                f"got {self.applied_strain}"
            )
        if self.load_state is None:
            tension = self.loading.lower().strip() == "tension"
            if (tension and self.applied_strain < 0.0) or (
                not tension and self.applied_strain > 0.0
            ):
                raise ValueError(
                    f"AnalysisConfig.applied_strain = {self.applied_strain} "
                    f"contradicts loading={self.loading!r}: the FE would "
                    f"solve in {'compression' if tension else 'tension'} "
                    f"while the analytical path reports {self.loading}. "
                    f"Flip the strain's sign, or omit applied_strain to use "
                    f"the loading's default (1 % in that direction)."
                )

        # --- Thermal / cure-residual load (issue #273) ----------------
        if not math.isfinite(self.delta_T):
            raise ValueError(
                f"AnalysisConfig.delta_T must be finite, got {self.delta_T}"
            )
        if abs(self.delta_T) > _DELTA_T_MAX:
            raise ValueError(
                f"AnalysisConfig.delta_T = {self.delta_T} deg C is outside "
                f"the supported range |delta_T| <= {_DELTA_T_MAX:.0f}. "
                f"delta_T is the temperature change FROM the stress-free "
                f"(cure) state, not an absolute temperature: a 177 C cure "
                f"taken to 22 C service is delta_T = -155, not -273 or 22."
            )
        # --- FE-only features on the analytical path ------------------
        # One shared definition (``_FE_ONLY_FEATURES``), also consulted by
        # ``run()`` after the run-time override resolves.
        if self.analytical_only:
            _reject_fe_only_under_analytical(
                self, where="AnalysisConfig(analytical_only=True)",
            )

        # --- General load state (issue #275) --------------------------
        if self.load_state is not None:
            ls = self.load_state
            if not isinstance(ls, LoadState):
                raise ValueError(
                    "AnalysisConfig.load_state must be a LoadState or None, "
                    f"got {type(ls).__name__}."
                )
            for name in ("Nx", "Ny", "Nxy", "Mx", "My", "Mxy",
                         "Qx", "Qy", "delta_T", "delta_C"):
                value = float(getattr(ls, name))
                if not math.isfinite(value):
                    raise ValueError(
                        f"AnalysisConfig.load_state.{name} must be finite, "
                        f"got {value}."
                    )
            # Membrane-only: the BC mapping refuses to superpose a
            # prescribed-displacement curvature with membrane tractions
            # (they act on the same faces), and Qx/Qy have no mapping.
            for name in ("Mx", "My", "Mxy"):
                if float(getattr(ls, name)) != 0.0:
                    raise ValueError(
                        f"AnalysisConfig.load_state.{name}="
                        f"{getattr(ls, name)} is not supported yet: "
                        "curvature resultants are applied as prescribed "
                        "displacements on the same faces a membrane state "
                        "loads with traction, so the two cannot be "
                        "superposed (issue #275). Use a membrane-only "
                        "state (Nx/Ny/Nxy)."
                    )
            for name in ("Qx", "Qy"):
                if float(getattr(ls, name)) != 0.0:
                    raise ValueError(
                        f"AnalysisConfig.load_state.{name}="
                        f"{getattr(ls, name)} is not supported: transverse "
                        "shear resultants have no 3-D boundary-condition "
                        "mapping. Use a membrane-only state (Nx/Ny/Nxy)."
                    )
            if not any(abs(float(getattr(ls, n))) > 0.0
                       for n in ("Nx", "Ny", "Nxy")):
                raise ValueError(
                    "AnalysisConfig.load_state carries no membrane "
                    "resultant (Nx, Ny and Nxy are all zero), which maps "
                    "to an empty boundary-condition set and a singular "
                    "system. Set at least one, or leave load_state=None "
                    "to use the applied_strain path."
                )
            # One owner per quantity: temperature lives on the config.
            for name in ("delta_T", "delta_C"):
                if float(getattr(ls, name)) != 0.0:
                    raise ValueError(
                        f"AnalysisConfig.load_state.{name}="
                        f"{getattr(ls, name)} must be zero. Environmental "
                        "loading is owned by the config, not the load "
                        "state: set AnalysisConfig.delta_T instead (a "
                        "second place to set the same quantity is how "
                        "sign errors get in). Moisture is not exposed at "
                        "all - nothing in the solve consumes delta_C."
                    )
            if self.enable_czm:
                raise ValueError(
                    "AnalysisConfig.load_state is not yet combinable with "
                    "enable_czm: the CZM path builds its own uniaxial "
                    "compression boundary conditions, so the load state "
                    "would be silently ignored (issue #275)."
                )
            if self.enable_progressive_damage:
                raise ValueError(
                    "AnalysisConfig.load_state is not yet combinable with "
                    "enable_progressive_damage: that solver ramps a "
                    "prescribed displacement to ultimate load, and a "
                    "force-controlled load state has no applied_strain to "
                    "ramp (issue #275)."
                )

        # --- Wrinkle placement (interface indices) --------------------
        n_plies = len(self.angles)
        for name in ("interface_1", "interface_2"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(
                    f"AnalysisConfig.{name} must be an int, got {value!r}"
                )
            if not (0 <= value < n_plies):
                raise ValueError(
                    f"AnalysisConfig.{name} must be in [0, {n_plies}) "
                    f"(0 <= interface < number of plies), got {value}"
                )

        # --- Mesh resolution (structural integers) --------------------
        for name in ("nx", "ny", "nz_per_ply"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(
                    f"AnalysisConfig.{name} must be an int, got {value!r}"
                )
            if value < 1:
                raise ValueError(
                    f"AnalysisConfig.{name} must be >= 1, got {value}"
                )

        # --- Solver ---------------------------------------------------
        valid_solvers = ("direct", "iterative")
        if (
            not isinstance(self.solver, str)
            or self.solver.lower().strip() not in valid_solvers
        ):
            raise ValueError(
                f"AnalysisConfig.solver must be one of "
                f"{list(valid_solvers)}, got {self.solver!r}"
            )

        # --- Iterative-solver controls (issue #265) -------------------
        # Positive finite CG tolerance.
        if not (
            isinstance(self.iterative_rtol, (int, float))
            and not isinstance(self.iterative_rtol, bool)
            and math.isfinite(self.iterative_rtol)
            and self.iterative_rtol > 0.0
        ):
            raise ValueError(
                f"AnalysisConfig.iterative_rtol must be a finite positive "
                f"float, got {self.iterative_rtol!r}"
            )
        # Positive integer iteration cap.
        if (
            not isinstance(self.iterative_maxiter, int)
            or isinstance(self.iterative_maxiter, bool)
            or self.iterative_maxiter < 1
        ):
            raise ValueError(
                f"AnalysisConfig.iterative_maxiter must be an int >= 1, "
                f"got {self.iterative_maxiter!r}"
            )
        # Non-negative finite ILU drop tolerance.
        if not (
            isinstance(self.ilu_drop_tol, (int, float))
            and not isinstance(self.ilu_drop_tol, bool)
            and math.isfinite(self.ilu_drop_tol)
            and self.ilu_drop_tol >= 0.0
        ):
            raise ValueError(
                f"AnalysisConfig.ilu_drop_tol must be a finite float >= 0, "
                f"got {self.ilu_drop_tol!r}"
            )
        # Optional ILU fill factor: None or a finite float >= 1.
        if self.ilu_fill_factor is not None and not (
            isinstance(self.ilu_fill_factor, (int, float))
            and not isinstance(self.ilu_fill_factor, bool)
            and math.isfinite(self.ilu_fill_factor)
            and self.ilu_fill_factor >= 1.0
        ):
            raise ValueError(
                f"AnalysisConfig.ilu_fill_factor must be a finite float "
                f">= 1 or None, got {self.ilu_fill_factor!r}"
            )
        valid_preconditioners = ("ilu", "jacobi", "none")
        if (
            not isinstance(self.preconditioner, str)
            or self.preconditioner.lower().strip() not in valid_preconditioners
        ):
            raise ValueError(
                f"AnalysisConfig.preconditioner must be one of "
                f"{list(valid_preconditioners)}, got {self.preconditioner!r}"
            )

        # --- Through-thickness decay scale ----------------------------
        # Optional positive float (mm) overriding the auto formula
        # ``max(wavelength / 2, amplitude)`` used by the graded
        # morphology profile-proportional path.  Must be strictly
        # positive and finite when provided.
        if self.through_thickness_decay_scale is not None and not (
            self.through_thickness_decay_scale > 0.0
            and math.isfinite(self.through_thickness_decay_scale)
        ):
            raise ValueError(
                f"AnalysisConfig.through_thickness_decay_scale must be a "
                f"finite positive float when set, "
                f"got {self.through_thickness_decay_scale}"
            )

        # --- Argon-Fleck quadratic coefficient ------------------------
        # Dimensionless non-negative float (0.0 = legacy linear BF).
        if (
            not isinstance(self.kink_band_quadratic_coeff, (int, float))
            or isinstance(self.kink_band_quadratic_coeff, bool)
            or not math.isfinite(self.kink_band_quadratic_coeff)
            or self.kink_band_quadratic_coeff < 0.0
        ):
            raise ValueError(
                f"AnalysisConfig.kink_band_quadratic_coeff must be a "
                f"finite float >= 0, "
                f"got {self.kink_band_quadratic_coeff!r}"
            )

        # --- Penetration gate -----------------------------------------
        if self.penetration_gate is not None and not isinstance(
            self.penetration_gate, GateParameters
        ):
            raise ValueError(
                "AnalysisConfig.penetration_gate must be a GateParameters "
                f"or None, got {type(self.penetration_gate).__name__}"
            )

        # --- Manufacturing process (issue #445) -----------------------
        # Normalised to the enum's plain string value, so the field stays
        # JSON-native and "wet-layup" / ManufacturingProcess.WET_LAYUP
        # both work.
        try:
            self.manufacturing_process = parse_process(
                self.manufacturing_process
            ).value
        except ValueError as exc:
            raise ValueError(f"AnalysisConfig.{exc}") from None

        # --- Resin-pocket zone ----------------------------------------
        # Fields are no-ops when ``enable_resin_pocket`` is False; still
        # type-checked so misconfigurations surface at construction time.
        if not isinstance(self.enable_resin_pocket, bool):
            raise ValueError(
                f"AnalysisConfig.enable_resin_pocket must be a bool, "
                f"got {self.enable_resin_pocket!r}"
            )
        for name in ("resin_pocket_height_scale", "resin_pocket_length_scale"):
            val = getattr(self, name)
            if not (
                isinstance(val, (int, float))
                and not isinstance(val, bool)
                and math.isfinite(val)
                and val > 0.0
            ):
                raise ValueError(
                    f"AnalysisConfig.{name} must be a finite positive "
                    f"float, got {val!r}"
                )

        # --- Surface resin pockets (tool-flat surface; issue #361) ----
        if not isinstance(self.enable_surface_resin_pockets, bool):
            raise ValueError(
                f"AnalysisConfig.enable_surface_resin_pockets must be a "
                f"bool, got {self.enable_surface_resin_pockets!r}"
            )
        if self.surface_pocket_side not in ("top", "bottom", "both"):
            raise ValueError(
                f"AnalysisConfig.surface_pocket_side must be 'top', "
                f"'bottom' or 'both', got {self.surface_pocket_side!r}"
            )
        if self.surface_pocket_min_gap is not None and not (
            isinstance(self.surface_pocket_min_gap, (int, float))
            and not isinstance(self.surface_pocket_min_gap, bool)
            and math.isfinite(self.surface_pocket_min_gap)
            and self.surface_pocket_min_gap >= 0.0
        ):
            raise ValueError(
                f"AnalysisConfig.surface_pocket_min_gap must be a "
                f"non-negative finite float or None, got "
                f"{self.surface_pocket_min_gap!r}"
            )
        if self.enable_surface_resin_pockets:
            # Surface pockets are an FE-only material effect; they have no
            # analytical-path knockdown, so an analytical-only run would
            # silently drop them (mirrors the FE-only nature of the crest
            # pocket, but rejected explicitly so it cannot no-op unnoticed).
            # The chosen surface must be tool-flat, i.e. the through-thickness
            # decay must reach 0 there. ``uniform`` never decays (wavy
            # surfaces); ``graded`` with a non-zero floor leaves residual
            # surface waviness.  Name the conflict and the fix.
            morph = (
                self.morphology.lower().strip()
                if isinstance(self.morphology, str)
                else self.morphology
            )
            if morph == "uniform":
                raise ValueError(
                    "AnalysisConfig: uniform morphology has wavy outer "
                    "surfaces (displacement never decays through the "
                    "thickness); surface resin pockets require a tool-flat "
                    "morphology. Use 'stack'/'convex'/'concave', or 'graded' "
                    "with decay_floor=0."
                )
            if morph == "graded" and self.decay_floor > 0.0:
                raise ValueError(
                    "AnalysisConfig: graded morphology with decay_floor="
                    f"{self.decay_floor} leaves the outer surfaces wavy "
                    "(the floor is a residual surface amplitude); surface "
                    "resin pockets require a tool-flat surface. Set "
                    "decay_floor=0 (or use 'stack'/'convex'/'concave')."
                )

        # --- tool_flat morphology (issue #371) ------------------------
        # ``surface_transition_plies`` is validated for every config (it is a
        # dataclass field), then the tool_flat-specific geometry bound and
        # combination rules are enforced only when the morphology is selected.
        if (
            not isinstance(self.surface_transition_plies, int)
            or isinstance(self.surface_transition_plies, bool)
            or self.surface_transition_plies < 1
        ):
            raise ValueError(
                f"AnalysisConfig.surface_transition_plies must be an int "
                f">= 1, got {self.surface_transition_plies!r}"
            )
        f_free = self.tool_flat_free_face_fraction
        if not (
            isinstance(f_free, (int, float))
            and not isinstance(f_free, bool)
            and math.isfinite(f_free)
            and 0.0 <= f_free <= 1.0
        ):
            raise ValueError(
                "AnalysisConfig.tool_flat_free_face_fraction must be a "
                f"float in [0, 1], got {f_free!r}"
            )
        morph = (
            self.morphology.lower().strip()
            if isinstance(self.morphology, str)
            else self.morphology
        )
        if morph == "tool_flat":
            # Element-inversion bound (verified in the #371 spike): each of
            # the ``surface_transition_plies`` transition elements is
            # squeezed by ``amplitude / surface_transition_plies`` over an
            # element height ``ply_thickness / nz_per_ply`` — over the crest
            # when the top face is pinned, over the shallower trough lobe
            # (``tau * amplitude``) when only the bottom is (issue #469).
            # Reject above a safe 0.8 fraction, naming BOTH remedies.
            n_plies_tf = len(self.angles)
            if f_free < 1.0:
                if self.surface_pocket_side == "both":
                    raise ValueError(
                        "AnalysisConfig: tool_flat_free_face_fraction < 1 "
                        "needs one free face, but surface_pocket_side='both' "
                        "pins both. Pin one face ('top' or 'bottom') or "
                        "set tool_flat_free_face_fraction=1.0."
                    )
                if self.surface_transition_plies >= n_plies_tf - 1:
                    raise ValueError(
                        "AnalysisConfig: tool_flat_free_face_fraction < 1 "
                        "decays the core, but surface_transition_plies="
                        f"{self.surface_transition_plies} leaves no core in "
                        f"{n_plies_tf} plies. Use surface_transition_plies "
                        f"<= {n_plies_tf - 2}."
                    )
            a_safe, a_core = tool_flat_amplitude_bounds(
                tool_side=self.surface_pocket_side,
                surface_transition_plies=self.surface_transition_plies,
                ply_thickness=self.ply_thickness,
                nz_per_ply=self.nz_per_ply,
                wavelength=self.wavelength,
                width=self.width,
                n_plies=n_plies_tf,
                free_face_fraction=f_free,
            )
            if self.amplitude > a_safe:
                need = math.ceil(
                    self.amplitude * self.surface_transition_plies / a_safe
                    - 1e-9
                )
                squeezed = (
                    "trough-side" if self.surface_pocket_side == "bottom"
                    else "crest-side"
                )
                raise ValueError(
                    "AnalysisConfig: tool_flat amplitude "
                    f"{self.amplitude:.4g} mm exceeds the safe bound "
                    f"{a_safe:.4g} mm — the {squeezed} transition elements "
                    "would invert (negative Jacobian). Either increase "
                    f"surface_transition_plies to >= {need} "
                    f"or reduce amplitude below {a_safe:.4g} mm "
                    "(the bound is 0.8 * surface_transition_plies * "
                    "ply_thickness / nz_per_ply, divided by the trough "
                    "depth fraction when only the bottom face is pinned)."
                )
            if self.amplitude > a_core:
                raise ValueError(
                    "AnalysisConfig: tool_flat amplitude "
                    f"{self.amplitude:.4g} mm exceeds the safe bound "
                    f"{a_core:.4g} mm for the core's decay toward the free "
                    "face — its elements would invert (negative Jacobian). "
                    "Raise tool_flat_free_face_fraction, reduce "
                    "surface_transition_plies or nz_per_ply, or reduce the "
                    "amplitude (the bound is 0.8 * (n_plies - 1 - "
                    "surface_transition_plies) * ply_thickness / nz_per_ply "
                    "/ (1 - tool_flat_free_face_fraction), divided again by "
                    "the trough depth fraction when the top face is pinned)."
                )
            # tool_flat is a single-wrinkle FE morphology whose pockets and
            # decay are not verified in combination with the multi-wrinkle
            # or through-width paths — reject rather than silently drop
            # the tool-flat decay (which would revert to the old linear taper).
            if self.wrinkles is not None:
                raise NotImplementedError(
                    "AnalysisConfig: tool_flat morphology is single-wrinkle; "
                    "it is not yet combinable with the multi-wrinkle "
                    "'wrinkles' override (which would ignore the tool-flat "
                    "decay). Use a single wrinkle or a different morphology."
                )
            # tool_flat + enable_czm is allowed since issue #453: the CZM
            # path carries the surface-pocket tags onto its cohesive mesh
            # (``WrinkleAnalysis._carry_material_zones``).
            if self.transverse_mode != "uniform":
                raise NotImplementedError(
                    "AnalysisConfig: tool_flat morphology is not yet "
                    "combinable with a non-uniform transverse_mode "
                    f"({self.transverse_mode!r}); the tool-flat decay is "
                    "verified for the x-only wrinkle only."
                )

        # --- Compaction Vf gradient (issue #379) ----------------------
        if not isinstance(self.enable_vf_gradient, bool):
            raise ValueError(
                f"AnalysisConfig.enable_vf_gradient must be a bool, "
                f"got {self.enable_vf_gradient!r}"
            )
        for name in ("vf_nominal",):
            val = getattr(self, name)
            if val is not None and not (
                isinstance(val, (int, float))
                and not isinstance(val, bool)
                and math.isfinite(val)
                and 0.0 < val < 1.0
            ):
                raise ValueError(
                    f"AnalysisConfig.{name} must be a float in (0, 1) or "
                    f"None, got {val!r}"
                )
        if not (
            isinstance(self.vf_max, (int, float))
            and not isinstance(self.vf_max, bool)
            and math.isfinite(self.vf_max)
            and 0.0 < self.vf_max <= 0.9
        ):
            raise ValueError(
                f"AnalysisConfig.vf_max must be a float in (0, 0.9], got "
                f"{self.vf_max!r}"
            )
        for name in ("vf_fiber", "vf_matrix"):
            val = getattr(self, name)
            if val is not None and not isinstance(val, str):
                raise ValueError(
                    f"AnalysisConfig.{name} must be a preset name (str) or "
                    f"None, got {val!r}"
                )
        if self.enable_vf_gradient:
            # FE-only: the gradient is a per-element material field, so an
            # analytical-only run would silently drop it (same rule as the
            # resin-pocket / surface-pocket features).
            # v1 restriction: only the tool_flat morphology has a flat outer
            # envelope, which is what makes the per-column thickness — and
            # therefore the resin mass — conserved under the kinematic rule.
            # Every other morphology leaves an undulating outer surface, so
            # the compaction would create or destroy material.
            if morph != "tool_flat":
                raise ValueError(
                    "AnalysisConfig: enable_vf_gradient is restricted to "
                    f"morphology='tool_flat' in v1, got {self.morphology!r}. "
                    "Only a tool-flat outer envelope conserves the "
                    "per-column thickness (and hence the resin mass) under "
                    "the compaction rule Vf = vf_nominal * h0/h; an "
                    "undulating outer surface would create or destroy "
                    "material. Use morphology='tool_flat' (with "
                    "surface_pocket_side='both' for the two-caul-plate "
                    "case) or disable the Vf gradient."
                )
            if self.enable_czm:
                raise NotImplementedError(
                    "AnalysisConfig: enable_vf_gradient is not yet "
                    "combinable with enable_czm (the per-element Vf "
                    "materials and cohesive elements are unverified "
                    "together)."
                )
            # Constituents must resolve now, not deep in the mesh path.
            from wrinklefe.core.compaction import VfGradientSpec

            material_name = (
                self.material.name if self.material is not None else ""
            )
            try:
                VfGradientSpec.for_material(
                    material_name,
                    fiber=self.vf_fiber,
                    matrix=self.vf_matrix,
                    vf_nominal=self.vf_nominal,
                    vf_max=self.vf_max,
                )
            except ValueError as exc:
                raise ValueError(
                    f"AnalysisConfig: enable_vf_gradient cannot resolve the "
                    f"micromechanics anchor: {exc}"
                ) from exc

        # --- Progressive-damage path ----------------------------------
        if not isinstance(self.enable_progressive_damage, bool):
            raise ValueError(
                f"AnalysisConfig.enable_progressive_damage must be a bool, "
                f"got {self.enable_progressive_damage!r}"
            )
        if self.enable_progressive_damage and self.enable_czm:
            raise ValueError(
                "AnalysisConfig: enable_progressive_damage and enable_czm "
                "cannot both be True (separate nonlinear FE paths)."
            )
        if (
            not isinstance(self.progressive_n_increments, int)
            or isinstance(self.progressive_n_increments, bool)
            or self.progressive_n_increments < 1
        ):
            raise ValueError(
                f"AnalysisConfig.progressive_n_increments must be an int "
                f">= 1, got {self.progressive_n_increments!r}"
            )
        if not (
            isinstance(self.progressive_residual_factor, (int, float))
            and not isinstance(self.progressive_residual_factor, bool)
            and 0.0 < self.progressive_residual_factor < 1.0
        ):
            raise ValueError(
                f"AnalysisConfig.progressive_residual_factor must be in "
                f"(0, 1), got {self.progressive_residual_factor!r}"
            )
        if self.progressive_max_strain is not None and not (
            isinstance(self.progressive_max_strain, (int, float))
            and not isinstance(self.progressive_max_strain, bool)
            and math.isfinite(self.progressive_max_strain)
            and self.progressive_max_strain > 0.0
        ):
            raise ValueError(
                f"AnalysisConfig.progressive_max_strain must be a finite "
                f"positive float when set, got {self.progressive_max_strain!r}"
            )

        # --- Cohesive zone modelling ----------------------------------
        # All CZM fields are no-ops when ``enable_czm`` is False; we
        # still type-check them so misconfigurations surface at
        # construction time rather than mid-solve.
        if not isinstance(self.enable_czm, bool):
            raise ValueError(
                f"AnalysisConfig.enable_czm must be a bool, "
                f"got {self.enable_czm!r}"
            )
        if self.czm_law != "bilinear":
            raise ValueError(
                f"AnalysisConfig.czm_law: only 'bilinear' is supported "
                f"in v1, got {self.czm_law!r}"
            )
        if isinstance(self.czm_interfaces, str):
            if self.czm_interfaces not in ("all", "near_crest"):
                raise ValueError(
                    "AnalysisConfig.czm_interfaces must be 'all', "
                    "'near_crest', or a list of int, got "
                    f"{self.czm_interfaces!r}"
                )
        elif isinstance(self.czm_interfaces, list):
            n_plies = len(self.angles)
            for i, idx in enumerate(self.czm_interfaces):
                if not isinstance(idx, int) or isinstance(idx, bool):
                    raise ValueError(
                        f"AnalysisConfig.czm_interfaces[{i}] must be an "
                        f"int, got {idx!r}"
                    )
                # Valid interior ply interfaces are 0 .. n_plies-2.
                if not (0 <= idx <= n_plies - 2):
                    raise ValueError(
                        f"AnalysisConfig.czm_interfaces[{i}] must be in "
                        f"[0, {n_plies - 2}], got {idx}"
                    )
        else:
            raise ValueError(
                "AnalysisConfig.czm_interfaces must be a string ('all' "
                "or 'near_crest') or a list[int], got "
                f"{type(self.czm_interfaces).__name__}"
            )
        for name in ("czm_GIc", "czm_GIIc", "czm_sigma_max", "czm_tau_max"):
            val = getattr(self, name)
            if val is None:
                continue
            if not (
                isinstance(val, (int, float))
                and not isinstance(val, bool)
                and math.isfinite(val)
                and val > 0.0
            ):
                raise ValueError(
                    f"AnalysisConfig.{name} must be a finite positive "
                    f"float when set, got {val!r}"
                )
        if not (
            isinstance(self.czm_penalty, (int, float))
            and not isinstance(self.czm_penalty, bool)
            and math.isfinite(self.czm_penalty)
            and self.czm_penalty > 0.0
        ):
            raise ValueError(
                f"AnalysisConfig.czm_penalty must be a finite positive "
                f"float, got {self.czm_penalty!r}"
            )
        if not (
            isinstance(self.czm_BK_eta, (int, float))
            and not isinstance(self.czm_BK_eta, bool)
            and math.isfinite(self.czm_BK_eta)
            and self.czm_BK_eta > 0.0
        ):
            raise ValueError(
                f"AnalysisConfig.czm_BK_eta must be a finite positive "
                f"float, got {self.czm_BK_eta!r}"
            )
        if (
            not isinstance(self.czm_n_load_increments, int)
            or isinstance(self.czm_n_load_increments, bool)
            or self.czm_n_load_increments < 1
        ):
            raise ValueError(
                f"AnalysisConfig.czm_n_load_increments must be an int "
                f">= 1, got {self.czm_n_load_increments!r}"
            )
        if not (
            isinstance(self.czm_newton_tol, (int, float))
            and not isinstance(self.czm_newton_tol, bool)
            and math.isfinite(self.czm_newton_tol)
            and self.czm_newton_tol > 0.0
        ):
            raise ValueError(
                f"AnalysisConfig.czm_newton_tol must be a finite positive "
                f"float, got {self.czm_newton_tol!r}"
            )

        # --- Multi-wrinkle override -----------------------------------
        # When ``wrinkles`` is provided, it overrides the named
        # single/dual-wrinkle dispatch.  An empty list is rejected
        # because the intent is ambiguous (use None for the default).
        if self.wrinkles is not None:
            if not isinstance(self.wrinkles, list):
                raise ValueError(
                    "AnalysisConfig.wrinkles must be a list of WrinkleSpec "
                    f"or None, got {type(self.wrinkles).__name__}"
                )
            if len(self.wrinkles) == 0:
                raise ValueError(
                    "AnalysisConfig.wrinkles must contain at least one "
                    "WrinkleSpec; pass None to use the default dispatch."
                )
            for i, spec in enumerate(self.wrinkles):
                if not isinstance(spec, WrinkleSpec):
                    raise ValueError(
                        f"AnalysisConfig.wrinkles[{i}] must be a "
                        f"WrinkleSpec, got {type(spec).__name__}"
                    )
                if not (spec.amplitude > 0 and math.isfinite(spec.amplitude)):
                    raise ValueError(
                        f"AnalysisConfig.wrinkles[{i}].amplitude must be "
                        f"a positive finite float, got {spec.amplitude}"
                    )
                if not (spec.wavelength > 0 and math.isfinite(spec.wavelength)):
                    raise ValueError(
                        f"AnalysisConfig.wrinkles[{i}].wavelength must be "
                        f"a positive finite float, got {spec.wavelength}"
                    )
                if not (spec.width > 0 and math.isfinite(spec.width)):
                    raise ValueError(
                        f"AnalysisConfig.wrinkles[{i}].width must be "
                        f"a positive finite float, got {spec.width}"
                    )
                if (
                    not isinstance(spec.ply_interface, int)
                    or isinstance(spec.ply_interface, bool)
                ):
                    raise ValueError(
                        f"AnalysisConfig.wrinkles[{i}].ply_interface must "
                        f"be an int, got {spec.ply_interface!r}"
                    )
                # WrinklePlacement valid range is [0, n_plies - 2]
                if not (0 <= spec.ply_interface <= n_plies - 2):
                    raise ValueError(
                        f"AnalysisConfig.wrinkles[{i}].ply_interface must "
                        f"be in [0, {n_plies - 2}] (n_plies={n_plies}), "
                        f"got {spec.ply_interface}"
                    )
                if not math.isfinite(spec.phase_offset):
                    raise ValueError(
                        f"AnalysisConfig.wrinkles[{i}].phase_offset must "
                        f"be finite, got {spec.phase_offset}"
                    )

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
                f"{version!r} (expected {CONFIG_VERSION})"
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


# Features that exist only in the FE mesh or the FE solve.  Each entry is
# ``field -> (predicate, why it cannot run on the analytical path)``.
#
# DELIBERATELY ABSENT: ``enable_resin_pocket``.  The crest lens is just as
# FE-only as the rest, but its documented contract (the field comment at
# its definition: "No effect on the analytical path or when
# ``analytical_only=True``") is that it is a *silent no-op* there, and
# ``tests/test_resin_pocket.py::test_analytical_only_skips_pocket`` pins
# that.  Adding it here would change documented behaviour, which is the
# author's call and not a bug fix — see
# ``test_crest_pocket_is_a_documented_no_op`` for the standing record of
# the inconsistency with its three guarded siblings.
#
# ONE definition, consulted from two places: ``AnalysisConfig._validate``
# (construction) and ``WrinkleAnalysis.run`` (after the run-time
# ``analytical_only`` override resolves).  They were previously separate
# per-feature ``if self.analytical_only`` blocks, which left two gaps: a
# run-time ``run(analytical_only=True)`` bypassed every one of them, and
# three features had no guard at either point.  Both let a run report a
# plausible number computed with the requested physics switched off — the
# failure mode this package refuses on principle.
_FE_ONLY_FEATURES: tuple[tuple[str, Callable[[AnalysisConfig], bool], str], ...] = (
    (
        "transverse_mode",
        lambda c: c.transverse_mode != "uniform",
        "the transverse surface only manifests in the mesh; set "
        "transverse_mode='uniform'",
    ),
    (
        "load_state",
        lambda c: c.load_state is not None,
        "the closed-form knockdown is defined for a uniaxial state only; a "
        "general load state is applied through 3-D boundary conditions",
    ),
    (
        "enable_czm",
        lambda c: bool(c.enable_czm),
        "cohesive interfaces are inserted into the mesh; there is no "
        "analytical delamination model",
    ),
    (
        "enable_progressive_damage",
        lambda c: bool(c.enable_progressive_damage),
        "the ply-discount solver steps a load ramp through repeated FE "
        "solves",
    ),
    (
        "enable_surface_resin_pockets",
        lambda c: bool(c.enable_surface_resin_pockets),
        "the surface pockets are an isotropic resin zone in the mesh",
    ),
    (
        "enable_vf_gradient",
        lambda c: bool(c.enable_vf_gradient),
        "the gradient installs per-element materials in the mesh",
    ),
)


def _reject_fe_only_under_analytical(cfg: AnalysisConfig, *, where: str) -> None:
    """Raise if an FE-only feature is requested on the analytical path.

    Parameters
    ----------
    cfg : AnalysisConfig
        The configuration to check.
    where : str
        How the analytical path was selected, quoted back to the user so
        the message names the thing they actually set — ``analytical_only=True``
        at construction, or ``run(analytical_only=True)`` at call time.

    Raises
    ------
    ValueError
        Naming every offending field and why each needs the FE path.  The
        message deliberately contains the phrase "requires the FE path",
        which the per-feature guards this replaced also used and which
        their tests match on — the wording is part of the contract, not
        incidental.
    """
    offenders = [
        (name, why) for name, active, why in _FE_ONLY_FEATURES if active(cfg)
    ]
    if not offenders:
        return
    detail = "; ".join(f"{name} ({why})" for name, why in offenders)
    fields = ", ".join(name for name, _why in offenders)
    raise ValueError(
        f"This config requires the FE path: {detail}. But {where} selects "
        f"the analytical/CLT path, and running anyway would report a "
        f"knockdown computed with {fields} switched off. Set "
        f"analytical_only=False, or disable: {fields}."
    )
