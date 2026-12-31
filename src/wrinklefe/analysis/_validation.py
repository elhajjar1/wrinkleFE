"""The checks an :class:`AnalysisConfig` runs on itself when it is built.

``AnalysisConfig.__post_init__`` fills in its derived fields and then calls
:func:`validate_config`.  A configuration that gets past it is one the
pipeline can run: every length is positive and finite, every option is one
of its allowed values, and no feature is combined with a path that would
silently ignore it.

There is one function per concern, and :func:`validate_config` calls them
in a fixed order.  The order is part of the behaviour: when several fields
are wrong, it decides which error the user is shown first.  Every check
raises :class:`ValueError` with the field's name and the value it got.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

from wrinklefe.analysis._wrinkle_spec import WrinkleSpec
from wrinklefe.core.laminate import LoadState
from wrinklefe.core.layup import validate_ply_angle
from wrinklefe.core.material import OrthotropicMaterial
from wrinklefe.core.morphology import (
    CLOSED_FORM_SHAPES,
    MORPHOLOGY_PHASES,
    SINGLE_WRINKLE_MODES,
    tool_flat_amplitude_bounds,
)
from wrinklefe.core.penetration_gate import GateParameters
from wrinklefe.core.process import parse_process
from wrinklefe.core.wrinkle import WrinkleSurface3D

if TYPE_CHECKING:
    from wrinklefe.analysis._config import AnalysisConfig


# Sanity bound on the cure-residual temperature change (deg C, issue
# #273).  ``delta_T`` is a *change from the stress-free state*, not an
# absolute temperature, so realistic magnitudes are O(100-200 deg C);
# anything past this is almost always an absolute temperature typed into
# the wrong field.
_DELTA_T_MAX = 1000.0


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
        # Part of the tool_flat morphology, which has a closed-form knockdown.
        lambda c: bool(c.enable_surface_resin_pockets)
        and str(c.morphology).lower().strip() != "tool_flat",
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


def _reject_closed_form_shape_on_fe(cfg: AnalysisConfig) -> None:
    """Raise if the FE path is asked for a shape that has no mesh geometry.

    Not a check of the configuration itself: ``AnalysisConfig(morphology=
    "dent")`` followed by ``run(analytical_only=True)`` is valid. ``run``
    and everything that builds the wrinkle's geometry call it.
    """
    if cfg.morphology not in CLOSED_FORM_SHAPES:
        return
    raise ValueError(
        f"morphology={cfg.morphology!r} has a closed-form knockdown only: "
        "the finite-element mesh has no geometry for it. Use "
        "run(analytical_only=True) or "
        "AnalysisConfig(analytical_only=True). For a finite-element run of "
        "a one-sided wrinkle choose 'tool_flat', which is a different "
        "geometry."
    )


def _validate_laminate(cfg: AnalysisConfig) -> None:
    """Material cards and ply angles."""
    # ``angles`` is filled in __post_init__ before _validate runs.
    assert cfg.angles is not None
    # --- Material cards -------------------------------------------
    # A preset name (or anything else) where a card belongs used to be
    # accepted here and then fail inside run() with "'str' object has
    # no attribute 'E1'". The card's own values are validated when the
    # card is built (OrthotropicMaterial.validate).
    for name in ("material", "resin_pocket_material"):
        card = getattr(cfg, name)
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
    if len(cfg.angles) == 0:
        raise ValueError(
            "AnalysisConfig.angles is empty: give at least one ply angle, "
            "or None for the default layup"
        )
    for i, angle in enumerate(cfg.angles):
        validate_ply_angle(
            float(angle), context=f"AnalysisConfig.angles[{i}] = "
        )


def _validate_wrinkle_geometry(cfg: AnalysisConfig) -> None:
    """The wrinkle's dimensions, morphology and phase, its through-thickness
    position, the amplitude profile and the transverse envelope."""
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
    if not (math.isfinite(cfg.amplitude) and cfg.amplitude >= 0):
        raise ValueError(
            f"AnalysisConfig.amplitude must be finite and >= 0 "
            f"(0 = flat / no wrinkle), got {cfg.amplitude}"
        )
    if not (math.isfinite(cfg.wavelength) and cfg.wavelength > 0):
        # Strictly positive: lambda divides into the closed-form
        # slope (2*pi*A/lambda) and the auto-derived domain_length.
        raise ValueError(
            f"AnalysisConfig.wavelength must be finite and > 0, "
            f"got {cfg.wavelength}"
        )
    if not (math.isfinite(cfg.width) and cfg.width > 0):
        raise ValueError(
            f"AnalysisConfig.width must be finite and > 0, "
            f"got {cfg.width}"
        )
    if not (math.isfinite(cfg.domain_length) and cfg.domain_length > 0):
        raise ValueError(
            f"AnalysisConfig.domain_length must be finite and > 0, "
            f"got {cfg.domain_length}"
        )
    if not (math.isfinite(cfg.domain_width) and cfg.domain_width > 0):
        raise ValueError(
            f"AnalysisConfig.domain_width must be finite and > 0, "
            f"got {cfg.domain_width}"
        )
    if not (math.isfinite(cfg.ply_thickness) and cfg.ply_thickness > 0):
        raise ValueError(
            f"AnalysisConfig.ply_thickness must be finite and > 0, "
            f"got {cfg.ply_thickness}"
        )

    # --- Morphology / phase ---------------------------------------
    # run() resolves morphology by name (possibly lower/strip'd) via
    # WrinkleConfiguration.from_morphology_name; an explicit numeric
    # ``phase`` overrides the named-morphology phase for dual-wrinkle
    # modes but the name is still consumed (single-wrinkle modes and
    # the from_morphology_name fallback both require a known name).
    valid_morphologies = sorted(
        set(MORPHOLOGY_PHASES) | set(SINGLE_WRINKLE_MODES)
        | set(CLOSED_FORM_SHAPES)
    )
    if (
        not isinstance(cfg.morphology, str)
        or cfg.morphology.lower().strip() not in valid_morphologies
    ):
        raise ValueError(
            f"AnalysisConfig.morphology must be one of "
            f"{valid_morphologies}, got {cfg.morphology!r}"
        )
    if cfg.phase is not None and not math.isfinite(float(cfg.phase)):
        raise ValueError(
            f"AnalysisConfig.phase must be finite when set, "
            f"got {cfg.phase}"
        )
    if not (0.0 <= cfg.decay_floor <= 1.0):
        raise ValueError(
            f"AnalysisConfig.decay_floor must be in [0, 1], "
            f"got {cfg.decay_floor}"
        )

    # Single-wrinkle through-thickness position as a fraction of T.
    # Must be a finite float in [0, 1]; NaN and infinities are rejected
    # so they cannot silently shift the decay centre off the laminate.
    try:
        wz_value = float(cfg.wrinkle_z_position)
    except (TypeError, ValueError):
        raise ValueError(
            f"AnalysisConfig.wrinkle_z_position must be a finite float "
            f"in [0, 1], got {cfg.wrinkle_z_position!r}"
        ) from None
    if not math.isfinite(wz_value) or not (0.0 <= wz_value <= 1.0):
        raise ValueError(
            f"AnalysisConfig.wrinkle_z_position must be a finite float "
            f"in [0, 1], got {cfg.wrinkle_z_position!r}"
        )

    # --- Amplitude profile (spatially varying A modulation) -------
    valid_amplitude_profiles = ("constant", "gaussian", "linear")
    if (
        not isinstance(cfg.amplitude_profile, str)
        or cfg.amplitude_profile.lower().strip() not in valid_amplitude_profiles
    ):
        raise ValueError(
            f"AnalysisConfig.amplitude_profile must be one of "
            f"{list(valid_amplitude_profiles)}, got {cfg.amplitude_profile!r}"
        )
    valid_amplitude_profile_axes = ("x", "y")
    if (
        not isinstance(cfg.amplitude_profile_axis, str)
        or cfg.amplitude_profile_axis.lower().strip()
        not in valid_amplitude_profile_axes
    ):
        raise ValueError(
            f"AnalysisConfig.amplitude_profile_axis must be one of "
            f"{list(valid_amplitude_profile_axes)}, "
            f"got {cfg.amplitude_profile_axis!r}"
        )
    if cfg.amplitude_profile_decay_length is not None and not (
        cfg.amplitude_profile_decay_length > 0.0
        and math.isfinite(cfg.amplitude_profile_decay_length)
    ):
        raise ValueError(
            f"AnalysisConfig.amplitude_profile_decay_length must be "
            f"a finite positive float when set, "
            f"got {cfg.amplitude_profile_decay_length}"
        )

    # --- Through-width (transverse) wrinkle surface (#300) --------
    # Reuse WrinkleSurface3D's own mode set so the two never drift.
    if (
        not isinstance(cfg.transverse_mode, str)
        or cfg.transverse_mode not in WrinkleSurface3D._VALID_MODES
    ):
        raise ValueError(
            f"AnalysisConfig.transverse_mode must be one of "
            f"{sorted(WrinkleSurface3D._VALID_MODES)}, "
            f"got {cfg.transverse_mode!r}"
        )
    # span_y / width_y overrides must be positive and finite when set;
    # ``None`` resolves to domain_width and span_y/4 at build time and is
    # therefore always valid.
    if cfg.transverse_span is not None and not (
        cfg.transverse_span > 0.0 and math.isfinite(cfg.transverse_span)
    ):
        raise ValueError(
            f"AnalysisConfig.transverse_span must be a finite positive "
            f"float when set, got {cfg.transverse_span}"
        )
    if cfg.transverse_width is not None and not (
        cfg.transverse_width > 0.0 and math.isfinite(cfg.transverse_width)
    ):
        raise ValueError(
            f"AnalysisConfig.transverse_width must be a finite positive "
            f"float when set, got {cfg.transverse_width}"
        )
    if cfg.transverse_mode != "uniform":
        # The transverse envelope only manifests in the FE mesh, so it is
        # meaningless on the x-only analytical path — fail fast instead of
        # silently ignoring the requested surface.
        # Multi-wrinkle FE and CZM composition with a 3-D surface are out
        # of scope for this first cut — reject the combination up front
        # (issue #300) rather than surprising the user mid-solve.
        if cfg.wrinkles is not None:
            raise NotImplementedError(
                "AnalysisConfig.transverse_mode="
                f"{cfg.transverse_mode!r} is not yet supported together "
                "with a multi-wrinkle 'wrinkles' list. Use a single-"
                "wrinkle config (wrinkles=None) or transverse_mode="
                "'uniform'."
            )
        if cfg.enable_czm:
            raise NotImplementedError(
                "AnalysisConfig.transverse_mode="
                f"{cfg.transverse_mode!r} is not yet supported together "
                "with enable_czm=True. Disable CZM or use "
                "transverse_mode='uniform'."
            )


def _validate_closed_form_shape(cfg: AnalysisConfig) -> None:
    """The shapes with a closed form only (rod, dent, hump, strip): the face
    they are on, the depth of a strip, and what they do not combine with."""
    assert cfg.angles is not None  # set by __post_init__
    shape = cfg.morphology.lower().strip()
    if cfg.wrinkled_face not in ("top", "bottom"):
        raise ValueError(
            f"AnalysisConfig.wrinkled_face must be one of "
            f"['top', 'bottom'], got {cfg.wrinkled_face!r}"
        )
    plies_above = cfg.strip_plies_above
    if shape != "strip" and plies_above is not None:
        raise ValueError(
            f"AnalysisConfig.strip_plies_above={plies_above!r} is for "
            f"morphology='strip' only, got morphology={shape!r}"
        )
    if shape not in CLOSED_FORM_SHAPES:
        if cfg.wrinkled_face != "top":
            instead = {
                "tool_flat": " Use surface_pocket_side, which names the flat "
                             "face and not the wrinkled one.",
                "graded": " Use wrinkle_z_position.",
            }.get(shape, "")
            raise ValueError(
                f"AnalysisConfig.wrinkled_face={cfg.wrinkled_face!r} has no "
                f"effect for morphology={shape!r}: it is for "
                f"{', '.join(CLOSED_FORM_SHAPES)} only.{instead}"
            )
        return

    # --- What these shapes do not combine with --------------------
    if cfg.wrinkles is not None:
        raise ValueError(
            f"AnalysisConfig: morphology={shape!r} is one wrinkle described "
            "by amplitude and wavelength; it is not combinable with a "
            "'wrinkles' list."
        )
    if cfg.penetration_gate is not None:
        raise ValueError(
            f"AnalysisConfig: morphology={shape!r} is not combinable with "
            "penetration_gate, whose penetration D/T was fitted to the half "
            "height of a wave, not to the height of a bump."
        )
    if float(cfg.wrinkle_z_position) != 0.5:
        raise ValueError(
            f"AnalysisConfig.wrinkle_z_position={cfg.wrinkle_z_position} is "
            f"not used for morphology={shape!r}: "
            + ("strip_plies_above and wrinkled_face place the strip."
               if shape == "strip" else "wrinkled_face places the wrinkle.")
        )

    n_plies = len(cfg.angles)
    if shape == "strip":
        if cfg.loading.lower().strip() != "tension":
            raise ValueError(
                "AnalysisConfig: morphology='strip' has a tension knockdown "
                f"only, got loading={cfg.loading!r}. There is no rule and no "
                "test for plies over an internal strip in compression."
            )
        if (
            not isinstance(plies_above, int)
            or isinstance(plies_above, bool)
            or not 1 <= plies_above <= n_plies - 1
        ):
            raise ValueError(
                "AnalysisConfig.strip_plies_above must be an int in "
                f"[1, {n_plies - 1}] for morphology='strip' (the plies "
                f"between the strip and the {cfg.wrinkled_face} face), "
                f"got {plies_above!r}"
            )
        return

    if shape != "rod" and cfg.decay_floor != 0.0:
        raise ValueError(
            f"AnalysisConfig.decay_floor must be 0 for morphology="
            f"{shape!r}, whose far face is flat, got {cfg.decay_floor}"
        )
    if shape != "hump":
        # Nothing would be left of the section, and the bending bound
        # divides by it.
        thickness = n_plies * cfg.ply_thickness
        lost = (1.0 - cfg.decay_floor) * cfg.amplitude
        if lost >= thickness:
            raise ValueError(
                f"AnalysisConfig.amplitude={cfg.amplitude} leaves no section "
                f"under the {shape}: it takes {lost:.6g} mm of a laminate "
                f"{thickness:.6g} mm thick"
            )


def _validate_loading(cfg: AnalysisConfig) -> None:
    """Loading mode and strain, the thermal load, FE-only features asked for
    on the analytical path, and the general load state."""
    # --- Loading --------------------------------------------------
    valid_loadings = ("compression", "tension")
    if (
        not isinstance(cfg.loading, str)
        or cfg.loading.lower().strip() not in valid_loadings
    ):
        raise ValueError(
            f"AnalysisConfig.loading must be one of "
            f"{list(valid_loadings)}, got {cfg.loading!r}"
        )
    if not math.isfinite(cfg.applied_strain):
        raise ValueError(
            f"AnalysisConfig.applied_strain must be finite, "
            f"got {cfg.applied_strain}"
        )
    if cfg.load_state is None:
        tension = cfg.loading.lower().strip() == "tension"
        if (tension and cfg.applied_strain < 0.0) or (
            not tension and cfg.applied_strain > 0.0
        ):
            raise ValueError(
                f"AnalysisConfig.applied_strain = {cfg.applied_strain} "
                f"contradicts loading={cfg.loading!r}: the FE would "
                f"solve in {'compression' if tension else 'tension'} "
                f"while the analytical path reports {cfg.loading}. "
                f"Flip the strain's sign, or omit applied_strain to use "
                f"the loading's default (1 % in that direction)."
            )

    # --- Thermal / cure-residual load (issue #273) ----------------
    if not math.isfinite(cfg.delta_T):
        raise ValueError(
            f"AnalysisConfig.delta_T must be finite, got {cfg.delta_T}"
        )
    if abs(cfg.delta_T) > _DELTA_T_MAX:
        raise ValueError(
            f"AnalysisConfig.delta_T = {cfg.delta_T} deg C is outside "
            f"the supported range |delta_T| <= {_DELTA_T_MAX:.0f}. "
            f"delta_T is the temperature change FROM the stress-free "
            f"(cure) state, not an absolute temperature: a 177 C cure "
            f"taken to 22 C service is delta_T = -155, not -273 or 22."
        )
    # --- FE-only features on the analytical path ------------------
    # One shared definition (``_FE_ONLY_FEATURES``), also consulted by
    # ``run()`` after the run-time override resolves.
    if cfg.analytical_only:
        _reject_fe_only_under_analytical(
            cfg, where="AnalysisConfig(analytical_only=True)",
        )

    # --- General load state (issue #275) --------------------------
    if cfg.load_state is not None:
        ls = cfg.load_state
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
        # Membrane-only: the solver can apply Mx and My, but a wrinkled
        # coupon under a moment has not been checked against anything, and
        # Mxy, Qx and Qy have no mapping.
        for name in ("Mx", "My", "Mxy"):
            if float(getattr(ls, name)) != 0.0:
                raise ValueError(
                    f"AnalysisConfig.load_state.{name}="
                    f"{getattr(ls, name)} is not supported yet: a wrinkled "
                    "laminate under a moment has not been checked (issue "
                    "#275). Use a membrane-only state (Nx/Ny/Nxy)."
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
        if cfg.enable_czm:
            raise ValueError(
                "AnalysisConfig.load_state is not yet combinable with "
                "enable_czm: the CZM path builds its own uniaxial "
                "compression boundary conditions, so the load state "
                "would be silently ignored (issue #275)."
            )
        if cfg.enable_progressive_damage:
            raise ValueError(
                "AnalysisConfig.load_state is not yet combinable with "
                "enable_progressive_damage: that solver ramps a "
                "prescribed displacement to ultimate load, and a "
                "force-controlled load state has no applied_strain to "
                "ramp (issue #275)."
            )


def _validate_placement(cfg: AnalysisConfig) -> None:
    """The interfaces the wrinkles sit at."""
    assert cfg.angles is not None  # set by __post_init__
    # --- Wrinkle placement (interface indices) --------------------
    n_plies = len(cfg.angles)
    for name in ("interface_1", "interface_2"):
        value = getattr(cfg, name)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(
                f"AnalysisConfig.{name} must be an int, got {value!r}"
            )
        if not (0 <= value < n_plies):
            raise ValueError(
                f"AnalysisConfig.{name} must be in [0, {n_plies}) "
                f"(0 <= interface < number of plies), got {value}"
            )


def _validate_mesh_and_solver(cfg: AnalysisConfig) -> None:
    """Mesh counts, the linear solver and the iterative solver's controls."""
    # --- Mesh resolution (structural integers) --------------------
    for name in ("nx", "ny", "nz_per_ply"):
        value = getattr(cfg, name)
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
        not isinstance(cfg.solver, str)
        or cfg.solver.lower().strip() not in valid_solvers
    ):
        raise ValueError(
            f"AnalysisConfig.solver must be one of "
            f"{list(valid_solvers)}, got {cfg.solver!r}"
        )

    # --- Iterative-solver controls (issue #265) -------------------
    # Positive finite CG tolerance.
    if not (
        isinstance(cfg.iterative_rtol, (int, float))
        and not isinstance(cfg.iterative_rtol, bool)
        and math.isfinite(cfg.iterative_rtol)
        and cfg.iterative_rtol > 0.0
    ):
        raise ValueError(
            f"AnalysisConfig.iterative_rtol must be a finite positive "
            f"float, got {cfg.iterative_rtol!r}"
        )
    # Positive integer iteration cap.
    if (
        not isinstance(cfg.iterative_maxiter, int)
        or isinstance(cfg.iterative_maxiter, bool)
        or cfg.iterative_maxiter < 1
    ):
        raise ValueError(
            f"AnalysisConfig.iterative_maxiter must be an int >= 1, "
            f"got {cfg.iterative_maxiter!r}"
        )
    # Non-negative finite ILU drop tolerance.
    if not (
        isinstance(cfg.ilu_drop_tol, (int, float))
        and not isinstance(cfg.ilu_drop_tol, bool)
        and math.isfinite(cfg.ilu_drop_tol)
        and cfg.ilu_drop_tol >= 0.0
    ):
        raise ValueError(
            f"AnalysisConfig.ilu_drop_tol must be a finite float >= 0, "
            f"got {cfg.ilu_drop_tol!r}"
        )
    # Optional ILU fill factor: None or a finite float >= 1.
    if cfg.ilu_fill_factor is not None and not (
        isinstance(cfg.ilu_fill_factor, (int, float))
        and not isinstance(cfg.ilu_fill_factor, bool)
        and math.isfinite(cfg.ilu_fill_factor)
        and cfg.ilu_fill_factor >= 1.0
    ):
        raise ValueError(
            f"AnalysisConfig.ilu_fill_factor must be a finite float "
            f">= 1 or None, got {cfg.ilu_fill_factor!r}"
        )
    valid_preconditioners = ("ilu", "jacobi", "none")
    if (
        not isinstance(cfg.preconditioner, str)
        or cfg.preconditioner.lower().strip() not in valid_preconditioners
    ):
        raise ValueError(
            f"AnalysisConfig.preconditioner must be one of "
            f"{list(valid_preconditioners)}, got {cfg.preconditioner!r}"
        )


def _validate_analytical_model(cfg: AnalysisConfig) -> None:
    """Parameters of the closed-form model: the decay scale, the kink-band
    coefficient, the penetration gate and the manufacturing process."""
    # --- Through-thickness decay scale ----------------------------
    # Optional positive float (mm) overriding the auto formula
    # ``max(wavelength / 2, amplitude)`` used by the graded
    # morphology profile-proportional path.  Must be strictly
    # positive and finite when provided.
    if cfg.through_thickness_decay_scale is not None and not (
        cfg.through_thickness_decay_scale > 0.0
        and math.isfinite(cfg.through_thickness_decay_scale)
    ):
        raise ValueError(
            f"AnalysisConfig.through_thickness_decay_scale must be a "
            f"finite positive float when set, "
            f"got {cfg.through_thickness_decay_scale}"
        )

    # --- Argon-Fleck quadratic coefficient ------------------------
    # Dimensionless non-negative float (0.0 = legacy linear BF).
    if (
        not isinstance(cfg.kink_band_quadratic_coeff, (int, float))
        or isinstance(cfg.kink_band_quadratic_coeff, bool)
        or not math.isfinite(cfg.kink_band_quadratic_coeff)
        or cfg.kink_band_quadratic_coeff < 0.0
    ):
        raise ValueError(
            f"AnalysisConfig.kink_band_quadratic_coeff must be a "
            f"finite float >= 0, "
            f"got {cfg.kink_band_quadratic_coeff!r}"
        )

    # --- Penetration gate -----------------------------------------
    if cfg.penetration_gate is not None and not isinstance(
        cfg.penetration_gate, GateParameters
    ):
        raise ValueError(
            "AnalysisConfig.penetration_gate must be a GateParameters "
            f"or None, got {type(cfg.penetration_gate).__name__}"
        )

    # --- Manufacturing process (issue #445) -----------------------
    # Normalised to the enum's plain string value, so the field stays
    # JSON-native and "wet-layup" / ManufacturingProcess.WET_LAYUP
    # both work.
    try:
        cfg.manufacturing_process = parse_process(
            cfg.manufacturing_process
        ).value
    except ValueError as exc:
        raise ValueError(f"AnalysisConfig.{exc}") from None


def _validate_resin_pockets(cfg: AnalysisConfig) -> None:
    """The resin-pocket zone at the wrinkle and the surface resin pockets."""
    # --- Resin-pocket zone ----------------------------------------
    # Fields are no-ops when ``enable_resin_pocket`` is False; still
    # type-checked so misconfigurations surface at construction time.
    if not isinstance(cfg.enable_resin_pocket, bool):
        raise ValueError(
            f"AnalysisConfig.enable_resin_pocket must be a bool, "
            f"got {cfg.enable_resin_pocket!r}"
        )
    for name in ("resin_pocket_height_scale", "resin_pocket_length_scale"):
        val = getattr(cfg, name)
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
    if not isinstance(cfg.enable_surface_resin_pockets, bool):
        raise ValueError(
            f"AnalysisConfig.enable_surface_resin_pockets must be a "
            f"bool, got {cfg.enable_surface_resin_pockets!r}"
        )
    if cfg.surface_pocket_side not in ("top", "bottom", "both"):
        raise ValueError(
            f"AnalysisConfig.surface_pocket_side must be 'top', "
            f"'bottom' or 'both', got {cfg.surface_pocket_side!r}"
        )
    if cfg.surface_pocket_min_gap is not None and not (
        isinstance(cfg.surface_pocket_min_gap, (int, float))
        and not isinstance(cfg.surface_pocket_min_gap, bool)
        and math.isfinite(cfg.surface_pocket_min_gap)
        and cfg.surface_pocket_min_gap >= 0.0
    ):
        raise ValueError(
            f"AnalysisConfig.surface_pocket_min_gap must be a "
            f"non-negative finite float or None, got "
            f"{cfg.surface_pocket_min_gap!r}"
        )
    if cfg.enable_surface_resin_pockets:
        # Surface pockets are an FE-only material effect; they have no
        # analytical-path knockdown, so an analytical-only run would
        # silently drop them (mirrors the FE-only nature of the crest
        # pocket, but rejected explicitly so it cannot no-op unnoticed).
        # The chosen surface must be tool-flat, i.e. the through-thickness
        # decay must reach 0 there. ``uniform`` never decays (wavy
        # surfaces); ``graded`` with a non-zero floor leaves residual
        # surface waviness.  Name the conflict and the fix.
        morph = (
            cfg.morphology.lower().strip()
            if isinstance(cfg.morphology, str)
            else cfg.morphology
        )
        if morph == "uniform":
            raise ValueError(
                "AnalysisConfig: uniform morphology has wavy outer "
                "surfaces (displacement never decays through the "
                "thickness); surface resin pockets require a tool-flat "
                "morphology. Use 'stack'/'convex'/'concave', or 'graded' "
                "with decay_floor=0."
            )
        if morph == "graded" and cfg.decay_floor > 0.0:
            raise ValueError(
                "AnalysisConfig: graded morphology with decay_floor="
                f"{cfg.decay_floor} leaves the outer surfaces wavy "
                "(the floor is a residual surface amplitude); surface "
                "resin pockets require a tool-flat surface. Set "
                "decay_floor=0 (or use 'stack'/'convex'/'concave')."
            )


def _validate_tool_flat(cfg: AnalysisConfig) -> None:
    """The ``tool_flat`` morphology: its transition plies, its free-face
    fraction and the amplitude its mesh can carry."""
    assert cfg.angles is not None  # set by __post_init__
    # --- tool_flat morphology (issue #371) ------------------------
    # ``surface_transition_plies`` is validated for every config (it is a
    # dataclass field), then the tool_flat-specific geometry bound and
    # combination rules are enforced only when the morphology is selected.
    if (
        not isinstance(cfg.surface_transition_plies, int)
        or isinstance(cfg.surface_transition_plies, bool)
        or cfg.surface_transition_plies < 1
    ):
        raise ValueError(
            f"AnalysisConfig.surface_transition_plies must be an int "
            f">= 1, got {cfg.surface_transition_plies!r}"
        )
    f_free = cfg.tool_flat_free_face_fraction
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
        cfg.morphology.lower().strip()
        if isinstance(cfg.morphology, str)
        else cfg.morphology
    )
    if morph == "tool_flat":
        # Element-inversion bound (verified in the #371 spike): each of
        # the ``surface_transition_plies`` transition elements is
        # squeezed by ``amplitude / surface_transition_plies`` over an
        # element height ``ply_thickness / nz_per_ply`` — over the crest
        # when the top face is pinned, over the shallower trough lobe
        # (``tau * amplitude``) when only the bottom is (issue #469).
        # Reject above a safe 0.8 fraction, naming BOTH remedies.
        n_plies_tf = len(cfg.angles)
        if f_free < 1.0:
            if cfg.surface_pocket_side == "both":
                raise ValueError(
                    "AnalysisConfig: tool_flat_free_face_fraction < 1 "
                    "needs one free face, but surface_pocket_side='both' "
                    "pins both. Pin one face ('top' or 'bottom') or "
                    "set tool_flat_free_face_fraction=1.0."
                )
            if cfg.surface_transition_plies >= n_plies_tf - 1:
                raise ValueError(
                    "AnalysisConfig: tool_flat_free_face_fraction < 1 "
                    "decays the core, but surface_transition_plies="
                    f"{cfg.surface_transition_plies} leaves no core in "
                    f"{n_plies_tf} plies. Use surface_transition_plies "
                    f"<= {n_plies_tf - 2}."
                )
        a_safe, a_core = tool_flat_amplitude_bounds(
            tool_side=cfg.surface_pocket_side,
            surface_transition_plies=cfg.surface_transition_plies,
            ply_thickness=cfg.ply_thickness,
            nz_per_ply=cfg.nz_per_ply,
            wavelength=cfg.wavelength,
            width=cfg.width,
            n_plies=n_plies_tf,
            free_face_fraction=f_free,
        )
        if cfg.amplitude > a_safe:
            need = math.ceil(
                cfg.amplitude * cfg.surface_transition_plies / a_safe
                - 1e-9
            )
            squeezed = (
                "trough-side" if cfg.surface_pocket_side == "bottom"
                else "crest-side"
            )
            raise ValueError(
                "AnalysisConfig: tool_flat amplitude "
                f"{cfg.amplitude:.4g} mm exceeds the safe bound "
                f"{a_safe:.4g} mm — the {squeezed} transition elements "
                "would invert (negative Jacobian). Either increase "
                f"surface_transition_plies to >= {need} "
                f"or reduce amplitude below {a_safe:.4g} mm "
                "(the bound is 0.8 * surface_transition_plies * "
                "ply_thickness / nz_per_ply, divided by the trough "
                "depth fraction when only the bottom face is pinned)."
            )
        if cfg.amplitude > a_core:
            raise ValueError(
                "AnalysisConfig: tool_flat amplitude "
                f"{cfg.amplitude:.4g} mm exceeds the safe bound "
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
        if cfg.wrinkles is not None:
            raise NotImplementedError(
                "AnalysisConfig: tool_flat morphology is single-wrinkle; "
                "it is not yet combinable with the multi-wrinkle "
                "'wrinkles' override (which would ignore the tool-flat "
                "decay). Use a single wrinkle or a different morphology."
            )
        # tool_flat + enable_czm is allowed since issue #453: the CZM
        # path carries the surface-pocket tags onto its cohesive mesh
        # (``WrinkleAnalysis._carry_material_zones``).
        if cfg.transverse_mode != "uniform":
            raise NotImplementedError(
                "AnalysisConfig: tool_flat morphology is not yet "
                "combinable with a non-uniform transverse_mode "
                f"({cfg.transverse_mode!r}); the tool-flat decay is "
                "verified for the x-only wrinkle only."
            )


def _validate_vf_gradient(cfg: AnalysisConfig) -> None:
    """The compaction fibre-volume-fraction gradient."""
    # The morphology, normalised as the tool_flat check normalises it.
    morph = (
        cfg.morphology.lower().strip()
        if isinstance(cfg.morphology, str)
        else cfg.morphology
    )
    # --- Compaction Vf gradient (issue #379) ----------------------
    if not isinstance(cfg.enable_vf_gradient, bool):
        raise ValueError(
            f"AnalysisConfig.enable_vf_gradient must be a bool, "
            f"got {cfg.enable_vf_gradient!r}"
        )
    for name in ("vf_nominal",):
        val = getattr(cfg, name)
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
        isinstance(cfg.vf_max, (int, float))
        and not isinstance(cfg.vf_max, bool)
        and math.isfinite(cfg.vf_max)
        and 0.0 < cfg.vf_max <= 0.9
    ):
        raise ValueError(
            f"AnalysisConfig.vf_max must be a float in (0, 0.9], got "
            f"{cfg.vf_max!r}"
        )
    for name in ("vf_fiber", "vf_matrix"):
        val = getattr(cfg, name)
        if val is not None and not isinstance(val, str):
            raise ValueError(
                f"AnalysisConfig.{name} must be a preset name (str) or "
                f"None, got {val!r}"
            )
    if cfg.enable_vf_gradient:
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
                f"morphology='tool_flat' in v1, got {cfg.morphology!r}. "
                "Only a tool-flat outer envelope conserves the "
                "per-column thickness (and hence the resin mass) under "
                "the compaction rule Vf = vf_nominal * h0/h; an "
                "undulating outer surface would create or destroy "
                "material. Use morphology='tool_flat' (with "
                "surface_pocket_side='both' for the two-caul-plate "
                "case) or disable the Vf gradient."
            )
        if cfg.enable_czm:
            raise NotImplementedError(
                "AnalysisConfig: enable_vf_gradient is not yet "
                "combinable with enable_czm (the per-element Vf "
                "materials and cohesive elements are unverified "
                "together)."
            )
        # Constituents must resolve now, not deep in the mesh path.
        from wrinklefe.core.compaction import VfGradientSpec

        material_name = (
            cfg.material.name if cfg.material is not None else ""
        )
        try:
            VfGradientSpec.for_material(
                material_name,
                fiber=cfg.vf_fiber,
                matrix=cfg.vf_matrix,
                vf_nominal=cfg.vf_nominal,
                vf_max=cfg.vf_max,
            )
        except ValueError as exc:
            raise ValueError(
                f"AnalysisConfig: enable_vf_gradient cannot resolve the "
                f"micromechanics anchor: {exc}"
            ) from exc


def _validate_progressive_damage(cfg: AnalysisConfig) -> None:
    """The progressive-damage path."""
    # --- Progressive-damage path ----------------------------------
    if not isinstance(cfg.enable_progressive_damage, bool):
        raise ValueError(
            f"AnalysisConfig.enable_progressive_damage must be a bool, "
            f"got {cfg.enable_progressive_damage!r}"
        )
    if cfg.enable_progressive_damage and cfg.enable_czm:
        raise ValueError(
            "AnalysisConfig: enable_progressive_damage and enable_czm "
            "cannot both be True (separate nonlinear FE paths)."
        )
    if (
        not isinstance(cfg.progressive_n_increments, int)
        or isinstance(cfg.progressive_n_increments, bool)
        or cfg.progressive_n_increments < 1
    ):
        raise ValueError(
            f"AnalysisConfig.progressive_n_increments must be an int "
            f">= 1, got {cfg.progressive_n_increments!r}"
        )
    if not (
        isinstance(cfg.progressive_residual_factor, (int, float))
        and not isinstance(cfg.progressive_residual_factor, bool)
        and 0.0 < cfg.progressive_residual_factor < 1.0
    ):
        raise ValueError(
            f"AnalysisConfig.progressive_residual_factor must be in "
            f"(0, 1), got {cfg.progressive_residual_factor!r}"
        )
    if cfg.progressive_max_strain is not None and not (
        isinstance(cfg.progressive_max_strain, (int, float))
        and not isinstance(cfg.progressive_max_strain, bool)
        and math.isfinite(cfg.progressive_max_strain)
        and cfg.progressive_max_strain > 0.0
    ):
        raise ValueError(
            f"AnalysisConfig.progressive_max_strain must be a finite "
            f"positive float when set, got {cfg.progressive_max_strain!r}"
        )


def _validate_czm(cfg: AnalysisConfig) -> None:
    """Cohesive zones: the law, the interfaces and the solve's controls."""
    assert cfg.angles is not None  # set by __post_init__
    # --- Cohesive zone modelling ----------------------------------
    # All CZM fields are no-ops when ``enable_czm`` is False; we
    # still type-check them so misconfigurations surface at
    # construction time rather than mid-solve.
    if not isinstance(cfg.enable_czm, bool):
        raise ValueError(
            f"AnalysisConfig.enable_czm must be a bool, "
            f"got {cfg.enable_czm!r}"
        )
    if cfg.czm_law != "bilinear":
        raise ValueError(
            f"AnalysisConfig.czm_law: only 'bilinear' is supported "
            f"in v1, got {cfg.czm_law!r}"
        )
    if isinstance(cfg.czm_interfaces, str):
        if cfg.czm_interfaces not in ("all", "near_crest"):
            raise ValueError(
                "AnalysisConfig.czm_interfaces must be 'all', "
                "'near_crest', or a list of int, got "
                f"{cfg.czm_interfaces!r}"
            )
    elif isinstance(cfg.czm_interfaces, list):
        n_plies = len(cfg.angles)
        for i, idx in enumerate(cfg.czm_interfaces):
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
            f"{type(cfg.czm_interfaces).__name__}"
        )
    for name in ("czm_GIc", "czm_GIIc", "czm_sigma_max", "czm_tau_max"):
        val = getattr(cfg, name)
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
        isinstance(cfg.czm_penalty, (int, float))
        and not isinstance(cfg.czm_penalty, bool)
        and math.isfinite(cfg.czm_penalty)
        and cfg.czm_penalty > 0.0
    ):
        raise ValueError(
            f"AnalysisConfig.czm_penalty must be a finite positive "
            f"float, got {cfg.czm_penalty!r}"
        )
    if not (
        isinstance(cfg.czm_BK_eta, (int, float))
        and not isinstance(cfg.czm_BK_eta, bool)
        and math.isfinite(cfg.czm_BK_eta)
        and cfg.czm_BK_eta > 0.0
    ):
        raise ValueError(
            f"AnalysisConfig.czm_BK_eta must be a finite positive "
            f"float, got {cfg.czm_BK_eta!r}"
        )
    if (
        not isinstance(cfg.czm_n_load_increments, int)
        or isinstance(cfg.czm_n_load_increments, bool)
        or cfg.czm_n_load_increments < 1
    ):
        raise ValueError(
            f"AnalysisConfig.czm_n_load_increments must be an int "
            f">= 1, got {cfg.czm_n_load_increments!r}"
        )
    if not (
        isinstance(cfg.czm_newton_tol, (int, float))
        and not isinstance(cfg.czm_newton_tol, bool)
        and math.isfinite(cfg.czm_newton_tol)
        and cfg.czm_newton_tol > 0.0
    ):
        raise ValueError(
            f"AnalysisConfig.czm_newton_tol must be a finite positive "
            f"float, got {cfg.czm_newton_tol!r}"
        )
    # The penalty stiffness has to be high enough for the law to soften:
    # ``CohesiveProperties`` refuses one that is not.  The same rule is
    # applied here, in the config's own field names, so a sweep or a
    # search fails when the config is built and not inside its first
    # solve.  Only with CZM on, and only when all four law values are
    # known: a card without cohesive values is reported by the run.
    mat = cfg.material
    if cfg.enable_czm and mat is not None:
        sigma = cfg.czm_sigma_max if cfg.czm_sigma_max is not None else mat.sigma_max
        tau = cfg.czm_tau_max if cfg.czm_tau_max is not None else mat.tau_max
        g_i = cfg.czm_GIc if cfg.czm_GIc is not None else mat.GIc
        g_ii = cfg.czm_GIIc if cfg.czm_GIIc is not None else mat.GIIc
        if (
            sigma is not None
            and tau is not None
            and g_i is not None
            and g_ii is not None
        ):
            k_min = max(sigma**2 / (2.0 * g_i), tau**2 / (2.0 * g_ii))
            if not cfg.czm_penalty > k_min:
                raise ValueError(
                    f"AnalysisConfig.czm_penalty = {cfg.czm_penalty:g} is "
                    "too low for a bilinear cohesive law with sigma_max = "
                    f"{sigma:g}, tau_max = {tau:g}, GIc = {g_i:g}, GIIc = "
                    f"{g_ii:g}: damage would start after the interface has "
                    "already failed. czm_penalty must exceed "
                    "max(sigma_max**2 / (2 GIc), tau_max**2 / (2 GIIc)) = "
                    f"{k_min:g}."
                )


def _validate_wrinkle_list(cfg: AnalysisConfig) -> None:
    """The multi-wrinkle override."""
    assert cfg.angles is not None  # set by __post_init__
    n_plies = len(cfg.angles)
    # --- Multi-wrinkle override -----------------------------------
    # When ``wrinkles`` is provided, it overrides the named
    # single/dual-wrinkle dispatch.  An empty list is rejected
    # because the intent is ambiguous (use None for the default).
    if cfg.wrinkles is not None:
        if not isinstance(cfg.wrinkles, list):
            raise ValueError(
                "AnalysisConfig.wrinkles must be a list of WrinkleSpec "
                f"or None, got {type(cfg.wrinkles).__name__}"
            )
        if len(cfg.wrinkles) == 0:
            raise ValueError(
                "AnalysisConfig.wrinkles must contain at least one "
                "WrinkleSpec; pass None to use the default dispatch."
            )
        if cfg.wrinkle_z_position != 0.5:
            raise ValueError(
                "AnalysisConfig.wrinkle_z_position does not apply to a "
                "'wrinkles' list: each wrinkle sits at its own "
                "ply_interface. Leave it at 0.5."
            )
        if cfg.enable_resin_pocket:
            raise ValueError(
                "AnalysisConfig.enable_resin_pocket is not supported with a "
                "multi-wrinkle 'wrinkles' list: the resin lens is sized "
                "from the single-wrinkle amplitude and wavelength, which "
                "describe none of the wrinkles."
            )
        for i, spec in enumerate(cfg.wrinkles):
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


def validate_config(cfg: AnalysisConfig) -> None:
    """Fail fast on physically invalid configuration.

    Called from ``AnalysisConfig.__post_init__`` after defaults
    (``domain_length``, ``material``, ``angles``) have been resolved.  Each
    check raises a :class:`ValueError` naming the offending field and value
    (a :class:`TypeError` for a material field that does not hold a
    material card) so that misconfiguration surfaces at construction
    time rather than as an obscure traceback deep in the solver/mesh
    path.

    The order of the calls below is part of the behaviour: it decides
    which of several errors is reported.
    """
    _validate_laminate(cfg)
    _validate_wrinkle_geometry(cfg)
    _validate_loading(cfg)
    _validate_closed_form_shape(cfg)
    _validate_placement(cfg)
    _validate_mesh_and_solver(cfg)
    _validate_analytical_model(cfg)
    _validate_resin_pockets(cfg)
    _validate_tool_flat(cfg)
    _validate_vf_gradient(cfg)
    _validate_progressive_damage(cfg)
    _validate_czm(cfg)
    _validate_wrinkle_list(cfg)
