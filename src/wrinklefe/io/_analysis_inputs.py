"""The settings of an analysis, for the NCR summary.

The summary used to state the geometry and the laminate only. Two runs
that differed in the decay floor and the cure temperature carried the same
"as-analyzed" block beside knockdowns of 0.88 and 0.55 (issue #600).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import MISSING, asdict, fields, is_dataclass
from typing import TYPE_CHECKING, Any

from wrinklefe.core.morphology import CLOSED_FORM_SHAPES, SINGLE_BUMP_SHAPES

if TYPE_CHECKING:
    from wrinklefe.analysis import AnalysisConfig

#: Fields the summary states in its own words, and ``verbose``, which
#: changes no result.
_STATED = frozenset({
    "amplitude", "wavelength", "width", "morphology", "loading",
    "material", "angles", "ply_thickness", "manufacturing_process",
    "analytical_only", "applied_strain", "load_state",
    "nx", "ny", "nz_per_ply", "verbose",
})

#: ``field: (label, unit)`` of every other field.
_LABELS: dict[str, tuple[str, str]] = {
    "phase": ("Phase between the two wrinkles", "rad"),
    "decay_floor": ("Decay floor (amplitude kept at the surfaces)", ""),
    "wrinkle_z_position": (
        "Wrinkle position (0 bottom, 1 top)", ""),
    "wrinkled_face": ("Wrinkled face", ""),
    "strip_plies_above": ("Plies between the strip and the wrinkled face", ""),
    "amplitude_profile": (
        "Amplitude profile (finite-element mesh only)", ""),
    "amplitude_profile_decay_length": ("Amplitude profile length", "mm"),
    "amplitude_profile_axis": ("Amplitude profile axis", ""),
    "transverse_mode": ("Shape across the width", ""),
    "transverse_span": ("Span across the width", "mm"),
    "transverse_width": ("Wrinkle half-width across the width", "mm"),
    "interface_1": ("First wrinkle interface", ""),
    "interface_2": ("Second wrinkle interface", ""),
    "wrinkles": ("Wrinkles", ""),
    "domain_length": ("Model length", "mm"),
    "domain_width": ("Model width", "mm"),
    "delta_T": ("Temperature change from the stress-free state", "°C"),
    "solver": ("Linear solver", ""),
    "iterative_rtol": ("Iterative solver tolerance", ""),
    "iterative_maxiter": ("Iterative solver iterations", ""),
    "ilu_drop_tol": ("ILU drop tolerance", ""),
    "ilu_fill_factor": ("ILU fill factor", ""),
    "preconditioner": ("Preconditioner", ""),
    "through_thickness_decay_scale": ("Closed-form decay length", "mm"),
    "kink_band_quadratic_coeff": ("Kink-band quadratic coefficient", ""),
    "penetration_gate": ("Penetration gate", ""),
    "enable_resin_pocket": ("Crest resin pocket", ""),
    "resin_pocket_material": ("Resin pocket material", ""),
    "resin_pocket_graded": ("Graded resin pocket", ""),
    "resin_pocket_height_scale": ("Resin pocket height scale", ""),
    "resin_pocket_length_scale": ("Resin pocket length scale", ""),
    "enable_surface_resin_pockets": ("Surface resin pockets", ""),
    "surface_pocket_side": ("Flat (tool) side", ""),
    "surface_pocket_min_gap": ("Smallest surface pocket", "mm"),
    "surface_transition_plies": ("Transition plies at the flat side", ""),
    "tool_flat_free_face_fraction": ("Amplitude kept at the free face", ""),
    "enable_vf_gradient": ("Fibre volume fraction gradient", ""),
    "vf_nominal": ("Nominal fibre volume fraction", ""),
    "vf_fiber": ("Fibre for the gradient", ""),
    "vf_matrix": ("Matrix for the gradient", ""),
    "vf_max": ("Largest fibre volume fraction", ""),
    "enable_progressive_damage": ("Progressive damage", ""),
    "progressive_n_increments": ("Progressive-damage increments", ""),
    "progressive_residual_factor": ("Residual stiffness factor", ""),
    "progressive_max_strain": ("Progressive-damage strain", ""),
    "enable_czm": ("Cohesive zones", ""),
    "czm_interfaces": ("Cohesive interfaces", ""),
    "czm_law": ("Cohesive law", ""),
    "czm_GIc": ("Mode I toughness", "N/mm"),
    "czm_GIIc": ("Mode II toughness", "N/mm"),
    "czm_sigma_max": ("Interface tensile strength", "MPa"),
    "czm_tau_max": ("Interface shear strength", "MPa"),
    "czm_penalty": ("Interface stiffness", "N/mm³"),
    "czm_BK_eta": ("Mode-mix exponent", ""),
    "czm_n_load_increments": ("Cohesive load increments", ""),
    "czm_newton_tol": ("Cohesive solver tolerance", ""),
}

#: What ``decay_floor`` is for a shape other than ``graded``.
_DECAY_FLOOR_OF = {
    "rod": "Height kept at the far face",
    "strip": "Height kept at the wrinkled face",
}

_Test = Callable[["AnalysisConfig"], bool]

#: Fields that change nothing unless another setting brings them in.
_IN_USE: tuple[tuple[tuple[str, ...], _Test], ...] = (
    (("decay_floor",), lambda c: c.morphology.lower().strip() in (
        "graded", "rod", "strip")),
    (("wrinkled_face", "strip_plies_above"),
     lambda c: c.morphology.lower().strip() in CLOSED_FORM_SHAPES),
    (("amplitude_profile_",), lambda c: c.amplitude_profile != "constant"),
    (("transverse_span", "transverse_width"),
     lambda c: c.transverse_mode != "uniform"),
    (("tool_flat_",), lambda c: c.morphology.lower().strip() == "tool_flat"),
    (("surface_",), lambda c: (
        c.enable_surface_resin_pockets
        or c.morphology.lower().strip() == "tool_flat")),
    (("resin_pocket_",), lambda c: c.enable_resin_pocket),
    (("vf_",), lambda c: c.enable_vf_gradient),
    (("progressive_",), lambda c: c.enable_progressive_damage),
    (("czm_",), lambda c: c.enable_czm),
    (("iterative_", "ilu_", "preconditioner"),
     lambda c: c.solver == "iterative"),
)


def _defaults(config: AnalysisConfig) -> dict[str, Any]:
    """What *config*'s fields would hold had they not been set."""
    from wrinklefe.analysis._config import _mid_interfaces

    out: dict[str, Any] = {}
    for f in fields(config):
        if f.default is not MISSING:
            out[f.name] = f.default
        elif f.default_factory is not MISSING:
            out[f.name] = f.default_factory()
    lower, upper = _mid_interfaces(len(config.angles or ()))
    out.update(
        interface_1=lower, interface_2=upper,
        domain_length=3.0 * config.wavelength,
        enable_surface_resin_pockets=(
            config.morphology.lower().strip() == "tool_flat"),
    )
    return out


def _same(a: Any, b: Any) -> bool:
    if (
        isinstance(a, (int, float)) and isinstance(b, (int, float))
        and not isinstance(a, bool) and not isinstance(b, bool)
    ):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-15)
    return bool(a == b)


def _shown(value: Any, unit: str = "") -> str:
    if isinstance(value, bool):
        return "on" if value else "off"
    if value is None:
        return "automatic"
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return name
    if is_dataclass(value) and not isinstance(value, type):
        return ", ".join(
            f"{key} {_shown(item)}" for key, item in asdict(value).items()
            if item not in (None, 0.0)
        )
    if isinstance(value, (list, tuple)):
        joint = "; " if value and is_dataclass(value[0]) else ", "
        return joint.join(_shown(item) for item in value)
    text = f"{value:.6g}" if isinstance(value, float) else str(value)
    return f"{text} {unit}" if unit else text


def describe_inputs(config: AnalysisConfig, *, finite_elements: bool) -> dict:
    """Everything that sets the numbers, beyond the geometry and laminate.

    Returns a JSON-serialisable block: ``settings``, one ``{name, label,
    value}`` for each setting that is in use and not at its default (the
    load and the mesh of a finite-element run always), and ``config``, the
    whole configuration as :meth:`AnalysisConfig.to_dict` gives it, which
    reproduces the run. ``config`` is ``None`` for one that cannot be
    written down (a penetration gate that is not a preset).
    """
    from wrinklefe.analysis._config import _material_to_jsonable

    settings: list[dict[str, str]] = []

    def add(name: str, label: str, value: str) -> None:
        settings.append({"name": name, "label": label, "value": value})

    add("analytical_only", "Analysis",
        "closed form and finite elements" if finite_elements
        else "closed form only")
    shape = config.morphology.lower().strip()
    if shape in SINGLE_BUMP_SHAPES:
        add("geometry", "Amplitude and wavelength",
            "the full height of the bump and twice its length")
    elif shape in CLOSED_FORM_SHAPES:
        add("geometry", "Amplitude and wavelength",
            "half the height of the bump and its length")
    if finite_elements:
        if config.load_state is not None:
            add("load_state", "Load (N/mm)", _shown(config.load_state))
        else:
            add("applied_strain", "Applied strain",
                f"{100.0 * config.applied_strain:.4g} %")
        add("mesh", "Mesh (length × width × per ply)",
            f"{config.nx} × {config.ny} × {config.nz_per_ply}")

    defaults = _defaults(config)
    for f in fields(config):
        name, value = f.name, getattr(config, f.name)
        if name in _STATED or _same(value, defaults.get(name)):
            continue
        if any(
            name.startswith(prefixes) and not in_use(config)
            for prefixes, in_use in _IN_USE
        ):
            continue
        # A field added later still shows, under its own name.
        label, unit = _LABELS.get(name, (name, ""))
        if name == "decay_floor":
            label = _DECAY_FLOOR_OF.get(shape, label)
        add(name, label, _shown(value, unit))

    card = _material_to_jsonable(config.material) or {}
    if "custom" in card:
        properties = ", ".join(
            f"{key} {_shown(value)}" for key, value in card["custom"].items()
            if key != "name" and value is not None
        )
        add("material", "Properties of this material (not a library one)",
            properties)
    try:
        whole: dict | None = config.to_dict()
    except ValueError:
        whole = None
    return {"settings": settings, "config": whole}
