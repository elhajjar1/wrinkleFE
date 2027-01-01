"""Streamlit web app for WrinkleFE composite-laminate wrinkle analysis.

Wraps the existing wrinklefe.analysis pipeline in a browser UI: sidebar
inputs feed an AnalysisConfig, the main area shows the wrinkle profile
plot and analysis results.

Run locally:
    streamlit run app.py

Deploy: see docs/internal/DEPLOYMENT_STREAMLIT.md.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import math
import os
import re
import sys
import tempfile
from collections.abc import Callable, MutableMapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib

matplotlib.use("Agg")  # headless backend; required on Streamlit Cloud

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

# Make the src-layout package importable on Streamlit Cloud, which does not
# pip-install the local repo.
_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import usage_tracking  # noqa: E402
from wrinklefe.analysis import (  # noqa: E402
    NO_ZERO_PLY_BASIS,
    AnalysisConfig,
    WrinkleAnalysis,
)
from wrinklefe.core.eccentricity import (  # noqa: E402
    ECCENTRICITY_REGIME_THRESHOLD,
    ONE_SIDED_TROUGH_ADVICE,
    bending_caveat,
)
from wrinklefe.core.laminate import Laminate  # noqa: E402
from wrinklefe.core.layup import check_ply_count, parse_layup  # noqa: E402
from wrinklefe.core.margins import analytical_path  # noqa: E402
from wrinklefe.core.material import MaterialLibrary, OrthotropicMaterial  # noqa: E402
from wrinklefe.core.morphology import (  # noqa: E402
    CLOSED_FORM_SHAPES,
    DECAY_FLOOR_MORPHOLOGIES,
    SINGLE_BUMP_SHAPES,
    WrinkleConfiguration,
    closed_form_envelope,
    graded_floor_warning,
    size_meaning,
    tool_flat_amplitude_bounds,
)
from wrinklefe.core.process import ManufacturingProcess  # noqa: E402
from wrinklefe.core.wrinkle import GaussianSinusoidal  # noqa: E402
from wrinklefe.goalseek import (  # noqa: E402
    DEFAULT_SCAN_POINTS,
    CriticalValueResult,
    _fe_forcing_features,
    find_critical_value,
)
from wrinklefe.io.export import (  # noqa: E402
    COHESIVE_ZONE_CAVEAT,
    CRITICAL_LIMIT_SCOPE,
    FE_STRENGTH_CAVEAT,
    build_analysis_summary,
    render_summary_markdown,
    render_summary_pdf,
)
from wrinklefe.io.permalink import (  # noqa: E402
    QUERY_PARAM as PERMALINK_PARAM,
)
from wrinklefe.io.permalink import (  # noqa: E402
    PermalinkError,
    decode_config,
    permalink_url,
)
from wrinklefe.io.results import (  # noqa: E402
    failure_report_plain,
    per_ply_csv_text,
    per_ply_rows,
)
from wrinklefe.viz import plotly_figs  # noqa: E402
from wrinklefe.viz.style import (  # noqa: E402
    MORPHOLOGY_COLORS,
    TENSION_MECHANISM_COLORS,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="WrinkleFE",
    page_icon=":dna:",
    layout="wide",
)

# Soft acknowledgment gate: shows a one-time cite/star screen and halts the
# app (via st.stop) until the visitor agrees. No-op on later reruns once the
# session is acknowledged. See usage_tracking.py.
usage_tracking.render_gate()

st.title("WrinkleFE — Composite Laminate Wrinkle Analysis")
st.caption(
    "Predicts strength and stiffness knockdown for composite laminates "
    "containing fiber-waviness defects, under in-plane compression or "
    "tension. Interlaminar shear, bending loads and porosity are not "
    "assessed. Configure parameters in the sidebar "
    "and click **Run analysis**."
)

LIB = MaterialLibrary()
MATERIAL_NAMES = sorted(LIB.list_names())
#: Morphologies the comparison runs side by side. They take the same
#: amplitude and wavelength; those of the shapes below mean something else
#: (the full height of a bump and twice its length).
COMPARABLE_MORPHOLOGIES = [
    "stack", "convex", "concave", "uniform", "graded", "tool_flat"]
#: What the morphology selector offers.
MORPHOLOGIES = [*COMPARABLE_MORPHOLOGIES, *CLOSED_FORM_SHAPES]

#: Fewest morphologies a comparison needs to say anything (issue #263).
COMPARE_MIN_MORPHOLOGIES = 2

#: Morphologies pre-selected in the comparison multiselect. The three
#: dual-wrinkle modes: they share a geometry and differ only in phase, so
#: they are the cleanest read on "how much does the morphology assumption
#: cost me?" — and they are what ``compare_morphologies`` defaults to.
COMPARE_DEFAULT_MORPHOLOGIES = ["stack", "convex", "concave"]

CUSTOM_MATERIAL_LABEL = "Custom…"
MATERIAL_OPTIONS = MATERIAL_NAMES + [CUSTOM_MATERIAL_LABEL]

# Field name -> (label, format, step, help) for the custom-material editor.
# Limited to the elastic + strength allowables that drive most analyses;
# hygrothermal/kink-band parameters fall back to the IM7/8552 defaults.
CUSTOM_MAT_ELASTIC_FIELDS = (
    ("E1", "E1 [MPa]", "%.0f"),
    ("E2", "E2 [MPa]", "%.0f"),
    ("E3", "E3 [MPa]", "%.0f"),
    ("G12", "G12 [MPa]", "%.0f"),
    ("G13", "G13 [MPa]", "%.0f"),
    ("G23", "G23 [MPa]", "%.0f"),
    ("nu12", "ν12", "%.3f"),
    ("nu13", "ν13", "%.3f"),
    ("nu23", "ν23", "%.3f"),
)
CUSTOM_MAT_STRENGTH_FIELDS = (
    ("Xt", "Xt [MPa]", "%.1f"),
    ("Xc", "Xc [MPa]", "%.1f"),
    ("Yt", "Yt [MPa]", "%.1f"),
    ("Yc", "Yc [MPa]", "%.1f"),
    ("Zt", "Zt [MPa]", "%.1f"),
    ("Zc", "Zc [MPa]", "%.1f"),
    ("S12", "S12 [MPa]", "%.1f"),
    ("S13", "S13 [MPa]", "%.1f"),
    ("S23", "S23 [MPa]", "%.1f"),
)

# UI-only defaults that have no direct counterpart on AnalysisConfig (the
# layup is a string in the UI but a list of angles in the dataclass; expert
# mode and the custom-material editor name are pure UI state; loading is
# stored as ±applied_strain on the dataclass).
DEFAULT_LAYUP = "[0/45/-45/90]_3s"
DEFAULT_EXPERT_MODE = False
DEFAULT_MATERIAL = "IM7_8552"
# How the laminate was made (issue #445). "unspecified" keeps the pre-#445
# behaviour: no scope warning and an unchanged run-cache key.
DEFAULT_MANUFACTURING_PROCESS = "unspecified"
DEFAULT_CUSTOM_NAME = "custom"
DEFAULT_LOADING = "compression"
DEFAULT_STRAIN_MAG_PCT = 1.0

# Inputs whose defaults live on :class:`AnalysisConfig`. Pulling them from a
# single freshly-constructed instance keeps the UI defaults from silently
# drifting away from the dataclass.
_CFG_DEFAULTS = AnalysisConfig()
DEFAULT_PLY_THICKNESS = _CFG_DEFAULTS.ply_thickness
DEFAULT_AMPLITUDE = _CFG_DEFAULTS.amplitude
DEFAULT_WAVELENGTH = _CFG_DEFAULTS.wavelength
DEFAULT_WIDTH = _CFG_DEFAULTS.width
DEFAULT_MORPHOLOGY = _CFG_DEFAULTS.morphology
DEFAULT_DECAY_FLOOR = _CFG_DEFAULTS.decay_floor
DEFAULT_AMPLITUDE_PROFILE = _CFG_DEFAULTS.amplitude_profile
# The dataclass default for the decay length is ``None`` (falls back to the
# wrinkle width at apply-time). Streamlit's ``number_input`` cannot store
# ``None``, so the sidebar uses the wrinkle-width default as a concrete
# starting value; the run handler still hands ``None`` to ``AnalysisConfig``
# when the user kept the default profile ("constant"), preserving the
# legacy back-compat behaviour.
DEFAULT_AMPLITUDE_PROFILE_DECAY_LENGTH = _CFG_DEFAULTS.width
DEFAULT_AMPLITUDE_PROFILE_AXIS = _CFG_DEFAULTS.amplitude_profile_axis
# Through-width (transverse / y) envelope (#300 / #375). The dataclass
# defaults for the span / width are ``None`` (auto: track the mesh width and
# ``span_y / 4`` respectively). Streamlit's ``number_input`` cannot hold
# ``None``, so the sidebar uses ``0.0`` as the "auto" sentinel — a 0 value is
# threaded back to ``AnalysisConfig`` as ``None``, preserving the auto
# behaviour and round-tripping the default config.
DEFAULT_TRANSVERSE_MODE = _CFG_DEFAULTS.transverse_mode
DEFAULT_TRANSVERSE_SPAN = 0.0
DEFAULT_TRANSVERSE_WIDTH = 0.0
DEFAULT_ANALYTICAL_ONLY = _CFG_DEFAULTS.analytical_only
# Thermal / cure-residual load (issue #273). ``delta_T`` is the
# temperature change FROM the stress-free (cure) state, so a cool-down is
# negative. Honoured on BOTH paths since Stage 2 (CLT thermal resultants;
# FE thermal initial-strain load vector), so the sidebar input — still
# expert-mode — no longer forces the analytical path.
DEFAULT_DELTA_T = _CFG_DEFAULTS.delta_T
DEFAULT_NX = _CFG_DEFAULTS.nx
DEFAULT_NY = _CFG_DEFAULTS.ny
DEFAULT_NZ_PER_PLY = _CFG_DEFAULTS.nz_per_ply

# CZM defaults. The on/off flag, interface placement, Newton tunables
# mirror ``AnalysisConfig``. The toughness/strength fields default to
# the IM7/8552 library values (the default material) so the *Reset to
# defaults* button has a concrete starting point; the actual seed value
# used at render time tracks whichever material the user has selected.
DEFAULT_ENABLE_CZM = _CFG_DEFAULTS.enable_czm
DEFAULT_CZM_INTERFACES = (
    _CFG_DEFAULTS.czm_interfaces
    if isinstance(_CFG_DEFAULTS.czm_interfaces, str)
    else "near_crest"
)
DEFAULT_CZM_LOAD_INCREMENTS = _CFG_DEFAULTS.czm_n_load_increments
DEFAULT_CZM_NEWTON_TOL = _CFG_DEFAULTS.czm_newton_tol
_default_mat_for_czm = LIB.get(DEFAULT_MATERIAL)
DEFAULT_CZM_GIC = (
    float(_default_mat_for_czm.GIc)
    if _default_mat_for_czm.GIc is not None else 0.30
)
DEFAULT_CZM_GIIC = (
    float(_default_mat_for_czm.GIIc)
    if _default_mat_for_czm.GIIc is not None else 0.80
)
DEFAULT_CZM_SIGMA_MAX = float(_default_mat_for_czm.sigma_max)
DEFAULT_CZM_TAU_MAX = float(_default_mat_for_czm.tau_max)

# Surface resin pockets (issue #361). Mirror ``AnalysisConfig`` so the UI
# default cannot drift from the analysis contract; both are exposed via the
# expert-mode sidebar and the Reset button.
DEFAULT_ENABLE_SURFACE_POCKETS = _CFG_DEFAULTS.enable_surface_resin_pockets
DEFAULT_SURFACE_POCKET_SIDE = _CFG_DEFAULTS.surface_pocket_side
# ``tool_flat`` morphology (issue #371): number of surface transition plies
# over which the wrinkle amplitude ramps from the full-amplitude core to the
# pinned flat surface. Mirrors ``AnalysisConfig`` so the UI cannot drift.
DEFAULT_SURFACE_TRANSITION_PLIES = _CFG_DEFAULTS.surface_transition_plies

# The shapes with a closed form only: the face the bump is on, and the
# number of plies between a strip and that face (the configuration has no
# default for it; one ply is valid for every laminate).
DEFAULT_WRINKLED_FACE = _CFG_DEFAULTS.wrinkled_face
DEFAULT_STRIP_PLIES_ABOVE = 1

# --- Inverse goal-seek ("Find acceptable limit", issue #280) -----------------
# The two ways a target can be expressed. Knockdown is the headline case (it
# is what a disposition is usually written against); an absolute MPa allowable
# maps onto the engine's ``target_strength_MPa``.
GS_TARGET_KNOCKDOWN = "Knockdown factor"
GS_TARGET_STRENGTH = "Strength (MPa)"
# Searchable parameters offered in the UI. ``find_critical_value`` accepts any
# float ``AnalysisConfig`` field, but these two are the ones a disposition is
# actually written around, and both have a sidebar widget to seed back.
GS_PARAMETERS = ("amplitude", "wavelength")
GS_PARAMETER_UNITS = {"amplitude": "mm", "wavelength": "mm"}
#: What the sidebar's Amplitude and Wavelength boxes accept.
AMPLITUDE_RANGE = (0.0, 5.0)
WAVELENGTH_RANGE = (1.0, 200.0)
GS_PARAMETER_RANGES = {
    "amplitude": AMPLITUDE_RANGE, "wavelength": WAVELENGTH_RANGE,
}
DEFAULT_GS_PARAMETER = "amplitude"
DEFAULT_GS_TARGET_MODE = GS_TARGET_KNOCKDOWN
DEFAULT_GS_TARGET = 0.85
DEFAULT_GS_TARGET_STRENGTH = 1000.0
# 0.0 is the "auto" sentinel for both bracket bounds — Streamlit's
# ``number_input`` cannot represent an empty value, and the engine derives a
# far better range (laminate thickness, tool_flat and mesh-inversion clamps)
# than a user typically would.
DEFAULT_GS_BRACKET_LO = 0.0
DEFAULT_GS_BRACKET_HI = 0.0
DEFAULT_GS_SCAN_POINTS = DEFAULT_SCAN_POINTS
DEFAULT_GS_RTOL = 1e-3

# Single source of truth used by the "Reset to defaults" button: maps each
# sidebar widget ``key=`` argument to the value it should hold after a reset.
# Keep this aligned with the ``key=`` strings on the widgets below.
DEFAULTS: dict[str, object] = {
    "expert_mode": DEFAULT_EXPERT_MODE,
    "sb_material": DEFAULT_MATERIAL,
    "sb_custom_name": DEFAULT_CUSTOM_NAME,
    "sb_manufacturing_process": DEFAULT_MANUFACTURING_PROCESS,
    "sb_ply_thickness": DEFAULT_PLY_THICKNESS,
    "sb_layup": DEFAULT_LAYUP,
    "sb_amplitude": DEFAULT_AMPLITUDE,
    "sb_wavelength": DEFAULT_WAVELENGTH,
    "sb_width": DEFAULT_WIDTH,
    "sb_morphology": DEFAULT_MORPHOLOGY,
    "sb_decay_floor": DEFAULT_DECAY_FLOOR,
    "sb_wrinkled_face": DEFAULT_WRINKLED_FACE,
    "sb_strip_plies_above": DEFAULT_STRIP_PLIES_ABOVE,
    "sb_amplitude_profile": DEFAULT_AMPLITUDE_PROFILE,
    "sb_amplitude_profile_decay_length": DEFAULT_AMPLITUDE_PROFILE_DECAY_LENGTH,
    "sb_amplitude_profile_axis": DEFAULT_AMPLITUDE_PROFILE_AXIS,
    # Through-width transverse envelope (#300 / #375).
    "sb_transverse_mode": DEFAULT_TRANSVERSE_MODE,
    "sb_transverse_span": DEFAULT_TRANSVERSE_SPAN,
    "sb_transverse_width": DEFAULT_TRANSVERSE_WIDTH,
    "sb_loading": DEFAULT_LOADING,
    "sb_strain_mag_pct": DEFAULT_STRAIN_MAG_PCT,
    "sb_delta_T": DEFAULT_DELTA_T,
    "sb_analytical_only": DEFAULT_ANALYTICAL_ONLY,
    "sb_nx": DEFAULT_NX,
    "sb_ny": DEFAULT_NY,
    "sb_nz_per_ply": DEFAULT_NZ_PER_PLY,
    # CZM
    "sb_enable_czm": DEFAULT_ENABLE_CZM,
    "sb_czm_interfaces": DEFAULT_CZM_INTERFACES,
    "sb_czm_load_increments": DEFAULT_CZM_LOAD_INCREMENTS,
    "sb_czm_newton_tol": DEFAULT_CZM_NEWTON_TOL,
    "sb_czm_GIc": DEFAULT_CZM_GIC,
    "sb_czm_GIIc": DEFAULT_CZM_GIIC,
    "sb_czm_sigma_max": DEFAULT_CZM_SIGMA_MAX,
    "sb_czm_tau_max": DEFAULT_CZM_TAU_MAX,
    # Surface resin pockets — legacy advanced opt-in (issue #361) and the
    # tool_flat morphology's own transition-ply control (issue #371).
    "sb_enable_surface_pockets": DEFAULT_ENABLE_SURFACE_POCKETS,
    "sb_surface_pocket_side": DEFAULT_SURFACE_POCKET_SIDE,
    "sb_surface_transition_plies": DEFAULT_SURFACE_TRANSITION_PLIES,
    # Inverse goal-seek — "Find acceptable limit" (issue #280).
    "sb_gs_parameter": DEFAULT_GS_PARAMETER,
    "sb_gs_target_mode": DEFAULT_GS_TARGET_MODE,
    "sb_gs_target": DEFAULT_GS_TARGET,
    "sb_gs_target_strength": DEFAULT_GS_TARGET_STRENGTH,
    "sb_gs_bracket_lo": DEFAULT_GS_BRACKET_LO,
    "sb_gs_bracket_hi": DEFAULT_GS_BRACKET_HI,
    "sb_gs_scan_points": DEFAULT_GS_SCAN_POINTS,
    "sb_gs_rtol": DEFAULT_GS_RTOL,
    # Morphology comparison (issue #263). A list default is copied on
    # registration below, so Reset cannot hand out the same mutable object.
    "sb_compare_morphologies": COMPARE_DEFAULT_MORPHOLOGIES,
}


#: Sidebar widgets that are drawn with Expert mode off as well. The others
#: keep their value while they are hidden (:func:`_keep_hidden_settings`).
_DRAWN_WITHOUT_EXPERT = frozenset({
    "expert_mode", "sb_material", "sb_manufacturing_process", "sb_layup",
    "sb_amplitude", "sb_wavelength", "sb_loading", "sb_strain_mag_pct",
    "sb_gs_parameter", "sb_gs_target_mode", "sb_gs_target",
    "sb_gs_target_strength", "sb_compare_morphologies",
})

#: Expert settings that the quick estimate uses too: name, unit, and the
#: morphologies that have the setting (``None`` for all of them). The rest
#: are settings of the FE solve, which only Expert mode runs.
_USED_WITHOUT_EXPERT: dict[str, tuple[str, str, tuple[str, ...] | None]] = {
    "sb_ply_thickness": ("ply thickness", " mm", None),
    "sb_width": ("envelope width", " mm", tuple(COMPARABLE_MORPHOLOGIES)),
    "sb_morphology": ("morphology", "", None),
    "sb_decay_floor": ("decay floor", "", DECAY_FLOOR_MORPHOLOGIES),
    "sb_wrinkled_face": ("wrinkled face", "", CLOSED_FORM_SHAPES),
    "sb_strip_plies_above": ("plies above the strip", "", ("strip",)),
    "sb_surface_pocket_side": ("pinned surface", "", ("tool_flat",)),
    "sb_surface_transition_plies": (
        "surface transition plies", "", ("tool_flat",)),
    "sb_delta_T": ("ΔT from cure", " °C", None),
    "sb_gs_bracket_lo": ("limit search from", "", None),
    "sb_gs_bracket_hi": ("limit search to", "", None),
    "sb_gs_scan_points": ("limit search points", "", None),
    "sb_gs_rtol": ("limit search tolerance", "", None),
}


# Permalinks (issue #281). ``PERMALINK_FALLBACK_BASE_URL`` is only used when
# the browser's own address is unavailable (outside a real script run); the
# consumed flag makes an inbound ``?cfg=`` seed the sidebar once per session
# rather than on every rerun -- see ``_consume_permalink`` for why.
PERMALINK_FALLBACK_BASE_URL = "https://wrinklefe.streamlit.app"
_PERMALINK_CONSUMED_KEY = "_permalink_consumed"


# Session-state key and size cap for the manual analysis-result cache that
# replaced ``@st.cache_data`` on the run path (issue #377). Defined up here so
# ``reset_inputs`` can clear the cache; the cache helpers themselves live next
# to ``_run_analysis`` further down.
_RUN_CACHE_KEY = "_run_cache"
_RUN_CACHE_MAX = 4


def reset_inputs() -> None:
    """Restore every sidebar input widget to its default value.

    Writes each :data:`DEFAULTS` entry into :data:`st.session_state` so the
    widget picks up the default on the next rerun. Also drops the run-derived
    state (``results`` / ``cfg_payload``) so the Analyze tab doesn't keep
    rendering the previous run under freshly-defaulted inputs, and clears the
    dynamic custom-material editor keys (``custom_*``), which are seeded from
    the chosen material on each rerun and would otherwise survive the reset
    (issue #374).

    The stored goal-seek result (issue #280) and morphology comparison
    (issue #263) are dropped for the same reason: each belongs to the
    configuration it was computed against, and a Reset replaces that
    configuration wholesale.
    """
    for key, value in DEFAULTS.items():
        # Copy list defaults (the comparison multiselect, issue #263): a
        # bare assignment would hand every reset — and the module
        # constant — the same mutable object.
        st.session_state[key] = list(value) if isinstance(value, list) else value
    # Drop the results and the payload they were computed from so a Reset
    # returns the Analyze tab to its empty state instead of showing a stale
    # run against default inputs.
    # ``_run_cache`` is the manual result cache the run handler consults
    # instead of ``@st.cache_data`` (issue #377); a Reset drops it too so the
    # next run genuinely re-solves rather than replaying a pre-Reset result.
    for run_key in (
        "results", "cfg_payload", "goalseek_result", "goalseek_payload",
        # The morphology comparison (issue #263) belongs to the
        # configuration it was run against, exactly like the goal-seek
        # result above.
        "morph_comparison", "morph_comparison_payloads",
        "morph_comparison_failures",
        "_config_not_loaded", "_config_to_check", "_czm_material_seed",
        _RUN_CACHE_KEY,
    ):
        st.session_state.pop(run_key, None)
    # st.session_state keys are ``str | int``; annotate so the reused loop
    # variable type-checks under the app's mypy gate.
    state_key: str | int
    for state_key in list(st.session_state.keys()):
        if isinstance(state_key, str) and state_key.startswith("custom_"):
            st.session_state.pop(state_key, None)


# Back-compat alias for older call sites.
_reset_sidebar_defaults = reset_inputs


# ---------------------------------------------------------------------------
# Config file I/O (upload / download) — issue #375 app slice.
#
# The download button serialises the current effective ``AnalysisConfig``
# (built from the live sidebar payload) with :meth:`AnalysisConfig.to_json`,
# so a case file round-trips with the CLI ``--config`` / ``--save-config``
# flags. Upload parses a file back into an ``AnalysisConfig`` and *seeds* the
# sidebar widgets from it — the inverse of ``_assemble_cfg_payload``. Seeding
# writes the widget ``session_state`` keys BEFORE the widgets are
# instantiated (a pending-upload object is staged in ``session_state`` and
# applied at the very top of the sidebar, exactly like the Reset callback),
# which is the only way to avoid Streamlit's "cannot be modified after the
# widget is instantiated" error.
# ---------------------------------------------------------------------------


def _clamp(value: float, lo: float, hi: float) -> float:
    """Clamp ``value`` into ``[lo, hi]`` so a seeded widget value can never
    fall outside the widget's own ``min_value`` / ``max_value`` (an
    externally-authored config could carry a physically-valid but
    out-of-widget-range number; clamping keeps the seeding from raising a
    ``StreamlitAPIException`` and crashing the rerun)."""
    return float(min(max(value, lo), hi))


def _angles_to_layup_str(angles: list[float]) -> str:
    """Render a resolved ply-angle list as a layup string the textarea (and
    :func:`parse_layup`) accept, e.g. ``[0, 45, -45, 90]`` -> ``"0, 45, -45,
    90"``. Integer-valued angles print without a trailing ``.0``."""
    return ", ".join(f"{float(a):g}" for a in angles)


def _follow_material(
    state: MutableMapping[str, Any], seeds: dict[str, float]
) -> None:
    """Reset the interface properties when the material changes.

    Streamlit ignores a widget's default once the widget has a value, so
    the toughnesses and strengths kept those of the first material chosen.
    A loaded case keeps its own: loading clears the remembered seeds.
    """
    previous = state.get("_czm_material_seed")
    if previous is not None and previous != seeds:
        state.update(seeds)
    state["_czm_material_seed"] = dict(seeds)


def _hidden_value(key: str) -> Any:
    """The setting of a sidebar widget that this rerun does not draw.

    Streamlit forgets a widget's value after the first rerun that does not
    draw the widget. A value the script writes itself stays.
    """
    if key in st.session_state:
        st.session_state[key] = st.session_state[key]
    return st.session_state.get(key, DEFAULTS[key])


def _keep_hidden_settings() -> None:
    """Keep what was set in Expert mode while it is switched off."""
    for key in [str(k) for k in st.session_state]:
        if key.startswith("custom_") or (
            key in DEFAULTS and key not in _DRAWN_WITHOUT_EXPERT
        ):
            st.session_state[key] = st.session_state[key]


def _expert_settings_in_use() -> list[str]:
    """The settings the quick estimate takes from Expert mode, in words.

    Only those that are not at their default: the page has to name what it
    uses and does not show.
    """
    out = []
    if st.session_state.get("sb_material") == CUSTOM_MATERIAL_LABEL:
        name = _plain_name(str(_hidden_value("sb_custom_name")))
        out.append(f"the properties of material {name}")
    morphology = _hidden_value("sb_morphology")
    for key, (label, unit, needs) in _USED_WITHOUT_EXPERT.items():
        value = _hidden_value(key)
        if value == DEFAULTS[key] or (
            needs is not None and morphology not in needs
        ):
            continue
        shown = f"{value:g}" if isinstance(value, (int, float)) else value
        out.append(f"{label} {shown}{unit}")
    return out


def _seed_material_state(
    material: OrthotropicMaterial | None,
    state: MutableMapping[str, Any],
) -> None:
    """Seed the material widgets from a loaded config's material.

    A library preset (name known and field-for-field equal) selects the
    matching dropdown entry; anything else routes through the custom-material
    editor (``Custom…`` + the ``custom_*`` elastic/strength keys), mirroring
    the sidebar's own custom path. Stale ``custom_*`` keys are cleared first
    so a preset load doesn't inherit a previous custom edit.
    """
    stale_key: str
    for stale_key in [
        k for k in state if isinstance(k, str) and k.startswith("custom_")
    ]:
        state.pop(stale_key, None)
    if material is None:
        state["sb_material"] = DEFAULT_MATERIAL
        return
    if material.name in MATERIAL_NAMES:
        try:
            if LIB.get(material.name).to_dict() == material.to_dict():
                state["sb_material"] = material.name
                return
        except KeyError:
            pass
    # Custom (or a tweaked preset): drive the custom editor.
    state["sb_material"] = CUSTOM_MATERIAL_LABEL
    state["sb_custom_name"] = _plain_name(material.name)
    for fkey, _label, _fmt in (
        CUSTOM_MAT_ELASTIC_FIELDS + CUSTOM_MAT_STRENGTH_FIELDS
    ):
        state[f"custom_{fkey}"] = float(getattr(material, fkey))


#: Interface properties that default to the material's, by config field.
_CZM_FROM_MATERIAL = {
    "czm_GIc": "GIc", "czm_GIIc": "GIIc",
    "czm_sigma_max": "sigma_max", "czm_tau_max": "tau_max",
}


def _seed_state_from_config(
    cfg: AnalysisConfig, state: MutableMapping[str, Any]
) -> None:
    """Seed every sidebar widget ``session_state`` key from ``cfg``.

    The inverse of the sidebar-to-``AnalysisConfig`` mapping used by
    ``_assemble_cfg_payload`` / :func:`_config_from_payload`. Loading a config
    is an expert action (many controls only render in Expert mode), so this
    forces ``expert_mode`` on. Numeric values are clamped to the widgets'
    ranges so an out-of-range external config seeds without crashing.
    """
    state["expert_mode"] = True
    state["sb_manufacturing_process"] = cfg.manufacturing_process
    state["sb_amplitude"] = _clamp(cfg.amplitude, *AMPLITUDE_RANGE)
    state["sb_wavelength"] = _clamp(cfg.wavelength, *WAVELENGTH_RANGE)
    state["sb_width"] = _clamp(cfg.width, 1.0, 200.0)
    state["sb_ply_thickness"] = _clamp(cfg.ply_thickness, 0.05, 1.0)
    if cfg.angles is not None:
        state["sb_layup"] = _angles_to_layup_str(cfg.angles)
    state["sb_morphology"] = cfg.morphology
    state["sb_decay_floor"] = _clamp(cfg.decay_floor, 0.0, 1.0)
    state["sb_wrinkled_face"] = cfg.wrinkled_face
    state["sb_strip_plies_above"] = int(
        cfg.strip_plies_above or DEFAULT_STRIP_PLIES_ABOVE
    )
    # Amplitude profile.
    state["sb_amplitude_profile"] = cfg.amplitude_profile
    state["sb_amplitude_profile_decay_length"] = (
        max(0.0, float(cfg.amplitude_profile_decay_length))
        if cfg.amplitude_profile_decay_length is not None
        else float(DEFAULT_AMPLITUDE_PROFILE_DECAY_LENGTH)
    )
    state["sb_amplitude_profile_axis"] = cfg.amplitude_profile_axis
    # Through-width transverse envelope (0 = auto sentinel).
    state["sb_transverse_mode"] = cfg.transverse_mode
    state["sb_transverse_span"] = (
        max(0.0, float(cfg.transverse_span))
        if cfg.transverse_span is not None
        else 0.0
    )
    state["sb_transverse_width"] = (
        max(0.0, float(cfg.transverse_width))
        if cfg.transverse_width is not None
        else 0.0
    )
    # Loading — sign lives on the radio, magnitude on the number input.
    state["sb_loading"] = cfg.loading
    state["sb_strain_mag_pct"] = _clamp(abs(cfg.applied_strain) * 100.0, 0.0, 5.0)
    # Thermal / cure-residual load — signed (cool-down from cure is negative).
    state["sb_delta_T"] = _clamp(float(cfg.delta_T), -1000.0, 1000.0)
    # Mesh.
    state["sb_nx"] = int(_clamp(cfg.nx, 4, 64))
    state["sb_ny"] = int(_clamp(cfg.ny, 4, 32))
    state["sb_nz_per_ply"] = int(_clamp(cfg.nz_per_ply, 1, 4))
    state["sb_analytical_only"] = bool(cfg.analytical_only)
    # Material.
    _seed_material_state(cfg.material, state)
    # Cohesive zone modelling.
    state["sb_enable_czm"] = bool(cfg.enable_czm)
    if isinstance(cfg.czm_interfaces, str):
        state["sb_czm_interfaces"] = cfg.czm_interfaces
    for name in _CZM_FROM_MATERIAL:
        value = getattr(cfg, name)
        if value is not None:
            state[f"sb_{name}"] = float(value)
        else:
            # The material's own value: do not keep the previous case's.
            state.pop(f"sb_{name}", None)
    state["sb_czm_load_increments"] = int(
        _clamp(cfg.czm_n_load_increments, 5, 100)
    )
    state["sb_czm_newton_tol"] = _clamp(cfg.czm_newton_tol, 1.0e-8, 1.0e-2)
    # Surface resin pockets.
    # tool_flat has its pockets by definition: that is not the opt-in, which
    # would put pockets under the other morphologies of a comparison.
    state["sb_enable_surface_pockets"] = (
        bool(cfg.enable_surface_resin_pockets)
        and cfg.morphology != "tool_flat"
    )
    state["sb_surface_pocket_side"] = cfg.surface_pocket_side
    state["sb_surface_transition_plies"] = int(
        _clamp(cfg.surface_transition_plies, 1, 12)
    )


#: Largest config file the app reads. A saved config is about 2 KB, and one
#: with the longest layup the app accepts about 10 KB.
MAX_CONFIG_BYTES = 64 * 1024


def _parse_uploaded_config(name: str, data: bytes | str) -> AnalysisConfig:
    """Parse uploaded config bytes into an :class:`AnalysisConfig`.

    Dispatches on the filename suffix (``.yaml`` / ``.yml`` -> YAML, else
    JSON) and validates through :meth:`AnalysisConfig.from_dict`, so an
    unknown key or a version mismatch raises a :class:`ValueError` the caller
    surfaces via ``st.error``.  A file over :data:`MAX_CONFIG_BYTES`, or a
    YAML one that repeats a value by reference (``*name``), is refused.
    """
    if len(data) > MAX_CONFIG_BYTES:
        raise ValueError(
            f"The file is {len(data) / 1024:.0f} KB. A saved config is a few "
            f"KB; the app reads at most {MAX_CONFIG_BYTES // 1024} KB."
        )
    text = data.decode("utf-8") if isinstance(data, (bytes, bytearray)) else data
    if Path(name).suffix.lower() in (".yaml", ".yml"):
        import yaml  # type: ignore[import-untyped]

        if any(
            isinstance(event, yaml.AliasEvent)
            for event in yaml.parse(text, Loader=yaml.SafeLoader)
        ):
            raise ValueError(
                "The file repeats a value by reference (a YAML alias such as "
                "*name). Write the value out instead."
            )
        raw = yaml.safe_load(text)
    else:
        raw = json.loads(text)
    if isinstance(raw, dict) and isinstance(raw.get("angles"), list):
        check_ply_count(len(raw["angles"]))
    return AnalysisConfig.from_dict(raw)


#: Settings that do nothing unless another one holds one of these values.
_INERT_UNLESS: tuple[tuple[str, tuple[Any, ...], tuple[str, ...]], ...] = (
    ("enable_czm", (True,), ("czm_",)),
    ("enable_resin_pocket", (True,), ("resin_pocket_",)),
    ("enable_surface_resin_pockets", (True,), ("surface_",)),
    ("enable_progressive_damage", (True,), ("progressive_",)),
    ("solver", ("iterative",), ("iterative_", "ilu_", "preconditioner")),
    ("analytical_only", (False,), ("nx", "ny", "nz_per_ply")),
    ("amplitude_profile", ("gaussian", "linear"), ("amplitude_profile_",)),
    ("morphology", DECAY_FLOOR_MORPHOLOGIES, ("decay_floor",)),
    # The envelope of the others follows from their length, and they have
    # no FE model.
    ("morphology", tuple(COMPARABLE_MORPHOLOGIES), (
        "width", "analytical_only", "nx", "ny", "nz_per_ply")),
    ("morphology", CLOSED_FORM_SHAPES, ("wrinkled_face", "strip_plies_above")),
)
#: Fields that change nothing the app shows.
_NOT_COMPARED = frozenset({"config_version", "verbose"})


def _same_setting(a: Any, b: Any) -> bool:
    """Equal, to the rounding a trip through the widgets introduces."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(
            _same_setting(a[k], b[k]) for k in a
        )
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(
            _same_setting(x, y) for x, y in zip(a, b, strict=True)
        )
    if (
        isinstance(a, (int, float)) and isinstance(b, (int, float))
        and not isinstance(a, bool) and not isinstance(b, bool)
    ):
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-12)
    return bool(a == b)


def _settings_not_loaded(
    loaded: AnalysisConfig, effective: AnalysisConfig | None
) -> list[str]:
    """What the sidebar could not take from a loaded case, one line each.

    Compares the loaded configuration with the one the seeded sidebar
    describes. The app has no control for some settings (multiple wrinkles,
    a combined load, ...) and limits the range of others, and it used to
    drop or clamp them and still say that the case had been opened.
    """
    if effective is None:
        return ["the app cannot run this combination of inputs"]
    theirs, ours = loaded.to_dict(), effective.to_dict()
    for name, attribute in _CZM_FROM_MATERIAL.items():
        if theirs[name] is None:
            theirs[name] = getattr(loaded.material, attribute)
    # The sidebar takes a custom material's name without its Markdown.
    custom = (theirs["material"] or {}).get("custom")
    if custom:
        custom["name"] = _plain_name(str(custom["name"]))

    def inert(name: str) -> bool:
        return any(
            name.startswith(prefixes)
            and theirs.get(switch) not in on and ours.get(switch) not in on
            for switch, on, prefixes in _INERT_UNLESS
        )

    def shown(value: Any) -> str:
        text = json.dumps(value, default=str)
        return text if len(text) <= 60 else text[:57] + "..."

    lines = []
    for name, value in theirs.items():
        if name in _NOT_COMPARED or inert(name):
            continue
        if _same_setting(value, ours.get(name)):
            continue
        if name == "material" and isinstance(value, dict):
            lines.append("material: some properties differ")
            continue
        lines.append(
            f"{name}: {shown(value)} in the file, "
            f"{shown(ours.get(name))} here"
        )
    return lines


def _plain_name(name: str) -> str:
    """A name from a file or link, without Markdown or HTML characters.

    It is shown in Markdown later on, where a link's author could
    otherwise place their own links and images.
    """
    return re.sub(r"[^\w .,/+%-]", "", name)[:80].strip() or "custom"


def _app_base_url() -> str:
    """Where this app is being served, for building an absolute permalink.

    ``st.context.url`` is the browser's own address, so a link built from it
    works wherever the app actually runs -- the hosted deployment, a
    colleague's ``streamlit run`` on localhost, a reverse-proxied internal
    copy. It is unavailable outside a real script run (notably under
    ``AppTest``), so fall back to the public deployment rather than emitting
    a relative link the user would have to assemble by hand.
    """
    try:
        url = str(st.context.url or "")
    except Exception:
        url = ""
    return url or PERMALINK_FALLBACK_BASE_URL


def _consume_permalink(
    params: MutableMapping[str, Any],
    state: MutableMapping[str, Any],
) -> tuple[AnalysisConfig | None, tuple[str, ...], str | None]:
    """Decode an inbound ``?cfg=`` permalink, at most once per session.

    Returns ``(config, warnings, error)``. Exactly one of ``config`` and
    ``error`` is set when a payload was present; both are ``None`` when there
    was nothing to read or it has already been read.

    Two things make this one-shot rather than per-rerun. The parameter is
    deliberately *left in the URL* so the link stays bookmarkable and a
    reload still opens the case -- which means it is still there on every
    rerun, and re-seeding from it would overwrite the visitor's edits every
    time they touched a widget. And a bad payload would re-raise its error on
    every rerun, so the consumed flag is set before the decode, not after it.

    Taking ``params`` and ``state`` as arguments keeps it testable without a
    Streamlit script run.
    """
    if state.get(_PERMALINK_CONSUMED_KEY):
        return None, (), None
    raw = params.get(PERMALINK_PARAM)
    if raw is None:
        # Nothing to consume, and nothing consumed: a permalink pasted into a
        # live session (unlikely, but it costs nothing to allow) still works.
        return None, (), None
    state[_PERMALINK_CONSUMED_KEY] = True
    # Streamlit hands back a list when a parameter is repeated; take the
    # first rather than refusing, so a duplicated parameter degrades to the
    # obvious reading instead of an error page.
    if isinstance(raw, (list, tuple)):
        raw = raw[0] if raw else ""
    try:
        decoded = decode_config(str(raw))
    except PermalinkError as exc:
        logger.warning("rejected inbound permalink: %s", exc)
        return None, (), str(exc)
    return decoded.config, decoded.warnings, None


# ---------------------------------------------------------------------------
# Sidebar helpers
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _hero_schematic() -> bytes:
    """Three-panel cartoon: pristine laminate → wrinkled laminate → strength loss.

    Rendered above the tabs as a 60-second orientation for first-time
    visitors. Static — no parameters, cached forever per session.
    """
    fig, axes = plt.subplots(
        1, 3, figsize=(8.4, 1.95), dpi=110,
        gridspec_kw={"width_ratios": [1.0, 1.3, 0.7]},
    )
    n_plies = 7
    band_h = 0.10
    band_gap = 0.02
    pitch = band_h + band_gap
    # Stylised cartoon hexes (Tailwind-style navy/slate + warning red). Kept
    # as literals on purpose — this hero-strip schematic is a decorative
    # marketing illustration, not a data plot, so it does not pull from the
    # ``wrinklefe.viz.style`` palettes.
    ply_colors = [
        "#1e3a8a", "#cbd5e0", "#1e3a8a", "#cbd5e0",
        "#1e3a8a", "#cbd5e0", "#1e3a8a",
    ]

    # Panel 1 — pristine: stacked horizontal bands.
    ax = axes[0]
    for i in range(n_plies):
        y = (i - (n_plies - 1) / 2) * pitch
        ax.add_patch(plt.Rectangle(
            (-0.85, y - band_h / 2), 1.7, band_h,
            color=ply_colors[i], lw=0,
        ))
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-0.9, 0.9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Pristine laminate", fontsize=9, pad=4)

    # Panel 2 — wrinkled: same bands deformed by a Gaussian-windowed cosine.
    ax = axes[1]
    x = np.linspace(-0.85, 0.85, 240)
    env = np.exp(-(x ** 2) / 0.28 ** 2)
    carrier = 0.10 * env * np.cos(2 * np.pi * x / 0.45)
    p_mid = (n_plies - 1) / 2.0
    for i in range(n_plies):
        y0 = (i - p_mid) * pitch
        # Slight through-thickness decay so the wrinkle "fades" outward.
        decay = 1.0 - 0.40 * abs(i - p_mid) / p_mid
        z_centre = y0 + decay * carrier
        ax.fill_between(
            x, z_centre - band_h / 2, z_centre + band_h / 2,
            color=ply_colors[i], lw=0,
        )
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-0.9, 0.9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Wrinkled laminate", fontsize=9, pad=4)

    # Panel 3 — predicted knockdown: two-bar strength comparison.
    ax = axes[2]
    ax.bar([0], [1.00], color="#94a3b8", width=0.55)
    ax.bar([1], [0.62], color="#dc2626", width=0.55)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0, 1.25)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["pristine", "wrinkled"], fontsize=8)
    ax.set_yticks([])
    ax.text(0, 1.04, "100%", ha="center", fontsize=8)
    ax.text(1, 0.66, "62%", ha="center", fontsize=8)
    ax.text(
        0.5, 1.18, "−38% strength",
        ha="center", fontsize=9, color="#dc2626", fontweight="bold",
    )
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Predicted knockdown", fontsize=9, pad=4)

    fig.subplots_adjust(
        left=0.02, right=0.98, top=0.85, bottom=0.05, wspace=0.30,
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _morphology_schematic(
    morphology: str,
    *,
    amplitude: float,
    wavelength: float,
    width: float,
    decay_floor: float = 0.0,
    wrinkled_face: str = "top",
) -> bytes:
    """Render a cartoon schematic of a morphology as PNG bytes.

    Driven by the user's actual wrinkle geometry — the same
    ``z(x) = A · exp(-(x/w)²) · cos(2πx/λ)`` profile shown on the
    Geometry tab — so the schematic visibly tracks the Amplitude /
    Wavelength / Envelope-width sliders. The Y axis is exaggerated
    relative to the physical aspect ratio so the wave stays visible at
    typical input values, but the visible amplitude and cycle count
    still scale with the sliders within a readable clamp range.

    Caching is intentionally not used: the function is cheap (a small
    matplotlib figure) and the kwargs change on nearly every rerun, so
    a cache hit is unlikely and a stale cached PNG would defeat the
    whole point of tying the cartoon to live values.
    """
    lam = max(float(wavelength), 1e-6)
    w = max(float(width), 1e-6)

    fig, ax = plt.subplots(figsize=(2.6, 1.6), dpi=110)

    # Canvas x ∈ [-1, 1] maps to a window where the gaussian envelope has
    # decayed to ~0.10 either side of the wrinkle centre.
    x_canvas = np.linspace(-1.0, 1.0, 400)
    env = np.exp(-((1.5 * x_canvas) ** 2))

    # Number of carrier cycles across the window scales with w/λ.
    # Bounds widened (was 0.4..10.0) so envelope-width changes across
    # the full slider range (w ∈ [5, 50] mm vs λ ∈ [4, 200] mm) remain
    # visible without saturating against the clamp.
    cycles_in_window = float(np.clip(3.0 * w / lam, 0.3, 20.0))
    phase = 2.0 * np.pi * (cycles_in_window / 2.0) * x_canvas

    # Visual amplitude tracks the physical aspect ratio A/λ (∝ peak
    # fibre slope) so peakier inputs look peakier. Bounds widened (was
    # 0.04..0.28) so the cartoon visibly responds across the full
    # Amplitude slider range (0.05..3.0 mm) instead of saturating
    # almost immediately.
    visual_amp = float(np.clip(8.0 * float(amplitude) / lam, 0.02, 0.6))

    z = visual_amp * env * np.cos(phase)
    z_plus = visual_amp * env * np.cos(phase + np.pi / 2)
    z_minus = visual_amp * env * np.cos(phase - np.pi / 2)

    # Stylised cartoon hexes — this is a decorative line drawing of the
    # morphology, not a data plot, so it intentionally uses literal blue /
    # red instead of pulling from ``wrinklefe.viz.style.MORPHOLOGY_COLORS``.
    blue, red = "#1f77b4", "#d62728"
    if morphology == "stack":
        ax.plot(x_canvas, z + 0.34, color=blue, lw=2.2)
        ax.plot(x_canvas, z - 0.34, color=blue, lw=2.2)
    elif morphology == "convex":
        ax.plot(x_canvas, z + 0.34, color=blue, lw=2.2)
        ax.plot(x_canvas, z_plus - 0.34, color=blue, lw=2.2)
    elif morphology == "concave":
        ax.plot(x_canvas, z + 0.34, color=red, lw=2.2)
        ax.plot(x_canvas, z_minus - 0.34, color=red, lw=2.2)
    elif morphology == "uniform":
        thin = 0.75 * z
        for offset in np.linspace(-0.55, 0.55, 7):
            ax.plot(x_canvas, thin + offset, color=blue, lw=1.4)
    elif morphology == "graded":
        offsets = np.linspace(-0.55, 0.55, 7)
        for offset in offsets:
            raw = 1.0 - abs(offset) / 0.55  # 1 at core, 0 at surfaces
            decay = decay_floor + (1.0 - decay_floor) * raw
            ax.plot(x_canvas, decay * z + offset, color=blue, lw=1.4)
    elif morphology == "tool_flat":
        # Uniform-amplitude core with the outer face(s) pinned exactly flat
        # over a short transition, and amber resin wedges filling the wrinkle
        # troughs just under the flat surface (issue #371). Seven plies:
        # the top ply is flat (tool face), the next two ramp, the core plies
        # carry the full wave, and the bottom face here is left undulating so
        # the flat-vs-wavy contrast reads at a glance.
        offsets = np.linspace(-0.55, 0.55, 7)
        n = len(offsets)
        # decay ramps 0 (top/flat) -> 1 across the top three plies, then
        # stays 1 for the interior.
        top_decays = [0.0, 0.5, 1.0]
        for i, offset in enumerate(offsets):
            k = n - 1 - i  # 0 at the top ply, increasing downward
            decay = top_decays[k] if k < len(top_decays) else 1.0
            ax.plot(x_canvas, decay * z + offset, color=blue, lw=1.4)
        # Amber trough pockets just under the flat top ply: the gap between
        # the flat cap (top offset) and the outermost full-amplitude core ply.
        flat_line = np.full_like(x_canvas, offsets[-1])
        core = z + offsets[-3]  # first full-amplitude ply below the transition
        ax.fill_between(
            x_canvas, core, flat_line, where=core < flat_line,
            facecolor="#e8a33d", alpha=0.55, hatch="xxx",
            edgecolor="#9c6a12", linewidth=0.0,
        )
    elif morphology in CLOSED_FORM_SHAPES:
        _draw_closed_form_shape(
            ax, morphology, x_canvas,
            height=float(np.clip(6.0 * float(amplitude) / lam, 0.08, 0.28)),
            decay_floor=decay_floor,
            up=1.0 if wrinkled_face == "top" else -1.0,
        )

    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-0.85, 0.85)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout(pad=0.1)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _draw_closed_form_shape(
    ax: Any, shape: str, x: np.ndarray, *, height: float, decay_floor: float,
    up: float,
) -> None:
    """Seven plies over a rod, a dent, a hump or a strip, on ``[-1, 1]``.

    *height* is the height of the bump on that canvas and *up* is +1 when
    the wrinkled face is the top one, -1 when it is the bottom one.
    """
    blue, amber = "#1f77b4", "#e8a33d"
    bump = height * np.exp(-((3.0 * x) ** 2))
    # From the wrinkled face to the far one.
    offsets = np.linspace(0.55, -0.55, 7)
    strip_at = 4  # plies between the strip and the wrinkled face
    for k, offset in enumerate(offsets):
        if shape == "strip":
            share = (
                decay_floor + (1.0 - decay_floor) * (k + 0.5) / strip_at
                if k < strip_at else 0.0
            )
        else:
            share = decay_floor + (1.0 - decay_floor) * (1.0 - k / 6.0)
        # A rod and a dent push the plies in, a hump and a strip out.
        sign = -1.0 if shape in ("rod", "dent") else 1.0
        ax.plot(x, up * (offset + sign * share * bump), color=blue, lw=1.4)
    if shape == "rod":
        # The resin beside the rod, up to the flat tool face.
        ax.plot(x, np.full_like(x, up * offsets[0]), color="#555555", lw=1.0)
        ax.fill_between(
            x, up * (offsets[0] - bump), up * offsets[0],
            facecolor=amber, alpha=0.55, linewidth=0.0,
        )
    elif shape == "strip":
        middle = offsets[strip_at - 1] - 0.5 * (offsets[0] - offsets[1])
        inside = np.abs(x) < 0.25
        ax.fill_between(
            x[inside], up * (middle - 0.04), up * (middle + 0.04),
            facecolor=amber, linewidth=0.0,
        )


def _is_tool_flat_morphology(morphology: str, decay_floor: float) -> bool:
    """True when the morphology cures against flat tooling on both faces.

    Surface resin pockets (issue #361) only exist where the
    through-thickness decay reaches exactly zero at the outer surface, so
    the outermost ply is pinned flat and the wrinkle troughs open a gap
    under it.  That holds for the dual-wrinkle modes
    (``stack``/``convex``/``concave``) and for ``graded`` with
    ``decay_floor == 0``; ``uniform`` (no decay) and ``graded`` with a
    non-zero floor leave wavy surfaces.  Mirrors the ``AnalysisConfig``
    validation so the preview never shows a zone an FE run would reject.
    """
    m = (morphology or "").lower().strip()
    # ``tool_flat`` (issue #371) pins the outer face(s) exactly flat by
    # construction — it is the canonical surface-pocket morphology.
    if m == "tool_flat":
        return True
    if m in ("stack", "convex", "concave"):
        return True
    return m == "graded" and abs(float(decay_floor)) < 1e-12


def _through_thickness_cross_section(
    *,
    morphology: str,
    amplitude: float,
    wavelength: float,
    width: float,
    angles: list[float],
    ply_thickness: float,
    decay_floor: float,
    amplitude_profile: str,
    amplitude_profile_decay_length: float | None,
    amplitude_profile_axis: str,
    enable_surface_resin_pockets: bool = False,
    surface_pocket_side: str = "top",
    surface_transition_plies: int = 2,
) -> Figure:
    """Deformed through-thickness (x–z) cross-section of the wrinkled stack.

    Unlike the sidebar cartoon (:func:`_morphology_schematic`, a stylised
    line drawing), this reuses the *real*
    :class:`~wrinklefe.core.morphology.WrinkleConfiguration` deformation
    field — the same one the FE mesh sees via ``apply_to_nodes`` — so the
    section faithfully tracks the active morphology, its through-thickness
    amplitude decay, the dual-wrinkle phase offset, and any in-plane
    amplitude profile. Each ply is drawn as a filled band whose
    mid-surface follows ``z0(p) + dz(x, p)``; the wrinkle-interface plies
    are outlined so the reader can see where the defect is seeded and how
    its amplitude fades toward the free surfaces.

    The wrinkle profiles are centred at ``x = 0`` (matching the Geometry
    tab's mid-surface plot) and the interfaces are resolved exactly as
    :class:`~wrinklefe.analysis.AnalysisConfig` resolves them
    (``mid = n_plies // 2``), so the picture matches what an analysis run
    with these inputs would build.

    When ``enable_surface_resin_pockets`` is set and the morphology is
    tool-flat (:func:`_is_tool_flat_morphology`), the wrinkle troughs just
    under the chosen flat surface(s) are shaded amber: the neat-resin
    pockets of issue #361.  They are rendered analytically as the fill
    between the flat tool line and the deformed outermost *undulating* ply
    — the same kinematic gap ``-w(x)·decay`` that
    :func:`~wrinklefe.core.resin_pocket.compute_surface_resin_blend` tags
    on an FE mesh — so the preview stays responsive (no mesh deform) yet
    faithful (cross-checked against the FE volume in the tests).  The
    total gap area per unit width, per rendered side, is attached to the
    returned figure as ``surface_pocket_gap_area`` (a ``{side: mm²}``
    dict, empty when nothing is drawn) so the caller can caption it; the
    return type is unchanged for backward compatibility.
    """
    n_plies = len(angles)
    prof = GaussianSinusoidal(
        amplitude=float(amplitude),
        wavelength=float(wavelength),
        width=float(width),
        center=0.0,
    )
    # Interface resolution mirrors AnalysisConfig.__post_init__ so the
    # cross-section lines up with an actual analysis of the same inputs.
    mid = n_plies // 2
    i1 = max(0, mid - 1)
    i2 = min(n_plies - 1, mid)
    wc = WrinkleConfiguration.from_morphology_name(
        morphology,
        prof,
        interface1=i1,
        interface2=i2,
        decay_floor=decay_floor,
        amplitude_profile=cast(
            Literal["constant", "gaussian", "linear"], amplitude_profile
        ),
        amplitude_profile_decay_length=amplitude_profile_decay_length,
        amplitude_profile_axis=cast(
            Literal["x", "y"], amplitude_profile_axis
        ),
        # tool_flat (issue #371): the pinned face(s) and the transition-zone
        # width define the pocket geometry; ignored by every other morphology.
        tool_side=cast(
            Literal["top", "bottom", "both"], surface_pocket_side
        ),
        surface_transition_plies=int(surface_transition_plies),
    )

    # x-window matches the mid-surface plot (±3·width captures the
    # Gaussian envelope). Deform every ply boundary in a single
    # vectorised ``apply_to_nodes`` call, at the same heights the FE mesh
    # uses (``WrinkleMesh._node_ply_positions``).
    x_half = 3.0 * max(float(width), 1e-6)
    n_x = 400
    x = np.linspace(-x_half, x_half, n_x)
    t = float(ply_thickness)
    z0 = np.arange(n_plies + 1) * t - n_plies * t / 2.0
    positions = np.clip(np.arange(n_plies + 1) - 0.5, 0.0, n_plies - 1.0)

    x_flat = np.tile(x, n_plies + 1)
    nodes = np.column_stack(
        [x_flat, np.zeros_like(x_flat), np.repeat(z0, n_x)])
    deformed = wc.apply_to_nodes(nodes, np.repeat(positions, n_x), n_plies)
    z_def = deformed[:, 2].reshape(n_plies + 1, n_x)

    cmap = plt.get_cmap("twilight")
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=110)
    for p in range(n_plies):
        colour = cmap(((angles[p] % 180) + 180) % 180 / 180)
        ax.fill_between(
            x, z_def[p], z_def[p + 1],
            color=colour, edgecolor="white", linewidth=0.25,
        )

    # Outline the wrinkle-interface plies for the dual-wrinkle
    # morphologies (stack/convex/concave), which seed the defect at a
    # specific pair of interfaces. The single-wrinkle modes
    # (uniform/graded) displace a broad band, so a single outline would
    # be misleading — their shape is already read from the bands.
    if morphology in ("stack", "convex", "concave"):
        for p in (i1, i2):
            ax.plot(x, z_def[p + 1], color="#d62728", linewidth=1.1)
            ax.plot(x, z_def[p], color="#d62728", linewidth=1.1)

    # --- Surface resin pockets (issue #361, #371) ----------------------
    # Shade the neat-resin zones filling the wrinkle troughs under a
    # tool-flat surface.  The amber wedge is the analytic kinematic gap
    # between the flat tool line and a deformed ply boundary — identical
    # to the gap ``compute_surface_resin_blend`` integrates on an FE mesh
    # (bound by the fidelity tests), drawn here without a mesh deform.
    # Rendered in the bands' own (mm) data coordinates so it lines up with
    # the exaggerated vertical scale.
    #
    # The morphology sets *which* boundary:
    #   - smooth-decay modes (stack/convex/concave, graded floor 0): the
    #     first one inward from the flat face; it carries a small residual
    #     displacement, so the gap is a sub-ply sliver.
    #   - ``tool_flat`` (#371): the amplitude ramps over
    #     ``surface_transition_plies`` plies to the flat surface, so the
    #     outermost boundary with the full amplitude; the vertical stretch
    #     the FE tags across the transition sums to its displacement.
    gap_areas: dict[str, float] = {}
    if enable_surface_resin_pockets and _is_tool_flat_morphology(
        morphology, decay_floor
    ):
        dz_field = z_def - z0[:, None]
        max_disp = float(np.abs(dz_field).max())
        tol = 1.0e-6 * max_disp
        per_boundary = np.abs(dz_field).max(axis=1)
        is_tool_flat = (morphology or "").lower().strip() == "tool_flat"
        moving = np.flatnonzero(
            per_boundary >= (1.0 - 1.0e-6) * max_disp if is_tool_flat
            else per_boundary > tol
        )
        sides = (
            ("top", "bottom")
            if surface_pocket_side == "both"
            else (surface_pocket_side,)
        )
        for side in sides:
            if moving.size == 0:
                continue
            boundary = int(moving.max() if side == "top" else moving.min())
            flat_z = float(z0[boundary])
            deformed_edge = z_def[boundary]
            if side == "top":
                gap = flat_z - deformed_edge
                lower, upper = deformed_edge, np.full_like(x, flat_z)
            else:
                gap = deformed_edge - flat_z
                lower, upper = np.full_like(x, flat_z), deformed_edge
            poly = ax.fill_between(
                x, lower, upper, where=gap > tol,
                facecolor="#e8a33d", alpha=0.55, hatch="xxx",
                edgecolor="#9c6a12", linewidth=0.0, zorder=3,
                label="surface resin pocket" if side == sides[0] else "",
            )
            poly.set_gid(f"surface_resin_{side}")
            gap_areas[side] = float(np.trapezoid(np.maximum(0.0, gap), x))
    # Expose the per-side gap area (mm² per unit width) for the caller's
    # caption without changing the return type (backward compatible).
    setattr(fig, "surface_pocket_gap_area", gap_areas)  # noqa: B010 - not a Figure attribute to mypy

    ax.set_xlim(-x_half, x_half)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("z through thickness [mm]")
    ax.set_title(
        f"{morphology.capitalize()} wrinkle — deformed ply stack "
        f"({n_plies} plies)"
    )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Hero / orientation content — rendered inside the Help tab below.
# Defined here as small helpers so the demo-button click handler can run
# before the tabs declaration (it needs to st.rerun() the whole script).
# ---------------------------------------------------------------------------

_HERO_INTRO_MD = (
    "Carbon-fibre composite parts — aircraft skins, wind blades, pressure "
    "vessels — develop tiny ripples (\"wrinkles\") during layup or cure. "
    "Even a 0.5 mm wrinkle can cut compressive strength by **30–60 %**. "
    "WrinkleFE predicts that loss in seconds so engineers and inspectors "
    "can decide: **scrap, repair, or accept.**"
)


# ---------------------------------------------------------------------------
# Sidebar inputs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SidebarInputs:
    """What the sidebar holds on one rerun of the page.

    :func:`_render_sidebar` draws the widgets and returns one of these.
    Everything below the sidebar reads the inputs from it instead of from
    module-level names, so the code that turns inputs into an analysis
    payload (:func:`_assemble_cfg_payload`) is a plain function of its
    arguments and can be tested without running the app.

    The values are the widgets' own: lengths in mm, the strain as a signed
    percentage, the mesh counts as the FE path would use them.  The three
    ``*_clicked`` flags are true only on the rerun in which that button was
    pressed.
    """

    expert_mode: bool
    material_dict: dict[str, Any]
    manufacturing_process: str
    ply_thickness: float
    layup_str: str
    amplitude: float
    wavelength: float
    width: float
    morphology: str
    decay_floor: float
    amplitude_profile: str
    amplitude_profile_decay_length: float | None
    amplitude_profile_axis: str
    transverse_mode: str
    transverse_span: float | None
    transverse_width: float | None
    enable_surface_pockets: bool
    surface_pocket_side: str
    surface_transition_plies: int
    wrinkled_face: str
    strip_plies_above: int
    loading: str
    applied_strain_pct: float
    delta_T: float
    analytical_only: bool
    nx: int
    ny: int
    nz_per_ply: int
    enable_czm: bool
    czm_GIc: float
    czm_GIIc: float
    czm_sigma_max: float
    czm_tau_max: float
    czm_interfaces_choice: str
    czm_load_increments: int
    czm_newton_tol: float
    surface_pockets_active: bool
    transverse_threaded: bool
    run_clicked: bool
    goalseek_clicked: bool
    gs_parameter: str
    gs_strength_mode: bool
    gs_target: float
    gs_target_strength: float
    gs_bracket_lo: float
    gs_bracket_hi: float
    gs_scan_points: int
    gs_rtol: float
    compare_clicked: bool
    compare_morphologies_selected: list[str]

    @property
    def effective_analytical_only(self) -> bool:
        """Whether a run of the selected morphology skips the FE solve.

        Cohesive zones, surface resin pockets and a non-uniform transverse
        envelope exist only in the FE model, so any of them overrides the
        *Analytical only* checkbox: the alternative is a run that silently
        drops the feature or is rejected in validation. A shape with a
        closed form only has no FE model at all.
        """
        return self.morphology in CLOSED_FORM_SHAPES or (
            bool(self.analytical_only)
            and not bool(self.enable_czm)
            and not self.surface_pockets_active
            and not self.transverse_threaded
        )


def _render_mesh_shear_warning(**fields: Any) -> bool:
    """Warn when the wrinkle would invert elements of the FE mesh, or nearly.

    Returns whether it would.
    """
    try:
        diag = WrinkleAnalysis(
            AnalysisConfig(**fields)).mesh_shear_diagnostics()
    except ValueError:
        return False  # reported when the run is asked for
    if diag.is_safe:
        return False
    limit = diag.amplitude_factor * fields["amplitude"]
    fix = f"amplitude ≤ {limit:.3g} mm"
    if diag.nz_per_ply_safe is not None:
        fix += f" or nz_per_ply ≤ {diag.nz_per_ply_safe}"
    if diag.will_invert:
        st.error(
            "⚠ The FE mesh will invert: the wrinkle dies out over too few "
            f"plies for this amplitude. Set **{fix}**, or use more plies."
        )
    else:
        st.warning(
            "The wrinkle takes up to "
            f"{100.0 * diag.squeeze:.0f} % of the height of an element, "
            f"which distorts the FE mesh. {fix[0].upper()}{fix[1:]} adds "
            "margin."
        )
    return diag.will_invert


def _render_sidebar() -> SidebarInputs:
    """Draw the sidebar and return the inputs it holds on this rerun."""
    with st.sidebar:
        # Apply a pending uploaded config BEFORE any widget is instantiated. The
        # file_uploader (rendered lower down) stages the parsed AnalysisConfig in
        # ``session_state["_pending_config"]`` and reruns; here — at the top of
        # the sidebar, before the widgets exist — we seed their keys, which is
        # the only point Streamlit allows a widget-backed key to be written.
        # An inbound ``?cfg=`` permalink (issue #281) seeds through the same
        # staging slot, so a shared link and an uploaded config file land in the
        # sidebar by one path. Read here, before the pop below, because this is
        # the last point before the widgets exist.
        #
        # The config-file uploader wins a tie: it is an action the visitor just
        # took in this session, where the URL is where they arrived from.
        (
            _permalink_cfg,
            _permalink_warnings,
            _permalink_error,
        ) = _consume_permalink(
            cast("MutableMapping[str, Any]", st.query_params),
            cast("MutableMapping[str, Any]", st.session_state),
        )
        # Feedback renders HERE, at the top of the sidebar, not in the
        # config-file block at the bottom: someone arriving from a link lands at
        # the top, and a message below the fold is a message they never see.
        # Arriving at a silently defaulted sidebar from a shared link is the one
        # outcome that most needs saying out loud.
        if _permalink_error:
            # The plain-English part leads; the decoder's reason (base64, zlib,
            # validation, version) goes in a caption for whoever reports it.
            st.error(
                "That shared link could not be read, so the sidebar is showing "
                "the defaults. It may have been cut short or changed when it was "
                "copied, or made by a newer version of WrinkleFE — ask the sender "
                "for the link again."
            )
            # Plain text: the reason quotes the link, whose author could
            # otherwise put links and images of their own on this page.
            st.text(f"Details: {_permalink_error[:300]}")
        _permalink_applied = False
        if _permalink_cfg is not None:
            st.session_state.setdefault("_pending_config", _permalink_cfg)
            # ``setdefault`` lost the tie if an upload was already staged; only
            # announce the shared case if it is the one actually being applied.
            _permalink_applied = (
                st.session_state.get("_pending_config") is _permalink_cfg
            )

        _pending_config = st.session_state.pop("_pending_config", None)
        if _pending_config is not None:
            _seed_state_from_config(
                _pending_config, cast("MutableMapping[str, Any]", st.session_state)
            )
            # Drop any prior run so the Analyze tab doesn't show stale results
            # under the freshly-loaded inputs (issue #374 semantics).
            for _run_key in ("results", "cfg_payload", "_config_not_loaded"):
                st.session_state.pop(_run_key, None)
            st.session_state["_config_loaded_toast"] = True
            # Compared with the seeded sidebar at the end of this run.
            st.session_state["_config_to_check"] = _pending_config
            # Keep the loaded interface toughnesses: see _follow_material.
            st.session_state.pop("_czm_material_seed", None)

        if _permalink_applied:
            # The generic "Config loaded" success lives in the bottom block,
            # where it suits a file the visitor just uploaded from there. A
            # link's visitor is up here.
            st.session_state.pop("_config_loaded_toast", None)
            st.info(
                "Opened a shared case — the sidebar holds the inputs from the "
                "link. Results are not part of a link: click **Run analysis**."
            )
        for _permalink_warning in _permalink_warnings:
            st.warning(_permalink_warning)
        _not_loaded = st.session_state.get("_config_not_loaded")
        if _not_loaded:
            st.error(
                "**This is not the case you opened.** The app could not take "
                "these settings from it, so its results will differ. Run it "
                "with the Python package or the command line instead."
            )
            st.text("\n".join(_not_loaded))

        # Same mechanism for "Apply this limit to the sidebar" (issue #280): the
        # Analyze tab stages ``(parameter, value)`` and reruns, and the geometry
        # widget key is seeded here, before the widget exists. A limit outside
        # the widget's own range is not offered for applying.
        _pending_gs_apply = st.session_state.pop("_pending_gs_apply", None)
        if _pending_gs_apply is not None:
            _gs_apply_param, _gs_apply_value = _pending_gs_apply
            if _gs_apply_param in GS_PARAMETERS:
                st.session_state[f"sb_{_gs_apply_param}"] = float(
                    _gs_apply_value
                )

        expert_mode = st.toggle(
            "Expert mode", value=DEFAULT_EXPERT_MODE, key="expert_mode",
            help=(
                "**Off (default)** — simplified sidebar with the essentials: "
                "material, layup, amplitude, wavelength, loading, strain. "
                "Runs are analytical only. Anything else you set in Expert "
                "mode stays in use and is listed below this switch; *Reset "
                "to defaults* clears it.\n\n"
                "**On** — full controls: ply thickness, envelope width, "
                "morphology selector, custom-material editor, decay floor, "
                "mesh density, and the full FE solve toggle."
            ),
        )

        if not expert_mode:
            _keep_hidden_settings()
            _in_use = _expert_settings_in_use()
            if _in_use:
                st.info(
                    "**Set in Expert mode and still in use:** "
                    + ", ".join(_in_use)
                    + ". Switch Expert mode on to change them, or use *Reset "
                    "to defaults*."
                )

        st.markdown("**Material & layup**")
        _material_options = (
            MATERIAL_OPTIONS
            if expert_mode
            or st.session_state.get("sb_material") == CUSTOM_MATERIAL_LABEL
            else MATERIAL_NAMES
        )
        default_idx = (
            _material_options.index(DEFAULT_MATERIAL)
            if DEFAULT_MATERIAL in _material_options else 0
        )
        material_choice = st.selectbox(
            "Material", _material_options, index=default_idx,
            key="sb_material",
            help=(
                "Pick a built-in carbon/epoxy or glass/epoxy system."
                + (
                    f" Choose **{CUSTOM_MATERIAL_LABEL}** to enter your own "
                    "ply properties."
                    if expert_mode else
                    " Switch on **Expert mode** at the top of the sidebar to "
                    "enter custom ply properties."
                )
            ),
        )

        if expert_mode and material_choice == CUSTOM_MATERIAL_LABEL:
            # Seed the custom editor from a sensible default so users only have
            # to override the values they care about.
            _seed_name = (
                "IM7_8552" if "IM7_8552" in MATERIAL_NAMES else MATERIAL_NAMES[0]
            )
            _seed = LIB.get(_seed_name)
            with st.expander("Custom material properties", expanded=True):
                st.caption(
                    "Defaults are seeded from "
                    f"**{_seed_name}**. Hygrothermal coefficients, gamma_Y and "
                    "LaRC parameters fall back to those defaults — only the "
                    "elastic constants and strength allowables below are "
                    "exposed here."
                )
                custom_name = st.text_input(
                    "Material name", value=DEFAULT_CUSTOM_NAME, max_chars=64,
                    key="sb_custom_name",
                    help="Free-text label used in exports and plots.",
                )
                st.markdown("*Elastic constants*")
                elastic_vals: dict[str, float] = {}
                elastic_cols = st.columns(3)
                for i, (key, label, fmt) in enumerate(CUSTOM_MAT_ELASTIC_FIELDS):
                    col = elastic_cols[i % 3]
                    seed_val = float(getattr(_seed, key))
                    step = 0.01 if key.startswith("nu") else 100.0
                    elastic_vals[key] = col.number_input(
                        label, min_value=0.0, value=seed_val,
                        step=step, format=fmt, key=f"custom_{key}",
                    )
                st.markdown("*Strength allowables*")
                strength_vals: dict[str, float] = {}
                strength_cols = st.columns(3)
                for i, (key, label, fmt) in enumerate(CUSTOM_MAT_STRENGTH_FIELDS):
                    col = strength_cols[i % 3]
                    seed_val = float(getattr(_seed, key))
                    strength_vals[key] = col.number_input(
                        label, min_value=0.0, value=seed_val,
                        step=1.0, format=fmt, key=f"custom_{key}",
                    )

            # Inherit non-exposed fields from the seed material.
            material_dict = _seed.to_dict()
            material_dict.update(elastic_vals)
            material_dict.update(strength_vals)
            material_dict["name"] = custom_name.strip() or "custom"
        elif material_choice == CUSTOM_MATERIAL_LABEL:
            # Entered in Expert mode; the editor is hidden, not cleared.
            material_dict = LIB.get(DEFAULT_MATERIAL).to_dict()
            for key, _label, _fmt in (
                CUSTOM_MAT_ELASTIC_FIELDS + CUSTOM_MAT_STRENGTH_FIELDS
            ):
                material_dict[key] = float(
                    st.session_state.get(f"custom_{key}", material_dict[key])
                )
            material_dict["name"] = (
                str(_hidden_value("sb_custom_name")).strip() or "custom"
            )
        else:
            material_dict = LIB.get(material_choice).to_dict()

        _process_values = [p.value for p in ManufacturingProcess]
        manufacturing_process = st.selectbox(
            "Manufacturing process", _process_values,
            index=_process_values.index(DEFAULT_MANUFACTURING_PROCESS),
            format_func=lambda v: ManufacturingProcess(v).label,
            key="sb_manufacturing_process",
            help=(
                "How the laminate was made. The knockdown models have been "
                "validated on prepreg laminates (autoclave, press and "
                "vacuum-bag cures); any other process, wet lay-up included, "
                "is flagged as outside the validated scope (issue #445). "
                "Reporting only: no number changes."
            ),
        )

        if expert_mode:
            ply_thickness = st.number_input(
                "Ply thickness [mm]",
                min_value=0.05, max_value=1.0,
                value=DEFAULT_PLY_THICKNESS, step=0.01,
                key="sb_ply_thickness",
                help=(
                    "Thickness of one ply in mm. Default 0.183 mm matches "
                    "CYCOM X850/T800. Total laminate thickness = ply_thickness × "
                    "number of plies in the layup."
                ),
            )
        else:
            ply_thickness = float(_hidden_value("sb_ply_thickness"))
        layup_str = st.text_area(
            "Layup",
            value=DEFAULT_LAYUP, height=80,
            key="sb_layup",
            help=(
                "Accepts contracted notation like `[0/45/-45/90]_3s` "
                "or an explicit comma-separated list of angles in degrees.\n\n"
                "**Contracted notation** — sublaminate in square brackets, "
                "plies separated by `/`, optional repeat count and trailing "
                "`s` for symmetry:\n\n"
                "| Input | Expanded plies |\n"
                "|---|---|\n"
                "| `[0/45/-45/90]_3s` | `0/45/-45/90` × 3 then mirrored — "
                "**24 plies** (default quasi-isotropic) |\n"
                "| `[0/±45/90]s` | `0,45,-45,90` mirrored — **8 plies** |\n"
                "| `[0_2/90]_2` | `0,0,90` × 2 — **6 plies** |\n"
                "| `[±30]_2` | `30,-30` × 2 — **4 plies** |\n\n"
                "Modifiers:\n"
                "- `±θ` expands to `θ, -θ` (two plies).\n"
                "- `θ_n` repeats a single ply *n* times (e.g. `0_4` ⇒ four 0° plies).\n"
                "- `_n` after the bracket repeats the whole sublaminate *n* times.\n"
                "- Trailing `s` mirrors the stack to enforce symmetry.\n\n"
                "**Explicit list** — comma-, semicolon-, or newline-separated "
                "angles, e.g. `0, 45, -45, 90, 90, -45, 45, 0`. Both forms can be "
                "edited freely in the textarea above."
            ),
        )
        try:
            parse_layup(layup_str)
        except ValueError as _layup_exc:
            st.error(f"Could not parse layup: {_layup_exc}")

        st.markdown("**Wrinkle geometry**")
        amplitude = st.number_input(
            "Amplitude A [mm]",
            min_value=AMPLITUDE_RANGE[0], max_value=AMPLITUDE_RANGE[1],
            value=DEFAULT_AMPLITUDE, step=0.01,
            key="sb_amplitude",
            help=(
                "Half-amplitude A [mm]: peak displacement of the wrinkled "
                "mid-surface from the flat reference, so "
                "z(x) = A·cos(2π x / λ) and the peak-to-trough height is 2A. "
                "Measure from a cross-section micrograph as "
                "A = (z_max − z_min) / 2. For the *rod*, *dent* and *hump* "
                "morphologies A is the full height of the bump."
            ),
        )
        wavelength = st.number_input(
            "Wavelength λ [mm]",
            min_value=WAVELENGTH_RANGE[0], max_value=WAVELENGTH_RANGE[1],
            value=DEFAULT_WAVELENGTH, step=0.5,
            key="sb_wavelength",
            help=(
                "Wavelength λ [mm]: spatial period of the "
                "cos(2π(x − x₀)/λ) carrier (crest-to-crest distance). "
                "Must be > 0. Larger λ at fixed A lowers the peak fibre "
                "angle θ_max ≈ arctan(2πA/λ). For the *rod*, *dent* and "
                "*hump* morphologies λ is twice the length of the bump; for "
                "*strip* it is its length."
            ),
        )
        # The selector is drawn further down; its value is already known.
        _shape = str(st.session_state.get("sb_morphology", DEFAULT_MORPHOLOGY))
        if _shape in CLOSED_FORM_SHAPES:
            # Its envelope follows from λ, so it has no box of its own.
            width = float(_hidden_value("sb_width"))
            st.caption(
                f"For a *{_shape}*, A is "
                + ("the full height of the bump and λ twice its length"
                   if _shape in SINGLE_BUMP_SHAPES
                   else "half the height of the bump and λ its length")
                + ". The envelope width follows from λ: "
                f"{closed_form_envelope(_shape, float(wavelength)):g} mm."
            )
        elif expert_mode:
            width = st.number_input(
                "Envelope width w [mm]",
                min_value=1.0, max_value=200.0,
                value=DEFAULT_WIDTH, step=0.5,
                key="sb_width",
                help=(
                    "Envelope decay length w [mm] about the centre x₀: "
                    "Gaussian 1/e scale in exp(−(x−x₀)²/w²). Smaller w "
                    "localises the wrinkle to a few wavelengths near x₀. "
                    "Must be > 0."
                ),
            )
        else:
            width = float(_hidden_value("sb_width"))

        st.markdown(
            "**Morphology & loading**" if expert_mode else "**Loading**"
        )
        if expert_mode:
            _morph_default_idx = (
                MORPHOLOGIES.index(DEFAULT_MORPHOLOGY)
                if DEFAULT_MORPHOLOGY in MORPHOLOGIES else 0
            )
            morphology = st.selectbox(
                "Morphology", MORPHOLOGIES, index=_morph_default_idx,
                key="sb_morphology",
                help=(
                    "Wrinkle shape pattern through the laminate thickness. The cartoon "
                    "below the dropdown shows the active choice; switch values to see "
                    "the others.\n\n"
                    "**Dual-wrinkle modes** — *two* wrinkles offset by phase φ "
                    "between their centrelines (Jin et al. 2026). Through-thickness "
                    "amplitude decays linearly from the interface plies to zero at "
                    "the outer surfaces:\n"
                    "- *stack* (φ = 0): peaks aligned. M_f = 1.0 — dual-wrinkle "
                    "baseline.\n"
                    "- *convex* (φ = π/2): interface bulges outward. M_f < 1 — "
                    "*least* damaging in compression.\n"
                    "- *concave* (φ = −π/2): interface pinches inward. M_f > 1 — "
                    "*most* damaging in compression.\n\n"
                    "**Single-wrinkle modes** — *one* wrinkle, varying through-thickness "
                    "amplitude:\n"
                    "- *uniform*: full amplitude on *every* ply (no decay). M_f = 1.0 "
                    "but unlike *stack* the outer-surface plies are also displaced.\n"
                    "- *graded*: linear decay from wrinkle core to surfaces, controlled "
                    "by the **Decay floor** slider (0 = full decay, 1 = none).\n"
                    "- *tool_flat*: full-amplitude core with the outer face(s) pinned "
                    "exactly flat over a short transition, cured against rigid tooling "
                    "/ a caul sheet. Shares *uniform*'s M_f = 1.0 and analytical "
                    "knockdown, but the pinned-flat surface fills the wrinkle troughs "
                    "with *significant* surface resin pockets (auto-enabled). Its side "
                    "and transition-ply controls appear directly below.\n\n"
                    "**One bump, closed form only** — no FE model has these "
                    "shapes, so they run on the analytical path. In "
                    "compression the knockdown is the lower of the kink-band "
                    "value and a bending bound:\n"
                    "- *rod*: a wrinkle over a rod on the tool, with a resin "
                    "pocket at that face; largest there and fading to the "
                    "**Decay floor** at the far face.\n"
                    "- *dent*: a dent in one face; the section is thinner "
                    "there.\n"
                    "- *hump*: a hump on one face; the section is thicker "
                    "there.\n"
                    "- *strip*: plies lifted by a strip inside the laminate. "
                    "Tension only.\n\n"
                    "Note: *stack* and *uniform* both report M_f = 1.0 but produce "
                    "different deformed meshes — *stack* is two wrinkles with the "
                    "envelope fading at the outer surfaces; *uniform* is one wrinkle "
                    "applied to every ply.\n\n"
                    "**Which to pick** — match what the outer surfaces do:\n"
                    "- both surfaces flat (an embedded wrinkle): *graded*, or "
                    "*stack* / *convex* / *concave*;\n"
                    "- both surfaces wavy (a wave through the whole thickness): "
                    "*uniform*;\n"
                    "- one surface follows the wrinkle and the other is flat "
                    "(a one-sided wrinkle): *dent*, *hump* or *rod* for the "
                    "analytical knockdown, *tool_flat* for the FE solve.\n\n"
                    + ONE_SIDED_TROUGH_ADVICE
                    + " On Shi et al.'s measured dents modelled as *graded*, "
                    "the analytical knockdown was up to 117% unsafe with no "
                    "warning."
                ),
            )
            if morphology not in DECAY_FLOOR_MORPHOLOGIES:
                # Still the floor of the *graded* row of a comparison.
                decay_floor = float(_hidden_value("sb_decay_floor"))
            else:
                decay_floor = st.slider(
                    "Decay floor", 0.0, 1.0, DEFAULT_DECAY_FLOOR, 0.05,
                    key="sb_decay_floor",
                    help=(
                        "Decay floor (dimensionless, [0, 1]).\n\n"
                        "*graded*: minimum fraction of the wrinkle "
                        "amplitude retained at the laminate outer "
                        "surfaces. 0 = full decay to zero amplitude at the "
                        "surfaces (pure graded); 1 = the full amplitude in "
                        "every ply. For a wave through the whole thickness "
                        "choose **uniform** instead: *graded* averages its "
                        "compression knockdown over the wrinkle and reads too "
                        "high.\n\n"
                        "*rod*: fraction of the height left at the far face."
                        "\n\n"
                        "*strip*: fraction of the height left at the wrinkled "
                        "face."
                    ),
                )
                _floor_warning = graded_floor_warning(
                    morphology, float(decay_floor),
                    str(st.session_state.get("sb_loading", DEFAULT_LOADING)))
                if _floor_warning:
                    st.warning(_floor_warning)
                if morphology == "graded":
                    st.caption(
                        "*graded* models an embedded wrinkle under flat "
                        "surfaces. For a one-sided surface trough choose "
                        "**dent** (or **tool_flat** for the FE solve): as "
                        "*graded* it gets no bending warning (see the "
                        "**Morphology** help)."
                    )
            if morphology in CLOSED_FORM_SHAPES:
                wrinkled_face = st.selectbox(
                    "Wrinkled face", ["top", "bottom"],
                    index=["top", "bottom"].index(DEFAULT_WRINKLED_FACE),
                    key="sb_wrinkled_face",
                    help=(
                        "The face with the bump, or the face the plies above "
                        "a strip are counted from. *top* is the last ply of "
                        "the layup. It matters for an unsymmetric layup only."
                    ),
                )
            else:
                wrinkled_face = str(_hidden_value("sb_wrinkled_face"))
            if morphology == "strip":
                strip_plies_above = int(st.number_input(
                    "Plies between the strip and that face",
                    min_value=1, max_value=500,
                    value=DEFAULT_STRIP_PLIES_ABOVE, step=1,
                    key="sb_strip_plies_above",
                    help=(
                        "Must be fewer than the plies of the laminate. For "
                        "strips at several depths run each and take the "
                        "lowest knockdown."
                    ),
                ))
                if st.session_state.get(
                    "sb_loading", DEFAULT_LOADING
                ) != "tension":
                    st.warning(
                        "A *strip* has a tension knockdown only: set "
                        "**Loading mode** to *tension* below."
                    )
            else:
                strip_plies_above = int(_hidden_value("sb_strip_plies_above"))

            # Thread the live Amplitude/Wavelength/Envelope-width/Decay-floor
            # values through so the cartoon tracks the sliders. The function
            # is uncached, so each rerun produces a fresh PNG matching the
            # current geometry.
            st.image(
                _morphology_schematic(
                    morphology,
                    amplitude=amplitude,
                    wavelength=wavelength,
                    width=width,
                    decay_floor=decay_floor,
                    wrinkled_face=wrinkled_face,
                ),
                caption=(
                    f"{morphology.capitalize()} morphology · "
                    f"A = {amplitude:g} mm, λ = {wavelength:g} mm"
                    + (
                        "" if morphology in CLOSED_FORM_SHAPES
                        else f", w = {width:g} mm"
                    )
                ),
                width="stretch",
            )
            if morphology in CLOSED_FORM_SHAPES:
                st.caption(
                    f"*{morphology}* has a closed-form knockdown only. No FE "
                    "solve is run for it, whatever is set below (amplitude "
                    "profile, through-width variation, mesh, cohesive "
                    "zones). For an FE run of a one-sided wrinkle choose "
                    "*tool_flat*, which is a different geometry."
                )

            # --- Surface resin pockets: part of the morphology definition ---
            # (issue #371). For ``tool_flat`` the pockets ARE the morphology's
            # physics — auto-enabled, with the pinned side and transition-ply
            # controls rendered right here, plus a live inversion-bound hint so
            # the config ValueError is never the user's first feedback. For the
            # legacy tool-flat morphologies the pockets are inherently tiny, so
            # they stay behind an advanced opt-in in the same visual group.
            if morphology == "tool_flat":
                surface_pocket_side = st.selectbox(
                    "Pinned tool-flat surface(s)",
                    ["top", "bottom", "both"],
                    index=["top", "bottom", "both"].index(
                        DEFAULT_SURFACE_POCKET_SIDE
                    ),
                    key="sb_surface_pocket_side",
                    help=(
                        "Which outer surface(s) the tooling / caul sheet pins "
                        "exactly flat: *top* (+z), *bottom* (-z), or *both*. The "
                        "wrinkle troughs just under each pinned face fill with "
                        "neat resin."
                    ),
                )
                surface_transition_plies = int(
                    st.number_input(
                        "Surface transition plies",
                        min_value=1, max_value=12,
                        value=int(DEFAULT_SURFACE_TRANSITION_PLIES), step=1,
                        key="sb_surface_transition_plies",
                        help=(
                            "Number of plies over which the amplitude ramps from "
                            "the full-amplitude core to the flat pinned surface. "
                            "Fewer plies concentrate the mismatch into deeper "
                            "pockets but tighten the amplitude bound (the "
                            "transition elements must not invert: over the "
                            "crest when the top is pinned, over the shallower "
                            "trough lobe when only the bottom is)."
                        ),
                    )
                )
                # The opt-in is for the other morphologies; tool_flat has
                # its pockets without it.
                enable_surface_pockets = bool(
                    _hidden_value("sb_enable_surface_pockets")
                )
                _nz_hint = int(
                    st.session_state.get("sb_nz_per_ply", DEFAULT_NZ_PER_PLY)
                )
                # Side-aware (issue #469): a bottom-only pin squeezes the
                # shallower trough lobe, not the crest.
                _a_safe, _ = tool_flat_amplitude_bounds(
                    tool_side=surface_pocket_side,
                    surface_transition_plies=surface_transition_plies,
                    ply_thickness=ply_thickness,
                    nz_per_ply=max(_nz_hint, 1),
                    wavelength=wavelength,
                    width=width,
                )
                _squeezed = (
                    "trough-side" if surface_pocket_side == "bottom"
                    else "crest-side"
                )
                st.caption(
                    "Surface resin pockets are **auto-enabled** for tool_flat — "
                    "they are its defining physics. Max safe amplitude for the "
                    f"current settings ≈ **{_a_safe:.3g} mm** "
                    f"(0.8 · {surface_transition_plies} plies · "
                    f"{ply_thickness:g} mm / {max(_nz_hint, 1)} nz"
                    + (
                        ", over the trough depth fraction"
                        if surface_pocket_side == "bottom" else ""
                    )
                    + ")."
                )
                if amplitude > _a_safe:
                    _need_plies = int(
                        np.ceil(
                            amplitude * surface_transition_plies / _a_safe
                            - 1e-9
                        )
                    )
                    st.warning(
                        f"Amplitude {amplitude:g} mm exceeds the tool_flat "
                        f"inversion bound ≈ {_a_safe:.3g} mm — the {_squeezed} "
                        "transition elements would invert. Increase **Surface "
                        f"transition plies** to ≥ {_need_plies} or reduce the "
                        f"amplitude below {_a_safe:.3g} mm before running."
                    )
            elif morphology in CLOSED_FORM_SHAPES:
                # No FE model, so no pockets; the settings of the compared
                # morphologies are kept.
                enable_surface_pockets = bool(
                    _hidden_value("sb_enable_surface_pockets")
                )
                surface_pocket_side = str(
                    _hidden_value("sb_surface_pocket_side")
                )
                surface_transition_plies = int(
                    _hidden_value("sb_surface_transition_plies")
                )
            else:
                with st.expander(
                    "Surface resin pockets (advanced)", expanded=False
                ):
                    enable_surface_pockets = st.checkbox(
                        "Model surface resin pockets",
                        value=DEFAULT_ENABLE_SURFACE_POCKETS,
                        key="sb_enable_surface_pockets",
                        help=(
                            "Legacy opt-in for the smooth-decay tool-flat "
                            "morphologies (stack/convex/concave, or graded with "
                            "decay floor 0). Their linear through-thickness decay "
                            "spreads the wave across every ply, so the trough gap "
                            "is only ~0.06 ply thickness at the defaults — the pockets are "
                            "inherently small and barely move the result. For "
                            "*significant* pockets choose the **tool_flat** "
                            "morphology above, where they are the defining "
                            "physics. Requires the full FE solve."
                        ),
                    )
                    surface_pocket_side = st.selectbox(
                        "Tool-flat surface(s)",
                        ["top", "bottom", "both"],
                        index=["top", "bottom", "both"].index(
                            DEFAULT_SURFACE_POCKET_SIDE
                        ),
                        key="sb_surface_pocket_side",
                        help=(
                            "Which flat face(s) to tag: *top* (+z), *bottom* "
                            "(-z), or *both*."
                        ),
                    )
                    if enable_surface_pockets and not _is_tool_flat_morphology(
                        morphology, decay_floor
                    ):
                        st.warning(
                            "Surface resin pockets need a tool-flat morphology — "
                            "stack/convex/concave, graded with decay floor 0, or "
                            "tool_flat. The current morphology (**"
                            f"{morphology}**"
                            + (
                                f", decay floor {decay_floor:g}"
                                if morphology == "graded" else ""
                            )
                            + ") leaves wavy outer surfaces, so pockets are "
                            "disabled for this run and not drawn in the "
                            "cross-section."
                        )
                # Still used by the *tool_flat* row of a comparison.
                surface_transition_plies = int(
                    _hidden_value("sb_surface_transition_plies")
                )

            st.markdown("**Amplitude profile (FE mesh)**")
            amplitude_profile = st.selectbox(
                "Profile shape",
                ["constant", "gaussian", "linear"],
                index=["constant", "gaussian", "linear"].index(
                    DEFAULT_AMPLITUDE_PROFILE
                ),
                key="sb_amplitude_profile",
                help=(
                    "Spatially varying in-plane modulation of the wrinkle "
                    "amplitude A, applied on top of the wrinkle's own "
                    "longitudinal envelope. 'constant' (default) keeps the "
                    "legacy uniform A. 'gaussian' multiplies A by "
                    "exp(−(s/d)²); 'linear' multiplies A by max(0, 1 − |s|/d) "
                    "(clipped at zero). Here s is the coordinate from the "
                    "wrinkle centre along the chosen axis and d is the "
                    "decay length. It shapes the FE mesh. The analytical "
                    "knockdown uses the full A."
                ),
            )
            _profile_active = amplitude_profile != "constant"
            amplitude_profile_decay_length_ui = st.number_input(
                "Decay length d [mm]",
                min_value=0.0,
                value=float(DEFAULT_AMPLITUDE_PROFILE_DECAY_LENGTH),
                step=0.5,
                disabled=not _profile_active,
                key="sb_amplitude_profile_decay_length",
                help=(
                    "Decay length d (mm): Gaussian sigma or linear-decay "
                    "extent. Must be > 0 when active. Ignored when "
                    "Profile shape = constant."
                ),
            )
            amplitude_profile_axis = st.selectbox(
                "Profile axis",
                ["x", "y"],
                index=["x", "y"].index(DEFAULT_AMPLITUDE_PROFILE_AXIS),
                disabled=not _profile_active,
                key="sb_amplitude_profile_axis",
                help=(
                    "Axis along which the amplitude modulation runs. "
                    "Choose 'y' (transverse) for an independent in-plane "
                    "tapering of A that does not stack with the existing "
                    "longitudinal envelope on x."
                ),
            )
            # Hand ``None`` to AnalysisConfig when the profile is constant
            # (the kwarg is then ignored) or when the user left the UI value
            # at the wrinkle-width default — both paths preserve the
            # back-compat behaviour where the wrinkle's own ``width`` is the
            # effective decay length.
            if not _profile_active:
                amplitude_profile_decay_length: float | None = None
            else:
                amplitude_profile_decay_length = float(
                    amplitude_profile_decay_length_ui
                )
                st.caption(_constant_amplitude_note(amplitude_profile))

            # --- Through-width (transverse / y) variation (#300 / #375) --------
            # The x-only wrinkle is uniform across the specimen width; the
            # non-uniform modes wrap the profile in a WrinkleSurface3D so the
            # crest amplitude varies across y (localized real-world wrinkles).
            # FE-only, single-wrinkle — the compatibility gate below refuses to
            # thread it alongside CZM. ``span`` / ``width`` use 0 = auto.
            st.markdown("**Through-width (transverse) variation**")
            _transverse_modes = [
                "uniform", "gaussian_decay", "sinusoidal_y", "elliptical",
            ]
            transverse_mode = st.selectbox(
                "Transverse mode",
                _transverse_modes,
                index=_transverse_modes.index(DEFAULT_TRANSVERSE_MODE),
                key="sb_transverse_mode",
                help=(
                    "Through-width envelope f(y) applied to the wrinkle crest "
                    "amplitude. 'uniform' (default) is the bare x-only wrinkle "
                    "(bit-identical to before). 'gaussian_decay' decays the "
                    "amplitude toward the edges (localized mid-width defect), "
                    "'sinusoidal_y' ripples it across the width, and 'elliptical' "
                    "confines it to a mid-width patch. Non-uniform modes are "
                    "**FE-only** (they force the full solve) and cannot combine "
                    "with Cohesive Zone Modeling."
                ),
            )
            _transverse_ui_active = transverse_mode != "uniform"
            transverse_span_ui = st.number_input(
                "Transverse span span_y [mm]  (0 = auto: mesh width)",
                min_value=0.0, max_value=1000.0,
                value=float(DEFAULT_TRANSVERSE_SPAN), step=1.0,
                disabled=not _transverse_ui_active,
                key="sb_transverse_span",
                help=(
                    "Specimen width the transverse envelope spans. 0 (auto) "
                    "tracks the meshed y-extent (domain_width). Ignored when "
                    "Transverse mode = uniform."
                ),
            )
            transverse_width_ui = st.number_input(
                "Transverse half-width width_y [mm]  (0 = auto: span/4)",
                min_value=0.0, max_value=1000.0,
                value=float(DEFAULT_TRANSVERSE_WIDTH), step=0.5,
                disabled=not _transverse_ui_active,
                key="sb_transverse_width",
                help=(
                    "Localization half-width: the Gaussian 1/e length for "
                    "'gaussian_decay' and the ellipse half-width for "
                    "'elliptical' (ignored by 'uniform'/'sinusoidal_y'). "
                    "0 (auto) resolves to span_y / 4."
                ),
            )
            # 0 is the "auto" sentinel -> hand None to AnalysisConfig.
            transverse_span = (
                float(transverse_span_ui) if transverse_span_ui > 0 else None
            )
            transverse_width = (
                float(transverse_width_ui) if transverse_width_ui > 0 else None
            )
            if _transverse_ui_active and morphology in CLOSED_FORM_SHAPES:
                st.caption(
                    "Through-width variation is not used for a "
                    f"*{morphology}*, which has no FE model."
                )
            elif _transverse_ui_active:
                st.caption(
                    f"Through-width variation active (mode = {transverse_mode}) — "
                    "forces the full FE path. The cross-section preview is an "
                    "x–z slice, so this y-effect is not drawn there."
                )
        else:
            # The morphology selector and its cartoon are drawn in Expert mode
            # only. What was set there stays in use; the FE-only settings do
            # not, because this path runs no FE solve.
            morphology = str(_hidden_value("sb_morphology"))
            decay_floor = float(_hidden_value("sb_decay_floor"))
            wrinkled_face = str(_hidden_value("sb_wrinkled_face"))
            strip_plies_above = int(_hidden_value("sb_strip_plies_above"))
            amplitude_profile = DEFAULT_AMPLITUDE_PROFILE
            amplitude_profile_decay_length = None
            amplitude_profile_axis = DEFAULT_AMPLITUDE_PROFILE_AXIS
            transverse_mode = DEFAULT_TRANSVERSE_MODE
            transverse_span = None
            transverse_width = None
            # Surface resin pockets depend on the expert-only FE solve, so the
            # opt-in is off here.
            enable_surface_pockets = DEFAULT_ENABLE_SURFACE_POCKETS
            surface_pocket_side = str(_hidden_value("sb_surface_pocket_side"))
            surface_transition_plies = int(
                _hidden_value("sb_surface_transition_plies")
            )

        _loading_options = ["compression", "tension"]
        _loading_default_idx = (
            _loading_options.index(DEFAULT_LOADING)
            if DEFAULT_LOADING in _loading_options else 0
        )
        loading = st.radio(
            "Loading mode", _loading_options, horizontal=True,
            index=_loading_default_idx, key="sb_loading",
        )
        strain_mag_pct = st.number_input(
            "Applied strain magnitude [%]",
            min_value=0.0, max_value=5.0,
            value=DEFAULT_STRAIN_MAG_PCT, step=0.1,
            key="sb_strain_mag_pct",
            help=(
                "Magnitude only — the sign is taken from the loading mode "
                "(compression → negative, tension → positive). Editing this "
                "value is preserved when you toggle the loading mode."
            ),
        )
        applied_strain_pct = -strain_mag_pct if loading == "compression" else strain_mag_pct

        # Thermal / cure-residual load (issue #273). Expert-mode only because
        # the sign convention is a classic footgun, but both solution paths
        # honour it since Stage 2 landed the FE initial-strain term.
        if expert_mode:
            delta_T = st.number_input(
                "Temperature change from cure ΔT [°C]",
                min_value=-1000.0, max_value=1000.0,
                value=DEFAULT_DELTA_T, step=5.0,
                key="sb_delta_T",
                help=(
                    "Uniform temperature change **from the stress-free (cure) "
                    "state**: ΔT = T_service − T_stress_free. **A cure "
                    "cool-down is negative** — a 177 °C cure taken to 22 °C "
                    "service is ΔT = −155. A positive value means the laminate "
                    "is hotter than its stress-free state. Adds the CLT thermal "
                    "resultants to the ABD solve and, on the FE path, the "
                    "element thermal initial-strain load vector — so "
                    "cure-induced residual stress reaches the ply stresses, "
                    "the first-ply-failure report and the FE failure indices. "
                    "The strain is applied to the cooled, free laminate: it "
                    "cools with its ends free, then is loaded. "
                    "The pristine retention baseline is solved at the same ΔT; "
                    "the measured modulus is not (a residual load offset is "
                    "not a stiffness change). 0 = no thermal load."
                ),
            )
        else:
            delta_T = float(_hidden_value("sb_delta_T"))

        if expert_mode:
            with st.expander("Advanced — mesh & solver", expanded=False):
                analytical_only = st.checkbox(
                    "Analytical only (skip FE solve)",
                    value=DEFAULT_ANALYTICAL_ONLY,
                    key="sb_analytical_only",
                    help=(
                        "Default off: the full FE solve runs (mesh, static "
                        "displacement-controlled solve, LaRC05 failure "
                        "evaluation) and yields stress fields, modulus retention "
                        "and strength retention. Tick this to fall "
                        "back to the closed-form analytical knockdown only — "
                        "much faster but no FE outputs."
                    ),
                )
                _no_fe = analytical_only or morphology in CLOSED_FORM_SHAPES
                nx = st.number_input(
                    "Mesh divisions in x", 4, 64, DEFAULT_NX, 2,
                    disabled=_no_fe,
                    key="sb_nx",
                    help=(
                        "Hex elements along the wrinkle (x) direction across the "
                        "domain length. More elements resolve the curvature but "
                        "scale solve time roughly linearly."
                    ),
                )
                ny = st.number_input(
                    "Mesh divisions in y", 4, 32, DEFAULT_NY, 2,
                    disabled=_no_fe,
                    key="sb_ny",
                    help=(
                        "Hex elements across the laminate width (y). Wrinkle is "
                        "uniform in y, so a coarse mesh is usually adequate."
                    ),
                )
                nz_per_ply = st.number_input(
                    "Mesh divisions per ply (z)", 1, 4, DEFAULT_NZ_PER_PLY,
                    disabled=_no_fe,
                    key="sb_nz_per_ply",
                    help=(
                        "Hex elements through the thickness of every individual "
                        "ply. Increase to capture interlaminar stress gradients."
                    ),
                )
                run_disabled = False
                if not _no_fe:
                    try:
                        _angles_mesh = parse_layup(layup_str)
                    except ValueError:
                        _angles_mesh = []  # reported when the run is asked for
                    _too_large = _mesh_size_problem(
                        len(_angles_mesh), int(nx), int(ny), int(nz_per_ply))
                    if _too_large is not None:
                        st.error(_too_large)
                    # Pre-run feasibility check: a wrinkle that dies out over
                    # too few plies turns elements inside out, and the run is
                    # refused. Say so before it is started (issue #244).
                    # ``tool_flat`` has its own limit beside the morphology.
                    elif _angles_mesh and morphology != "tool_flat":
                        run_disabled = _render_mesh_shear_warning(
                            amplitude=float(amplitude),
                            wavelength=float(wavelength),
                            width=float(width),
                            morphology=morphology,
                            decay_floor=float(decay_floor),
                            amplitude_profile=amplitude_profile,
                            amplitude_profile_decay_length=(
                                amplitude_profile_decay_length),
                            amplitude_profile_axis=amplitude_profile_axis,
                            angles=_angles_mesh,
                            ply_thickness=float(ply_thickness),
                            nx=int(nx), ny=int(ny),
                            nz_per_ply=int(nz_per_ply),
                        )
                if morphology in CLOSED_FORM_SHAPES:
                    st.caption(
                        f"Mesh inputs are inactive — *{morphology}* has no FE "
                        "model."
                    )
                elif analytical_only:
                    st.caption(
                        "Mesh inputs are inactive — the closed-form analytical "
                        "knockdown skips the FE solve."
                    )
                else:
                    st.caption(
                        ":hourglass_flowing_sand: Full FE solve. On Streamlit "
                        "Cloud's CPU this typically takes 30–90 s for the default "
                        "mesh; reducing nx, ny, or nz_per_ply speeds it up."
                    )
        else:
            # Novice path: fast analytical-only run, no FE. Switch on Expert
            # mode to expose mesh density and the FE toggle.
            analytical_only = True
            nx = DEFAULT_NX
            ny = DEFAULT_NY
            nz_per_ply = DEFAULT_NZ_PER_PLY
            run_disabled = False
            st.caption(
                "Quick analytical estimate. Switch on **Expert mode** above "
                "for the full FE solve, stress fields, and per-ply failure indices."
            )

        # ------------------------------------------------------------------
        # Cohesive zone modelling (delamination prediction). Expert-mode only:
        # CZM requires the full nonlinear FE solve (Newton-Raphson), and the FE
        # solve itself is gated behind Expert mode (novice mode forces
        # ``analytical_only=True``), so the control belongs alongside the other
        # expert FE settings rather than in the simplified novice sidebar.
        # Collapsed by default so the expert flow is unchanged for users who
        # don't want CZM. When the checkbox is ticked, the FE solve switches
        # from the linear StaticSolver to Newton-Raphson and zero-thickness
        # cohesive elements are inserted at the requested ply interfaces.
        # ------------------------------------------------------------------
        if expert_mode:
            with st.expander(
                "Research: Cohesive Zone Modeling (delamination)", expanded=False,
            ):
                enable_czm = st.checkbox(
                    "Enable Cohesive Zone Modeling (delamination prediction)",
                    value=DEFAULT_ENABLE_CZM,
                    key="sb_enable_czm",
                    help=(
                        "Adds zero-thickness cohesive interface elements at ply "
                        "boundaries. When enabled, the FE solve switches from "
                        "linear (StaticSolver) to nonlinear Newton-Raphson. "
                        "Run time is ~5-20x longer; produces damage field "
                        "output and energy dissipation per interface. Requires "
                        "the full FE solve (untick *Analytical only* under "
                        "Advanced — mesh & solver)."
                    ),
                )

                # Seed the toughness / strength inputs from the chosen material
                # so users only have to override values they care about. When
                # the material exposes no default for a quantity, fall back to
                # 0.0 — AnalysisConfig will then refuse to run unless the user
                # supplies a non-zero override (matching the API contract).
                _mat_seed = OrthotropicMaterial.from_dict(material_dict)
                _gic_seed = float(_mat_seed.GIc) if _mat_seed.GIc is not None else 0.30
                _giic_seed = float(_mat_seed.GIIc) if _mat_seed.GIIc is not None else 0.80
                _sigma_seed = float(_mat_seed.sigma_max)
                _tau_seed = float(_mat_seed.tau_max)
                _follow_material(
                    cast("MutableMapping[str, Any]", st.session_state),
                    {
                        "sb_czm_GIc": _gic_seed,
                        "sb_czm_GIIc": _giic_seed,
                        "sb_czm_sigma_max": _sigma_seed,
                        "sb_czm_tau_max": _tau_seed,
                    },
                )

                if enable_czm:
                    czm_GIc = st.number_input(
                        "Mode-I toughness G_Ic [N/mm]",
                        min_value=0.0, value=_gic_seed, step=0.01,
                        format="%.4f", key="sb_czm_GIc",
                        help=(
                            "Mode-I (opening) fracture toughness. Default seeded "
                            "from the selected material's library value."
                        ),
                    )
                    czm_GIIc = st.number_input(
                        "Mode-II toughness G_IIc [N/mm]",
                        min_value=0.0, value=_giic_seed, step=0.01,
                        format="%.4f", key="sb_czm_GIIc",
                        help=(
                            "Mode-II (shear) fracture toughness. Default seeded "
                            "from the selected material's library value."
                        ),
                    )
                    czm_sigma_max = st.number_input(
                        "Mode-I peak strength σ_max [MPa]",
                        min_value=0.0, value=_sigma_seed, step=1.0,
                        format="%.1f", key="sb_czm_sigma_max",
                        help="Peak normal traction at which interface damage initiates.",
                    )
                    czm_tau_max = st.number_input(
                        "Mode-II peak strength τ_max [MPa]",
                        min_value=0.0, value=_tau_seed, step=1.0,
                        format="%.1f", key="sb_czm_tau_max",
                        help="Peak shear traction at which interface damage initiates.",
                    )
                    czm_interfaces_choice = st.selectbox(
                        "Interface placement",
                        ["near_crest", "all"],
                        index=["near_crest", "all"].index(DEFAULT_CZM_INTERFACES),
                        key="sb_czm_interfaces",
                        help=(
                            "*near_crest* (default) inserts cohesive elements at "
                            "the single ply interface closest to the wrinkle "
                            "peak. *all* inserts cohesive elements at every "
                            "interior ply interface (slower)."
                        ),
                    )
                    czm_load_increments = st.number_input(
                        "Newton load increments",
                        min_value=5, max_value=100,
                        value=int(DEFAULT_CZM_LOAD_INCREMENTS), step=1,
                        key="sb_czm_load_increments",
                        help=(
                            "Number of incremental load steps used by the "
                            "Newton-Raphson solver. More increments improve "
                            "robustness for stiff damage problems at the cost "
                            "of run time."
                        ),
                    )
                    czm_newton_tol = st.number_input(
                        "Newton residual tolerance",
                        min_value=1.0e-8, max_value=1.0e-2,
                        value=float(DEFAULT_CZM_NEWTON_TOL),
                        step=1.0e-5, format="%.1e",
                        key="sb_czm_newton_tol",
                        help=(
                            "Relative residual tolerance for Newton convergence "
                            "at each load increment."
                        ),
                    )
                    st.caption(
                        f"Cohesive zones are not used for a *{morphology}*, "
                        "which has no FE model."
                        if morphology in CLOSED_FORM_SHAPES else
                        ":hourglass_flowing_sand: CZM run time is typically "
                        "5–20x the linear FE path. Use a small mesh "
                        "(nx ≤ 8) for first explorations."
                    )
                else:
                    # Defaults still need to be defined so the run handler can
                    # reference them unconditionally.
                    czm_GIc = _gic_seed
                    czm_GIIc = _giic_seed
                    czm_sigma_max = _sigma_seed
                    czm_tau_max = _tau_seed
                    czm_interfaces_choice = DEFAULT_CZM_INTERFACES
                    czm_load_increments = DEFAULT_CZM_LOAD_INCREMENTS
                    czm_newton_tol = DEFAULT_CZM_NEWTON_TOL
        else:
            # Novice path: CZM is unavailable because the FE solve it depends
            # on is expert-only. Define the variables the run handler
            # references unconditionally so the analytical run still works.
            enable_czm = False
            _mat_seed = OrthotropicMaterial.from_dict(material_dict)
            czm_GIc = float(_mat_seed.GIc) if _mat_seed.GIc is not None else 0.30
            czm_GIIc = float(_mat_seed.GIIc) if _mat_seed.GIIc is not None else 0.80
            czm_sigma_max = float(_mat_seed.sigma_max)
            czm_tau_max = float(_mat_seed.tau_max)
            czm_interfaces_choice = DEFAULT_CZM_INTERFACES
            czm_load_increments = DEFAULT_CZM_LOAD_INCREMENTS
            czm_newton_tol = DEFAULT_CZM_NEWTON_TOL

        # ------------------------------------------------------------------
        # Surface resin pockets now live in the morphology definition (issue
        # #371): the tool_flat side/transition controls and the legacy advanced
        # opt-in are rendered above, directly under the Morphology selector.
        # Here we only resolve how they thread into the run.
        #
        #   - ``tool_flat``: pockets are the morphology's physics — the config
        #     auto-enables them on the FE path.  We respect *Analytical only*
        #     (tool_flat analytical == uniform), so it does NOT force the FE
        #     path; the side + transition-plies just travel into the config.
        #   - legacy morphologies: the advanced checkbox is an explicit FE-only
        #     opt-in, wired in only when the morphology is genuinely tool-flat
        #     (so an incompatible morphology can never build an invalid config).
        # ------------------------------------------------------------------
        _is_tool_flat_selected = morphology == "tool_flat"
        _legacy_pockets_active = bool(
            enable_surface_pockets
            and not _is_tool_flat_selected
            and _is_tool_flat_morphology(morphology, decay_floor)
        )
        # Only the explicit legacy opt-in forces the FE path (tool_flat honours
        # the Analytical-only checkbox).
        _surface_pockets_active = _legacy_pockets_active

        # ------------------------------------------------------------------
        # Through-width transverse envelope compatibility gate (#300 / #375).
        # A non-uniform transverse mode is FE-only and cannot combine with CZM
        # (rejected at AnalysisConfig construction). Mirror the tool_flat UX:
        # when the combo is incompatible, warn and DON'T thread the flags (so a
        # run can never build an invalid config); otherwise mark it threaded so
        # ``_assemble_cfg_payload`` carries it and the effective analytical-only
        # flag is forced off (a non-uniform mode requires the FE path).
        # ------------------------------------------------------------------
        _transverse_active = transverse_mode != "uniform"
        _transverse_incompatible = _transverse_active and bool(enable_czm)
        _transverse_threaded = _transverse_active and not _transverse_incompatible
        if _transverse_incompatible and morphology not in CLOSED_FORM_SHAPES:
            st.warning(
                "Through-width transverse modes are FE-only and cannot combine "
                "with Cohesive Zone Modeling (rejected at config construction). "
                "Disable CZM or set **Transverse mode** to *uniform*. The "
                "transverse envelope is ignored for this run."
            )

        run_clicked = st.button(
            "Run analysis",
            type="primary",
            width="stretch",
            disabled=run_disabled,
            help=(
                "Fix the mesh-inversion warning above before running."
                if run_disabled
                else None
            ),
        )

        # ------------------------------------------------------------------
        # Inverse goal-seek — "Find acceptable limit" (issue #280).
        #
        # Run analysis answers "given this wrinkle, what is the knockdown?".
        # A disposition is written around the inverse: "what is the largest
        # wrinkle we can accept?". The button sits directly under Run
        # analysis because it consumes exactly the same sidebar inputs — only
        # the target and the searched parameter are extra, and those live in
        # the settings expander below so the common case stays one click.
        #
        # The engine resolves the solve path itself (analytical unless the
        # config enables an FE-only feature), so the cost note below is
        # driven by the same flags the run handler uses and is shown BEFORE
        # anything is spent.
        # ------------------------------------------------------------------
        goalseek_clicked = st.button(
            "Find acceptable limit",
            width="stretch",
            disabled=run_disabled,
            help=(
                "Fix the mesh-inversion warning above before searching."
                if run_disabled
                else (
                    "Inverse search: the largest wrinkle these inputs can carry "
                    "while still meeting a target knockdown (or an absolute "
                    "MPa allowable), for the analysed load only. The answer is "
                    "verified by a real forward run on the safe side. Settings "
                    "are in the expander below."
                )
            ),
        )
        with st.expander("Acceptable-limit settings", expanded=False):
            gs_parameter = st.selectbox(
                "Search parameter",
                GS_PARAMETERS,
                key="sb_gs_parameter",
                help=(
                    "Which wrinkle dimension to solve for. **amplitude** is the "
                    "headline case — the number an inspection criterion is "
                    "written around. Knockdown is monotonic in amplitude but "
                    "*not* in wavelength for every morphology; the search "
                    "measures that and refuses rather than guessing."
                ),
            )
            gs_target_mode = st.radio(
                "Express the target as",
                (GS_TARGET_KNOCKDOWN, GS_TARGET_STRENGTH),
                key="sb_gs_target_mode",
                horizontal=True,
                help=(
                    "A knockdown factor (residual fraction of pristine "
                    "strength) or an absolute allowable in MPa. The MPa form "
                    "is for unidirectional layups only: the model's MPa value "
                    "is the strength of a 0° ply."
                ),
            )
            _gs_strength_mode = gs_target_mode == GS_TARGET_STRENGTH
            gs_target = st.number_input(
                "Target knockdown",
                min_value=0.01, max_value=0.99,
                value=DEFAULT_GS_TARGET, step=0.01, format="%.2f",
                key="sb_gs_target",
                disabled=_gs_strength_mode,
                help=(
                    "Acceptance threshold as a residual-strength fraction: "
                    "0.85 means 'still carries 85 % of pristine strength'."
                ),
            )
            gs_target_strength = st.number_input(
                "Target strength [MPa]",
                min_value=1.0, max_value=10000.0,
                value=DEFAULT_GS_TARGET_STRENGTH, step=10.0,
                key="sb_gs_target_strength",
                disabled=not _gs_strength_mode,
                help=(
                    "Acceptance threshold as an absolute predicted strength — "
                    "the design allowable for the affected location."
                ),
            )
            if expert_mode:
                st.markdown("**Advanced**")
                gs_bracket_lo = st.number_input(
                    "Bracket lower bound (0 = auto)",
                    min_value=0.0, value=DEFAULT_GS_BRACKET_LO, step=0.01,
                    key="sb_gs_bracket_lo",
                    help=(
                        "Leave both bounds at 0 to let the search derive the "
                        "range (for amplitude: 0 to the laminate thickness, "
                        "clamped by the tool_flat and mesh-inversion limits). "
                        "A bracket is applied only when the upper bound is "
                        "greater than 0."
                    ),
                )
                gs_bracket_hi = st.number_input(
                    "Bracket upper bound (0 = auto)",
                    min_value=0.0, value=DEFAULT_GS_BRACKET_HI, step=0.01,
                    key="sb_gs_bracket_hi",
                    help=(
                        "Upper end of an explicit search range. Still clamped "
                        "by the validation limits that would otherwise make a "
                        "probe fail mid-search."
                    ),
                )
                gs_scan_points = st.number_input(
                    "Scan points", min_value=3, max_value=33,
                    value=DEFAULT_GS_SCAN_POINTS, step=2,
                    key="sb_gs_scan_points",
                    help=(
                        "Points in the bounded scan that measures the search "
                        "direction and monotonicity before any root-finding. "
                        "Fewer points is cheaper but can walk past an interior "
                        "minimum."
                    ),
                )
                gs_rtol = st.number_input(
                    "Root tolerance (rtol)",
                    min_value=1e-8, max_value=1e-2,
                    value=DEFAULT_GS_RTOL, step=1e-4, format="%.1e",
                    key="sb_gs_rtol",
                    help=(
                        "Relative tolerance on the searched parameter, passed "
                        "to scipy's brentq. The reported limit is then backed "
                        "off to the safe side and re-verified, so this sets "
                        "precision, not conservatism."
                    ),
                )
            else:
                gs_bracket_lo = float(_hidden_value("sb_gs_bracket_lo"))
                gs_bracket_hi = float(_hidden_value("sb_gs_bracket_hi"))
                gs_scan_points = int(_hidden_value("sb_gs_scan_points"))
                gs_rtol = float(_hidden_value("sb_gs_rtol"))

            # Cost note, before the click. The search runs analytical unless
            # the config enables an FE-only feature — the same flags the run
            # handler resolves ``analytical_only`` from.
            _gs_forces_fe = morphology not in CLOSED_FORM_SHAPES and bool(
                enable_czm
                or _surface_pockets_active
                or _transverse_threaded
                or _is_tool_flat_selected
            )
            if _gs_forces_fe:
                st.warning(
                    ":hourglass_flowing_sand: This configuration enables an "
                    "FE-only feature, so the search runs on the **full FE "
                    "path**: about 25 forward solves — minutes, not seconds. "
                    "Turn the FE-only feature off for a sub-second analytical "
                    "search."
                )
            elif morphology in CLOSED_FORM_SHAPES:
                st.caption(
                    "About 25 evaluations of the closed form — well under a "
                    "second."
                )
            else:
                st.caption(
                    "About 25 forward evaluations on the analytical path — "
                    "well under a second. Enabling CZM, surface resin pockets "
                    "or a non-uniform transverse mode switches the search to "
                    "the FE path (minutes)."
                )

        # ------------------------------------------------------------------
        # Morphology comparison — "how sensitive is this to the morphology
        # assumption?" (issue #263).
        #
        # The morphology is usually the least-known input: amplitude and
        # wavelength come off a micrograph, the through-thickness form is
        # partly judgement. The CLI answered this with one command while the
        # app forced a run-per-morphology with the numbers copied out by
        # hand, because session state holds exactly one result.
        #
        # Opt-in, so the default single-run path costs nothing.
        # ------------------------------------------------------------------
        compare_clicked = st.button(
            "Compare morphologies",
            width="stretch",
            disabled=run_disabled,
            help=(
                "Fix the mesh-inversion warning above before comparing."
                if run_disabled
                else (
                    "Run the same laminate and wrinkle geometry across several "
                    "morphologies and show them side by side. Everything else "
                    "comes from the sidebar; pick the morphologies in the "
                    "expander below."
                )
            ),
        )
        with st.expander("Comparison settings", expanded=False):
            compare_morphologies_selected = st.multiselect(
                "Morphologies to compare",
                COMPARABLE_MORPHOLOGIES,
                default=list(COMPARE_DEFAULT_MORPHOLOGIES),
                key="sb_compare_morphologies",
                help=(
                    "At least two. The sidebar **Morphology** is ignored for "
                    "the comparison — it stays the one a single *Run analysis* "
                    "uses. The settings that only *graded* and *tool_flat* "
                    "have are named below. *rod*, *dent*, *hump* and *strip* "
                    "are not offered, and with one of them in the sidebar "
                    "there is no comparison: their amplitude and wavelength "
                    "measure something else."
                ),
            )
            # Filled at the end, from the jobs the comparison would run.
            _compare_note = st.container()

        st.divider()
        # Reset via an on_click callback (not an inline handler): the callback
        # fires at the start of the next rerun, BEFORE the sidebar widgets are
        # re-instantiated, so writing their defaults back into session_state is
        # allowed. Handling the click inline instead raises a StreamlitAPI
        # exception ("cannot be modified after the widget ... is instantiated")
        # because the widgets already exist by the time the button is read.
        st.button(
            "↻ Reset to defaults",
            width="stretch",
            on_click=reset_inputs,
            help=(
                "Restore every sidebar input (material, layup, wrinkle geometry, "
                "loading, mesh) to its original default value. Modified entries "
                "are discarded; the page reruns immediately."
            ),
        )

        with st.expander("What do these terms mean?", expanded=False):
            st.markdown(
                "**Wrinkle** — a ripple in the otherwise flat plies of a "
                "composite part, introduced during layup or cure.\n\n"
                "**Layup** — the stacking sequence of plies (e.g. 0°/45°/-45°/90°) "
                "that gives the laminate its directional stiffness.\n\n"
                "**Morphology** — how the wrinkle is shaped through the "
                "thickness: aligned (stack), bulging (convex), pinched "
                "(concave), uniform, fading to flat surfaces (graded), "
                "flat on the tool side only (tool_flat), or one bump: over a "
                "rod, a dent, a hump, or over a strip inside the "
                "laminate.\n\n"
                "**FE solve** — a 3-D finite-element calculation of the actual "
                "stresses inside the wrinkled region. Slower than the analytical "
                "estimate but gives stress fields and per-ply failure.\n\n"
                "**Knockdown** — the fraction of pristine strength the part "
                "still has. `0.62` means the wrinkle reduces strength to 62 % "
                "of the pristine value.\n\n"
                "**Damage index D** — a 0-to-1 score; `0` means no damage from "
                "the wrinkle, `1` means complete loss of load-carrying capacity."
            )
    inputs = SidebarInputs(
        expert_mode=expert_mode,
        material_dict=material_dict,
        manufacturing_process=manufacturing_process,
        ply_thickness=ply_thickness,
        layup_str=layup_str,
        amplitude=amplitude,
        wavelength=wavelength,
        width=width,
        morphology=morphology,
        decay_floor=decay_floor,
        amplitude_profile=amplitude_profile,
        amplitude_profile_decay_length=amplitude_profile_decay_length,
        amplitude_profile_axis=amplitude_profile_axis,
        transverse_mode=transverse_mode,
        transverse_span=transverse_span,
        transverse_width=transverse_width,
        enable_surface_pockets=enable_surface_pockets,
        surface_pocket_side=surface_pocket_side,
        surface_transition_plies=surface_transition_plies,
        wrinkled_face=wrinkled_face,
        strip_plies_above=strip_plies_above,
        loading=loading,
        applied_strain_pct=applied_strain_pct,
        delta_T=delta_T,
        analytical_only=analytical_only,
        nx=nx,
        ny=ny,
        nz_per_ply=nz_per_ply,
        enable_czm=enable_czm,
        czm_GIc=czm_GIc,
        czm_GIIc=czm_GIIc,
        czm_sigma_max=czm_sigma_max,
        czm_tau_max=czm_tau_max,
        czm_interfaces_choice=czm_interfaces_choice,
        czm_load_increments=czm_load_increments,
        czm_newton_tol=czm_newton_tol,
        surface_pockets_active=_surface_pockets_active,
        transverse_threaded=_transverse_threaded,
        run_clicked=run_clicked,
        goalseek_clicked=goalseek_clicked,
        gs_parameter=gs_parameter,
        gs_strength_mode=_gs_strength_mode,
        gs_target=gs_target,
        gs_target_strength=gs_target_strength,
        gs_bracket_lo=gs_bracket_lo,
        gs_bracket_hi=gs_bracket_hi,
        gs_scan_points=gs_scan_points,
        gs_rtol=gs_rtol,
        compare_clicked=compare_clicked,
        compare_morphologies_selected=compare_morphologies_selected,
    )
    with _compare_note:
        _render_comparison_note(inputs)
    return inputs



# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _config_from_payload(cfg_payload: tuple) -> AnalysisConfig:
    """Build an :class:`AnalysisConfig` from a sidebar ``cfg_payload`` tuple.

    Single source of truth for turning the hashable sidebar payload (the
    ``angles_tuple`` / ``material_tuple`` shapes assembled by
    :func:`_assemble_cfg_payload`) into a real :class:`AnalysisConfig`.
    Shared by :func:`run_analysis_cached` (which solves on it) and the
    sidebar **Download config** button (which serialises it via
    :meth:`AnalysisConfig.to_json`), so a downloaded case file is exactly
    the config a run would use and round-trips with the CLI ``--config`` /
    ``--save-config`` flags.
    """
    cfg_dict = dict(cfg_payload)
    angles = list(cfg_dict.pop("angles_tuple"))
    material_dict = dict(cfg_dict.pop("material_tuple"))
    material = OrthotropicMaterial.from_dict(material_dict)

    # CZM kwargs only enter ``AnalysisConfig`` when CZM is actually
    # enabled — passing them while ``enable_czm=False`` would be a
    # silent no-op but would also churn the cache for users who never
    # touch the feature.
    czm_kwargs: dict = {}
    if cfg_dict.get("enable_czm", False):
        czm_kwargs = dict(
            enable_czm=True,
            czm_interfaces=cfg_dict.get("czm_interfaces", "near_crest"),
            czm_GIc=cfg_dict.get("czm_GIc"),
            czm_GIIc=cfg_dict.get("czm_GIIc"),
            czm_sigma_max=cfg_dict.get("czm_sigma_max"),
            czm_tau_max=cfg_dict.get("czm_tau_max"),
            czm_n_load_increments=int(cfg_dict.get("czm_n_load_increments", 20)),
            czm_newton_tol=float(cfg_dict.get("czm_newton_tol", 1.0e-4)),
        )

    # Surface resin pockets (issues #361 / #371). For the tool_flat
    # morphology the config auto-enables the pockets on the FE path, so we
    # only thread through its pinned side + transition-ply width. For the
    # legacy morphologies the run handler flags the explicit opt-in
    # (requested + tool-flat morphology) so an incompatible morphology never
    # reaches AnalysisConfig validation.
    surface_pocket_kwargs: dict = {}
    _morph_name = cfg_dict.get("morphology", "stack")
    if _morph_name == "tool_flat":
        surface_pocket_kwargs["surface_pocket_side"] = cfg_dict.get(
            "surface_pocket_side", "top"
        )
        surface_pocket_kwargs["surface_transition_plies"] = int(
            cfg_dict.get("surface_transition_plies", 2)
        )
    elif cfg_dict.get("enable_surface_resin_pockets", False):
        surface_pocket_kwargs = dict(
            enable_surface_resin_pockets=True,
            surface_pocket_side=cfg_dict.get("surface_pocket_side", "top"),
        )

    # Through-width transverse envelope (#300 / #375). Only threaded when a
    # non-uniform mode is active — the sidebar refuses to add these keys for
    # an incompatible combo (CZM / analytical-only), so a payload carrying a
    # non-uniform ``transverse_mode`` is always FE-path and valid. ``span`` /
    # ``width`` travel only when the user pinned them (``None`` = auto).
    transverse_kwargs: dict = {}
    if cfg_dict.get("transverse_mode", "uniform") != "uniform":
        transverse_kwargs["transverse_mode"] = cfg_dict["transverse_mode"]
        if cfg_dict.get("transverse_span") is not None:
            transverse_kwargs["transverse_span"] = float(
                cfg_dict["transverse_span"]
            )
        if cfg_dict.get("transverse_width") is not None:
            transverse_kwargs["transverse_width"] = float(
                cfg_dict["transverse_width"]
            )

    # The shapes with a closed form only; the keys are there for them alone.
    shape_kwargs = {
        name: cfg_dict[name]
        for name in ("wrinkled_face", "strip_plies_above")
        if name in cfg_dict
    }

    return AnalysisConfig(
        amplitude=cfg_dict["amplitude"],
        wavelength=cfg_dict["wavelength"],
        width=cfg_dict["width"],
        morphology=cfg_dict["morphology"],
        decay_floor=cfg_dict["decay_floor"],
        amplitude_profile=cfg_dict.get("amplitude_profile", "constant"),
        amplitude_profile_decay_length=cfg_dict.get(
            "amplitude_profile_decay_length", None
        ),
        amplitude_profile_axis=cfg_dict.get("amplitude_profile_axis", "x"),
        loading=cfg_dict["loading"],
        material=material,
        angles=angles,
        ply_thickness=cfg_dict["ply_thickness"],
        applied_strain=cfg_dict["applied_strain"],
        delta_T=cfg_dict.get("delta_T", 0.0),
        nx=cfg_dict.get("nx", DEFAULT_NX),
        ny=cfg_dict.get("ny", DEFAULT_NY),
        nz_per_ply=cfg_dict.get("nz_per_ply", 1),
        analytical_only=cfg_dict["analytical_only"],
        manufacturing_process=cfg_dict.get(
            "manufacturing_process", DEFAULT_MANUFACTURING_PROCESS
        ),
        **czm_kwargs,
        **surface_pocket_kwargs,
        **transverse_kwargs,
        **shape_kwargs,
    )


# ---------------------------------------------------------------------------
# Analysis run + manual result cache (issue #377)
#
# The solve used to sit behind ``@st.cache_data``. That made repeat-identical
# runs instant but froze the progress bar: Streamlit refuses to record widget
# calls made inside a cache-decorated function against a layout block created
# outside it (issue #242), so the engine's ``progress_callback`` could not
# drive ``st.progress`` and the bar sat at a hard-coded 10 % for the whole
# solve — indistinguishable from a hung run on a 30-90 s CZM job.
#
# So the run is uncached now (``_run_analysis``) and the *result dict* is
# cached by hand in ``st.session_state`` keyed on the hashable ``cfg_payload``
# — the same key ``@st.cache_data`` hashed. FE result dicts carry mesh /
# stress / failure-index arrays, so the cache is bounded to the
# ``_RUN_CACHE_MAX`` most recently used payloads instead of growing for the
# life of the session.
# ---------------------------------------------------------------------------

def _run_cache() -> MutableMapping[tuple, dict]:
    """Return the session-scoped result cache, creating it on first use."""
    cache = st.session_state.get(_RUN_CACHE_KEY)
    if not isinstance(cache, dict):
        cache = {}
        st.session_state[_RUN_CACHE_KEY] = cache
    return cache


def _run_cache_get(cfg_payload: tuple) -> dict | None:
    """Look up a previous run's result dict, refreshing its recency.

    Returns ``None`` on a miss. A hit moves the entry to the most-recent end
    so a payload the user keeps re-running is never the one evicted.
    """
    cache = _run_cache()
    if cfg_payload not in cache:
        return None
    result = cache.pop(cfg_payload)
    cache[cfg_payload] = result
    return result


def _run_cache_put(cfg_payload: tuple, result: dict) -> None:
    """Store a result dict, evicting least-recently-used entries past the cap."""
    cache = _run_cache()
    cache.pop(cfg_payload, None)  # re-insert so the entry lands at the end
    cache[cfg_payload] = result
    while len(cache) > _RUN_CACHE_MAX:
        # ``dict`` preserves insertion order, so the first key is the
        # least-recently used one.
        cache.pop(next(iter(cache)))


#: Largest FE model the app solves, in degrees of freedom. Memory grows
#: with it: about 0.9 GB at this size, on a host that gives the whole app
#: 2.7 GB. The default mesh of a 24-ply laminate has 13,875.
MAX_FE_DOF = 30_000

#: Overrides :data:`MAX_FE_DOF`, for someone running the app on their own
#: machine.
_MAX_FE_DOF_ENV = "WRINKLEFE_APP_MAX_DOF"


def _max_fe_dof() -> int:
    """The model-size limit in force."""
    try:
        return int(os.environ[_MAX_FE_DOF_ENV])
    except (KeyError, ValueError):
        return MAX_FE_DOF


def _mesh_size_problem(
    n_plies: int, nx: int, ny: int, nz_per_ply: int
) -> str | None:
    """Why the app will not solve this mesh, or ``None``."""
    dof = 3 * (nx + 1) * (ny + 1) * (n_plies * nz_per_ply + 1)
    limit = _max_fe_dof()
    if dof <= limit:
        return None
    return (
        f"This FE model has {dof:,} degrees of freedom ({n_plies} plies, "
        f"mesh {nx} x {ny} x {nz_per_ply} per ply). The app solves at most "
        f"{limit:,}: reduce nx, ny or the divisions per ply, tick Analytical "
        "only, or use the Python package or the command line."
    )


def _refuse_fe_run(cfg: AnalysisConfig) -> None:
    """Raise ``ValueError`` before a solve the host has no memory for, or
    one with no load, whose strength retention would read 1."""
    if cfg.load_state is None and cfg.applied_strain == 0.0:
        raise ValueError(
            "The applied strain is 0 %, so the FE model carries no load and "
            "has no strength to report. Set a strain, or tick Analytical only."
        )
    problem = _mesh_size_problem(
        len(cfg.angles or ()), cfg.nx, cfg.ny, cfg.nz_per_ply)
    if problem is not None:
        raise ValueError(problem)


def _run_analysis(
    cfg_payload: tuple,
    progress_callback: Callable[[str, float], None] | None = None,
) -> dict:
    """Run the analysis and package the results for the app (uncached).

    ``cfg_payload`` is the hashable tuple of config items assembled by
    :func:`_assemble_cfg_payload`. ``progress_callback`` is forwarded
    verbatim to :meth:`WrinkleAnalysis.run`, which calls it as
    ``callback(label, fraction)`` at every phase boundary.

    Callers should go through :func:`run_analysis_cached`, which adds the
    session-scoped result cache.
    """
    cfg_dict = dict(cfg_payload)
    cfg = _config_from_payload(cfg_payload)
    if not cfg_dict["analytical_only"]:
        _refuse_fe_run(cfg)
    result = WrinkleAnalysis(cfg).run(
        analytical_only=cfg_dict["analytical_only"],
        progress_callback=progress_callback,
    )

    fe: dict | None = None
    if not cfg_dict["analytical_only"] and result.field_results is not None:
        max_disp_mm, _ = result.field_results.max_displacement()
        rep = result.failure_report
        # Plain, JSON-safe copies of the failure reports (an infinite
        # reserve factor is stored as None): they go into the JSON
        # download. ``clt`` is the pristine laminate by lamination theory;
        # the other two are the wrinkled laminate and its flat baseline
        # from the FE field.
        clt_plain = failure_report_plain(rep) or {}
        ply_fi = clt_plain.get("ply_failure_indices", {})
        ply_rf = clt_plain.get("ply_reserve_factors", {})
        mesh = result.mesh
        fr = result.field_results
        # The FE path populates mesh and field_results together; the
        # outer guard checked field_results, so mesh is non-None here.
        assert mesh is not None
        nodes_arr = np.asarray(mesh.nodes, dtype=np.float64)
        elements_arr = np.asarray(mesh.elements, dtype=np.int64)
        stress_per_elem = np.asarray(fr.stress_local).mean(axis=1)
        element_centers = nodes_arr[elements_arr].mean(axis=1)
        fi_per_gauss = {
            k: np.asarray(v, dtype=np.float64)
            for k, v in (result.failure_indices or {}).items()
        }
        # Per-component global |max| stress, indexed by Voigt component.
        # The y-slice scrubber uses these so the colorbar range matches
        # the symmetric range the 3D contour computes. Without it the
        # slice silently re-normalises per station and users mistakenly
        # see the stress as uniform along y. See issue #200.
        if stress_per_elem.size:
            stress_vmax_per_comp = np.nanmax(
                np.abs(stress_per_elem), axis=0
            ).astype(float)
        else:
            stress_vmax_per_comp = np.zeros(
                stress_per_elem.shape[1] if stress_per_elem.ndim == 2 else 6,
                dtype=float,
            )
        # Per-criterion global max FI (FI is ≥ 0, so vmin = 0).
        fi_vmax_per_crit: dict[str, float] = {}
        for crit, arr in fi_per_gauss.items():
            if arr.size:
                vmax_c = float(np.nanmax(arr))
                if not np.isfinite(vmax_c) or vmax_c <= 0.0:
                    vmax_c = 1.0
                fi_vmax_per_crit[crit] = vmax_c
            else:
                fi_vmax_per_crit[crit] = 1.0
        fe = {
            "modulus_retention": float(result.modulus_retention),
            "modulus_retention_global": float(
                result.modulus_retention_global
            ),
            "retention_factors": {
                k: float(v) for k, v in (result.retention_factors or {}).items()
            },
            "baseline_fi": {
                k: float(v) for k, v in (result.baseline_fi or {}).items()
            },
            # Criteria whose retention is an undefined ratio, not a low
            # one (see AnalysisResults.retention_degenerate).
            "retention_degenerate": sorted(
                name
                for name, flag in (result.retention_degenerate or {}).items()
                if flag
            ),
            "retention_warnings": result.retention_warnings(),
            "n_nodes": int(mesh.n_nodes),
            "n_elements": int(mesh.n_elements),
            "max_displacement_mm": float(max_disp_mm),
            "critical_criterion": getattr(rep, "critical_criterion", None),
            "critical_mode": getattr(rep, "critical_mode", None),
            "critical_ply": (
                int(rep.critical_ply)
                if rep is not None and getattr(rep, "critical_ply", None) is not None
                else None
            ),
            "ply_failure_indices": ply_fi,
            "ply_reserve_factors": ply_rf,
            "ply_failure_modes": clt_plain.get("ply_failure_modes", {}),
            "load_factor": clt_plain.get("load_factor"),
            "fe_report": failure_report_plain(result.fe_failure_report),
            "fe_report_pristine": failure_report_plain(
                result.fe_failure_report_pristine
            ),
            # Numpy arrays for the 3D viz. Stripped from the JSON export.
            "nodes": nodes_arr,
            "elements": elements_arr,
            "ply_ids": np.asarray(mesh.ply_ids, dtype=np.int64),
            "displacement": np.asarray(fr.displacement, dtype=np.float64),
            "stress_per_elem": stress_per_elem,
            "element_centers": element_centers,
            "fi_per_gauss": fi_per_gauss,
            # Precomputed global colorbar extrema for the y-slice
            # scrubber.  See issue #200.
            "stress_vmax_per_comp": stress_vmax_per_comp,
            "fi_vmax_per_crit": fi_vmax_per_crit,
            # Precomputed boundary-face triangulation cached once per
            # solve so slider re-renders skip the boundary cull. See
            # issue #198.
            "mesh3d_geometry": plotly_figs.compute_mesh3d_geometry(
                elements_arr
            ),
        }

    # CZM payload — only populated when AnalysisConfig.enable_czm=True
    # actually drove the FE solve down the Newton-Raphson path. Kept in
    # a sub-dict so the Analyze tab's results section can quickly check
    # ``results.get("czm")``
    # without juggling None-checks on a flat top-level structure.
    czm_payload: dict | None = None
    if cfg_dict.get("enable_czm", False) and result.czm_damage is not None:
        damage_arr = np.asarray(result.czm_damage)
        if damage_arr.size:
            damage_per_elem = (
                damage_arr.mean(axis=1) if damage_arr.ndim == 2 else damage_arr
            )
            n_above_half = int(np.sum(damage_per_elem > 0.5))
            max_d = float(np.max(damage_arr))
        else:
            damage_per_elem = damage_arr
            n_above_half = 0
            max_d = 0.0
        crack_per_iface = {
            int(k): float(v)
            for k, v in (result.czm_crack_length_per_interface or {}).items()
        }
        energy_per_iface = {
            int(k): float(v)
            for k, v in (result.czm_energy_per_interface or {}).items()
        }
        czm_payload = {
            "enabled": True,
            "converged": bool(result.czm_converged)
            if result.czm_converged is not None else None,
            "failure_hint": result.czm_failure_hint,
            "interfaces_used": list(result.czm_interfaces_used or []),
            "max_damage": max_d,
            "n_elements_above_half": n_above_half,
            "energy_dissipated": float(result.czm_energy_dissipated or 0.0),
            "crack_length_per_interface": crack_per_iface,
            "energy_per_interface": energy_per_iface,
            # Keep the full AnalysisResults object alongside the
            # scalar metrics so the Analyze tab's results section can call
            # ``czm_overview_figure(result)`` without re-running the
            # solve. The object is non-pickleable in places (e.g. it
            # holds mesh handles) so the JSON export must strip it; we
            # tag it with a leading underscore so ``_strip_arrays``
            # (which only filters ``np.ndarray``) can be extended to
            # drop underscore-prefixed keys too.
            "_result": result,
        }

    return {
        "summary": result.summary(),
        "loading": cfg_dict["loading"],
        "applied_strain_abs": float(cfg_dict["applied_strain"]),
        "max_angle_deg": float(np.degrees(result.max_angle_rad)),
        "effective_angle_deg": float(np.degrees(result.effective_angle_rad)),
        "morphology_factor": float(result.morphology_factor),
        "gamma_Y_eff": float(result.gamma_Y_eff),
        "analytical_knockdown": float(result.analytical_knockdown),
        "analytical_modulus_knockdown": float(
            result.analytical_modulus_knockdown
        ),
        "analytical_strength_MPa": float(result.analytical_strength_MPa),
        "analytical_strength_basis": result.analytical_strength_basis,
        "mesh_warning": result.mesh_warning() if fe is not None else None,
        "graded_warning": result.graded_warning(),
        "layup_scope_caveat": result.layup_scope_caveat,
        # The same, for the NCR summary to print above its numbers.
        "validity_warnings": result.validity_warnings(),
        "damage_index": float(result.damage_index),
        # None for a strip, for which it is not computed.
        "load_path_eccentricity_ratio": (
            float(result.load_path_eccentricity_ratio)
            if result.load_path_eccentricity_ratio is not None else None
        ),
        "bending_dominated": bool(result.bending_dominated),
        # Issue #452: the eccentric-column bending bound.
        "bending_bound_applied": bool(result.bending_bound_applied),
        "governing_bound": result.governing_bound,
        "bending_knockdown": (
            float(result.bending_knockdown)
            if result.bending_knockdown is not None else None
        ),
        "kink_band_knockdown": (
            float(result.kink_band_knockdown)
            if result.kink_band_knockdown is not None else None
        ),
        # Issue #455: which model produced analytical_knockdown, so the NCR
        # summary can look up the validation margin of the right regime.
        "analytical_path": analytical_path(result.config),
        # Issue #445: reporting only.
        "manufacturing_process": result.manufacturing_process,
        "process_out_of_scope": bool(result.process_out_of_scope),
        "process_scope_caveat": result.process_scope_caveat,
        "tension_mechanisms": (
            {k: float(v) if isinstance(v, (int, float, np.floating)) else v
             for k, v in result.tension_mechanisms.items()}
            if result.tension_mechanisms else None
        ),
        "fe": fe,
        "czm": czm_payload,
        # The live AnalysisResults, for the full-result archive download
        # (issue #277). Underscore-prefixed, so ``_strip_arrays`` keeps it
        # out of the JSON export exactly as it already does for the CZM
        # handle. Held for the archive and nothing else: a run that took an
        # hour should be downloadable rather than only screenshottable.
        "_result": result,
        # Progressive-damage summary — only when a progressive run happened
        # (``progressive_history`` is the reliable sentinel; the scalars
        # default to 0.0 / 1.0).
        "progressive": (
            {
                "knockdown": float(result.progressive_knockdown),
                "strength_MPa": float(result.progressive_strength_MPa),
                "pristine_strength_MPa": float(
                    result.progressive_pristine_strength_MPa
                ),
                "converged": result.progressive_converged,
                "reached_peak": result.progressive_reached_peak,
                "warnings": result.progressive_warnings(),
            }
            if result.progressive_history is not None
            else None
        ),
    }


def run_analysis_cached(
    cfg_payload: tuple,
    progress_callback: Callable[[str, float], None] | None = None,
) -> dict:
    """Run the analysis, reusing the result of an identical earlier run.

    Thin wrapper over :func:`_run_analysis`: a session-scoped, bounded
    lookup on ``cfg_payload`` (see :data:`_RUN_CACHE_MAX`) returns a
    previous run's result dict instantly, and a miss solves — forwarding
    ``progress_callback`` so the caller can drive live progress widgets
    (issue #377). The returned dict has exactly the shape
    :func:`_run_analysis` builds; a cache hit hands back the *same* object,
    so callers must not mutate it.
    """
    cached = _run_cache_get(cfg_payload)
    if cached is not None:
        return cached
    result = _run_analysis(cfg_payload, progress_callback=progress_callback)
    _run_cache_put(cfg_payload, result)
    return result


# ---------------------------------------------------------------------------
# CZM rendering
# ---------------------------------------------------------------------------


def _render_czm_results(czm: dict) -> None:
    """Render the *Cohesive Zone Modeling Results* section on the Analyze tab.

    Driven by the ``czm`` sub-dict that ``run_analysis_cached`` attaches
    to the results payload. When the underlying solve was enabled but
    produced no damage data (e.g. ``czm_damage`` is empty), the function
    surfaces a clear warning instead of crashing on the missing figure.
    """
    st.subheader("Research outputs")
    st.caption("Not design values: do not use them for a disposition.")
    with st.expander("Cohesive Zone Modeling Results", expanded=True):
        st.warning(f"**Caveat:** {COHESIVE_ZONE_CAVEAT}")
        result_obj = czm.get("_result")
        # Sentinel: enable_czm=True but no damage array was populated.
        # This usually means the solve failed before reaching the
        # Newton-Raphson stage or no cohesive elements were inserted.
        damage_missing = (
            result_obj is None
            or result_obj.czm_damage is None
            or not result_obj.czm_damage.size
        )
        if damage_missing:
            # If the Newton-Raphson solve reported a failure, lead with the
            # actionable tuning hint instead of the generic message.
            hint = czm.get("failure_hint")
            if czm.get("converged") is False and hint:
                st.error(hint)
            st.warning(
                "CZM was enabled but no damage data was produced — "
                "the solver may have failed before the Newton-Raphson "
                "stage, or no cohesive elements were inserted at the "
                "selected interfaces."
            )
            return

        # Top-line metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Max damage",
            f"{czm['max_damage']:.3f}",
            help=(
                "Peak Gauss-point damage scalar across every cohesive "
                "element. 0 = intact, 1 = fully separated."
            ),
        )
        m2.metric(
            "Energy dissipated",
            f"{czm['energy_dissipated']:.3e} N·mm",
            help="Total cohesive energy dissipated across all interfaces.",
        )
        m3.metric(
            "Elements w/ damage > 0.5",
            f"{czm['n_elements_above_half']}",
            help=(
                "Count of cohesive elements whose per-element mean "
                "damage exceeds 0.5 — a proxy for the partially-failed "
                "delamination footprint."
            ),
        )
        crack_lengths = czm.get("crack_length_per_interface", {}) or {}
        if crack_lengths:
            _total_crack = sum(crack_lengths.values())
            m4.metric(
                "Total crack length",
                f"{_total_crack:.3e} mm",
                help=(
                    "Summed crack length across all cohesive "
                    "interfaces (element area / mesh width, with "
                    "damage > 0.99)."
                ),
            )
        else:
            m4.metric("Total crack length", "—")

        st.caption(
            f"Converged: **{czm.get('converged')}**  ·  "
            f"Interfaces: "
            f"**{', '.join(str(i) for i in czm.get('interfaces_used', [])) or '(none)'}**"
        )

        # Damage onset: the load at which the first interface point reaches
        # its mixed-mode strength (issue #453), where it is, and whether
        # the model's loaded end rather than the wrinkle set it (#465).
        hist = getattr(result_obj, "czm_damage_history", None)
        onset = hist.initiation() if hist is not None else None
        if hist is not None and onset is not None:
            where = ""
            if onset.location is not None and hist.x_max > hist.x_min:
                x_rel = (onset.location[0] - hist.x_min) / (
                    hist.x_max - hist.x_min)
                where = f" at x/L = {x_rel:.2f}"
            st.markdown(
                f"**Damage onset:** {onset.nominal_stress:.1f} MPa{where}"
                + (" (extrapolated past the ramp)" if onset.extrapolated
                   else ""),
                help=(
                    "Carried stress at which the first cohesive interface "
                    "point reaches its mixed-mode interlaminar strength. "
                    "A delamination-onset load, not a strength prediction: "
                    "see Interpreting results, 'CZM outcomes'."
                ),
            )
            if onset.at_loaded_end:
                gauge = hist.gauge_initiation()
                gauge_txt = (
                    f"{gauge.nominal_stress:.1f} MPa"
                    if gauge is not None else "not available"
                )
                st.warning(
                    "The damage onset is at a loaded end of the model "
                    "(within one laminate thickness), set by the end "
                    "boundary condition rather than the wrinkle. "
                    f"Onset away from the ends: **{gauge_txt}**."
                )

        # Non-converged solve: surface the actionable tuning hint so the
        # user learns which knob to turn rather than a bare "converged:
        # False". Partial damage results above are still shown.
        if czm.get("converged") is False:
            st.error(
                czm.get("failure_hint")
                or (
                    "The CZM solve did not converge. Try more load "
                    "increments (czm_n_load_increments) or a looser Newton "
                    "tolerance (czm_newton_tol)."
                )
            )

        # Per-interface crack-length table
        if crack_lengths:
            st.markdown("**Crack length per interface**")
            rows = sorted(crack_lengths.items())
            st.table(
                {
                    "Interface": [str(i) for i, _ in rows],
                    "Crack length (mm)": [f"{v:.4e}" for _, v in rows],
                    "Energy (N·mm)": [
                        f"{czm.get('energy_per_interface', {}).get(i, 0.0):.4e}"
                        for i, _ in rows
                    ],
                }
            )

        # 2x2 overview figure from wrinklefe.viz.plots_2d
        try:
            from wrinklefe.viz import czm_overview_figure as _czm_fig

            # damage_missing above guarantees result_obj is not None here.
            assert result_obj is not None
            fig = _czm_fig(result_obj)
            st.pyplot(fig, clear_figure=True)
        except Exception as exc:
            st.warning(
                f"Could not render the CZM overview figure: {exc}"
            )


# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------

def _assemble_cfg_payload(
    inputs: SidebarInputs,
    layup: list,
    effective_analytical_only: bool,
    *,
    morphology_override: str | None = None,
) -> tuple:
    """Build the immutable, hashable analysis payload from the sidebar
    inputs.

    Single source of truth for both the run handler (which solves on it and
    stores it) and the staleness check (which rebuilds the live sidebar
    payload each rerun and compares it against the stored one). A plain
    function of its arguments: ``inputs`` is what the sidebar holds, and
    ``layup`` and ``effective_analytical_only`` are passed separately
    because the caller validates the first and the comparison re-derives
    the second per morphology. Mesh / CZM / surface-pocket keys are added
    only when they affect the result, so the payload stays a faithful
    fingerprint of the run (issue #374).

    ``morphology_override`` builds the payload for a morphology other than
    the selected one — the morphology-comparison view (issue #263) needs
    one payload per compared morphology. It is *not* a field swap on the
    finished tuple: the surface-resin-pocket keys are gated on whether the
    morphology is tool-flat, so overriding the name alone would produce a
    config this app would never build for that morphology (``tool_flat``
    without its pinned side, or a legacy pocket opt-in riding along on a
    morphology that cannot carry it). The gate is therefore re-derived
    from the effective morphology below. With the override unset every
    key is computed exactly as before, so the payload — and the run-cache
    key and staleness comparison that depend on it — are unchanged.
    """
    _morph = inputs.morphology if morphology_override is None else morphology_override
    # Re-derive the morphology-dependent surface-pocket gate (mirrors the
    # sidebar block that sets ``_is_tool_flat_selected`` /
    # ``_legacy_pockets_active``).
    _tool_flat_sel = _morph == "tool_flat"
    _legacy_pockets = bool(
        inputs.enable_surface_pockets
        and not _tool_flat_sel
        and _is_tool_flat_morphology(_morph, inputs.decay_floor)
    )
    # These have no FE model, so none of its features travels with them.
    _closed_form = _morph in CLOSED_FORM_SHAPES

    cfg_items: dict = {
        "amplitude": inputs.amplitude,
        "wavelength": inputs.wavelength,
        # The envelope a closed-form shape has, which its reports then name.
        "width": (
            closed_form_envelope(_morph, inputs.wavelength)
            if _closed_form else inputs.width
        ),
        "morphology": _morph,
        # The other morphologies have no floor.
        "decay_floor": (
            inputs.decay_floor if _morph in DECAY_FLOOR_MORPHOLOGIES
            else DEFAULT_DECAY_FLOOR
        ),
        "amplitude_profile": inputs.amplitude_profile,
        "amplitude_profile_decay_length": inputs.amplitude_profile_decay_length,
        "amplitude_profile_axis": inputs.amplitude_profile_axis,
        "loading": inputs.loading,
        "ply_thickness": inputs.ply_thickness,
        "angles_tuple": tuple(layup),
        "applied_strain": inputs.applied_strain_pct / 100.0,
        "delta_T": float(inputs.delta_T),
        "material_tuple": tuple(sorted(inputs.material_dict.items())),
        "analytical_only": effective_analytical_only,
    }
    # Issue #445. Only a specified process enters the payload, so the
    # default run's cache key is unchanged.
    if inputs.manufacturing_process != DEFAULT_MANUFACTURING_PROCESS:
        cfg_items["manufacturing_process"] = inputs.manufacturing_process
    # Mesh keys only matter for the FE path; omitting them in
    # analytical-only mode means the cache key doesn't churn when the
    # user tweaks nx/ny/nz.
    if not effective_analytical_only:
        cfg_items["nx"] = int(inputs.nx)
        cfg_items["ny"] = int(inputs.ny)
        cfg_items["nz_per_ply"] = int(inputs.nz_per_ply)
    # CZM keys — only added when CZM is enabled so the cache key
    # for non-CZM runs is bit-identical to the pre-CZM behaviour.
    if inputs.enable_czm and not _closed_form:
        cfg_items["enable_czm"] = True
        cfg_items["czm_interfaces"] = inputs.czm_interfaces_choice
        cfg_items["czm_GIc"] = float(inputs.czm_GIc)
        cfg_items["czm_GIIc"] = float(inputs.czm_GIIc)
        cfg_items["czm_sigma_max"] = float(inputs.czm_sigma_max)
        cfg_items["czm_tau_max"] = float(inputs.czm_tau_max)
        cfg_items["czm_n_load_increments"] = int(inputs.czm_load_increments)
        cfg_items["czm_newton_tol"] = float(inputs.czm_newton_tol)
    # Surface resin pockets (issues #361 / #371).
    #   - tool_flat: thread the pinned side + transition-ply width; the
    #     config auto-enables the pockets on the FE path.
    #   - legacy opt-in: only added when requested AND the morphology is
    #     tool-flat, so the config never sees the flag with an
    #     incompatible morphology (bit-identical cache key when off).
    if _tool_flat_sel:
        cfg_items["surface_pocket_side"] = inputs.surface_pocket_side
        cfg_items["surface_transition_plies"] = int(inputs.surface_transition_plies)
    elif _legacy_pockets:
        cfg_items["enable_surface_resin_pockets"] = True
        cfg_items["surface_pocket_side"] = inputs.surface_pocket_side
    if _closed_form:
        cfg_items["wrinkled_face"] = inputs.wrinkled_face
        if _morph == "strip":
            cfg_items["strip_plies_above"] = int(inputs.strip_plies_above)
    # Through-width transverse envelope (#300 / #375). Only threaded for a
    # compatible non-uniform mode (the gate above clears ``_transverse_threaded``
    # for the CZM combo), so a payload carrying ``transverse_mode`` is always a
    # valid FE-path config. ``span`` / ``width`` travel only when pinned (a 0
    # sentinel resolved to ``None``), keeping the default cache key untouched.
    if inputs.transverse_threaded and not _closed_form:
        cfg_items["transverse_mode"] = inputs.transverse_mode
        if inputs.transverse_span is not None:
            cfg_items["transverse_span"] = float(inputs.transverse_span)
        if inputs.transverse_width is not None:
            cfg_items["transverse_width"] = float(inputs.transverse_width)
    return tuple(sorted(cfg_items.items()))


def _app_wrinklefe_version() -> str:
    """Installed package version, or a visible sentinel when unknown.

    One lookup for every export that stamps provenance: the results JSON,
    the analysis summary and the morphology comparison.
    """
    try:
        return version("wrinklefe")
    except PackageNotFoundError:
        return "0.0.0+unknown"


def _comparison_analytical_only(inputs: SidebarInputs, morph: str) -> bool:
    """Resolve *Analytical only* for one compared morphology.

    The run handler's ladder, re-derived per morphology because the
    surface-resin-pocket opt-in is morphology-gated: the legacy checkbox
    forces the FE path, but only on a morphology that can actually carry
    pockets. Without this, comparing ``stack`` against ``graded`` with
    the opt-in ticked would silently solve one on the FE path and the
    other analytically and present the two knockdowns in the same column.
    """
    _tool_flat = morph == "tool_flat"
    _legacy_pockets = bool(
        inputs.enable_surface_pockets
        and not _tool_flat
        and _is_tool_flat_morphology(morph, inputs.decay_floor)
    )
    return (
        bool(inputs.analytical_only)
        and not bool(inputs.enable_czm)
        and not _legacy_pockets
        and not inputs.transverse_threaded
    )


def _comparison_payloads(
    inputs: SidebarInputs, layup: list, morphs: Sequence[str]
) -> list[tuple[str, tuple]]:
    """One ``(morphology, cfg_payload)`` per compared morphology.

    Each payload is built by :func:`_assemble_cfg_payload` with the
    morphology overridden, so it is exactly the payload a single *Run
    analysis* on that morphology would produce — which also means the
    comparison shares the run cache with single runs in both directions.
    """
    return [
        (
            morph,
            _assemble_cfg_payload(
                inputs,
                layup,
                _comparison_analytical_only(inputs, morph),
                morphology_override=morph,
            ),
        )
        for morph in morphs
    ]


def _morphology_settings(cfg_payload: tuple) -> str:
    """The settings that not every compared morphology has, in words.

    A compared row that has one must name it: the sidebar shows it only
    while that morphology is selected.
    """
    cfg = dict(cfg_payload)
    named = []
    if cfg["morphology"] == "graded":
        named.append(f"decay floor {cfg['decay_floor']:g}")
    if cfg["morphology"] == "tool_flat":
        named.append(f"pinned surface {cfg['surface_pocket_side']}")
        named.append(f"transition plies {cfg['surface_transition_plies']}")
    if cfg.get("enable_surface_resin_pockets"):
        # The opt-in: only a morphology with a flat surface takes it.
        named.append(f"surface resin pockets {cfg['surface_pocket_side']}")
    return ", ".join(named)


def _comparison_refusal(morphology: str) -> str | None:
    """Why the sidebar's sizes cannot be compared across morphologies.

    ``None`` for a wave. The full height of a bump, read as the half
    height of a wave, describes a wrinkle twice as high.
    """
    if morphology not in CLOSED_FORM_SHAPES:
        return None
    return (
        f"Not available for a *{morphology}*: the amplitude and the "
        "wavelength in the sidebar do not mean the same for the "
        f"morphologies compared. Here they are {size_meaning(morphology)}; "
        f"there they are {size_meaning(DEFAULT_MORPHOLOGY)}. Choose one of "
        "them as **Morphology** and enter its sizes first."
    )


def _render_comparison_note(inputs: SidebarInputs) -> None:
    """What a comparison would run, under its settings."""
    refusal = _comparison_refusal(inputs.morphology)
    if refusal:
        st.caption(refusal)
        return
    jobs = _comparison_payloads(
        inputs, [], inputs.compare_morphologies_selected
    )
    if len(jobs) < COMPARE_MIN_MORPHOLOGIES:
        st.caption(
            f"Select at least {COMPARE_MIN_MORPHOLOGIES} morphologies "
            "to enable the comparison."
        )
        return
    settings = [
        f"*{morph}*: {text}" for morph, payload in jobs
        if (text := _morphology_settings(payload))
    ]
    if settings:
        st.caption(
            "Settings used — " + "; ".join(settings) + ". They are the ones "
            "the Expert-mode sidebar shows while that morphology is selected."
        )
    n_fe = sum(not dict(payload)["analytical_only"] for _, payload in jobs)
    if n_fe == 0:
        st.caption(f"{len(jobs)} analytical runs — well under a second.")
        return
    st.warning(
        f"This is **{n_fe} FE solve{'' if n_fe == 1 else 's'}**"
        + (
            ", one per morphology"
            if n_fe == len(jobs)
            else f" and {len(jobs) - n_fe} analytical"
        )
        + ", run one after another. "
        + (
            "Cohesive zones, surface resin pockets and a transverse mode "
            "need the FE model; switch them off for a quick sensitivity "
            "check first."
            if inputs.analytical_only
            else "Tick *Analytical only* for a quick sensitivity check first."
        )
    )


def _per_ply_csv(angles: Sequence[float], fe: dict | None) -> str:
    """Per-ply results as CSV text, one row per ply.

    The same table as :func:`wrinklefe.io.results.export_results_csv`:
    the pristine laminate by lamination theory, then the wrinkled laminate
    and its flat baseline from the FE field (the ``fe_`` columns).  A
    reserve factor is the ply's own load factor, not ``1 / max_FI``.  A
    column whose report is missing is left empty.
    """
    fe = fe or {}
    rows = per_ply_rows(
        list(angles), fe, fe.get("fe_report"), fe.get("fe_report_pristine"),
    )
    return per_ply_csv_text(rows)


def _per_ply_fe_figure(fe: dict | None) -> Figure | None:
    """Per-ply failure index of the wrinkled laminate against its flat
    baseline, both from the FE field.  ``None`` without an FE report."""
    report = (fe or {}).get("fe_report") or {}
    indices = report.get("ply_failure_indices") or {}
    if not indices:
        return None
    criterion = report.get("critical_criterion")
    if criterion not in indices:
        criterion = next(iter(indices))
    wrinkled = np.asarray(indices[criterion], dtype=float)
    pristine_indices = (
        ((fe or {}).get("fe_report_pristine") or {}).get("ply_failure_indices")
        or {}
    ).get(criterion)
    plies = np.arange(len(wrinkled))
    critical = report.get("critical_ply")

    fig, ax = plt.subplots(figsize=(7, 3))
    width = 0.4 if pristine_indices is not None else 0.7
    offset = width / 2 if pristine_indices is not None else 0.0
    if pristine_indices is not None:
        ax.bar(
            plies - offset, np.asarray(pristine_indices, dtype=float), width,
            color="0.8", edgecolor="0.4", linewidth=0.6, label="flat baseline",
        )
    bars = ax.bar(
        plies + offset, wrinkled, width,
        color=MORPHOLOGY_COLORS["stack"], label="wrinkled",
    )
    # The first ply to fail: hatched and outlined, so it is identifiable
    # in grayscale and with a colour-vision deficiency.
    if critical is not None and 0 <= critical < len(bars):
        bars[critical].set_color(MORPHOLOGY_COLORS["concave"])
        bars[critical].set_edgecolor("black")
        bars[critical].set_linewidth(1.6)
        bars[critical].set_hatch("//")
    ax.axhline(1.0, color="grey", linestyle="--", linewidth=0.6)
    ax.set_xticks(plies)
    ax.set_xlabel("Ply index")
    ax.set_ylabel(f"FI ({criterion})")
    ax.legend(
        frameon=False, fontsize=8, ncol=2,
        loc="lower right", bbox_to_anchor=(1.0, 1.0),
    )
    fig.tight_layout()
    return fig


def _first_ply_failure_text(report: dict | None) -> str | None:
    """One line naming a report's first ply failure, or ``None``."""
    report = report or {}
    criterion = report.get("critical_criterion")
    if not criterion:
        return None
    pieces = [f"criterion `{criterion}`"]
    if report.get("critical_mode"):
        pieces.append(f"mode `{report['critical_mode']}`")
    if report.get("critical_ply") is not None:
        pieces.append(f"ply index `{report['critical_ply']}`")
    if report.get("load_factor") is not None:
        pieces.append(f"load factor `{report['load_factor']:.3f}`")
    return ", ".join(pieces)


def _comparison_report(fe: dict | None) -> dict:
    """The failure report a morphology's comparison row is read from.

    The wrinkled laminate's FE report where the payload has one.  The
    lamination-theory keys on the payload itself describe the flat
    laminate, which is the same for every morphology; they are the
    fallback for a payload cached before the FE report existed.
    """
    fe = fe or {}
    return fe.get("fe_report") or fe


def _comparison_max_fi(fe: dict | None) -> float | None:
    """Largest failure index of the wrinkled laminate, across every
    criterion and ply.

    ``None`` on the analytical path, which has no failure indices at all
    — reported as an empty cell rather than a zero, because "no FE was
    run" and "nothing was close to failing" are different answers.
    """
    ply_fi = _comparison_report(fe).get("ply_failure_indices") or {}
    values = [
        float(v)
        for arr in ply_fi.values()
        for v in arr
        if math.isfinite(float(v))
    ]
    return max(values) if values else None


def _comparison_rows(
    comparison: dict[str, dict],
    payloads: dict[str, tuple] | None = None,
) -> list[dict]:
    """Flatten the stored comparison into one row per morphology.

    Pure: takes the result dicts the run path already builds, so it is
    testable without Streamlit and without a solve. ``payloads`` holds what
    each was computed from, for the settings only that morphology has.
    """
    rows = []
    for morph, res in comparison.items():
        fe = res.get("fe")
        rows.append({
            "morphology": morph,
            "knockdown": float(res["analytical_knockdown"]),
            "strength_MPa": float(res["analytical_strength_MPa"]),
            "max_angle_deg": float(res["max_angle_deg"]),
            "morphology_factor": float(res["morphology_factor"]),
            "damage_index": float(res["damage_index"]),
            "max_FI": _comparison_max_fi(fe),
            "critical_criterion": _comparison_report(fe).get(
                "critical_criterion"
            ),
            "critical_mode": _comparison_report(fe).get("critical_mode"),
            "analytical_only": fe is None,
            "strength_basis": res.get(
                "analytical_strength_basis", "laminate"),
            "bending_dominated": bool(res.get("bending_dominated")),
            "graded_warning": res.get("graded_warning"),
            "layup_scope_caveat": res.get("layup_scope_caveat"),
            "morphology_settings": (
                _morphology_settings(payloads[morph])
                if payloads and morph in payloads else ""
            ),
        })
    return rows


def _comparison_csv(rows: Sequence[dict], cfg_payload: tuple) -> bytes:
    """Combined CSV — one row per morphology, plus config provenance.

    The provenance columns repeat on every row rather than riding in a
    header comment, so the file loads straight into Pandas or Excel and
    a row still says which laminate and geometry produced it once it has
    been copied out of context.
    """
    cfg = dict(cfg_payload)
    provenance = {
        "amplitude_mm": cfg.get("amplitude"),
        "wavelength_mm": cfg.get("wavelength"),
        "width_mm": cfg.get("width"),
        "loading": cfg.get("loading"),
        "applied_strain": cfg.get("applied_strain"),
        "ply_thickness_mm": cfg.get("ply_thickness"),
        "layup_deg": ";".join(
            str(a) for a in (cfg.get("angles_tuple") or ())
        ),
        "wrinklefe_version": _app_wrinklefe_version(),
    }
    columns = [
        "morphology", "knockdown", "strength_MPa", "max_angle_deg",
        "morphology_factor", "damage_index", "max_FI",
        "critical_criterion", "critical_mode", "analytical_only",
        "strength_basis", "bending_dominated", "morphology_settings",
        *provenance,
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        out = {k: ("" if row.get(k) is None else row.get(k)) for k in row}
        out.update(provenance)
        writer.writerow(out)
    return buf.getvalue().encode()


def _comparison_figure(rows: Sequence[dict]):
    """Knockdown per morphology, coloured by the central palette.

    Returns ``None`` when Plotly is unavailable, so a missing optional
    dependency degrades to the table rather than breaking the tab.
    """
    try:
        import plotly.graph_objects as go
    except Exception:  # noqa: BLE001 — optional dependency
        return None

    from wrinklefe.viz.style import MORPHOLOGY_COLORS

    names = [r["morphology"] for r in rows]
    values = [r["knockdown"] for r in rows]
    fig = go.Figure(
        go.Bar(
            x=names,
            y=values,
            marker_color=[
                MORPHOLOGY_COLORS.get(n, "gray") for n in names
            ],
            text=[f"{v:.3f}" for v in values],
            textposition="outside",
            hovertemplate="%{x}<br>knockdown %{y:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis_title="Morphology",
        yaxis_title="Knockdown (fraction of pristine strength)",
        # Knockdown is a fraction of pristine strength: anchoring at 0
        # keeps the bar lengths proportional, so a 0.62 does not look
        # twice a 0.58 because the axis started at 0.55.
        yaxis=dict(range=[0.0, max(1.0, max(values) * 1.15)]),
        showlegend=False,
        margin=dict(l=10, r=10, t=30, b=10),
        height=340,
    )
    return fig


def _live_cfg_payload(inputs: SidebarInputs) -> tuple | None:
    """The payload a run of the current inputs would use, or ``None`` when
    there is none (a layup that does not parse)."""
    try:
        return _assemble_cfg_payload(
            inputs,
            parse_layup(inputs.layup_str),
            inputs.effective_analytical_only,
        )
    except Exception:
        return None


def _is_stale(inputs: SidebarInputs, stored: tuple | None) -> bool:
    """Whether the sidebar has moved away from what *stored* describes.

    Inputs that make no payload count as moved: a result on display is not
    for a layup that cannot be read.
    """
    return stored is not None and _live_cfg_payload(inputs) != stored


def _current_config(inputs: SidebarInputs) -> AnalysisConfig | None:
    """The effective :class:`AnalysisConfig` the live sidebar state describes.

    Builds the same payload a run would use (:func:`_live_cfg_payload`) and
    turns it into an :class:`AnalysisConfig` via :func:`_config_from_payload`,
    so it is exactly the config the current inputs describe and is available
    before any run. Returns ``None`` when the inputs can't be assembled into
    a valid config (e.g. a half-typed layup), so a caller can disable its
    button instead of crashing.

    Shared by the config-file download and the permalink (issue #281): one
    link and one file off the same inputs must describe the same case.
    """
    payload = _live_cfg_payload(inputs)
    if payload is None:
        return None
    try:
        return _config_from_payload(payload)
    except Exception:
        return None


def _current_config_json(inputs: SidebarInputs) -> str | None:
    """Serialise the current effective config, or ``None`` if there isn't one."""
    config = _current_config(inputs)
    return None if config is None else config.to_json()


# ---------------------------------------------------------------------------
# Inverse goal-seek helpers (issue #280).
# ---------------------------------------------------------------------------


def _gs_unit_suffix(parameter: str) -> str:
    """`` mm`` for a length parameter, empty otherwise (never a guess)."""
    unit = GS_PARAMETER_UNITS.get(parameter)
    return f" {unit}" if unit else ""


def _critical_limit_block(
    result: CriticalValueResult | None,
    goalseek_payload: tuple | None,
    run_payload: tuple | None,
) -> dict | None:
    """The NCR ``critical_limit`` block for a stored goal-seek result.

    Returns ``None`` unless the search **converged** *and* it was run
    against exactly the configuration the displayed results were computed
    from — the stored goal-seek payload and the run payload are the same
    hashable fingerprint ``_assemble_cfg_payload`` builds, so equality is
    the whole test.

    The guard is deliberately strict. An acceptance limit is a number a
    Material Review Board reads off an official attachment; a limit
    derived for a *different* laminate, loading or morphology riding
    along on someone else's NCR is a wrong-number-on-a-controlled-
    document hazard, and the search range itself is derived from the base
    config (for ``wavelength`` it is scaled from the base value), so the
    result genuinely does not transfer between configurations.
    """
    if result is None or goalseek_payload is None or run_payload is None:
        return None
    if result.status != "converged" or result.critical_value is None:
        return None
    if tuple(goalseek_payload) != tuple(run_payload):
        return None
    return {
        "parameter": result.parameter,
        "parameter_units": GS_PARAMETER_UNITS.get(result.parameter),
        "direction": result.direction,
        "objective": result.objective_name,
        "target": float(result.target),
        "target_units": "MPa" if result.target_is_strength else None,
        "critical_value": float(result.critical_value),
        "achieved_knockdown": (
            None if result.achieved_knockdown is None
            else float(result.achieved_knockdown)
        ),
        "achieved_strength_MPa": (
            None if result.achieved_strength_MPa is None
            else float(result.achieved_strength_MPa)
        ),
        "method": "analytical" if result.analytical_only else "fe",
        "n_evaluations": int(result.n_evaluations),
        "rtol": float(result.rtol),
    }


def _constant_amplitude_note(amplitude_profile: str) -> str | None:
    """What an amplitude profile does not change, or ``None`` without one.

    The closed-form models take the wrinkle's angle at the full amplitude.
    The page draws the tapered wrinkle, so a knockdown that ignores the
    taper has to say so. The bending bound ignores it too: the taper
    leaves the crest, where the load path is furthest off, at the full
    amplitude.
    """
    if amplitude_profile == "constant":
        return None
    return (
        f"The {amplitude_profile} amplitude profile shapes the FE mesh. The "
        "analytical model takes the fibre angle at the full amplitude, so "
        "the analytical knockdown, and with it the strength loss and the "
        "severity, does not show the taper."
    )


def _comparison_is_stale(inputs: SidebarInputs) -> bool:
    """Have the sidebar inputs moved since the stored comparison ran?

    Rebuilds what the same comparison would run now and compares it with
    what it did run. The sidebar's own **Morphology** selector is in
    neither, nor is a setting that none of the compared morphologies has.
    """
    stored = st.session_state.get("morph_comparison_payloads")
    if not stored:
        return False
    try:
        layup = parse_layup(inputs.layup_str)
    except ValueError:
        return True  # as in _is_stale
    live = dict(_comparison_payloads(inputs, layup, list(stored)))
    return bool(live != stored)


def _render_morphology_comparison(
    comparison: dict[str, dict],
    payloads: dict[str, tuple],
    stale: bool,
    failures: dict[str, str] | None = None,
) -> None:
    """Render the stored morphology comparison: table, chart, download.

    ``failures`` maps a requested morphology to why it could not be run.
    They are shown, not dropped: a morphology missing from the table
    without explanation reads as "not requested", which is a different
    and misleading statement.
    """
    st.subheader("Morphology comparison")
    if stale:
        st.warning(
            "⚠️ **Inputs have changed since this comparison.** The numbers "
            "below were computed for the previous configuration. Click "
            "**Compare morphologies** to run it again.",
            icon="⚠️",
        )

    rows = _comparison_rows(comparison, payloads)
    if not rows:
        st.info("No comparison results to show.")
        return
    cfg_payload = next(iter(payloads.values()), None)

    if failures:
        st.warning(
            "**Not comparable with these inputs:** "
            + "; ".join(f"`{m}`" for m in failures)
            + ". The rest are shown below.",
            icon="⚠️",
        )
        with st.expander("Why these morphologies could not be run"):
            for _m, _why in failures.items():
                st.markdown(f"**{_m}** — {_why}")

    _analytical = all(r["analytical_only"] for r in rows)
    st.caption(
        "Same laminate, geometry and loading; only the through-thickness "
        "morphology differs. "
        + (
            "Analytical path — no failure indices, so **max FI** is blank."
            if _analytical
            else "FE path."
        )
    )

    # The same warning a single run shows (issue #439).
    _bending = [r["morphology"] for r in rows if r.get("bending_dominated")]
    if _bending:
        st.warning(
            "**Bending-dominated wrinkle** for "
            + ", ".join(f"`{m}`" for m in _bending)
            + ": the wrinkle shifts the load path enough that the section "
            "bends as well as kinks, so these knockdowns are outside the "
            "validated range. Run the morphology on its own for details."
        )
    if rows[0].get("layup_scope_caveat"):
        st.warning(
            "**Layup outside the scope of the closed-form models:** "
            f"{rows[0]['layup_scope_caveat']}"
        )
    for row in rows:
        if row.get("graded_warning"):
            st.warning(f"**`{row['morphology']}`:** {row['graded_warning']}")
    _profile_note = _constant_amplitude_note(
        str(dict(cfg_payload or ()).get("amplitude_profile", "constant")))
    if _profile_note:
        st.warning(f"**Amplitude profile in the analytical model:** {_profile_note}")

    # Spread first: it is the answer to the question the view exists for.
    _kds = [r["knockdown"] for r in rows]
    _lo = min(rows, key=lambda r: r["knockdown"])
    _hi = max(rows, key=lambda r: r["knockdown"])
    _col_a, _col_b, _col_c = st.columns(3)
    _col_a.metric(
        "Most severe", f"{_lo['knockdown']:.3f}", _lo["morphology"],
        delta_color="off",
    )
    _col_b.metric(
        "Least severe", f"{_hi['knockdown']:.3f}", _hi["morphology"],
        delta_color="off",
    )
    _col_c.metric(
        "Spread", f"{max(_kds) - min(_kds):.3f}",
        "knockdown range", delta_color="off",
    )

    fig = _comparison_figure(rows)
    if fig is not None:
        st.plotly_chart(fig, width="stretch")

    st.dataframe(
        [
            {
                "morphology": r["morphology"],
                "knockdown": round(r["knockdown"], 4),
                **({
                    "strength (MPa)"
                    if r.get("strength_basis", "laminate") == "laminate"
                    else "0° ply strength (MPa)": round(r["strength_MPa"], 1),
                } if r.get("strength_basis") != NO_ZERO_PLY_BASIS else {}),
                "θ_max (deg)": round(r["max_angle_deg"], 2),
                "morphology factor": round(r["morphology_factor"], 4),
                "damage index D": round(r["damage_index"], 4),
                "max FI": (
                    round(r["max_FI"], 4) if r["max_FI"] is not None else None
                ),
                "governing criterion": r["critical_criterion"],
                "own settings": r["morphology_settings"],
            }
            for r in rows
        ],
        width="stretch",
        hide_index=True,
    )

    if cfg_payload is not None:
        st.download_button(
            "Download comparison as CSV",
            data=_comparison_csv(rows, cfg_payload),
            file_name="wrinklefe_morphology_comparison.csv",
            mime="text/csv",
            help=(
                "One row per morphology, with the laminate and geometry "
                "repeated on each row so a row still identifies its run "
                "once copied out of context."
            ),
        )


def _warn_about_limit(result: CriticalValueResult) -> None:
    """Show the validity warnings of the case the limit describes.

    A single run shows them; the limit, which people quote, did not.
    """
    if result.critical_config is None:
        return
    limit = WrinkleAnalysis(result.critical_config).run(analytical_only=True)
    _limit_caveat = bending_caveat(
        limit.bending_dominated, limit.bending_bound_applied,
        limit.governing_bound,
    )
    if _limit_caveat:
        _limit_label = (
            "Bending-dominated wrinkle at this limit"
            if limit.bending_dominated
            else "Bending bound governs at this limit"
        )
        st.warning(f"**{_limit_label}:** {_limit_caveat}")
    if limit.layup_scope_caveat:
        st.warning(
            "**Layup outside the scope of the closed-form models:** "
            f"{limit.layup_scope_caveat}"
        )
    graded = limit.graded_warning()
    if graded:
        st.warning(
            f"**Graded wrinkle through the whole thickness:** {graded}")
    if limit.process_out_of_scope:
        st.warning(
            "**Manufacturing process outside the validated scope:** "
            f"{limit.process_scope_caveat}"
        )
    profile_note = _constant_amplitude_note(
        result.critical_config.amplitude_profile)
    if profile_note:
        st.warning(f"**Amplitude profile in the analytical model:** {profile_note}")


def _render_goalseek_result(
    result: CriticalValueResult, stale: bool
) -> None:
    """Render a stored goal-seek result: the answer, or the refusal.

    Refusal messages are shown **verbatim**. The engine's messages quote
    the measurements behind the refusal and name the knob that has to
    move; paraphrasing them loses the diagnosis.
    """
    st.subheader("Acceptable limit (inverse goal-seek)")
    if stale:
        st.warning(
            "⚠️ **Inputs have changed since this search.** The limit below "
            "was computed for the previous configuration. Click **Find "
            "acceptable limit** to search again.",
            icon="⚠️",
        )

    unit = _gs_unit_suffix(result.parameter)
    target_unit = " MPa" if result.target_is_strength else ""
    if result.status == "converged" and result.critical_value is not None:
        extreme = (
            "Largest" if result.direction == "decreasing" else "Smallest"
        )
        g1, g2, g3 = st.columns(3)
        g1.metric(
            f"{extreme} acceptable {result.parameter}",
            f"{result.critical_value:.4g}{unit}",
            help=(
                "The conservative answer: the value on the *acceptable* "
                "side of the root. Quote this number, not the raw root."
            ),
        )
        _achieved = result.achieved_objective
        _root = result.critical_value_root
        g2.metric(
            f"Achieved {result.objective_name}",
            "—" if _achieved is None else f"{_achieved:.4f}{target_unit}",
            help=(
                f"Measured at the reported limit by a real forward run "
                f"(target {result.target:.4g}{target_unit})."
            ),
        )
        g3.metric(
            "Forward evaluations",
            f"{result.n_evaluations}",
            help=(
                "Full forward solves spent on the scan, the root-find and "
                "the safe-side verification."
            ),
        )
        st.success(
            f"**{result.critical_value:.4g}{unit}** is the {extreme.lower()} "
            f"{result.parameter} these inputs can carry with "
            f"{result.objective_name} ≥ {result.target:.4g}{target_unit}. "
            f"`brentq` converges *to* the root, not to the acceptable side "
            f"of it, so the search backs the answer off toward safety and "
            f"**verifies it with an extra forward run** — the achieved "
            f"value above is that check, not an interpolation. The raw "
            f"root was "
            f"{'—' if _root is None else format(_root, '.6g')}{unit}; the "
            f"conservative value is the one to quote."
        )
        if result.message:
            st.warning(result.message)
        st.caption(CRITICAL_LIMIT_SCOPE)
        _warn_about_limit(result)
    elif result.status == "no_crossing":
        st.warning(result.message, icon="ℹ️")
        st.caption(
            "*No crossing in range* is not necessarily an error: it can "
            "simply mean no defect size in the searched range fails your "
            "criterion."
        )
    else:
        st.error(result.message, icon="🚫")

    # The scanned curve is the evidence behind both the answer and every
    # refusal, so it is drawn whenever there are measurements to draw.
    if result.scan_values:
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        result.plot(ax=ax)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)
        st.caption(
            f"Scan over [{result.bounds[0]:.4g}, {result.bounds[1]:.4g}]"
            f"{unit} "
            f"(lower bound: {result.bounds_source[0]}, upper: "
            f"{result.bounds_source[1]}) · direction measured: "
            f"{result.direction} · {result.sign_changes} sign change"
            f"{'' if result.sign_changes == 1 else 's'} · "
            f"{'analytical' if result.analytical_only else 'FE'} path"
        )

    if result.evaluations:
        with st.expander("Evaluation ledger", expanded=False):
            st.dataframe(
                [
                    {
                        "#": ev.index,
                        result.parameter: ev.value,
                        result.objective_name: ev.objective,
                        "knockdown": ev.knockdown,
                        **(
                            {"strength (MPa)": ev.strength_MPa}
                            if result.target_is_strength else {}
                        ),
                        "residual": ev.residual,
                        "phase": ev.phase,
                        "runtime (s)": round(ev.runtime_s, 4),
                    }
                    for ev in result.evaluations
                ],
                width="stretch",
                hide_index=True,
            )
            st.caption(
                "Phases: `scan` measures direction and monotonicity, "
                "`root` is the bracketed root-find, `backoff` steps to the "
                "safe side, `verify` is the confirming forward run."
            )

    if (
        result.status == "converged"
        and result.critical_value is not None
        and result.parameter in GS_PARAMETERS
    ):
        _lowest, _highest = GS_PARAMETER_RANGES[result.parameter]
        _fits = _lowest <= result.critical_value <= _highest
        if not _fits:
            st.warning(
                f"This limit is outside what the sidebar accepts: a "
                f"{result.parameter} from {_lowest:g} to {_highest:g}{unit}. "
                "To analyse the case at the limit, use the Python package or "
                "the command line."
            )
        if st.button(
            f"Apply this {result.parameter} to the sidebar",
            disabled=not _fits,
            help=(
                f"Seed the sidebar **{result.parameter}** with "
                f"{result.critical_value:.4g}{unit} so you can run the "
                f"full analysis at the limit. The search above is then "
                f"flagged as computed for the previous inputs — which it "
                f"was."
            ),
        ):
            st.session_state["_pending_gs_apply"] = (
                result.parameter, float(result.critical_value)
            )
            st.rerun()


# ---------------------------------------------------------------------------
# Export tab (issue #510). The builders come first: each takes the cached
# payloads and returns the text or document a download carries, so it can be
# unit-tested without running the page. The ``_render_*`` functions after
# them are the Streamlit layout.
# ---------------------------------------------------------------------------
_SUMMARY_FILE_STEM = "wrinkle_analysis_summary"


def _comparison_json(rows: Sequence[dict], cfg_payload: tuple) -> bytes:
    """The morphology comparison as JSON, with the configuration it shares.

    ``morphology`` is left out of the configuration: it is the one input
    that differs from row to row. So are the settings that not every
    morphology has, which each row names in ``morphology_settings``.
    """
    per_row = {
        "morphology", "decay_floor", "enable_surface_resin_pockets",
        "surface_pocket_side", "surface_transition_plies",
    }
    return json.dumps(
        {
            "wrinklefe_version": _app_wrinklefe_version(),
            "configuration": {
                k: (list(v) if isinstance(v, tuple) else v)
                for k, v in dict(cfg_payload).items()
                if k not in per_row
            },
            "morphologies": rows,
        },
        indent=2,
        default=str,
    ).encode()


def _strip_arrays(obj: Any) -> Any:
    """Drop numpy arrays and internal AnalysisResults handles so the JSON
    export stays small.

    Arrays are only useful for the in-app 3D viz; underscore-prefixed keys
    hold non-JSON-safe Python objects (e.g. the CZM ``_result``) that the
    export must not attempt to serialise.
    """
    if isinstance(obj, dict):
        return {
            k: _strip_arrays(v)
            for k, v in obj.items()
            if not isinstance(v, np.ndarray)
            and not (isinstance(k, str) and k.startswith("_"))
        }
    if isinstance(obj, list):
        return [_strip_arrays(v) for v in obj]
    return obj


def _results_json_payload(
    cfg_payload: tuple,
    results: dict,
    *,
    tool_version: str,
    timestamp_utc: str,
) -> dict:
    """The *Download results as JSON* document: provenance, the run's
    configuration, and its results without the field arrays."""
    config = dict(cfg_payload)
    config["angles"] = list(config.pop("angles_tuple"))
    config["material"] = dict(config.pop("material_tuple"))
    return {
        "meta": {
            "wrinklefe_version": tool_version,
            "timestamp_utc": timestamp_utc,
        },
        "config": config,
        "results": _strip_arrays(results),
    }


def _first_ply_load_factor(report: dict | None, criterion: str) -> float | None:
    """A criterion's first-ply load factor from a cached FE report: the
    smallest per-ply reserve factor.  ``None`` without a report, or when
    no ply can fail."""
    factors = ((report or {}).get("ply_reserve_factors") or {}).get(criterion)
    finite = [float(f) for f in (factors or []) if f is not None]
    return min(finite) if finite else None


def _retention_details(fe: dict) -> dict[str, dict[str, float | None]]:
    """What each criterion's retention factor is formed from.

    The retention is the wrinkled laminate's first-ply load factor over
    the flat baseline's.  The maximum failure indices at the applied
    strain are listed next to them; their ratio is close to the retention
    but is not it, because an index need not be linear in the load.
    """
    wrinkled_report = fe.get("fe_report")
    pristine_report = fe.get("fe_report_pristine")
    wrinkled_indices = (wrinkled_report or {}).get("ply_failure_indices") or {}
    undefined = fe.get("retention_degenerate") or []
    details: dict[str, dict[str, float | None]] = {}
    for crit, ret in fe["retention_factors"].items():
        indices = wrinkled_indices.get(crit) or []
        details[crit] = {
            "retention": None if crit in undefined else ret,
            "pristine_load_factor": _first_ply_load_factor(pristine_report, crit),
            "wrinkled_load_factor": _first_ply_load_factor(wrinkled_report, crit),
            "pristine_max_fi": (fe.get("baseline_fi") or {}).get(crit),
            "wrinkled_max_fi": max(indices) if indices else None,
        }
    return details


def _retention_csv(fe: dict) -> str:
    """FE strength-retention factors as CSV text, one row per criterion,
    with the load factors each is the ratio of and the maximum failure
    indices at the applied strain (:func:`_retention_details`)."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["criterion", "retention_factor",
         "pristine_max_fi", "wrinkled_max_fi",
         "pristine_load_factor", "wrinkled_load_factor"]
    )

    def cell(value: float | None) -> str:
        return f"{value:.6g}" if value is not None else ""

    for crit, row in _retention_details(fe).items():
        writer.writerow([
            crit,
            cell(row["retention"]),
            cell(row["pristine_max_fi"]),
            cell(row["wrinkled_max_fi"]),
            cell(row["pristine_load_factor"]),
            cell(row["wrinkled_load_factor"]),
        ])
    return buf.getvalue()


def _summary_inputs(cfg: dict, results: dict) -> tuple[dict, dict]:
    """The ``defect`` and ``engineering`` blocks of the analysis summary,
    read from a run's configuration and its cached results."""
    material = dict(cfg.get("material_tuple", ()))
    angles = list(cfg.get("angles_tuple", ()))
    fe = results.get("fe")
    defect = {
        "amplitude_mm": cfg.get("amplitude"),
        "wavelength_mm": cfg.get("wavelength"),
        "width_mm": cfg.get("width"),
        "morphology": cfg.get("morphology"),
        "loading": cfg.get("loading"),
        "ply_thickness_mm": cfg.get("ply_thickness"),
        "n_plies": len(angles),
        "layup": angles,
        "material_name": material.get("name"),
        "manufacturing_process": cfg.get(
            "manufacturing_process", DEFAULT_MANUFACTURING_PROCESS
        ),
    }
    engineering = {
        "analytical_knockdown": results.get("analytical_knockdown"),
        "analytical_strength_MPa": results.get("analytical_strength_MPa"),
        "damage_index": results.get("damage_index"),
        "max_angle_deg": results.get("max_angle_deg"),
        "effective_angle_deg": results.get("effective_angle_deg"),
        "morphology_factor": results.get("morphology_factor"),
        "load_path_eccentricity_ratio": results.get(
            "load_path_eccentricity_ratio"
        ),
        "bending_dominated": results.get("bending_dominated"),
        "bending_bound_applied": results.get("bending_bound_applied"),
        "governing_bound": results.get("governing_bound"),
        "bending_knockdown": results.get("bending_knockdown"),
        "kink_band_knockdown": results.get("kink_band_knockdown"),
        "analytical_path": results.get("analytical_path"),
        "fe": (
            {
                "modulus_retention": fe.get("modulus_retention"),
                "modulus_retention_global": fe.get(
                    "modulus_retention_global"
                ),
                "retention_factors": fe.get("retention_factors"),
                "retention_degenerate": fe.get("retention_degenerate"),
                "critical_criterion": fe.get("critical_criterion"),
                "critical_mode": fe.get("critical_mode"),
                "critical_ply": fe.get("critical_ply"),
            }
            if fe
            else None
        ),
        "progressive": results.get("progressive"),
    }
    return defect, engineering


def _summary_file_stem(reference: str | None) -> str:
    """File-name stem for the summary downloads: the reference with its
    spaces as underscores, or a default when there is none."""
    return (
        (reference or _SUMMARY_FILE_STEM).strip().replace(" ", "_")
        or _SUMMARY_FILE_STEM
    )


def _render_comparison_export() -> None:
    """Downloads for the morphology comparison (issue #263).

    The comparison exports independently of a single run: it is its own
    result, and gating it behind "results" would tell a user who has only
    compared that there is nothing to export when there plainly is.
    """
    comparison = st.session_state.get("morph_comparison")
    payloads = st.session_state.get("morph_comparison_payloads")
    if not comparison or not payloads:
        return
    st.subheader("Morphology comparison")
    rows = _comparison_rows(comparison, payloads)
    cfg_payload = next(iter(payloads.values()))
    st.download_button(
        "Download morphology comparison as CSV",
        data=_comparison_csv(rows, cfg_payload),
        file_name="wrinklefe_morphology_comparison.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download morphology comparison as JSON",
        data=_comparison_json(rows, cfg_payload),
        file_name="wrinklefe_morphology_comparison.json",
        mime="application/json",
    )
    st.divider()


def _render_archive_download(result: Any) -> None:
    """Download for the full-result archive (issue #277).

    Distinct from the results JSON, which is a report: that one reduces
    per-Gauss-point fields to summary statistics, this one keeps them, so
    the run can be reopened later — or handed to a colleague — without
    re-solving.
    """
    try:
        from wrinklefe.io.archive import (
            DEFAULT_SUFFIX,
        )
        from wrinklefe.io.archive import (
            save_results as _save_archive,
        )

        # Encoded once per result, not once per rerun: Streamlit
        # re-executes the whole script on every widget interaction, and
        # re-walking a full field graph each time (leaving a temp directory
        # behind each time) would make simply clicking around the Export
        # tab expensive.
        #
        # Keyed by holding the result object and comparing with ``is``, not
        # by ``id()``: an id is only unique among live objects, so a freed
        # result's id could be reused by the next one and serve last run's
        # bytes under this run's button.
        cache = st.session_state.get("_archive_bytes")
        if cache is not None and cache[0] is result:
            archive_bytes = cache[1]
        else:
            with tempfile.TemporaryDirectory() as archive_dir:
                archive_bytes = _save_archive(
                    result,
                    Path(archive_dir) / f"wrinklefe_result{DEFAULT_SUFFIX}",
                ).read_bytes()
            # One run's archive at a time: these are megabytes, and only
            # the current result has a button.
            st.session_state["_archive_bytes"] = (result, archive_bytes)
    except Exception as exc:  # noqa: BLE001 — report it
        st.caption(f"Full-result archive unavailable for this run: {exc}")
        return
    st.download_button(
        "Download full result archive (.wfr, "
        f"{len(archive_bytes) / 1024:.0f} KB)",
        data=archive_bytes,
        file_name=f"wrinklefe_result{DEFAULT_SUFFIX}",
        mime="application/octet-stream",
        help=(
            "The complete result, losslessly: per-Gauss-point "
            "stress and strain, failure indices and modes, and "
            "the cohesive fields. Reload it with "
            "wrinklefe.io.archive.load_results to re-plot or "
            "post-process without re-solving. Unlike the JSON "
            "above, no array is reduced to summary statistics."
        ),
    )


def _render_result_downloads(tool_version: str) -> None:
    """Downloads for the current run: the results JSON, the full archive,
    and the retention and per-ply CSVs."""
    results = st.session_state["results"]
    cfg_payload = st.session_state["cfg_payload"]
    timestamp_utc = datetime.now(timezone.utc).isoformat()

    payload = _results_json_payload(
        cfg_payload,
        results,
        tool_version=tool_version,
        timestamp_utc=timestamp_utc,
    )
    st.download_button(
        "Download results as JSON",
        data=json.dumps(payload, indent=2).encode(),
        file_name="wrinklefe_results.json",
        mime="application/json",
    )

    archive_result = results.get("_result")
    if archive_result is not None:
        _render_archive_download(archive_result)

    fe = results.get("fe")
    if fe and fe.get("retention_factors"):
        st.download_button(
            "Download retention factors as CSV",
            data=_retention_csv(fe).encode(),
            file_name="wrinklefe_retention.csv",
            mime="text/csv",
        )

    # Per-ply CSV — Pandas-friendly tabular dump matching the
    # wrinklefe.io.results.export_results_csv schema (issue #2).
    st.download_button(
        "Download per-ply results as CSV",
        data=_per_ply_csv(
            list(dict(cfg_payload)["angles_tuple"]), fe
        ).encode(),
        file_name="wrinklefe_per_ply.csv",
        mime="text/csv",
        help=(
            "Per-ply tabular summary (one row per ply). Schema matches "
            "wrinklefe.io.results.export_results_csv."
        ),
    )

    st.caption(
        f"WrinkleFE {tool_version} · export timestamp {timestamp_utc}"
    )


def _render_analysis_summary(tool_version: str) -> None:
    """The analysis validation summary: an attachment for a
    Nonconformance Report, generated from the current run on request."""
    st.divider()
    st.subheader("Analysis validation summary (NCR attachment)")
    st.caption(
        "A concise engineering validation of this wrinkle, intended to "
        "be attached to a Nonconformance Report. It carries the "
        "geometry, laminate, WrinkleFE analysis, cited criteria, and a "
        "**non-binding** recommended disposition — no part/serial or "
        "MRB sign-off (that lives on the NCR itself). It does not issue "
        "a final disposition; a qualified Material Review Board reviews, "
        "may modify, and approves the outcome."
    )

    # Acceptance limit (issue #280). Attached ONLY when the stored
    # goal-seek converged against exactly the configuration these results
    # were computed from — an acceptance limit derived for a different
    # laminate, loading or morphology riding along on an NCR attachment is
    # a wrong-number-on-a-controlled-document hazard, so the guard is
    # payload equality, not a heuristic.
    critical_limit = _critical_limit_block(
        st.session_state.get("goalseek_result"),
        st.session_state.get("goalseek_payload"),
        st.session_state.get("cfg_payload"),
    )
    if critical_limit is not None:
        st.caption(
            "✓ The acceptance limit found for this exact configuration "
            f"(**{critical_limit['critical_value']:.4g} "
            f"{critical_limit['parameter_units'] or ''}** "
            f"{critical_limit['parameter']}) is included in the "
            "summary below."
        )
    elif st.session_state.get("goalseek_result") is not None:
        st.caption(
            "The stored acceptable-limit search is **not** included: it "
            "either did not converge or was run against different "
            "inputs. Re-run **Find acceptable limit** and **Run "
            "analysis** on the same configuration to carry the limit "
            "onto this attachment."
        )

    with st.form("summary_form"):
        reference = st.text_input(
            "Reference (optional)",
            placeholder="e.g. NCR no. or part reference",
        )
        prepared_by = st.text_input("Prepared by (optional)")
        notes = st.text_area("Engineering notes (optional)", height=80)
        submitted = st.form_submit_button("Generate analysis summary")
    if not submitted:
        return

    results = st.session_state["results"]
    defect, engineering = _summary_inputs(
        dict(st.session_state["cfg_payload"]), results
    )
    summary = build_analysis_summary(
        defect=defect,
        engineering=engineering,
        reference=reference,
        prepared_by=prepared_by,
        notes=notes,
        tool_version=tool_version,
        critical_limit=critical_limit,
        config=_config_from_payload(st.session_state["cfg_payload"]),
        warnings=results.get("validity_warnings") or (),
    )

    recommendation = summary["disposition_recommendation"]
    st.success(
        f"Severity: **{recommendation['severity']}** · Recommended path "
        f"(non-binding): {recommendation['recommended_path']}"
    )
    summary_md = render_summary_markdown(summary)
    with st.expander("Preview summary", expanded=True):
        # Streamlit would typeset "$450 ... $1200" in a note as mathematics.
        st.markdown(summary_md.replace("$", "\\$"))

    stem = _summary_file_stem(reference)
    as_pdf, as_markdown, as_json = st.columns(3)
    with as_pdf:
        st.download_button(
            "Download summary (PDF)",
            data=render_summary_pdf(summary),
            file_name=f"{stem}.pdf",
            mime="application/pdf",
        )
    with as_markdown:
        st.download_button(
            "Download summary (Markdown)",
            data=summary_md.encode(),
            file_name=f"{stem}.md",
            mime="text/markdown",
        )
    with as_json:
        st.download_button(
            "Download summary (JSON)",
            data=json.dumps(summary, indent=2).encode(),
            file_name=f"{stem}.json",
            mime="application/json",
        )


def _render_export_tab() -> None:
    """The Export tab: the comparison's downloads, then the current run's
    downloads and its analysis summary."""
    _render_comparison_export()
    if "results" not in st.session_state:
        st.info("Run an analysis to enable export.")
        return
    tool_version = _app_wrinklefe_version()
    _render_result_downloads(tool_version)
    _render_analysis_summary(tool_version)


# ---------------------------------------------------------------------------
# Analyze tab: the live preview (issue #510). The figure builders are pure;
# ``_render_preview`` lays them out from the sidebar's current inputs.
# ---------------------------------------------------------------------------
def _graded_amplitude_fractions(n_plies: int, decay_floor: float) -> np.ndarray:
    """Fraction of the core amplitude each ply carries in the graded
    morphology: 1 at the mid-plane, falling linearly to ``decay_floor`` at
    the two surfaces."""
    ply_idx = np.arange(n_plies)
    p_mid = (n_plies - 1) / 2.0
    raw = np.maximum(0.0, 1.0 - np.abs(ply_idx - p_mid) / max(p_mid, 1e-9))
    return np.asarray(decay_floor + (1.0 - decay_floor) * raw)


def _graded_amplitude_figure(n_plies: int, decay_floor: float) -> Figure:
    """Bar per ply of :func:`_graded_amplitude_fractions`, top ply first."""
    fig_d, ax_d = plt.subplots(figsize=(4, 3))
    ax_d.barh(
        np.arange(n_plies),
        _graded_amplitude_fractions(n_plies, decay_floor),
        color=MORPHOLOGY_COLORS["anti-stack"],
    )
    ax_d.set_xlabel("Amplitude fraction")
    ax_d.set_ylabel("Ply index")
    ax_d.set_xlim(0, 1.05)
    ax_d.invert_yaxis()
    fig_d.tight_layout()
    return fig_d


def _layup_stack_figure(angles: Sequence[float]) -> Figure:
    """One labelled band per ply, top ply first, coloured by fibre angle
    modulo 180°."""
    cmap = plt.get_cmap("twilight")
    n = len(angles)
    fig_l, ax_l = plt.subplots(figsize=(5, max(2.5, 0.18 * n)))
    for i, a in enumerate(angles):
        colour = cmap(((a % 180) + 180) % 180 / 180)
        ax_l.barh(i, 1.0, color=colour, edgecolor="white", linewidth=0.4)
        ax_l.text(
            0.5, i, f"{int(a):+d}°",
            ha="center", va="center", fontsize=8,
            color="white" if abs(a) % 180 not in (0, 90) else "black",
        )
    ax_l.set_xlim(0, 1)
    ax_l.set_xticks([])
    ax_l.set_ylabel("Ply index (top ↓ bottom)")
    ax_l.set_yticks(range(n))
    ax_l.invert_yaxis()
    fig_l.tight_layout()
    return fig_l


def _midsurface_profile_figure(
    profile: GaussianSinusoidal, width: float
) -> Figure:
    """The wrinkle's mid-surface height z(x) above its fibre angle θ(x),
    over three envelope widths either side, with ±θ_max marked."""
    theta_max_deg = np.degrees(profile.max_angle())
    x = np.linspace(-3 * width, 3 * width, 800)
    z = profile.displacement(x)
    theta_deg = np.degrees(np.arctan(profile.slope(x)))
    fig, (ax_z, ax_theta) = plt.subplots(
        2, 1, figsize=(8, 4.6), sharex=True,
        gridspec_kw={"height_ratios": [1.4, 1.0]},
    )
    ax_z.plot(x, z, color=MORPHOLOGY_COLORS["stack"], linewidth=1.5)
    ax_z.axhline(0.0, color="grey", linewidth=0.5)
    ax_z.set_ylabel("z(x) [mm]")
    ax_z.set_title("z(x) = A · exp(−x²/w²) · cos(2π x/λ)")
    ax_z.grid(alpha=0.3)

    ax_theta.plot(x, theta_deg, color=MORPHOLOGY_COLORS["concave"], linewidth=1.2)
    ax_theta.axhline(theta_max_deg, color="grey", linestyle="--", linewidth=0.6)
    ax_theta.axhline(-theta_max_deg, color="grey", linestyle="--", linewidth=0.6)
    ax_theta.set_xlabel("x [mm]")
    ax_theta.set_ylabel("θ(x) [deg]")
    ax_theta.grid(alpha=0.3)
    fig.tight_layout()
    return fig


#: Thickest laminate the preview draws ply by ply. It is redrawn on every
#: change in the sidebar, and 1000 plies take about ten seconds.
MAX_PREVIEW_PLIES = 200

_PREVIEW_TOO_THICK = (
    f"Not drawn for more than {MAX_PREVIEW_PLIES} plies. The analysis is not "
    "affected."
)


def _render_preview(
    *,
    profile: GaussianSinusoidal,
    expert_mode: bool,
    layup_str: str,
    morphology: str,
    amplitude: float,
    wavelength: float,
    width: float,
    ply_thickness: float,
    decay_floor: float,
    amplitude_profile: str,
    amplitude_profile_decay_length: float | None,
    amplitude_profile_axis: str,
    enable_surface_pockets: bool,
    surface_pocket_side: str,
    surface_transition_plies: int,
) -> None:
    """The wrinkle and laminate as the sidebar currently describes them.

    Drawn from the live inputs, not from a run, so it updates as they
    change. Open until there are results to show.
    """
    with st.expander(
        "Wrinkle & laminate preview",
        expanded=("results" not in st.session_state),
    ):
        # θ_max is shared by the through-thickness caption below and the
        # mid-surface caption at the bottom, so compute it once up front.
        theta_max_deg = np.degrees(profile.max_angle())

        st.subheader("Through-thickness cross-section")
        st.caption(
            "How the wrinkle manifests through the laminate thickness. Each "
            "band is one ply, coloured by its fibre angle (same hue mapping as "
            "the layup visualizer below); the section is deformed by the real "
            "morphology field the FE mesh uses, so it tracks the amplitude, "
            "wavelength, envelope width"
            + (
                ", morphology, and decay-floor"
                if expert_mode else " (switch on Expert mode to vary morphology)"
            )
            + " you set in the sidebar."
        )
        try:
            _tt_angles = parse_layup(layup_str)
        except Exception as e:  # noqa: BLE001 — surface parse errors to the user
            st.warning(f"Could not parse layup: {e}")
        else:
            if len(_tt_angles) < 1:
                st.info("Enter a layup to render the cross-section.")
            elif morphology in CLOSED_FORM_SHAPES:
                st.info(
                    f"No cross-section is drawn for *{morphology}*: the "
                    "section is the geometry of the FE mesh, and this shape "
                    "has a closed form only. The sketch beside the "
                    "morphology selector shows its form."
                )
            elif len(_tt_angles) > MAX_PREVIEW_PLIES:
                st.info(_PREVIEW_TOO_THICK)
            else:
                fig_tt = _through_thickness_cross_section(
                    morphology=morphology,
                    amplitude=amplitude,
                    wavelength=wavelength,
                    width=width,
                    angles=_tt_angles,
                    ply_thickness=ply_thickness,
                    decay_floor=decay_floor,
                    amplitude_profile=amplitude_profile,
                    amplitude_profile_decay_length=amplitude_profile_decay_length,
                    amplitude_profile_axis=amplitude_profile_axis,
                    enable_surface_resin_pockets=enable_surface_pockets,
                    surface_pocket_side=surface_pocket_side,
                    surface_transition_plies=surface_transition_plies,
                )
                _gap_areas = getattr(fig_tt, "surface_pocket_gap_area", {})
                st.pyplot(fig_tt, clear_figure=True)
                _total_t = len(_tt_angles) * ply_thickness
                st.caption(
                    f"{len(_tt_angles)} plies · total thickness "
                    f"{_total_t:.2f} mm · θ_max = {theta_max_deg:.2f}° · "
                    "red outlines mark the wrinkle-interface plies. Vertical "
                    "scale is exaggerated relative to x for visibility."
                    if morphology in ("stack", "convex", "concave")
                    else
                    f"{len(_tt_angles)} plies · total thickness "
                    f"{_total_t:.2f} mm · θ_max = {theta_max_deg:.2f}°. "
                    "Vertical scale is exaggerated relative to x for visibility."
                )
                if _gap_areas:
                    _total_gap = sum(_gap_areas.values())
                    _sides_txt = " + ".join(sorted(_gap_areas))
                    st.caption(
                        "Amber hatching marks the surface resin pockets "
                        f"filling the wrinkle troughs under the tool-flat "
                        f"surface ({_sides_txt}) — total gap "
                        f"≈ {_total_gap:.3f} mm² per unit width. The FE run "
                        "models this same zone as a soft isotropic resin blend."
                    )

        if morphology == "graded":
            with st.expander("Through-thickness amplitude profile", expanded=False):
                try:
                    _angles_preview = parse_layup(layup_str)
                except ValueError as e:
                    st.warning(f"Could not parse layup: {e}")
                else:
                    st.pyplot(
                        _graded_amplitude_figure(
                            len(_angles_preview), decay_floor
                        ),
                        clear_figure=True,
                    )
                    st.caption(
                        f"Decay floor = {decay_floor:.2f}; surface plies retain "
                        f"{decay_floor*100:.0f}% of the wrinkle-core amplitude."
                    )

        with st.expander("Layup stack visualizer", expanded=False):
            try:
                _angles = parse_layup(layup_str)
            except Exception as e:
                st.warning(f"Could not parse layup: {e}")
            else:
                if len(_angles) > MAX_PREVIEW_PLIES:
                    st.info(_PREVIEW_TOO_THICK)
                else:
                    st.pyplot(_layup_stack_figure(_angles), clear_figure=True)
                    st.caption(
                        f"{len(_angles)} plies · colours hue-mapped on ply "
                        "angle modulo 180°."
                    )

        st.subheader("Wrinkle mid-surface profile")
        st.pyplot(_midsurface_profile_figure(profile, width), clear_figure=True)
        st.caption(
            f"Numerical θ_max = {theta_max_deg:.2f}°  ·  "
            f"Closed-form approx arctan(2πA/λ) = "
            f"{np.degrees(profile.max_angle_approx()):.2f}°"
        )


# ---------------------------------------------------------------------------
# Analyze tab: one run's results (issue #510). ``_before_after`` is a pure
# builder; the ``_render_*`` functions are the Streamlit layout, moved here
# from the page script so that it only has to call ``_render_results``.
# ---------------------------------------------------------------------------
def _before_after(results: dict, cfg: dict) -> dict:
    """Numbers for the *Before / after this wrinkle* card.

    Strength comes from the analytical model: the pristine strength is the
    wrinkled strength divided by the knockdown.  ``strength_basis`` says
    whether that is the laminate's strength or a 0-degree ply's.  Stiffness
    needs an FE run: the wrinkled modulus is the pristine laminate's axial
    modulus (lamination theory) scaled by the FE modulus retention.  A
    value that cannot be computed is ``None``.
    """
    knockdown = float(results.get("analytical_knockdown", 1.0))
    wrinkled_strength = float(results.get("analytical_strength_MPa", 0.0))
    material = dict(cfg.get("material_tuple", ()))
    pristine_modulus: float | None = None
    angles = cfg.get("angles_tuple")
    if material.get("E1") and angles:
        # The material's own E1 used to be shown as the laminate's: 171 GPa
        # for a quasi-isotropic laminate of 65.
        pristine_modulus = Laminate.from_angles(
            [float(a) for a in angles],
            OrthotropicMaterial.from_dict(material),
            ply_thickness=float(cfg.get("ply_thickness", 1.0)),
        ).Ex / 1000.0

    fe = results.get("fe")
    wrinkled_modulus: float | None = None
    stiffness_loss_pct: float | None = None
    if fe is not None and pristine_modulus is not None:
        modulus_retention = float(fe.get("modulus_retention", 1.0))
        wrinkled_modulus = pristine_modulus * modulus_retention
        stiffness_loss_pct = (1.0 - modulus_retention) * 100.0
    return {
        "pristine_strength_MPa": (
            wrinkled_strength / knockdown if knockdown > 1e-6 else None
        ),
        "wrinkled_strength_MPa": wrinkled_strength,
        "strength_basis": results.get(
            "analytical_strength_basis", "laminate"),
        "strength_loss_pct": (1.0 - knockdown) * 100.0,
        "pristine_modulus_GPa": pristine_modulus,
        "wrinkled_modulus_GPa": wrinkled_modulus,
        "stiffness_loss_pct": stiffness_loss_pct,
    }


def _wrinkle_cost(
    strength_loss: float, stiffness_loss: float | None,
    *, has_fe_model: bool = True,
) -> str:
    """What the wrinkle does to strength and stiffness, in a sentence or two.

    The losses are percentages of the flat laminate's values. The stiffness
    of the FE solve can come out a little above the flat laminate's.
    *has_fe_model* is False for a shape with a closed form only.
    """
    cost = f"This wrinkle costs you **{abs(strength_loss):.0f} %** of strength"
    if stiffness_loss is None and not has_fe_model:
        return f"{cost}. This shape has no FE model."
    if stiffness_loss is None:
        return (
            f"{cost}. To also see the stiffness drop, switch on *Expert "
            "mode* and run with *Analytical only* unticked in the sidebar's "
            "*Advanced* expander."
        )
    change = f"**{abs(stiffness_loss):.1f} %**"
    return (
        cost
        + (
            f" and adds {change} to the stiffness"
            if round(stiffness_loss, 1) < 0
            else f" and {change} of stiffness"
        )
        + ". Wrinkles almost always hurt strength far more than stiffness."
    )


def _render_no_results() -> None:
    """What the Analyze tab says before any run."""
    st.markdown(
        "**No results yet** — set up the laminate in the sidebar and "
        "click **▶ Run analysis**. Results will appear here, below the "
        "preview."
    )
    st.markdown(
        "Once the analysis completes this view will show:\n\n"
        "- The peak fibre misalignment angle in the wrinkle\n"
        "- The analytical and FE-predicted strength knockdown\n"
        "- The first ply to fail and its load factor "
        "(LaRC05 criterion, FE runs)\n"
        "- A 3-D view of the stress field through the laminate\n"
        "- Per-ply failure indices and the controlling ply"
    )
    st.caption(
        "Tip: with **Expert mode** off a run is a fast analytical "
        "estimate. Switch it on for the FE solve, and tick **Analytical "
        "only** inside the *Advanced — mesh & solver* expander to skip it. "
        "Open the **What do these terms mean?** expander at the bottom "
        "of the sidebar if any term is unfamiliar."
    )


def _render_staleness_banner(inputs: SidebarInputs) -> None:
    """Warn when the sidebar no longer matches the run on display."""
    # ------------------------------------------------------------------
    # Staleness banner (issue #374): the displayed results were computed
    # from st.session_state["cfg_payload"]. If the live sidebar inputs no
    # longer hash to that payload, the results below (including the
    # Before/after card, which mixes stored + live values) describe the
    # PREVIOUS configuration — say so prominently rather than silently.
    # ------------------------------------------------------------------
    if _is_stale(inputs, st.session_state.get("cfg_payload")):
        st.warning(
            "⚠️ **Inputs have changed since this run.** The results below "
            "are for the previous configuration. Click **▶ Run analysis** "
            "to update them.",
            icon="⚠️",
        )


def _render_before_after(r: dict) -> None:
    """Before / after comparison card (#98 item 6)."""
    cfg = dict(st.session_state.get("cfg_payload", ()))
    card = _before_after(r, cfg)
    has_fe_model = cfg.get("morphology") not in CLOSED_FORM_SHAPES
    strength_loss = card["strength_loss_pct"]
    stiffness_loss = card["stiffness_loss_pct"]

    if card["strength_basis"] == NO_ZERO_PLY_BASIS:
        return  # it would compare strengths of a ply the layup does not have
    st.subheader("Before / after this wrinkle")
    strength_label = (
        "Strength" if card["strength_basis"] == "laminate"
        else "0° ply strength"
    )
    ba_cols = st.columns(2)
    with ba_cols[0]:
        st.markdown("**Pristine baseline**")
        if card["pristine_strength_MPa"] is not None:
            st.markdown(
                f"{strength_label} · "
                f"**{card['pristine_strength_MPa']:,.0f} MPa**"
            )
        if card["pristine_modulus_GPa"] is not None:
            st.markdown(
                f"Stiffness (Eₓ) · **{card['pristine_modulus_GPa']:.1f} GPa**"
            )
    with ba_cols[1]:
        st.markdown("**Your wrinkled laminate**")
        strength_arrow = "▼" if strength_loss >= 0 else "▲"
        st.markdown(
            f"{strength_label} · "
            f"**{card['wrinkled_strength_MPa']:,.0f} MPa**  "
            f"({strength_arrow} {abs(strength_loss):.0f} %)"
        )
        if card["wrinkled_modulus_GPa"] is not None and stiffness_loss is not None:
            stiffness_arrow = "▼" if stiffness_loss >= 0 else "▲"
            st.markdown(
                f"Stiffness (Eₓ) · **{card['wrinkled_modulus_GPa']:.1f} GPa**  "
                f"({stiffness_arrow} {abs(stiffness_loss):.1f} %)"
            )
        else:
            st.markdown(
                "Stiffness (Eₓ) · _run with FE on to compute_"
                if has_fe_model else
                "Stiffness (Eₓ) · _no FE model of this shape_"
            )

    st.caption(_wrinkle_cost(
        strength_loss, stiffness_loss, has_fe_model=has_fe_model))


def _render_analytical_predictions(r: dict) -> None:
    """The analytical model's knockdown, angles and mechanisms."""
    st.subheader("Analytical predictions")
    # Above the metrics, like the FE caveat: the knockdown next to it is
    # outside its validated regime when this fires (issue #439), and
    # may be the eccentric-column bending bound (issue #452).
    _bend_caveat = bending_caveat(
        bool(r.get("bending_dominated")),
        bool(r.get("bending_bound_applied")),
        r.get("governing_bound"),
    )
    if _bend_caveat:
        _bend_label = (
            "Bending-dominated wrinkle" if r.get("bending_dominated")
            else "Bending bound governs"
        )
        st.warning(f"**{_bend_label}:** {_bend_caveat}")
    if r.get("layup_scope_caveat"):
        st.warning(
            "**Layup outside the scope of the closed-form models:** "
            f"{r['layup_scope_caveat']}"
        )
    if r.get("graded_warning"):
        st.warning(
            "**Graded wrinkle through the whole thickness:** "
            f"{r['graded_warning']}"
        )
    if r.get("process_out_of_scope"):
        st.warning(
            "**Manufacturing process outside the validated scope:** "
            f"{r.get('process_scope_caveat')}"
        )
    _run_cfg = dict(st.session_state.get("cfg_payload", ()))
    _profile_note = _constant_amplitude_note(
        str(_run_cfg.get("amplitude_profile", "constant")))
    if _profile_note:
        st.warning(f"**Amplitude profile in the analytical model:** {_profile_note}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Max fibre misalignment", f"{r['max_angle_deg']:.2f}°",
        help=(
            "How far the worst fibres have rotated away from straight. "
            "Below ~3° is mild; above ~10° starts to dominate failure."
        ),
    )
    c2.metric(
        "Analytical knockdown", f"{r['analytical_knockdown']:.3f}",
        help=(
            "Fraction of pristine strength remaining. `1.0` = no loss; "
            "`0.5` = half the strength lost; lower is worse."
        ),
    )
    if r.get("analytical_strength_basis", "laminate") == "laminate":
        c3.metric(
            "Predicted strength", f"{r['analytical_strength_MPa']:.1f} MPa",
            help=(
                "Closed-form failure stress estimate for the wrinkled "
                "unidirectional laminate: the knockdown times the "
                "material's strength along the fibres."
            ),
        )
    elif r["analytical_strength_basis"] == NO_ZERO_PLY_BASIS:
        c3.metric(
            "Predicted strength", "none",
            help="The closed-form models need a 0° ply; this layup has none.",
        )
    else:
        c3.metric(
            "0° ply strength", f"{r['analytical_strength_MPa']:.1f} MPa",
            help=(
                "The knockdown times the strength of a 0° ply (Xc or Xt). "
                "**Not the laminate's strength**, which is lower: multiply "
                "the laminate's own pristine strength by the knockdown, and "
                "compare that with the stress your design needs to carry."
            ),
        )
    c4.metric(
        "Damage index D", f"{r['damage_index']:.3f}",
        help=(
            "0-to-1 severity score. `0` = no damage; `1` = total loss "
            "of load-carrying capacity. The severity bands call 0.40 to "
            "0.65 major and 0.65 or more severe."
        ),
    )

    if r.get("load_path_eccentricity_ratio") is not None:
        st.caption(
            f"Load-path eccentricity **e/t = "
            f"{float(r['load_path_eccentricity_ratio']):.3f}**: how far "
            "the wrinkle moves the laminate's load path, as a fraction "
            "of its thickness. At or above "
            f"{ECCENTRICITY_REGIME_THRESHOLD:.2f} in compression the "
            "section bends as well as kinks, which the kink-band "
            "knockdown does not represent. On a whole-thickness wave, a "
            "rod, a dent and a hump the knockdown is the lower of the "
            "kink-band value and an eccentric-column bending bound, at any "
            "eccentricity."
        )
    if r.get("bending_knockdown") is not None:
        _governs = (
            "governs" if r.get("governing_bound") == "bending"
            else "does not govern"
        )
        st.caption(
            f"Eccentric-column bending bound **"
            f"{float(r['bending_knockdown']):.3f}** against kink-band "
            f"**{float(r['kink_band_knockdown']):.3f}**: the bending "
            f"bound {_governs} (issue #452)."
        )

    _mod_kd = float(r.get("analytical_modulus_knockdown", 1.0))
    if _mod_kd < 0.9999:
        st.caption(
            f"Analytical **stiffness** knockdown (axial modulus E₁): "
            f"**{_mod_kd:.3f}** — closed-form CLT estimate for this "
            "wrinkle (no FE solve). Stiffness is far more wrinkle-tolerant "
            "than strength."
            + (
                " It follows from the ply angles and does not count the "
                "changed thickness of the section; no test has checked it "
                "for this shape."
                if _run_cfg.get("morphology") in CLOSED_FORM_SHAPES else ""
            )
        )

    d1, d2, d3 = st.columns(3)
    d1.metric(
        "Morphology factor M_f", f"{r['morphology_factor']:.3f}",
        help=(
            "How damaging this wrinkle shape is vs the stack baseline "
            "(`1.0`). `>1` = more damaging; `<1` = less damaging."
        ),
    )
    d2.metric(
        "Effective fibre angle θ_eff", f"{r['effective_angle_deg']:.2f}°",
        help=(
            "Single-angle representation of the wrinkle that drives "
            "the analytical knockdown in compression: the peak "
            "misalignment times the morphology factor M_f."
        ),
    )
    d3.metric(
        "Yield strain γ_Y eff", f"{r['gamma_Y_eff']:.4f}",
        help=(
            "Matrix shear-yield strain used by the Budiansky-Fleck "
            "kink-band model. In compression, for a laminate with at "
            "least 87.5% 0° plies on any morphology except graded, rod, "
            "dent and hump, it is the material's S12 / Xc; between 40% "
            "and 87.5% it is interpolated, which no test checks. "
            "Internal parameter — useful for "
            "advanced calibration, less so for first-time interpretation."
        ),
    )

    if r.get("tension_mechanisms"):
        with st.expander(
            "Tension mechanism breakdown", expanded=True
        ):
            tm = r["tension_mechanisms"]
            bar_keys = [k for k in ("kd_matrix", "kd_oop")
                        if isinstance(tm.get(k), (int, float))]
            if bar_keys:
                fig_tm, ax_tm = plt.subplots(figsize=(5, 2.6))
                _tm_labels = [k.replace("kd_", "") for k in bar_keys]
                ax_tm.bar(
                    _tm_labels,
                    [tm[k] for k in bar_keys],
                    color=[
                        TENSION_MECHANISM_COLORS.get(label, "gray")
                        for label in _tm_labels
                    ],
                )
                ax_tm.set_ylabel("Knockdown contribution")
                ax_tm.set_ylim(0, max(1.05, max(tm[k] for k in bar_keys) * 1.1))
                ax_tm.axhline(1.0, color="grey", linestyle="--", linewidth=0.6)
                ax_tm.grid(axis="y", alpha=0.3)
                fig_tm.tight_layout()
                st.pyplot(fig_tm, clear_figure=True)
            if tm.get("mode"):
                st.markdown(f"Controlling mechanism: **{tm['mode']}**")
            rest = {k: v for k, v in tm.items()
                    if k not in {"kd_matrix", "kd_oop", "mode"}}
            if rest:
                st.json(rest)


def _render_fe_results(fe: dict) -> None:
    """The FE solve: retention, per-ply failure, fields and mesh."""
    st.subheader("FE solution")
    # Above the metrics, not below them or behind an expander: the
    # strength-retention number sits right next to it. Same words
    # as the NCR summary (FE_STRENGTH_CAVEAT), so the app and the
    # attachment cannot disagree.
    st.warning(f"**Caveat:** {FE_STRENGTH_CAVEAT}")
    f1, f2, f3 = st.columns(3)
    f1.metric(
        "Modulus retention", f"{fe['modulus_retention']:.3f}",
        help=(
            "Fraction of pristine stiffness remaining. Usually "
            "stays above `0.9` even for severe wrinkles — wrinkles "
            "hurt strength far more than they hurt stiffness."
        ),
    )
    # An undefined retention is stored as 0, which reads as "all lost".
    undefined = set(fe.get("retention_degenerate") or [])
    defined = {
        name: value for name, value in fe["retention_factors"].items()
        if name not in undefined
    }
    worst = min(defined.values()) if defined else None
    f2.metric(
        "Strength retention (worst criterion)",
        f"{worst:.3f}" if worst is not None
        else "undefined" if undefined else "—",
        help=(
            "The load at which the wrinkled laminate's first ply "
            "fails, as a fraction of the flat laminate's, under the "
            "*worst* of the failure criteria evaluated. `1.0` = no "
            "loss. It does not depend on the applied strain. "
            "Indicative only — see the caveat above for where it "
            "has matched measured strength and where it has not."
        ),
    )
    f3.metric(
        "Max displacement", f"{fe['max_displacement_mm']:.4f} mm",
        help=(
            "Peak nodal displacement magnitude in the FE solve. "
            "Sanity-check that this scales with the applied strain; "
            "extremely small values suggest constraint issues."
        ),
    )

    for text in fe.get("retention_warnings") or []:
        st.warning(f"**Strength retention undefined:** {text}")

    if defined:
        st.markdown("**Strength retention by failure criterion**")
        crits = list(defined)
        ret_vals = [defined[c] for c in crits]
        fig_ret, ax_ret = plt.subplots(
            figsize=(7, max(1.6, 0.55 * len(crits) + 1.0))
        )
        y = np.arange(len(crits))
        ax_ret.barh(y, ret_vals, color=MORPHOLOGY_COLORS["convex"],
                    label="Retention (wrinkled / pristine)")
        ax_ret.axvline(1.0, color="grey", linestyle="--", linewidth=0.8)
        ax_ret.set_yticks(y)
        ax_ret.set_yticklabels(crits)
        ax_ret.set_xlabel("Retention")
        ax_ret.set_xlim(0, max(1.05, max(ret_vals) * 1.1))
        ax_ret.grid(axis="x", alpha=0.3)
        fig_ret.tight_layout()
        st.pyplot(fig_ret, clear_figure=True)
        details = _retention_details(fe)
        if any(row["pristine_max_fi"] is not None for row in details.values()):
            base_table = {
                c: {
                    "retention": row["retention"],
                    "first-ply load factor, flat": row["pristine_load_factor"],
                    "first-ply load factor, wrinkled": row["wrinkled_load_factor"],
                    "max FI at the applied strain, flat": row["pristine_max_fi"],
                }
                for c, row in details.items()
            }
            with st.expander("Per-criterion details", expanded=False):
                st.table(base_table)
                st.caption(
                    "Retention is the wrinkled laminate's first-ply load "
                    "factor over the flat laminate's. A load factor is "
                    "the factor on the applied strain at which the first "
                    "ply fails."
                )

    _fig_fe_ply = _per_ply_fe_figure(fe)
    if _fig_fe_ply is not None:
        st.markdown("**Per-ply failure index, wrinkled laminate (FE)**")
        st.pyplot(_fig_fe_ply, clear_figure=True)
        st.caption(
            "The largest element failure index in each ply at the "
            "applied strain, from the FE stress field: the wrinkled "
            "laminate and, in grey, the flat baseline. FI ≥ 1 means "
            "the ply has failed at the applied strain. The first "
            "ply to fail is in red, hatched and outlined."
        )
        _fpf_wrinkled = _first_ply_failure_text(fe.get("fe_report"))
        if _fpf_wrinkled:
            st.markdown(
                "**First ply failure (wrinkled laminate, FE):** "
                + _fpf_wrinkled
            )
        _fpf_flat = _first_ply_failure_text(fe.get("fe_report_pristine"))
        if _fpf_flat:
            st.markdown(
                "**First ply failure (flat baseline, FE):** " + _fpf_flat
            )
        st.caption(
            "The load factor is the factor on the applied strain at "
            "which the first ply fails."
        )

    with st.expander(
        "Pristine laminate by lamination theory", expanded=False
    ):
        if fe.get("ply_failure_indices"):
            st.markdown("**Per-ply failure index, pristine laminate**")
            pf = fe["ply_failure_indices"]
            crit_for_plot = (
                fe.get("critical_criterion")
                if fe.get("critical_criterion") in pf
                else next(iter(pf))
            )
            fi_arr = np.asarray(pf[crit_for_plot], dtype=float)
            _critical_ply = fe.get("critical_ply")
            colours = [
                MORPHOLOGY_COLORS["concave"] if i == _critical_ply
                else MORPHOLOGY_COLORS["stack"]
                for i in range(len(fi_arr))
            ]
            # Extra non-colour cue for deuteranopia: outline the critical
            # ply in black and thicken its edge so it remains visually
            # distinct without relying on the red/blue contrast alone.
            edge_colors = [
                "black" if i == _critical_ply else "none"
                for i in range(len(fi_arr))
            ]
            edge_widths = [
                1.6 if i == _critical_ply else 0.0
                for i in range(len(fi_arr))
            ]
            fig_fi, ax_fi = plt.subplots(figsize=(7, 3))
            _bars = ax_fi.bar(
                range(len(fi_arr)), fi_arr,
                color=colours,
                edgecolor=edge_colors,
                linewidth=edge_widths,
            )
            # Hatch the critical ply individually — matplotlib's bar
            # hatch kwarg only accepts a single value, so apply per-bar.
            if _critical_ply is not None and 0 <= _critical_ply < len(_bars):
                _bars[_critical_ply].set_hatch("//")
            ax_fi.axhline(1.0, color="grey", linestyle="--", linewidth=0.6)
            ax_fi.set_xlabel("Ply index")
            ax_fi.set_ylabel(f"FI ({crit_for_plot})")
            fig_fi.tight_layout()
            st.pyplot(fig_fi, clear_figure=True)
            st.caption(
                "The flat (pristine) laminate at the applied strain, by "
                "classical lamination theory. The wrinkle is not "
                "included: its effect is the retention above. "
                "FI ≥ 1 indicates failure of that ply under the "
                "applied strain. Critical ply highlighted in red, with "
                "a hatched fill and black outline so it remains "
                "identifiable in grayscale or for colour-vision "
                "deficiencies."
            )

        _fpf_clt = _first_ply_failure_text(fe)
        if _fpf_clt:
            st.markdown(
                "**First ply failure (pristine laminate, lamination "
                "theory):** " + _fpf_clt
            )

    if (
        isinstance(fe.get("nodes"), np.ndarray)
        and isinstance(fe.get("elements"), np.ndarray)
    ):
        st.subheader("3D field viz")
        st.caption(
            "Drag to rotate, scroll to zoom. Sliders below the plot "
            "re-render in milliseconds (the FE solve is cached)."
        )
        STRESS_COMPONENTS = [
            (0, "σ₁₁"), (1, "σ₂₂"), (2, "σ₃₃"),
            (3, "τ₂₃"), (4, "τ₁₃"), (5, "τ₁₂"),
        ]
        view_mode = st.radio(
            "View mode",
            ["Stress contour", "Deformed mesh", "Failure index"],
            horizontal=True,
            key="viz_view_mode",
        )
        y_centers = fe["element_centers"][:, 1]
        y_unique = np.unique(y_centers)

        def _y_station_slider() -> float | None:
            """Render the shared keyed y-station slider.

            Uses a stable ``key`` so the chosen station is
            preserved across view-mode switches. Returns
            ``None`` if the mesh has no y-variation to scrub.
            """
            if y_unique.size <= 1:
                return None
            return float(
                st.select_slider(
                    "y-station [mm]",
                    options=[float(y) for y in y_unique],
                    value=float(y_unique[len(y_unique) // 2]),
                    key="viz_y_station",
                )
            )

        if view_mode == "Stress contour":
            comp = st.selectbox(
                "Stress component (Voigt)",
                STRESS_COMPONENTS,
                index=2,
                format_func=lambda t: t[1],
                key="viz_stress_component",
            )
            fig_3d = plotly_figs.stress_contour_figure(
                fe["nodes"], fe["elements"], fe["stress_per_elem"],
                component_index=comp[0],
                component_label=comp[1],
                precomputed_geometry=fe.get("mesh3d_geometry"),
            )
            st.plotly_chart(fig_3d, width="stretch")

            st.markdown("**y-slice scrubber**")
            y_station = _y_station_slider()
            if y_station is not None:
                slice_comp = st.selectbox(
                    "Slice stress component",
                    STRESS_COMPONENTS,
                    index=2,
                    format_func=lambda t: t[1],
                    key="viz_slice_component",
                )
                slice_range = st.radio(
                    "Colorbar range",
                    ["global (default)", "per-slice"],
                    index=0,
                    horizontal=True,
                    key="viz_slice_range_mode",
                    help=(
                        "Default uses the global |max| of this "
                        "stress component across the whole part, so "
                        "the slice colorbar matches the 3D contour "
                        "and you see real changes as you scrub y. "
                        "'per-slice' renormalises to the visible "
                        "station only — useful for inspecting one "
                        "cold cross-section in detail. See #200."
                    ),
                )
                vmax_global = float(
                    fe["stress_vmax_per_comp"][slice_comp[0]]
                )
                if slice_range == "global (default)" and vmax_global > 0:
                    slice_kwargs = dict(
                        vmin=-vmax_global, vmax=vmax_global
                    )
                else:
                    slice_kwargs = {}
                fig_slice = plotly_figs.y_slice_figure(
                    fe["element_centers"], fe["elements"], fe["nodes"],
                    fe["stress_per_elem"], slice_comp[0], y_station,
                    component_label=slice_comp[1],
                    **slice_kwargs,
                )
                if fig_slice is not None:
                    st.plotly_chart(fig_slice, width="stretch")
        elif view_mode == "Deformed mesh":
            scale = st.slider(
                "Deformation exaggeration",
                1.0, 200.0, 50.0, 1.0,
                key="viz_deformation_scale",
                help=(
                    "FE displacements are ~10⁻³ mm, far below the "
                    "mesh dimensions. Multiply by this factor to "
                    "make the deformation visible."
                ),
            )
            fig_3d = plotly_figs.deformed_mesh_figure(
                fe["nodes"], fe["elements"], fe["displacement"],
                scale=scale,
                precomputed_geometry=fe.get("mesh3d_geometry"),
            )
            st.plotly_chart(fig_3d, width="stretch")
            # No y-slice for the deformed-mesh view: a stress
            # component picker would be confusing here and a
            # displacement-magnitude slice helper does not
            # exist. See issue #77.
        else:
            fi_dict = fe.get("fi_per_gauss", {})
            fi_keys = list(fi_dict.keys())
            if not fi_keys:
                st.info("No per-gauss failure indices were captured.")
            else:
                crit_for_3d = st.selectbox(
                    "Failure criterion",
                    fi_keys,
                    index=(
                        fi_keys.index(fe.get("critical_criterion"))
                        if fe.get("critical_criterion") in fi_keys else 0
                    ),
                    key="viz_fi_criterion",
                )
                fig_3d = plotly_figs.fi_3d_figure(
                    fe["nodes"], fe["elements"],
                    fi_dict[crit_for_3d], crit_for_3d,
                    precomputed_geometry=fe.get("mesh3d_geometry"),
                )
                st.plotly_chart(fig_3d, width="stretch")

                st.markdown("**y-slice scrubber**")
                y_station = _y_station_slider()
                if y_station is not None:
                    fi_slice_range = st.radio(
                        "Colorbar range",
                        ["global (default)", "per-slice"],
                        index=0,
                        horizontal=True,
                        key="viz_fi_slice_range_mode",
                        help=(
                            "Default uses the global max FI for "
                            "this criterion so the slice colorbar "
                            "matches the 3D contour and the "
                            "saturation tracks the real per-station "
                            "FI as you scrub y. 'per-slice' "
                            "renormalises to the visible station "
                            "only. See #200."
                        ),
                    )
                    fi_vmax_global = float(
                        fe.get("fi_vmax_per_crit", {}).get(
                            crit_for_3d, 0.0
                        )
                    )
                    if (
                        fi_slice_range == "global (default)"
                        and fi_vmax_global > 0
                    ):
                        fi_slice_kwargs = dict(
                            vmin=0.0, vmax=fi_vmax_global
                        )
                    else:
                        fi_slice_kwargs = {}
                    fig_slice = plotly_figs.fi_y_slice_figure(
                        fe["element_centers"], fe["elements"],
                        fe["nodes"], fi_dict[crit_for_3d], y_station,
                        criterion=crit_for_3d,
                        **fi_slice_kwargs,
                    )
                    if fig_slice is not None:
                        st.plotly_chart(fig_slice, width="stretch")

    with st.expander("Mesh statistics"):
        st.write(
            f"Nodes: **{fe['n_nodes']:,}**  ·  "
            f"Elements: **{fe['n_elements']:,}**"
        )


def _render_results(r: dict, inputs: SidebarInputs) -> None:
    """One run's results, top to bottom, on the Analyze tab."""
    _render_staleness_banner(inputs)
    _render_before_after(r)
    _render_analytical_predictions(r)

    fe = r.get("fe")
    if fe is not None:
        if r.get("mesh_warning"):
            st.warning(f"**Mesh too coarse for this wrinkle:** {r['mesh_warning']}")
        _render_fe_results(fe)
    elif dict(st.session_state.get("cfg_payload", ())).get(
        "morphology"
    ) in CLOSED_FORM_SHAPES:
        st.info(
            "There are no FE outputs: this shape has a closed-form "
            "knockdown only."
        )
    else:
        st.info(
            "FE outputs are hidden because the run used the analytical "
            "model only. Switch on **Expert mode**, leave **Analytical "
            "only** unticked in the sidebar's *Advanced* panel and re-run "
            "to see modulus and strength retention."
        )

    # Cohesive Zone Modeling Results — only rendered when CZM ran.
    czm = r.get("czm")
    if czm is not None:
        _render_czm_results(czm)

    st.subheader("Full text summary")
    st.text(r["summary"])


# ---------------------------------------------------------------------------
# Config file I/O UI (issue #375). Rendered as a second sidebar block — it
# lives after ``_live_cfg_payload`` / ``_config_from_payload`` are defined so
# the download can serialise the live effective config. Appears at the bottom
# of the sidebar (below Reset).
# ---------------------------------------------------------------------------
def _render_config_sharing(inputs: SidebarInputs) -> None:
    """The permalink and the config-file save / load, at the bottom of
    the sidebar."""
    with st.sidebar:
        _to_check = st.session_state.pop("_config_to_check", None)
        if _to_check is not None:
            _not_loaded = _settings_not_loaded(
                _to_check, _current_config(inputs)
            )
            if _not_loaded:
                # Shown at the top of the sidebar, which has been drawn.
                st.session_state["_config_not_loaded"] = _not_loaded
                st.session_state.pop("_config_loaded_toast", None)
                st.rerun()
        if st.session_state.pop("_config_loaded_toast", False):
            st.success("Config loaded into the sidebar.")
        with st.expander("Share this case (link)", expanded=False):
            _share_cfg = _current_config(inputs)
            if _share_cfg is None:
                st.caption(
                    "Finish the sidebar inputs — the link is built from a valid "
                    "configuration, and one of them is currently incomplete."
                )
            else:
                try:
                    _share_url = permalink_url(_share_cfg, _app_base_url())
                except Exception as _share_exc:  # noqa: BLE001 — report it
                    st.caption(f"Could not build a link: {_share_exc}")
                else:
                    st.code(_share_url, language=None)
                    st.caption(
                        f"{len(_share_url)} characters. Opening it loads this "
                        "exact case — layup, material (including a custom one), "
                        "geometry, morphology, loading, mesh and CZM settings — "
                        "into a fresh sidebar. Results are not in the link; "
                        "re-run, or share the full-result archive from the "
                        "Export tab. The link reflects the inputs as they are "
                        "now, so re-copy it after changing them."
                    )

        with st.expander("Config file (save / load)", expanded=False):
            _cfg_json = _current_config_json(inputs)
            # Stash the serialised effective config so the download reflects the
            # exact bytes and the round-trip is inspectable (also used by tests).
            st.session_state["_effective_config_json"] = _cfg_json
            st.download_button(
                "Download config (JSON)",
                data=(_cfg_json or "{}").encode("utf-8"),
                file_name="wrinklefe_config.json",
                mime="application/json",
                disabled=_cfg_json is None,
                width="stretch",
                help=(
                    "Save the current sidebar settings as a portable "
                    "AnalysisConfig JSON. Round-trips with the CLI "
                    "`--config` / `--save-config` flags and can be re-loaded "
                    "below. Works before running an analysis."
                ),
            )
            _uploaded_cfg = st.file_uploader(
                "Load config (JSON / YAML)",
                type=["json", "yaml", "yml"],
                help=(
                    "Load a saved AnalysisConfig (from this app or the CLI "
                    "`--save-config`) back into the sidebar. Expert mode is "
                    "switched on so every loaded control is visible."
                ),
            )
            if _uploaded_cfg is not None and _uploaded_cfg.file_id != (
                st.session_state.get("_config_upload_id")
            ):
                # Mark this upload processed up front so a parse error doesn't
                # re-fire the error on every rerun.
                st.session_state["_config_upload_id"] = _uploaded_cfg.file_id
                try:
                    _loaded_cfg = _parse_uploaded_config(
                        _uploaded_cfg.name, _uploaded_cfg.getvalue()
                    )
                except Exception as _exc:
                    st.error("Could not load config:")
                    st.text(str(_exc)[:500])
                else:
                    # Stage for the top-of-sidebar seeding block, then rerun so
                    # the widgets pick up the loaded values before they render
                    # (avoids the set-after-instantiate error).
                    st.session_state["_pending_config"] = _loaded_cfg
                    st.rerun()


def _demo_payload(inputs: SidebarInputs) -> tuple:
    """The built-in demo: what the untouched sidebar would run.

    Built like any other run, so that it is the same case to the staleness
    check and to an acceptable limit found after it.
    """
    return _assemble_cfg_payload(
        replace(
            inputs,
            material_dict=LIB.get(DEFAULT_MATERIAL).to_dict(),
            manufacturing_process=DEFAULT_MANUFACTURING_PROCESS,
            ply_thickness=DEFAULT_PLY_THICKNESS,
            amplitude=DEFAULT_AMPLITUDE,
            wavelength=DEFAULT_WAVELENGTH,
            width=DEFAULT_WIDTH,
            morphology=DEFAULT_MORPHOLOGY,
            amplitude_profile=DEFAULT_AMPLITUDE_PROFILE,
            amplitude_profile_decay_length=None,
            amplitude_profile_axis=DEFAULT_AMPLITUDE_PROFILE_AXIS,
            enable_surface_pockets=DEFAULT_ENABLE_SURFACE_POCKETS,
            loading=DEFAULT_LOADING,
            applied_strain_pct=-DEFAULT_STRAIN_MAG_PCT,
            delta_T=DEFAULT_DELTA_T,
            enable_czm=DEFAULT_ENABLE_CZM,
            transverse_threaded=False,
        ),
        parse_layup(DEFAULT_LAYUP),
        True,
    )


def _handle_run(inputs: SidebarInputs, *, demo: bool) -> None:
    """Solve the case the sidebar describes, or the built-in demo, and
    store the result for the tabs.

    Called before the tabs render, so the Analyze tab's results section
    sees the updated session state and the empty-state placeholder
    doesn't render alongside the running indicator.
    """
    if demo:
        # Analytical only, so a first-time visitor sees results in the
        # Analyze tab in ~2 s without touching the sidebar.
        cfg_payload = _demo_payload(inputs)
    else:
        try:
            layup = parse_layup(inputs.layup_str)
        except ValueError as e:
            st.error(f"Could not parse layup: {e}")
            st.stop()

        try:
            # Validate the custom material up front so the cache isn't keyed
            # on an invalid OrthotropicMaterial that will only blow up inside
            # AnalysisConfig.
            OrthotropicMaterial.from_dict(inputs.material_dict)
        except ValueError as e:
            st.error(f"Invalid custom material: {e}")
            st.stop()

        # An FE-only feature overrides the *Analytical only* checkbox;
        # see ``SidebarInputs.effective_analytical_only``.
        cfg_payload = _assemble_cfg_payload(
            inputs, layup, inputs.effective_analytical_only
        )

    with st.status("Running analysis…", expanded=True) as status:
        st.write("Building laminate, wrinkle geometry, and mesh…")
        if not inputs.analytical_only:
            st.caption(
                "Use the **Stop** button in the top-right toolbar to "
                "cancel a long FE solve."
            )
        # Live progress (issue #377). The solve runs uncached now — the old
        # @st.cache_data boundary was what stopped a widget created out here
        # from being driven from inside the run (issue #242), which is why
        # this bar used to be a hard-coded, frozen 10 %. The engine's
        # ``progress_callback`` fires at every phase boundary
        # (mesh -> assemble -> solve -> failure -> retention), and repeat
        # runs of an identical payload come back from the manual session
        # cache without re-solving.
        progress_bar = st.progress(0.0, text="Starting…")
        # One-element list rather than a flag, so the callback can set it
        # without a nonlocal declaration.
        _progress_widget_warned: list[bool] = [False]

        def _on_progress(label: str, fraction: float) -> None:
            """Drive the status widgets from the engine's phase callback.

            Deliberately total: a bad fraction is clamped and any widget
            error is swallowed (logged once at debug), because a cosmetic
            progress update must never abort a solve that is already
            minutes in.
            """
            try:
                frac = float(fraction)
            except (TypeError, ValueError):
                frac = 0.0
            if not math.isfinite(frac):
                frac = 0.0
            frac = max(0.0, min(1.0, frac))
            try:
                progress_bar.progress(
                    frac, text=f"{label}… ({int(round(frac * 100.0))} %)"
                )
                status.update(label=f"Running analysis — {label}…")
            except Exception:
                if not _progress_widget_warned[0]:
                    _progress_widget_warned[0] = True
                    logger.debug(
                        "Progress widget update failed; continuing the solve.",
                        exc_info=True,
                    )

        try:
            results = run_analysis_cached(
                cfg_payload, progress_callback=_on_progress
            )
        except ValueError as exc:
            status.update(label="Invalid input", state="error", expanded=True)
            st.error(f"Invalid input: {exc}")
            st.stop()
        except np.linalg.LinAlgError as exc:
            status.update(label="FE solve failed", state="error", expanded=True)
            st.error(
                "FE matrix is singular. Try increasing the mesh density "
                "(nx, ny, or nz_per_ply) or check that the layup is "
                f"symmetric. Underlying error: {exc}"
            )
            st.stop()
        except MemoryError:
            status.update(label="Out of memory", state="error", expanded=True)
            st.error(
                "Out of memory while assembling the FE system. Reduce nx, "
                "ny, or nz_per_ply, or tick *Analytical only* to skip the "
                "FE solve."
            )
            st.stop()
        except Exception as exc:
            status.update(label="Analysis failed", state="error", expanded=True)
            st.error(f"Analysis failed: {exc}")
            with st.expander("Traceback"):
                st.exception(exc)
            st.stop()
        try:
            progress_bar.progress(1.0, text="Analysis complete")
        except Exception:
            pass
        st.write("Done.")
        status.update(label="Analysis complete", state="complete", expanded=False)

    st.session_state["results"] = results
    st.session_state["cfg_payload"] = cfg_payload

    # Best-effort usage log of the completed run (fail-soft; see usage_tracking).
    _cfg_logged = dict(cfg_payload)
    _angles_logged = _cfg_logged.get("angles_tuple", ())
    usage_tracking.log_event(
        "run",
        props={
            "morphology": _cfg_logged.get("morphology"),
            "loading": _cfg_logged.get("loading"),
            "analytical_only": _cfg_logged.get("analytical_only"),
            "n_plies": len(_angles_logged) if isinstance(_angles_logged, (tuple, list)) else 0,
            "demo": bool(demo),
        },
    )

    if demo:
        st.success(
            "✓ Demo analysis complete with sensible defaults "
            "(IM7/8552, quasi-isotropic 24-ply, 1 % compression). "
            "The results are shown below on this tab — "
            "then tweak any sidebar parameter and click *Run analysis* "
            "to compare against your own configuration."
        )


def _handle_goal_seek(inputs: SidebarInputs) -> None:
    """Search for the acceptable limit and store it (issue #280).

    Like the run handler, it is called before the tabs render, so the
    search status appears above the tab strip and the Analyze tab sees
    the finished result on the same rerun.
    """
    try:
        _gs_layup = parse_layup(inputs.layup_str)
    except ValueError as _gs_exc:
        st.error(f"Could not parse layup: {_gs_exc}")
        st.stop()
    try:
        OrthotropicMaterial.from_dict(inputs.material_dict)
    except ValueError as _gs_exc:
        st.error(f"Invalid custom material: {_gs_exc}")
        st.stop()

    # Same effective-path resolution as a run, so the searched config is
    # bit-identical to the one Run analysis would solve. ``analytical_only``
    # is then passed to the engine as None: its own ladder decides, and an
    # FE-forcing feature can neither be silently dropped nor silently cost
    # the user a 25-solve FE search without the warning shown in the sidebar.
    _gs_payload = _assemble_cfg_payload(
        inputs, _gs_layup, inputs.effective_analytical_only
    )

    _gs_bracket: tuple[float, float] | None = None
    if float(inputs.gs_bracket_hi) > 0.0:
        _gs_bracket = (float(inputs.gs_bracket_lo), float(inputs.gs_bracket_hi))
        if _gs_bracket[0] >= _gs_bracket[1]:
            st.error(
                "Bracket lower bound must be less than the upper bound "
                f"(got {_gs_bracket[0]:g} and {_gs_bracket[1]:g}). Leave "
                "both at 0 to derive the range automatically."
            )
            st.stop()

    with st.status(
        "Searching for the acceptable limit…", expanded=True
    ) as _gs_status:
        st.write(
            f"Scanning **{inputs.gs_parameter}** over the resolved range, then "
            f"root-finding on the target…"
        )
        st.caption(
            "About 25 forward evaluations, ending in a verification run "
            "on the safe side of the root."
        )
        try:
            _gs_cfg = _config_from_payload(_gs_payload)
            if _fe_forcing_features(_gs_cfg):
                _refuse_fe_run(_gs_cfg)
            _gs_result = find_critical_value(
                _gs_cfg,
                parameter=str(inputs.gs_parameter),
                target_knockdown=(
                    None if inputs.gs_strength_mode else float(inputs.gs_target)
                ),
                target_strength_MPa=(
                    float(inputs.gs_target_strength) if inputs.gs_strength_mode else None
                ),
                bracket=_gs_bracket,
                scan_points=int(inputs.gs_scan_points),
                rtol=float(inputs.gs_rtol),
                analytical_only=None,
            )
        except ValueError as _gs_exc:
            # Input-shaped refusals (an FE-only feature under an analytical
            # request, tool_flat, a degenerate range). The engine's message
            # names the knob that has to move — show it verbatim.
            _gs_status.update(
                label="Search refused", state="error", expanded=True
            )
            st.error(str(_gs_exc))
            st.stop()
        except MemoryError:
            _gs_status.update(
                label="Out of memory", state="error", expanded=True
            )
            st.error(
                "Out of memory during the search. Reduce nx, ny, or "
                "nz_per_ply, or turn off the FE-only feature that forces "
                "the FE path."
            )
            st.stop()
        except Exception as _gs_exc:  # noqa: BLE001 — surface to the user
            _gs_status.update(
                label="Search failed", state="error", expanded=True
            )
            st.error(f"Critical-value search failed: {_gs_exc}")
            with st.expander("Traceback"):
                st.exception(_gs_exc)
            st.stop()
        _gs_converged = _gs_result.status == "converged"
        _gs_status.update(
            label=(
                "Acceptable limit found" if _gs_converged
                else f"No unique limit ({_gs_result.status})"
            ),
            state="complete" if _gs_converged else "error",
            expanded=False,
        )

    st.session_state["goalseek_result"] = _gs_result
    st.session_state["goalseek_payload"] = _gs_payload

    # Best-effort usage log (fail-soft; see usage_tracking).
    usage_tracking.log_event(
        "goalseek",
        props={
            "parameter": _gs_result.parameter,
            "objective": _gs_result.objective_name,
            "status": _gs_result.status,
            "analytical_only": _gs_result.analytical_only,
            "n_evaluations": _gs_result.n_evaluations,
        },
    )


# ---------------------------------------------------------------------------
# Morphology comparison handler (issue #263).
#
# Deliberately N sequential single runs through ``run_analysis_cached``
# rather than ``WrinkleAnalysis.compare_morphologies``: the app's cached
# runner is what gives every morphology the same packaging the single-run
# view already reads, a shared cache in both directions (compare then run
# one of them, or the reverse, and the second is free), and a per-solve
# progress hook. ``compare_morphologies`` would re-solve inside the
# engine with none of that.
# ---------------------------------------------------------------------------
def _handle_comparison(inputs: SidebarInputs) -> None:
    """Run the selected morphologies on the sidebar's case and store the
    results for the Analyze tab."""
    _cmp_refusal = _comparison_refusal(inputs.morphology)
    if _cmp_refusal:
        st.error(_cmp_refusal)
        st.stop()
    _cmp_selected = list(inputs.compare_morphologies_selected)
    if len(_cmp_selected) < COMPARE_MIN_MORPHOLOGIES:
        st.error(
            f"Select at least {COMPARE_MIN_MORPHOLOGIES} morphologies in "
            "*Comparison settings* before comparing."
        )
        st.stop()

    try:
        _cmp_layup = parse_layup(inputs.layup_str)
    except ValueError as _cmp_exc:
        st.error(f"Could not parse layup: {_cmp_exc}")
        st.stop()
    try:
        OrthotropicMaterial.from_dict(inputs.material_dict)
    except ValueError as _cmp_exc:
        st.error(f"Invalid custom material: {_cmp_exc}")
        st.stop()

    _cmp_jobs = _comparison_payloads(inputs, _cmp_layup, _cmp_selected)
    _cmp_results: dict[str, dict] = {}
    _cmp_failures: dict[str, str] = {}

    with st.status(
        f"Comparing {len(_cmp_jobs)} morphologies…", expanded=True
    ) as _cmp_status:
        _cmp_bar = st.progress(0.0, text="Starting…")
        _cmp_total = len(_cmp_jobs)
        for _cmp_i, (_cmp_morph, _cmp_payload) in enumerate(_cmp_jobs):
            st.write(f"Running **{_cmp_morph}**…")

            def _cmp_progress(
                label: str,
                fraction: float,
                _i: int = _cmp_i,
                _m: str = _cmp_morph,
            ) -> None:
                """Map one solve's 0-1 progress onto its slice of the bar.

                Defaults bind the loop variables at definition time; a
                closure over them would report every solve as the last
                morphology. Total, like the single-run handler: a
                cosmetic update must never abort a solve.
                """
                try:
                    frac = float(fraction)
                    if not math.isfinite(frac):
                        frac = 0.0
                except (TypeError, ValueError):
                    frac = 0.0
                frac = max(0.0, min(1.0, frac))
                overall = (_i + frac) / _cmp_total
                try:
                    _cmp_bar.progress(
                        overall,
                        text=(
                            f"{_m} ({_i + 1}/{_cmp_total}) — {label}… "
                            f"({int(round(overall * 100.0))} %)"
                        ),
                    )
                except Exception:  # noqa: BLE001 — cosmetic only
                    logger.debug(
                        "Comparison progress update failed.", exc_info=True
                    )

            # One morphology failing does NOT abort the comparison. Some
            # morphologies reject configurations others accept —
            # ``tool_flat`` refuses the app's own default amplitude,
            # because its crest-side transition elements would invert —
            # and losing four good answers to the fifth's validation
            # error is the wrong trade for a view whose whole purpose is
            # the spread across morphologies. The failures are reported
            # with their reasons alongside the results.
            try:
                _cmp_results[_cmp_morph] = run_analysis_cached(
                    _cmp_payload, progress_callback=_cmp_progress
                )
            except Exception as _cmp_exc:  # noqa: BLE001 — reported below
                _cmp_failures[_cmp_morph] = str(_cmp_exc)
                st.write(f"↳ **{_cmp_morph}** could not be run.")
                logger.info(
                    "Morphology comparison skipped %s: %s",
                    _cmp_morph, _cmp_exc,
                )

        try:
            _cmp_bar.progress(1.0, text="Comparison complete")
        except Exception:  # noqa: BLE001 — cosmetic only
            pass
        _cmp_ok = len(_cmp_results)
        _cmp_status.update(
            label=(
                f"Compared {_cmp_ok} of {_cmp_total} morphologies"
                if _cmp_failures
                else f"Compared {_cmp_total} morphologies"
            ),
            state="complete" if _cmp_results else "error",
            expanded=bool(_cmp_failures),
        )

    if not _cmp_results:
        st.error(
            "No morphology could be run with these inputs. "
            + " ".join(
                f"**{m}**: {msg}" for m, msg in _cmp_failures.items()
            )
        )
        st.stop()

    st.session_state["morph_comparison"] = _cmp_results
    st.session_state["morph_comparison_failures"] = _cmp_failures
    # What each row was computed from: the staleness check, the settings a
    # row names, and the provenance columns of the exports read it.
    st.session_state["morph_comparison_payloads"] = dict(_cmp_jobs)

    usage_tracking.log_event(
        "compare_morphologies",
        props={
            "n_morphologies": _cmp_total,
            "morphologies": ",".join(_cmp_selected),
            "loading": inputs.loading,
            "analytical_only": all(
                _cmp_results[m].get("fe") is None for m in _cmp_results
            ),
        },
    )


def _render_stored_goalseek(inputs: SidebarInputs) -> None:
    """Show the stored acceptable-limit result, if there is one."""
    # ----------------------------------------------------------------------
    # Acceptable limit (issue #280). Rendered above the run results and
    # independently of them: the search is its own answer and is useful
    # before any forward run has been made. Staleness is the same
    # hash-compare the run results use (#374) — the live sidebar payload
    # against the payload the search was performed on.
    # ----------------------------------------------------------------------
    _gs_stored = st.session_state.get("goalseek_result")
    if _gs_stored is not None:
        _render_goalseek_result(
            _gs_stored,
            stale=_is_stale(inputs, st.session_state.get("goalseek_payload")),
        )
        st.divider()


def _render_stored_comparison(inputs: SidebarInputs) -> None:
    """Show the stored morphology comparison, if there is one."""
    # ----------------------------------------------------------------------
    # Morphology comparison (issue #263). Like the acceptable limit above,
    # it is its own answer and renders independently of a single run —
    # "how sensitive is my knockdown to the morphology assumption?" is a
    # question you ask before committing to one morphology. Same
    # hash-compare staleness treatment (#374).
    # ----------------------------------------------------------------------
    _cmp_stored = st.session_state.get("morph_comparison")
    if _cmp_stored:
        _render_morphology_comparison(
            _cmp_stored,
            st.session_state.get("morph_comparison_payloads") or {},
            stale=_comparison_is_stale(inputs),
            failures=st.session_state.get("morph_comparison_failures"),
        )
        st.divider()


def _render_help_tab() -> None:
    """The Help tab: what the tool is for, the one-click demo, and
    what to do next."""
    st.markdown(_HERO_INTRO_MD)
    st.image(_hero_schematic(), width="stretch")

    _demo_cols = st.columns([2, 1, 2])
    if _demo_cols[1].button(
        "▶ Try a demo analysis",
        type="primary",
        width="stretch",
        help=(
            "One-click analytical run with IM7/8552 and a quasi-isotropic "
            "[0/45/-45/90]_3s layup. Results appear on the Analyze tab in ~2 s."
        ),
    ):
        st.session_state["_demo_pending"] = True
        st.rerun()

    st.markdown("---")
    st.markdown(
        "**What to do next**\n\n"
        "1. *Configure your own laminate* on the **Analyze** tab / sidebar "
        "(material, layup, wrinkle amplitude and wavelength, loading mode and "
        "strain).\n"
        "2. *Click* **▶ Run analysis** at the bottom of the sidebar.\n"
        "3. *Review* the results on the **Analyze** tab — the **Before / "
        "after** card up top shows strength and stiffness loss in plain "
        "language.\n"
        "4. *Not sure which morphology to assume?* Click **Compare "
        "morphologies** to run the same laminate across several and see "
        "the spread — the morphology is usually the least-known input.\n"
        "5. *Export* the run as JSON or CSV from the **Export** tab.\n\n"
        "In a hurry? *Try the demo above* for an instant analytical run with "
        "sensible defaults — the results appear on the **Analyze** tab.\n\n"
        "Switch on **Expert mode** at the top of the sidebar to expose the "
        "morphology selector, custom-material editor, decay floor, mesh "
        "density, and the full FE solve."
    )


# ---------------------------------------------------------------------------
# The page
#
# Everything above defines; this is what runs on each rerun.  The handlers
# come before the tabs so a finished run, search or comparison is already in
# the session state when the Analyze tab renders.
# ---------------------------------------------------------------------------
_sidebar = _render_sidebar()
_render_config_sharing(_sidebar)

_demo_pending = st.session_state.pop("_demo_pending", False)
if _sidebar.run_clicked or _demo_pending:
    _handle_run(_sidebar, demo=_demo_pending)
if _sidebar.goalseek_clicked:
    _handle_goal_seek(_sidebar)
if _sidebar.compare_clicked:
    _handle_comparison(_sidebar)

tab_analyze, tab_export, tab_help = st.tabs(
    ["Analyze", "Export", "Help"]
)

with tab_analyze:
    _render_preview(
        profile=GaussianSinusoidal(
            amplitude=_sidebar.amplitude,
            wavelength=_sidebar.wavelength,
            width=(
                closed_form_envelope(_sidebar.morphology, _sidebar.wavelength)
                if _sidebar.morphology in CLOSED_FORM_SHAPES
                else _sidebar.width
            ),
        ),
        expert_mode=_sidebar.expert_mode,
        layup_str=_sidebar.layup_str,
        morphology=_sidebar.morphology,
        amplitude=_sidebar.amplitude,
        wavelength=_sidebar.wavelength,
        width=_sidebar.width,
        ply_thickness=_sidebar.ply_thickness,
        decay_floor=_sidebar.decay_floor,
        amplitude_profile=_sidebar.amplitude_profile,
        amplitude_profile_decay_length=_sidebar.amplitude_profile_decay_length,
        amplitude_profile_axis=_sidebar.amplitude_profile_axis,
        enable_surface_pockets=(
            _sidebar.enable_surface_pockets
            or _sidebar.morphology == "tool_flat"
        ),
        surface_pocket_side=_sidebar.surface_pocket_side,
        surface_transition_plies=_sidebar.surface_transition_plies,
    )
    # The acceptable limit and the morphology comparison render above the
    # run results and independently of them: each is its own answer, and
    # is useful before any single run has been made.
    _render_stored_goalseek(_sidebar)
    _render_stored_comparison(_sidebar)

    if "results" not in st.session_state:
        _render_no_results()
    else:
        _render_results(st.session_state["results"], _sidebar)

with tab_export:
    _render_export_tab()

with tab_help:
    _render_help_tab()
