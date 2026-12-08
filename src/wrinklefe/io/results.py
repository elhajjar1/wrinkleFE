"""Tabular / structured export of :class:`AnalysisResults` to CSV and JSON.

This module complements :mod:`wrinklefe.io.export` (which already provides
the legacy ``export_results_json`` and the mesh-oriented Abaqus/VTK
writers).  The exporters here are designed for downstream comparison and
plotting in Excel, Pandas or Jupyter:

- :func:`export_results_json` writes a *structured*, schema-versioned
  JSON document.  Numeric scalars and short 1D arrays are serialised in
  full; larger arrays (e.g. per-Gauss-point stress fields) are reduced
  to summary statistics so the file stays a few-KB artefact rather than
  a multi-MB dump.
- :func:`export_results_csv` writes a per-ply, Pandas-friendly CSV table
  with one row per ply.
- :func:`results_to_dict` returns the same JSON-shaped dict in-memory,
  so callers (CLI, Streamlit, tests) can post-process the structure
  without round-tripping through a file.

The JSON output is deterministic (``sort_keys=True``) and all numeric
values are plain Python ``float`` / ``int`` so the file round-trips
cleanly through :func:`json.load`.

A schema version field is embedded so future evolutions don't silently
break consumers; see :data:`SCHEMA_VERSION` for when to bump it.

Both this module and :mod:`wrinklefe.io.export` define a function named
``export_results_json``, and the two documents are almost entirely
disjoint.  On an FE run the legacy document emits 33 leaf paths and
this one 166, and all they share are ``provenance`` and the three
``mesh`` counts; on an analytical-only run (no ``mesh`` block) the
overlap outside ``provenance`` is empty.  Not one result, prediction or
configuration value is reachable by the same path in both, partly
through outright renames (``configuration`` against ``config``,
``analytical_predictions`` against ``analytical``).

The two are not interchangeable: a consumer written against one reads
essentially nothing from the other.  Tell them apart by their top-level
keys -- this document has ``schema_version``, the legacy one has
``wrinklefe_version``.  The legacy layout is deprecated since 1.3 and
will be removed in 2.0, leaving this as the one JSON export (see
:mod:`wrinklefe.io`).
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from wrinklefe.core.margins import margin_for_results
from wrinklefe.io.export import build_provenance

if TYPE_CHECKING:
    from wrinklefe.analysis import AnalysisConfig, AnalysisResults


# ----------------------------------------------------------------------
# Schema
# ----------------------------------------------------------------------

#: Schema version of the structured JSON document, ``"major.minor"``.
#:
#: Bump the **minor** part for an additive change (a new block or key
#: that an existing consumer can ignore) and the **major** part for a
#: breaking one (a key removed, renamed, or given a new meaning).  The
#: module docstring used to say "bump whenever the public shape
#: changes" while this comment said "only when non-additive"; the two
#: disagreed for exactly the additive case, so the rule is stated once,
#: here.
#:
#: History: 1.2 added the ``provenance`` block; 1.3 added the
#: ``analytical`` keys ``load_path_eccentricity_mm``,
#: ``load_path_eccentricity_ratio`` and ``bending_dominated`` (issue #439);
#: 1.4 added the ``scope`` block: the manufacturing process and whether
#: it, or a penetration-gate preset, is outside the validated scope
#: (issue #445); 1.5 added the ``analytical`` keys
#: ``whole_thickness_wave``, ``bending_bound_applied``,
#: ``bending_knockdown``, ``kink_band_knockdown`` and ``governing_bound``:
#: the eccentric-column bending bound on a bending-dominated
#: whole-thickness wave (issue #452). ``analytical_knockdown`` keeps its
#: meaning (the analytical prediction) and is the lower of the two bounds
#: when the bending bound applies.
#: 1.6 added the ``validation_margin`` block: the regime-conditional
#: margin on the analytical knockdown, its regime and the number of
#: validation cases behind it (issue #455). 1.7 added the ``analytical``
#: keys ``analytical_onset_validated`` and ``analytical_onset_caveat``:
#: the onset estimate is unvalidated (issue #463). 1.8 added
#: ``first_ply_failure.basis``. From 1.8, ``load_factor``,
#: ``first_ply_failure`` and the ``per_ply`` rows are evaluated at the
#: applied load; before, they used a nominal load of
#: ``applied_strain * 1000`` N/mm, so their values differ.
SCHEMA_VERSION = "1.8"

#: What ``first_ply_failure`` and the ``per_ply`` rows describe.
FIRST_PLY_FAILURE_BASIS = "pristine_laminate_clt"

#: 1D arrays at or below this length are serialised in full; longer
#: arrays are reduced to {min, max, mean, p95}.  A few-hundred-element
#: ceiling keeps the JSON small without truncating per-ply data for
#: realistic layups.
_ARRAY_INLINE_LIMIT = 256


# ----------------------------------------------------------------------
# JSON-friendly conversion helpers
# ----------------------------------------------------------------------

def _to_jsonable(obj: Any) -> Any:
    """Coerce numpy / dataclass / set values into JSON-native types.

    Used as ``json.dumps(..., default=_to_jsonable)`` for anything the
    inline conversion missed.  Raises ``TypeError`` for genuinely
    unsupported types so silent data loss is impossible.
    """
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, frozenset, tuple)):
        return list(obj)
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj):
        return {f.name: _to_jsonable(getattr(obj, f.name)) for f in fields(obj)}
    raise TypeError(
        f"Object of type {type(obj).__name__!r} is not JSON-serialisable"
    )


def _f(value: Any) -> float:
    """Convert a numeric scalar to a plain Python float."""
    return float(value)


def _array_summary(arr: np.ndarray) -> dict:
    """Reduce a numeric array to (min, max, mean, p95) summary stats.

    The exporter inlines short 1D arrays in full; long arrays
    (per-Gauss-point fields) are summarised here so the JSON stays small.
    """
    a = np.asarray(arr, dtype=np.float64).ravel()
    if a.size == 0:
        return {"min": None, "max": None, "mean": None, "p95": None, "n": 0}
    return {
        "min": _f(np.min(a)),
        "max": _f(np.max(a)),
        "mean": _f(np.mean(a)),
        "p95": _f(np.percentile(a, 95)),
        "n": int(a.size),
    }


def _array_or_summary(arr: Any) -> Any:
    """Inline short 1D arrays; summarise larger / multi-D arrays."""
    if arr is None:
        return None
    a = np.asarray(arr)
    if a.ndim == 1 and a.size <= _ARRAY_INLINE_LIMIT:
        return [_f(x) for x in a]
    return _array_summary(a)


# ----------------------------------------------------------------------
# Config + results -> dict
# ----------------------------------------------------------------------

def _config_to_dict(cfg: AnalysisConfig) -> dict:
    """Serialise an :class:`AnalysisConfig` to a plain JSON-able dict.

    The material is reduced to its name (full property tables are not
    needed in a results export — callers who need them already have the
    material library).
    """
    out: dict = {}
    for f in fields(cfg):
        value = getattr(cfg, f.name)
        if f.name == "material":
            out[f.name] = value.name if value is not None else None
        elif isinstance(value, np.ndarray):
            out[f.name] = value.tolist()
        elif isinstance(value, (list, tuple)):
            out[f.name] = [
                _f(v) if isinstance(v, (np.integer, np.floating)) else v
                for v in value
            ]
        elif isinstance(value, (np.integer,)):
            out[f.name] = int(value)
        elif isinstance(value, (np.floating,)):
            out[f.name] = _f(value)
        else:
            out[f.name] = value
    return out


def ply_min_reserve_factor(
    ply: int,
    failure_indices: Mapping[str, Sequence[float] | np.ndarray],
    reserve_factors: (
        Mapping[str, Sequence[float | None] | np.ndarray] | None
    ) = None,
) -> float | None:
    """Smallest reserve factor of one ply across the criteria.

    The reserve factor is the factor by which the load can be scaled
    before the ply fails.  It is taken from *reserve_factors* (see
    :attr:`~wrinklefe.failure.evaluator.LaminateFailureReport.ply_reserve_factors`).
    ``1 / FI`` is used only for a criterion that has no entry there: it is
    the reserve factor only when the index is linear in the load, which
    LaRC05 fibre kinking, for one, is not.

    Parameters
    ----------
    ply : int
        Ply index.
    failure_indices, reserve_factors : mapping of str to sequence
        Per-ply values for each criterion name.  A reserve factor may be
        ``None`` (an infinite one stored JSON-safely); it is skipped.

    Returns
    -------
    float or None
        ``None`` when no criterion gives a finite positive value (an
        unloaded ply has an infinite reserve factor), which keeps the JSON
        and CSV exports free of ``inf``.
    """
    reserve_factors = reserve_factors or {}
    best = math.inf
    for name, fi_values in failure_indices.items():
        rf_values = reserve_factors.get(name)
        if rf_values is not None and ply < len(rf_values):
            value = rf_values[ply]
            if value is None:
                continue
            rf = float(value)
        elif ply < len(fi_values) and fi_values[ply] > 0:
            rf = 1.0 / float(fi_values[ply])
        else:
            continue
        if math.isfinite(rf) and 0.0 < rf < best:
            best = rf
    return best if math.isfinite(best) else None


def _per_ply_rows(results: AnalysisResults) -> list[dict]:
    """Build the per-ply summary table.

    One row per ply with:
        index, angle_deg, max_FI, min_RF, critical_mode, critical_criterion

    The rows describe the **flat (pristine) laminate** at the applied
    load, by classical lamination theory; they do not include the wrinkle.
    ``max_FI`` is the largest failure index across the criteria and
    ``min_RF`` the smallest reserve factor (see
    :func:`ply_min_reserve_factor`).  ``min_RF`` is not ``1 / max_FI``
    unless the governing index is linear in the load.

    If no failure_report is attached (e.g. ``analytical_only=True``) only
    ``index`` and ``angle_deg`` are populated — the FI / mode columns are
    written as ``None`` (JSON ``null``) so the schema is stable.
    """
    cfg = results.config
    angles = list(cfg.angles or [])
    n_plies = len(angles)

    rows: list[dict] = []
    rep = results.failure_report

    # Pre-collect per-criterion FI arrays so we can find the worst across
    # all criteria for each ply.
    per_ply_fi: dict[str, np.ndarray] = {}
    if rep is not None and getattr(rep, "ply_failure_indices", None):
        for crit_name, arr in rep.ply_failure_indices.items():
            per_ply_fi[crit_name] = np.asarray(arr, dtype=np.float64).ravel()
    per_ply_rf: dict[str, np.ndarray] = {
        crit_name: np.asarray(arr, dtype=np.float64).ravel()
        for crit_name, arr in (
            getattr(rep, "ply_reserve_factors", None) or {}
        ).items()
    }

    for k in range(n_plies):
        row: dict = {
            "index": int(k),
            "angle_deg": _f(angles[k]),
            "max_FI": None,
            "min_RF": None,
            "critical_mode": None,
            "critical_criterion": None,
        }
        if per_ply_fi:
            # Worst (largest) FI across criteria for this ply.
            crit_best = None
            fi_best = -np.inf
            for crit_name, fi_arr in per_ply_fi.items():
                if k < fi_arr.size and fi_arr[k] > fi_best:
                    fi_best = float(fi_arr[k])
                    crit_best = crit_name
            if crit_best is not None and np.isfinite(fi_best):
                row["max_FI"] = fi_best
                row["min_RF"] = ply_min_reserve_factor(k, per_ply_fi, per_ply_rf)
                row["critical_criterion"] = crit_best
                # Mode: pull from the FPF/LPF dict if available; the
                # LaminateFailureReport stores per-criterion FPF/LPF
                # which is keyed by criterion, not by ply, so we only
                # populate the mode when the ply happens to be the FPF
                # ply for that criterion.
                fpf = (getattr(rep, "fpf", {}) or {}).get(crit_best, {})
                if fpf.get("ply") == k:
                    row["critical_mode"] = fpf.get("mode") or None
                else:
                    lpf = (getattr(rep, "lpf", {}) or {}).get(crit_best, {})
                    if lpf.get("ply") == k:
                        row["critical_mode"] = lpf.get("mode") or None
        rows.append(row)
    return rows


def _first_ply_failure(results: AnalysisResults) -> dict | None:
    """First-ply failure summary across all criteria (lowest load factor).

    This is the **flat (pristine) laminate** at the applied load, by
    classical lamination theory: ``basis`` says so in the document.  The
    load factor is the factor on the applied strain (or ``load_state``) at
    which the first ply fails.  It does not include the wrinkle.
    """
    rep = results.failure_report
    if rep is None or not getattr(rep, "fpf", None):
        return None
    crit = rep.critical_criterion or next(iter(rep.fpf))
    data = rep.fpf.get(crit, {})
    return {
        "basis": FIRST_PLY_FAILURE_BASIS,
        "criterion": crit,
        "ply_index": int(data.get("ply", rep.critical_ply or 0)),
        "mode": data.get("mode") or rep.critical_mode or None,
        "load_factor": (
            _f(data.get("load_factor"))
            if data.get("load_factor") is not None
            else None
        ),
    }


def _knockdown_factors(results: AnalysisResults) -> dict:
    """Bundle the analytical + FE knockdown / retention factors."""
    out: dict = {
        "analytical": _f(results.analytical_knockdown),
        "analytical_modulus": _f(results.analytical_modulus_knockdown),
    }
    # FE-derived strength retention factors are keyed by criterion in
    # results.retention_factors; we surface a single ``fe`` scalar as the
    # minimum (most conservative) retention across criteria, plus the
    # per-criterion breakdown for callers who want detail.
    retention = results.retention_factors or {}
    if retention:
        rf_values = [float(v) for v in retention.values() if v is not None]
        if rf_values:
            out["fe"] = min(rf_values)
        out["fe_per_criterion"] = {k: float(v) for k, v in retention.items()}
    # Criteria whose retention is an undefined ratio rather than a small
    # number (see AnalysisResults.retention_degenerate).  Emitted only
    # when at least one fires, so a normal run's document is unchanged --
    # but a consumer reading ``fe`` from a UD run needs to see it, and a
    # log warning does not reach them.
    degenerate = sorted(
        name for name, flag in (results.retention_degenerate or {}).items()
        if flag
    )
    if degenerate:
        out["fe_retention_degenerate"] = degenerate
    if results.modulus_retention is not None:
        out["modulus_retention"] = _f(results.modulus_retention)
    if results.modulus_retention_global is not None:
        out["modulus_retention_global"] = _f(results.modulus_retention_global)
    # Only emitted on failure so machine consumers can tell a fallback 1.0
    # from a genuinely computed 1.0; absent (and byte-identical) for valid
    # runs, preserving ledger zero-drift.
    if results.modulus_retention_failed:
        out["modulus_retention_failed"] = True
    if results.modulus_retention_global_failed:
        out["modulus_retention_global_failed"] = True
    # Proportional load factor under a general load state (issue #275).
    # Emitted only when AnalysisConfig.load_state was set — absent (and
    # byte-identical) for every applied_strain run, preserving ledger
    # zero-drift.
    if results.load_state_factor is not None:
        out["load_state_factor"] = _f(results.load_state_factor)
    if results.load_state_factor_pristine is not None:
        out["load_state_factor_pristine"] = _f(results.load_state_factor_pristine)
    if results.load_state_factor_knockdown is not None:
        out["load_state_factor_knockdown"] = _f(results.load_state_factor_knockdown)
    # CZM/Newton convergence-failure diagnostics — present only on a
    # non-converged nonlinear solve (both None when converged), so they are
    # absent and byte-identical for valid runs, preserving ledger zero-drift.
    if results.czm_failure_diagnostics is not None:
        out["czm_failure_diagnostics"] = results.czm_failure_diagnostics
    if results.czm_failure_hint is not None:
        out["czm_failure_hint"] = results.czm_failure_hint
    return out


def _load_factor(results: AnalysisResults) -> float:
    """Top-level "load factor" surfaced in the export.

    With a failure report, this is the first-ply-failure load factor of
    the **pristine laminate** at the applied load (see
    :func:`_first_ply_failure`): the factor on the applied strain at which
    the flat laminate's first ply fails.  It does not include the wrinkle.

    Without one (an analytical-only run with no thermal load) the field
    falls back to the analytical knockdown so that it is always populated.
    That is a different quantity, so read ``first_ply_failure``: it is
    ``null`` exactly when this fallback is in use.
    """
    rep = results.failure_report
    if rep is not None and getattr(rep, "fpf", None):
        crit = rep.critical_criterion or next(iter(rep.fpf))
        lf = rep.fpf.get(crit, {}).get("load_factor")
        if lf is not None and np.isfinite(lf):
            return _f(lf)
    return _f(results.analytical_knockdown)


def _stress_field_summary(results: AnalysisResults) -> dict | None:
    """Reduce the (n_elem, n_gauss, 6) stress tensor to summary stats."""
    fr = results.field_results
    if fr is None or fr.stress_global is None:
        return None
    stress = np.asarray(fr.stress_global, dtype=np.float64)
    if stress.size == 0:
        return None
    component_names = (
        "stress_11", "stress_22", "stress_33",
        "stress_23", "stress_13", "stress_12",
    )
    out: dict = {}
    # Voigt index along last axis.
    flat = stress.reshape(-1, stress.shape[-1])
    for i, name in enumerate(component_names):
        out[name] = _array_summary(flat[:, i])
    return out


def _validation_margin(results: AnalysisResults) -> dict:
    """The regime-conditional margin on the analytical knockdown (#455)."""
    out = {"applies_to": "analytical_knockdown"}
    out.update(
        margin_for_results(results).to_dict(
            knockdown=_f(results.analytical_knockdown)
        )
    )
    return out


def results_to_dict(results: AnalysisResults) -> dict:
    """Build the JSON-shaped dict for :func:`export_results_json`.

    Exposed so callers (CLI, Streamlit, tests) can introspect the same
    payload that would be written to disk.
    """
    cfg = results.config

    payload: dict = {
        "schema_version": SCHEMA_VERSION,
        # Same builder the legacy exporter and the NCR summary use, so
        # the three paths cannot report different environments for the
        # same run.  Before 1.2 this block was missing here, which left
        # the *schema-versioned* export -- the one this package points
        # forward-looking consumers at -- as the only one that could not
        # support a reproducibility claim against the validation ledger.
        # ``include_timestamp=False``: this document guarantees
        # byte-identical output for identical input, and a wall-clock
        # field would break that for no reproducibility gain -- the
        # version set is what lets a result be reproduced, and the write
        # time is already on the filesystem.
        "provenance": build_provenance(
            solver={"type": cfg.solver}, include_timestamp=False,
        ),
        "config": _config_to_dict(cfg),
        "load_factor": _load_factor(results),
        "analytical": {
            "morphology_factor": _f(results.morphology_factor),
            "max_angle_rad": _f(results.max_angle_rad),
            "max_angle_deg": _f(np.degrees(results.max_angle_rad)),
            "effective_angle_rad": _f(results.effective_angle_rad),
            "effective_angle_deg": _f(np.degrees(results.effective_angle_rad)),
            "damage_index": _f(results.damage_index),
            "analytical_knockdown": _f(results.analytical_knockdown),
            "analytical_onset_knockdown": (
                _f(results.analytical_onset_knockdown)
                if results.analytical_onset_knockdown is not None
                else None
            ),
            # Issue #463: the onset estimate is unvalidated.
            "analytical_onset_validated": (
                False
                if results.analytical_onset_knockdown is not None
                else None
            ),
            "analytical_onset_caveat": results.analytical_onset_caveat,
            "analytical_modulus_knockdown": _f(
                results.analytical_modulus_knockdown
            ),
            "analytical_strength_MPa": _f(results.analytical_strength_MPa),
            "gamma_Y_eff": _f(results.gamma_Y_eff),
            "load_path_eccentricity_mm": _f(results.load_path_eccentricity_mm),
            "load_path_eccentricity_ratio": _f(
                results.load_path_eccentricity_ratio
            ),
            "bending_dominated": bool(results.bending_dominated),
            # Issue #452. ``governing_bound`` is "kink_band" or "bending"
            # in compression and null in tension; the two knockdowns are
            # null where they do not apply.
            "whole_thickness_wave": bool(results.whole_thickness_wave),
            "bending_bound_applied": bool(results.bending_bound_applied),
            "bending_knockdown": (
                _f(results.bending_knockdown)
                if results.bending_knockdown is not None else None
            ),
            "kink_band_knockdown": (
                _f(results.kink_band_knockdown)
                if results.kink_band_knockdown is not None else None
            ),
            "governing_bound": results.governing_bound,
        },
        # Issue #445: reporting only. The caveats apply to every
        # knockdown in this document, not only the analytical ones.
        "scope": {
            "manufacturing_process": results.manufacturing_process,
            "process_out_of_scope": bool(results.process_out_of_scope),
            "process_scope_caveat": results.process_scope_caveat,
            "gate_out_of_scope": bool(results.gate_out_of_scope),
            "gate_scope_caveat": results.gate_scope_caveat,
        },
        # Issue #455: reporting only. The margin applies to the analytical
        # knockdown and is read from the shipped, ledger-fitted table.
        "validation_margin": _validation_margin(results),
        "first_ply_failure": _first_ply_failure(results),
        "per_ply": _per_ply_rows(results),
        "knockdown_factors": _knockdown_factors(results),
    }

    # Optional mesh / FE summaries — only included when present so
    # analytical-only runs produce a compact file.
    if results.mesh is not None:
        payload["mesh"] = {
            "n_nodes": int(results.mesh.n_nodes),
            "n_elements": int(results.mesh.n_elements),
            "n_dof": int(results.mesh.n_dof),
        }

    if results.field_results is not None:
        max_disp, max_disp_node = results.field_results.max_displacement()
        payload["fe"] = {
            "max_displacement_mm": _f(max_disp),
            "max_displacement_node": int(max_disp_node),
            "stress_field_summary": _stress_field_summary(results),
        }

    if results.tension_mechanisms:
        payload["tension_mechanisms"] = {
            k: (_f(v) if isinstance(v, (int, float, np.floating)) else v)
            for k, v in results.tension_mechanisms.items()
        }

    # Progressive-damage block — only when a progressive run happened.
    # ``progressive_history`` is the reliable sentinel (the scalar fields
    # default to 0.0 / 1.0); it holds ``(applied_strain, nominal_stress)``
    # samples from the wrinkled coupon's load history.
    if results.progressive_history is not None:
        payload["progressive"] = {
            "strength_MPa": _f(results.progressive_strength_MPa),
            "pristine_strength_MPa": _f(
                results.progressive_pristine_strength_MPa
            ),
            "knockdown": _f(results.progressive_knockdown),
            "n_increments": len(results.progressive_history),
            "history": [
                [_f(strain), _f(stress)]
                for strain, stress in results.progressive_history
            ],
        }

    return payload


# ----------------------------------------------------------------------
# Public file writers
# ----------------------------------------------------------------------

def export_results_json(
    results: AnalysisResults,
    path: str | Path,
) -> None:
    """Write an :class:`AnalysisResults` as a schema-versioned JSON file.

    The output is deterministic (``sort_keys=True``) and uses plain
    Python ``int`` / ``float`` everywhere so it round-trips cleanly
    through :func:`json.load`.

    Parameters
    ----------
    results : AnalysisResults
        Output of :meth:`WrinkleAnalysis.run`.
    path : str or Path
        Output file path; parent directories are created if needed.

    Notes
    -----
    Numpy arrays longer than ``_ARRAY_INLINE_LIMIT`` (or multi-
    dimensional) are reduced to ``{min, max, mean, p95, n}`` summary
    stats so a stress field at every Gauss point does not bloat the
    file.

    See Also
    --------
    export_results_csv : Pandas-friendly per-ply tabular export.
    """
    payload = results_to_dict(results)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(
            payload, sort_keys=True, indent=2, default=_to_jsonable
        ),
        encoding="utf-8",
    )


# CSV column order — kept stable so downstream consumers can pin to it.
_CSV_COLUMNS = (
    "ply_index",
    "angle_deg",
    "max_FI",
    "min_RF",
    "critical_mode",
    "critical_criterion",
)


def export_results_csv(
    results: AnalysisResults,
    path: str | Path,
) -> None:
    """Write the per-ply summary table as a Pandas-friendly CSV.

    Columns
    -------
    ``ply_index, angle_deg, max_FI, min_RF, critical_mode, critical_criterion``

    The row count equals ``len(results.config.angles)``.  When no
    failure report is attached (e.g. ``analytical_only=True``) the FI /
    mode columns are written as empty strings, but the table shape is
    preserved.

    ``min_RF`` is the ply's reserve factor from the failure report: the
    factor by which the report's load can be scaled before the ply fails.
    It equals ``1 / max_FI`` only when the governing index is linear in
    the load, which LaRC05 fibre kinking is not.  It is empty for an
    unloaded ply.

    Parameters
    ----------
    results : AnalysisResults
        Output of :meth:`WrinkleAnalysis.run`.
    path : str or Path
        Output file path; parent directories are created if needed.

    See Also
    --------
    export_results_json : Structured JSON export with all numeric scalars.
    """
    rows = _per_ply_rows(results)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "ply_index": r["index"],
                "angle_deg": r["angle_deg"],
                "max_FI": (
                    f"{r['max_FI']:.10g}" if r["max_FI"] is not None else ""
                ),
                "min_RF": (
                    f"{r['min_RF']:.10g}" if r["min_RF"] is not None else ""
                ),
                "critical_mode": r["critical_mode"] or "",
                "critical_criterion": r["critical_criterion"] or "",
            })
