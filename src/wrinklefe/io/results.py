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
import io
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, fields, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from wrinklefe.core.margins import margin_for_results
from wrinklefe.core.material import OrthotropicMaterial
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
#: the eccentric-column bending bound (issue #452), now compared at any
#: eccentricity on every whole-thickness wave, rod, dent and hump.
#: ``analytical_knockdown`` keeps its meaning (the analytical prediction)
#: and is the lower of the two bounds when the bending bound applies.
#: 1.6 added the ``validation_margin`` block: the regime-conditional
#: margin on the analytical knockdown, its regime and the number of
#: validation cases behind it (issue #455). 1.7 added the ``analytical``
#: keys ``analytical_onset_validated`` and ``analytical_onset_caveat``:
#: the onset estimate is unvalidated (issue #463). 1.8 added
#: ``first_ply_failure.basis``. From 1.8, ``load_factor``,
#: ``first_ply_failure`` and the ``per_ply`` rows are evaluated at the
#: applied load; before, they used a nominal load of
#: ``applied_strain * 1000`` N/mm, so their values differ. 1.9 added the
#: ``fe_first_ply_failure`` block and the per-ply ``fe_*`` keys: the
#: wrinkled laminate and its flat baseline from the FE stress field. From
#: 1.9 the per-ply ``critical_mode`` is given for every ply, not only the
#: first- and last-failing ones.
#:
#: 2.0 removed the top-level ``load_factor`` (issue #512).  It held two
#: different quantities under one key: the pristine laminate's first-ply
#: load factor when there was a failure report, and the analytical
#: knockdown when there was not.  Both are of order one, so nothing in
#: the number said which it was.  Read them by name instead:
#: ``first_ply_failure.load_factor`` (``first_ply_failure`` is ``null``
#: without a report) and ``analytical.analytical_knockdown``.
#: 2.1 adds ``converged``, ``reached_peak``, ``warnings`` and ``runs`` to
#: the ``progressive`` block. 2.2 adds ``layup_out_of_scope`` and
#: ``layup_scope_caveat`` to the ``scope`` block (issue #573). For the
#: morphology ``strip``, new with it, the two ``load_path_eccentricity``
#: values and ``whole_thickness_wave`` are ``null``: not computed.
SCHEMA_VERSION = "2.2"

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
        elif isinstance(value, OrthotropicMaterial):
            out[f.name] = value.name
        elif is_dataclass(value) and not isinstance(value, type):
            # A penetration gate or a load state.
            out[f.name] = asdict(value)
        elif f.name == "wrinkles" and value is not None:
            out[f.name] = [asdict(spec) for spec in value]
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


def _report_field(report: Any, name: str) -> Any:
    """A failure report's field, from the dataclass or a plain mapping."""
    if report is None:
        return None
    if isinstance(report, Mapping):
        return report.get(name)
    return getattr(report, name, None)


def failure_report_plain(report: Any) -> dict | None:
    """A failure report's per-ply content as plain, JSON-safe values.

    For callers that cache or serialise a report without the dataclass
    (the web app).  Lists replace arrays, and an infinite reserve factor
    (an unloaded ply) becomes ``None``, because JSON has no infinity.
    :func:`ply_failure_summary` and :func:`per_ply_rows` accept the result
    wherever they accept a report.

    Returns
    -------
    dict or None
        ``ply_failure_indices``, ``ply_reserve_factors``,
        ``ply_failure_modes``, ``critical_criterion``, ``critical_mode``,
        ``critical_ply`` and ``load_factor`` (of the critical criterion's
        first ply failure).  ``None`` for no report.
    """
    if report is None:
        return None

    def finite_or_none(value: Any) -> float | None:
        return float(value) if value is not None and np.isfinite(value) else None

    criterion = _report_field(report, "critical_criterion") or None
    fpf = (_report_field(report, "fpf") or {}).get(criterion, {})
    ply = _report_field(report, "critical_ply")
    return {
        "ply_failure_indices": {
            name: [float(v) for v in np.asarray(arr, dtype=float).ravel()]
            for name, arr in (
                _report_field(report, "ply_failure_indices") or {}
            ).items()
        },
        "ply_reserve_factors": {
            name: [
                finite_or_none(v)
                for v in np.asarray(arr, dtype=float).ravel()
            ]
            for name, arr in (
                _report_field(report, "ply_reserve_factors") or {}
            ).items()
        },
        "ply_failure_modes": {
            name: [str(m) for m in modes]
            for name, modes in (
                _report_field(report, "ply_failure_modes") or {}
            ).items()
        },
        "critical_criterion": criterion,
        "critical_mode": _report_field(report, "critical_mode") or None,
        "critical_ply": int(ply) if criterion and ply is not None else None,
        "load_factor": finite_or_none(fpf.get("load_factor")),
    }


def ply_failure_summary(report: Any, ply: int) -> dict:
    """One ply's worst case in a failure report.

    Parameters
    ----------
    report : LaminateFailureReport, mapping or None
        A report, or a plain mapping with the same field names (the app
        caches its results that way).
    ply : int
        Ply index.

    Returns
    -------
    dict
        ``max_FI`` (largest failure index across the criteria),
        ``min_RF`` (smallest reserve factor, see
        :func:`ply_min_reserve_factor`), ``critical_criterion`` (the
        criterion with the largest index) and ``critical_mode`` (its
        failure mode).  All ``None`` when the report has nothing for the
        ply.  ``min_RF`` is not ``1 / max_FI`` unless the governing index
        is linear in the load.
    """
    row: dict = {
        "max_FI": None,
        "min_RF": None,
        "critical_mode": None,
        "critical_criterion": None,
    }
    per_ply_fi = {
        name: np.asarray(arr, dtype=np.float64).ravel()
        for name, arr in (
            _report_field(report, "ply_failure_indices") or {}
        ).items()
    }
    if not per_ply_fi:
        return row
    crit_best = None
    fi_best = -np.inf
    for name, fi_arr in per_ply_fi.items():
        if ply < fi_arr.size and fi_arr[ply] > fi_best:
            fi_best = float(fi_arr[ply])
            crit_best = name
    if crit_best is None or not np.isfinite(fi_best):
        return row

    row["max_FI"] = fi_best
    row["min_RF"] = ply_min_reserve_factor(
        ply, per_ply_fi, _report_field(report, "ply_reserve_factors") or {},
    )
    row["critical_criterion"] = crit_best

    modes = (_report_field(report, "ply_failure_modes") or {}).get(crit_best)
    if modes is not None and ply < len(modes):
        row["critical_mode"] = str(modes[ply]) or None
        return row
    # A report without per-ply modes records the mode only for its
    # first-ply-failure and highest-index plies, and for its critical ply.
    for block in ("fpf", "max_index"):
        entry = (_report_field(report, block) or {}).get(crit_best, {})
        if entry.get("ply") == ply:
            row["critical_mode"] = entry.get("mode") or None
            return row
    if (
        _report_field(report, "critical_criterion") == crit_best
        and _report_field(report, "critical_ply") == ply
    ):
        row["critical_mode"] = _report_field(report, "critical_mode") or None
    return row


#: Per-ply keys describing the wrinkled laminate and its flat baseline,
#: both from the FE stress field.
_FE_PLY_KEYS = (
    "fe_max_FI",
    "fe_min_RF",
    "fe_critical_mode",
    "fe_critical_criterion",
    "fe_pristine_max_FI",
    "fe_pristine_min_RF",
)


def per_ply_rows(
    angles: Sequence[float],
    clt_report: Any = None,
    fe_report: Any = None,
    fe_pristine_report: Any = None,
) -> list[dict]:
    """Build the per-ply summary table from the failure reports.

    One row per ply:

    - ``index``, ``angle_deg``.
    - ``max_FI``, ``min_RF``, ``critical_mode``, ``critical_criterion``:
      the **flat (pristine) laminate** at the applied load, by classical
      lamination theory (*clt_report*).  No wrinkle.
    - ``fe_max_FI``, ``fe_min_RF``, ``fe_critical_mode``,
      ``fe_critical_criterion``: the **wrinkled laminate**, from the FE
      stress field (*fe_report*).  The index is the largest element mean
      in the ply.
    - ``fe_pristine_max_FI``, ``fe_pristine_min_RF``: the flat FE baseline
      (*fe_pristine_report*), to compare the wrinkled values with like for
      like.

    A reserve factor is the factor on the applied load at which the ply
    first fails.  A value is ``None`` (JSON ``null``) when its report is
    missing, so the shape is stable: on an analytical-only run only
    ``index`` and ``angle_deg`` are populated.
    """
    rows: list[dict] = []
    for k, angle in enumerate(angles):
        row: dict = {"index": int(k), "angle_deg": _f(angle)}
        row.update(ply_failure_summary(clt_report, k))
        wrinkled = ply_failure_summary(fe_report, k)
        pristine = ply_failure_summary(fe_pristine_report, k)
        row["fe_max_FI"] = wrinkled["max_FI"]
        row["fe_min_RF"] = wrinkled["min_RF"]
        row["fe_critical_mode"] = wrinkled["critical_mode"]
        row["fe_critical_criterion"] = wrinkled["critical_criterion"]
        row["fe_pristine_max_FI"] = pristine["max_FI"]
        row["fe_pristine_min_RF"] = pristine["min_RF"]
        rows.append(row)
    return rows


def _per_ply_rows(results: AnalysisResults) -> list[dict]:
    """:func:`per_ply_rows` for an :class:`AnalysisResults`."""
    return per_ply_rows(
        list(results.config.angles or []),
        results.failure_report,
        results.fe_failure_report,
        results.fe_failure_report_pristine,
    )


def per_ply_csv_text(rows: Sequence[Mapping[str, Any]]) -> str:
    """The per-ply table as CSV text, in :data:`_CSV_COLUMNS` order."""
    def cell(value: Any) -> Any:
        if value is None:
            return ""
        if isinstance(value, float):
            return f"{value:.10g}"
        return value

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=_CSV_COLUMNS)
    writer.writeheader()
    for r in rows:
        out = {"ply_index": r["index"], "angle_deg": r["angle_deg"]}
        for key in _CSV_COLUMNS[2:]:
            out[key] = cell(r.get(key))
        writer.writerow(out)
    return buf.getvalue()


def _fe_first_ply_failure(results: AnalysisResults) -> dict | None:
    """First-ply failure of the wrinkled laminate and its flat FE baseline.

    ``None`` without an FE solve.  Each entry names its ``basis``.  The
    ``load_factor`` is the factor on the applied load at which the first
    ply fails; ``failure_index`` is that ply's largest element index at
    the applied load.
    """
    def block(report: Any, basis: str) -> dict | None:
        if report is None or not getattr(report, "fpf", None):
            return None
        crit = report.critical_criterion or next(iter(report.fpf))
        data = report.fpf.get(crit, {})
        factor = data.get("load_factor")
        return {
            "basis": basis,
            "criterion": crit,
            "ply_index": int(data.get("ply", report.critical_ply or 0)),
            "mode": data.get("mode") or None,
            "failure_index": _f(data.get("fi", 0.0)),
            "load_factor": (
                _f(factor) if factor is not None and np.isfinite(factor)
                else None
            ),
        }

    wrinkled = block(results.fe_failure_report, "wrinkled_laminate_fe")
    if wrinkled is None:
        return None
    return {
        "wrinkled": wrinkled,
        "pristine": block(
            results.fe_failure_report_pristine, "pristine_laminate_fe"
        ),
    }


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
            # "laminate" (unidirectional), "0-degree ply" or
            # "no 0-degree ply" (the MPa value then describes nothing).
            "analytical_strength_basis": results.analytical_strength_basis,
            "gamma_Y_eff": _f(results.gamma_Y_eff),
            # Null for a strip, for which they are not computed.
            "load_path_eccentricity_mm": (
                _f(results.load_path_eccentricity_mm)
                if results.load_path_eccentricity_mm is not None else None
            ),
            "load_path_eccentricity_ratio": (
                _f(results.load_path_eccentricity_ratio)
                if results.load_path_eccentricity_ratio is not None else None
            ),
            "bending_dominated": bool(results.bending_dominated),
            # Issue #452. ``governing_bound`` is "kink_band" or "bending"
            # in compression and null in tension; the two knockdowns are
            # null where they do not apply. Since issue #565
            # ``bending_bound_applied`` is true on every whole-thickness
            # compression wave, not only a bending-dominated one.
            "whole_thickness_wave": (
                bool(results.whole_thickness_wave)
                if results.whole_thickness_wave is not None else None
            ),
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
            "layup_out_of_scope": bool(results.layup_out_of_scope),
            "layup_scope_caveat": results.layup_scope_caveat,
        },
        # Issue #455: reporting only. The margin applies to the analytical
        # knockdown and is read from the shipped, ledger-fitted table.
        "validation_margin": _validation_margin(results),
        "first_ply_failure": _first_ply_failure(results),
        "fe_first_ply_failure": _fe_first_ply_failure(results),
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

    # The stresses, failure indices and displacements of a cohesive-zone
    # run that stopped early are those of its last converged increment.
    if results.czm_converged is not None:
        payload["cohesive_zone"] = {
            "converged": bool(results.czm_converged),
            "load_fraction": (
                _f(results.czm_load_fraction)
                if results.czm_load_fraction is not None else None
            ),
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
            # Whether the numbers above can be read as strengths: the
            # damage iteration settled, and the load peaked inside the
            # ramp.  ``null`` for a result archived before these were
            # recorded.
            "converged": results.progressive_converged,
            "reached_peak": results.progressive_reached_peak,
            "warnings": results.progressive_warnings(),
            "runs": results.progressive_status,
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
# New columns are appended, never inserted.
_CSV_COLUMNS = (
    "ply_index",
    "angle_deg",
    "max_FI",
    "min_RF",
    "critical_mode",
    "critical_criterion",
    *_FE_PLY_KEYS,
)


def export_results_csv(
    results: AnalysisResults,
    path: str | Path,
) -> None:
    """Write the per-ply summary table as a Pandas-friendly CSV.

    Columns
    -------
    ``ply_index, angle_deg, max_FI, min_RF, critical_mode,
    critical_criterion, fe_max_FI, fe_min_RF, fe_critical_mode,
    fe_critical_criterion, fe_pristine_max_FI, fe_pristine_min_RF``

    See :func:`per_ply_rows` for what each means.  In short: the first
    four result columns are the flat (pristine) laminate by lamination
    theory, the ``fe_`` columns the wrinkled laminate from the FE field,
    and the ``fe_pristine_`` columns the flat FE baseline.

    The row count equals ``len(results.config.angles)``.  A column whose
    report is missing (all result columns on an analytical-only run) is
    written as empty strings, so the table shape is preserved.

    A reserve factor (``min_RF``) is the factor on the applied load at
    which the ply first fails.  It equals ``1 / max_FI`` only when the
    governing index is linear in the load, which LaRC05 fibre kinking is
    not.  It is empty for an unloaded ply.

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
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as fh:
        fh.write(per_ply_csv_text(_per_ply_rows(results)))
