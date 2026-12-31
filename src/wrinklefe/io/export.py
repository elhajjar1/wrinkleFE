"""Export utilities for WrinkleFE results, meshes, and field data.

Provides functions to export:

- Analysis results to JSON for post-processing and archiving.
- Mesh and laminate data to Abaqus ``.inp`` format for commercial FE solvers.
- Mesh and field results to VTK legacy format for ParaView visualisation.

References
----------
Abaqus Analysis User's Manual, Dassault Systemes (node/element format).
VTK File Formats, Kitware (legacy unstructured grid format).
"""

from __future__ import annotations

import json
import platform
import warnings
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import scipy

from wrinklefe import __version__ as _wrinklefe_version
from wrinklefe.core.eccentricity import (
    BENDING_REGIME_CAVEAT,
    bending_caveat,
    bending_regime,
)
from wrinklefe.core.layup import parse_layup, to_contracted_layup
from wrinklefe.core.margins import MARGIN_DEFINITION, lookup_margin, regime_for
from wrinklefe.core.morphology import CLOSED_FORM_SHAPES
from wrinklefe.core.process import parse_process, process_scope_caveat
from wrinklefe.io._analysis_inputs import describe_inputs

if TYPE_CHECKING:
    from wrinklefe.analysis import AnalysisConfig, AnalysisResults
    from wrinklefe.core.laminate import Laminate
    from wrinklefe.core.mesh import MeshData
    from wrinklefe.solver.results import FieldResults


# ====================================================================== #
# Provenance — shared by every export path so they can't drift
# ====================================================================== #

def build_provenance(
    solver: dict | None = None, *, include_timestamp: bool = True,
) -> dict:
    """Environment/reproducibility block stamped onto exported results.

    Records the installed WrinkleFE version (never a hardcoded literal —
    issue #261) alongside the numerics stack and platform, so a results
    file can support a reproducibility claim against the validation
    ledger. Shared by :func:`export_results_json` and
    :func:`build_analysis_summary` so the two paths can never disagree.

    Parameters
    ----------
    solver : dict, optional
        Solver settings snapshot (e.g. ``{"type": "direct"}``) folded
        into the block under the ``"solver"`` key when provided.
    include_timestamp : bool, default True
        Whether to stamp ``timestamp_utc``.  Pass ``False`` from an
        export that guarantees byte-identical output for identical
        input, because a wall-clock field makes two writes of the same
        result differ.

        Dropping it costs nothing for reproducibility: what lets a
        result be reproduced is the version set below, and *when the
        file was written* is already recorded by the filesystem.  The
        legacy exporter keeps the stamp, since it makes no determinism
        guarantee; :mod:`wrinklefe.io.results` omits it, because it
        does.

    Returns
    -------
    dict
        JSON-serialisable provenance block.
    """
    prov: dict[str, Any] = {
        "wrinklefe": _wrinklefe_version,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(aliased=True, terse=True),
    }
    if include_timestamp:
        prov["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    if solver is not None:
        prov["solver"] = solver
    return prov


# ====================================================================== #
# JSON export
# ====================================================================== #

#: Shown by every entry point to the legacy JSON layout. The structured,
#: schema-versioned document (:mod:`wrinklefe.io.results`) replaces it.
LEGACY_JSON_DEPRECATION = (
    "The legacy WrinkleFE JSON layout (top-level 'wrinklefe_version'; "
    "wrinklefe.io.export.export_results_json / analysis_results_to_dict) "
    "is deprecated since 1.3 and will be removed in 2.0. Use the "
    "structured, schema-versioned export instead: "
    "wrinklefe.io.results.export_results_json / results_to_dict, or "
    "'--json-schema structured' on the command line."
)


def analysis_results_to_dict(results: AnalysisResults) -> dict:
    """Serialise an :class:`~wrinklefe.analysis.AnalysisResults` to a dict
    in the **legacy** layout.

    .. deprecated:: 1.3
        Removed in 2.0. Use :func:`wrinklefe.io.results.results_to_dict`,
        the structured, schema-versioned document. The two layouts share
        no result paths (see :mod:`wrinklefe.io`).

    Parameters
    ----------
    results : AnalysisResults
        The analysis results to serialise.

    Returns
    -------
    dict
        JSON-serialisable per-run dictionary.
    """
    warnings.warn(LEGACY_JSON_DEPRECATION, DeprecationWarning, stacklevel=2)
    return _legacy_results_dict(results)


def _legacy_results_dict(results: AnalysisResults) -> dict:
    """The legacy per-run layout, without the deprecation warning.

    Shared by the deprecated public entry points and the CLI, which keeps
    the legacy layout as its default for one release and announces the
    change itself. Large array data (FE fields) is summarised rather than
    written in full.
    """
    cfg = results.config
    # What a rod, a dent, a hump and a strip need to be run again. The
    # layout of the other morphologies stays as it was.
    shape = cfg.morphology in CLOSED_FORM_SHAPES
    data: dict = {
        # Real installed version, not a literal (issue #261). Retained
        # as a top-level key for backward compatibility; the full
        # environment lives in "provenance" below.
        "wrinklefe_version": _wrinklefe_version,
        "provenance": build_provenance(solver={"type": cfg.solver}),
        "configuration": {
            "amplitude_mm": cfg.amplitude,
            "wavelength_mm": cfg.wavelength,
            "width_mm": cfg.envelope_width,
            "morphology": cfg.morphology,
            "loading": cfg.loading,
            "material": cfg.material.name if cfg.material else None,
            "ply_thickness_mm": cfg.ply_thickness,
            "n_plies": len(cfg.angles) if cfg.angles else 0,
            "applied_strain": cfg.applied_strain,
            "solver": cfg.solver,
            # The wrinkles of a multi-wrinkle run, whose scalar geometry
            # above describes none of them; null otherwise.
            "wrinkles": (
                None if cfg.wrinkles is None
                else [asdict(spec) for spec in cfg.wrinkles]
            ),
            **(
                {
                    "wrinkled_face": cfg.wrinkled_face,
                    "strip_plies_above": cfg.strip_plies_above,
                    "decay_floor": cfg.decay_floor,
                } if shape else {}
            ),
        },
        "analytical_predictions": {
            "morphology_factor": float(results.morphology_factor),
            "max_angle_rad": float(results.max_angle_rad),
            "max_angle_deg": float(np.degrees(results.max_angle_rad)),
            "effective_angle_rad": float(results.effective_angle_rad),
            "effective_angle_deg": float(np.degrees(results.effective_angle_rad)),
            "damage_index": float(results.damage_index),
            "analytical_knockdown": float(results.analytical_knockdown),
            "analytical_modulus_knockdown": float(
                results.analytical_modulus_knockdown
            ),
            "analytical_strength_MPa": float(results.analytical_strength_MPa),
            "analytical_strength_basis": results.analytical_strength_basis,
            **({"governing_bound": results.governing_bound} if shape else {}),
        },
    }

    # Mesh summary
    if results.mesh is not None:
        data["mesh"] = {
            "n_nodes": results.mesh.n_nodes,
            "n_elements": results.mesh.n_elements,
            "n_dof": results.mesh.n_dof,
            "domain_size_mm": list(results.mesh.domain_size),
        }

    # FE field summary
    if results.field_results is not None:
        max_disp, max_disp_node = results.field_results.max_displacement()
        data["fe_results"] = {
            "max_displacement_mm": float(max_disp),
            "max_displacement_node": int(max_disp_node),
        }

    return data


def export_results_json(
    results: AnalysisResults,
    filepath: str | Path,
) -> None:
    """Export an :class:`~wrinklefe.analysis.AnalysisResults` object to JSON
    in the **legacy** layout.

    .. deprecated:: 1.3
        Removed in 2.0. Use :func:`wrinklefe.io.results.export_results_json`,
        which writes the structured, schema-versioned document. The two
        layouts share no result paths (see :mod:`wrinklefe.io`).

    Parameters
    ----------
    results : AnalysisResults
        The analysis results to export.
    filepath : str or Path
        Output JSON file path.
    """
    warnings.warn(LEGACY_JSON_DEPRECATION, DeprecationWarning, stacklevel=2)
    data = _legacy_results_dict(results)
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    filepath.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ====================================================================== #
# Abaqus .inp export
# ====================================================================== #

def export_abaqus_inp(
    mesh: MeshData,
    laminate: Laminate,
    filepath: str | Path,
) -> None:
    """Export mesh and laminate data to Abaqus ``.inp`` format.

    Writes nodes (1-based), hex8 elements grouped by ply, and boundary
    face node sets.  This provides a starting point for Abaqus analysis;
    material sections, loads, and step definitions must be added by the
    user.

    Parameters
    ----------
    mesh : MeshData
        The finite element mesh.
    laminate : Laminate
        The laminate definition (used for ply count and grouping).
    filepath : str or Path
        Output file path (should end with ``.inp``).
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    n_plies = laminate.n_plies

    with open(filepath, "w") as f:
        # Header
        f.write("*HEADING\n")
        f.write("WrinkleFE - Wrinkled composite laminate mesh\n")
        f.write(
            f"** {mesh.n_nodes} nodes, {mesh.n_elements} C3D8 elements, "
            f"{n_plies} plies\n"
        )
        f.write("**\n")

        # Nodes (1-based indexing)
        f.write("*NODE\n")
        for nid in range(mesh.n_nodes):
            x, y, z = mesh.nodes[nid]
            f.write(f"{nid + 1:8d}, {x:14.6e}, {y:14.6e}, {z:14.6e}\n")

        # Elements grouped by ply
        for ply_idx in range(n_plies):
            elem_ids = mesh.elements_in_ply(ply_idx)
            if elem_ids.size == 0:
                continue
            f.write("**\n")
            f.write(f"*ELEMENT, TYPE=C3D8, ELSET=PLY_{ply_idx}\n")
            for eid in elem_ids:
                conn = mesh.elements[eid] + 1  # Convert to 1-based
                conn_str = ", ".join(str(int(n)) for n in conn)
                f.write(f"{eid + 1:8d}, {conn_str}\n")

        # Node sets for boundary faces
        f.write("**\n")
        f.write("** BOUNDARY NODE SETS\n")
        for face in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max"):
            face_nodes = mesh.nodes_on_face(face) + 1  # 1-based
            f.write(f"*NSET, NSET={face.upper()}\n")
            for line_start in range(0, len(face_nodes), 16):
                chunk = face_nodes[line_start: line_start + 16]
                f.write(", ".join(str(int(n)) for n in chunk) + "\n")

        f.write("**\n")
        f.write("** END OF MESH DATA\n")
        f.write("** Add material sections, loads, and step definitions below.\n")


# ====================================================================== #
# VTK export
# ====================================================================== #

def export_vtk(
    mesh: MeshData,
    field_results: FieldResults | None,
    filepath: str | Path,
) -> None:
    """Export mesh and field data to VTK legacy format for ParaView.

    Writes an unstructured grid (``.vtk``) file with hex8 cells.

    Point data written:

    - ``fiber_angle`` (radians) from mesh geometry
    - ``displacement`` (3-component vector, mm) if *field_results* is provided

    Cell data written:

    - ``ply_id`` (integer)
    - ``ply_angle`` (degrees)
    - ``stress_11``, ``stress_22``, ``stress_33``, ``stress_23``,
      ``stress_13``, ``stress_12`` (MPa, true element average over the
      element's Gauss points) if *field_results* is provided.  Each value
      is the mean of the corresponding global-frame stress component over
      all Gauss points in the element, so the field is a genuine
      per-element representative value rather than a single sampled point.

    Parameters
    ----------
    mesh : MeshData
        The finite element mesh.
    field_results : FieldResults or None
        FE solution fields.  If ``None``, only mesh geometry and fiber
        angles are written.
    filepath : str or Path
        Output file path (should end with ``.vtk``).
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    n_nodes = mesh.n_nodes
    n_elem = mesh.n_elements

    with open(filepath, "w") as f:
        # VTK header
        f.write("# vtk DataFile Version 3.0\n")
        f.write("WrinkleFE - Wrinkled composite laminate\n")
        f.write("ASCII\n")
        f.write("DATASET UNSTRUCTURED_GRID\n")

        # Points
        f.write(f"POINTS {n_nodes} double\n")
        for nid in range(n_nodes):
            x, y, z = mesh.nodes[nid]
            f.write(f"{x:.8e} {y:.8e} {z:.8e}\n")

        # Cells
        total_ints = n_elem * 9  # 8 nodes + 1 count per element
        f.write(f"\nCELLS {n_elem} {total_ints}\n")
        for eid in range(n_elem):
            conn = mesh.elements[eid]
            conn_str = " ".join(str(int(n)) for n in conn)
            f.write(f"8 {conn_str}\n")

        # Cell types (12 = VTK_HEXAHEDRON)
        f.write(f"\nCELL_TYPES {n_elem}\n")
        for _ in range(n_elem):
            f.write("12\n")

        # --- Point data ---
        f.write(f"\nPOINT_DATA {n_nodes}\n")

        # Fiber angle
        f.write("SCALARS fiber_angle double 1\n")
        f.write("LOOKUP_TABLE default\n")
        for nid in range(n_nodes):
            f.write(f"{mesh.fiber_angles[nid]:.8e}\n")

        # Displacement (if available)
        if field_results is not None:
            f.write("VECTORS displacement double\n")
            for nid in range(n_nodes):
                ux, uy, uz = field_results.displacement[nid]
                f.write(f"{ux:.8e} {uy:.8e} {uz:.8e}\n")

        # --- Cell data ---
        f.write(f"\nCELL_DATA {n_elem}\n")

        # Ply ID
        f.write("SCALARS ply_id int 1\n")
        f.write("LOOKUP_TABLE default\n")
        for eid in range(n_elem):
            f.write(f"{int(mesh.ply_ids[eid])}\n")

        # Ply angle
        f.write("SCALARS ply_angle double 1\n")
        f.write("LOOKUP_TABLE default\n")
        for eid in range(n_elem):
            f.write(f"{mesh.ply_angles[eid]:.4f}\n")

        # Stress components (if available) -- true element average over the
        # element's Gauss points.  Voigt ordering of stress_global is
        # [sigma_11, sigma_22, sigma_33, tau_23, tau_13, tau_12].
        if field_results is not None and field_results.stress_global.size > 0:
            stress = field_results.stress_global  # (n_elem, n_gauss, 6)
            # Mean over Gauss-point axis -> (n_elem, 6)
            elem_avg = stress.mean(axis=1)
            component_names = (
                "stress_11",
                "stress_22",
                "stress_33",
                "stress_23",
                "stress_13",
                "stress_12",
            )
            for comp_idx, name in enumerate(component_names):
                f.write(f"SCALARS {name} double 1\n")
                f.write("LOOKUP_TABLE default\n")
                for eid in range(n_elem):
                    f.write(f"{elem_avg[eid, comp_idx]:.6e}\n")


# ====================================================================== #
# Wrinkle analysis validation summary — NCR attachment
# ====================================================================== #
#
# These helpers turn a WrinkleFE analysis of an out-of-plane fibre wrinkle
# into a concise engineering validation summary that an engineer can
# attach to a Nonconformance Report (NCR).  It deliberately carries no
# QMS/admin fields (NCR number, part/serial, work order, MRB sign-off):
# that paperwork lives on the NCR itself.  This artefact is the technical
# validation only.
#
# Scope/authority note: the recommendation produced here is *decision
# support only*.  It does not constitute a final disposition.  Severity
# thresholds below are generic engineering guidance and MUST be superseded
# by the program-specific allowables, drawing requirements, and process
# specifications that the Material Review Board (MRB) applies.  The
# qualified MRB reviews, may modify, and approves the final disposition.

# Residual-strength fraction (= analytical knockdown) and damage-index
# severity bands.  The worst (lowest) tier from either metric governs.
_SEVERITY_BANDS = (
    # (label, min_knockdown, max_damage_index, recommended_path, approvals)
    (
        "Negligible",
        0.97,
        0.05,
        "Candidate for USE-AS-IS, contingent on confirming residual "
        "strength ≥ design allowable for the affected location.",
        ("Originating/Design Engineering",),
    ),
    (
        "Minor",
        0.90,
        0.20,
        "USE-AS-IS with documented stress justification, or a cosmetic "
        "blend/local rework if the wrinkle is surface-accessible.",
        ("Design Engineering", "Quality"),
    ),
    (
        "Moderate",
        0.75,
        0.40,
        "Engineering disposition required: REPAIR per an approved scheme, "
        "or USE-AS-IS only if a positive margin of safety is demonstrated "
        "by substantiating analysis or test.",
        ("Design Engineering", "Stress", "Quality"),
    ),
    (
        "Major",
        0.50,
        0.65,
        "REPAIR or REWORK per a qualified procedure with full MRB "
        "substantiation. Customer/DER concurrence is likely required.",
        ("Design Engineering", "Stress", "Quality", "Customer/DER"),
    ),
    (
        "Severe",
        0.0,
        1.01,
        "REJECT — SCRAP, or major REPAIR only under an engineering-"
        "approved, fully substantiated scheme. Mandatory customer/DER "
        "review.",
        ("Design Engineering", "Stress", "Quality", "Customer/DER",
         "Program Management"),
    ),
)


def recommend_disposition(
    knockdown: float,
    damage_index: float,
    *,
    loading: str | None = None,
) -> dict:
    """Classify wrinkle severity and recommend a (non-binding) MRB path.

    The recommendation is decision support for a Material Review Board.
    It is **not** a final disposition: the MRB reviews, may modify, and
    approves the outcome against program-specific allowables.

    Parameters
    ----------
    knockdown : float
        Residual strength fraction of the wrinkled laminate (0–1,
        where 1.0 = no strength loss).
    damage_index : float
        WrinkleFE damage index D (0 = pristine, 1 = full loss of
        load-carrying capacity).
    loading : str, optional
        ``'compression'`` or ``'tension'``.  Used only to annotate the
        rationale: compression is the more severe of the two in-plane
        loads covered (see :data:`LOAD_CASE_SCOPE` for what is not).

    Returns
    -------
    dict
        Keys: ``severity``, ``recommended_path``, ``required_approvals``,
        ``rationale``, ``governed_by``, and ``is_final`` (always
        ``False``).
    """
    kd = float(knockdown)
    di = float(damage_index)

    # Pick the worst (latest) band each metric falls into, then take the
    # more conservative of the two.
    by_knockdown = len(_SEVERITY_BANDS) - 1
    for idx, (_, min_kd, _, _, _) in enumerate(_SEVERITY_BANDS):
        if kd >= min_kd:
            by_knockdown = idx
            break

    by_damage = 0
    for idx, (_, _, max_di, _, _) in enumerate(_SEVERITY_BANDS):
        if di < max_di:
            by_damage = idx
            break
    else:
        by_damage = len(_SEVERITY_BANDS) - 1

    band_idx = max(by_knockdown, by_damage)
    label, _, _, path, approvals = _SEVERITY_BANDS[band_idx]

    if by_knockdown >= by_damage:
        governed_by = "residual strength (analytical knockdown)"
    else:
        governed_by = "damage index D"

    strength_loss_pct = max(0.0, (1.0 - kd) * 100.0)
    rationale = (
        f"Predicted residual strength is {kd * 100.0:.1f}% of pristine "
        f"(≈{strength_loss_pct:.1f}% strength loss); damage index "
        f"D = {di:.3f}. Severity is governed by {governed_by}."
    )
    if loading:
        lo = str(loading).lower()
        if "compress" in lo:
            rationale += (
                " Loading is compression-dominated: of the in-plane loads "
                "this tool covers, compression is the most severe for "
                "fibre wrinkles (kink-band / micro-buckling driven), so "
                "treat the recommendation conservatively."
            )
        elif "tens" in lo:
            rationale += (
                " Loading is tension-dominated: wrinkles are generally "
                "more tolerant in tension, but verify the governing "
                "failure mode against the drawing requirement."
            )

    return {
        "severity": label,
        "recommended_path": path,
        "required_approvals": list(approvals),
        "rationale": rationale,
        "governed_by": governed_by,
        "is_final": False,
    }


#: Which load cases a strength number speaks for. Every summary carries it
#: with the disposition, because the order of severity is not the same for
#: every load: the evidence is in docs/interpreting_results.md ("Load cases
#: that are not assessed"). Plain text, no Markdown, so JSON consumers and
#: the PDF get the same words.
LOAD_CASE_SCOPE = (
    "This assessment covers fibre waviness under in-plane compression or "
    "tension. Interlaminar (short-beam) shear, bending loads and porosity "
    "are not assessed. A wrinkle that is mild in compression can be severe "
    "in interlaminar shear, and a passing short-beam shear test does not "
    "clear a wrinkle."
)

#: The same scope for an acceptance limit, quoted by the summary and the app.
CRITICAL_LIMIT_SCOPE = (
    "This limit is for the analysed load only: it says nothing about "
    "interlaminar shear, bending loads or porosity."
)

# Disclaimer carried on the acceptance-limit block (issue #280). Its MRB
# language is composed from the two sentences this module already uses --
# the disposition note's opening and the closing clause of
# ``criteria_cited`` -- rather than new legal wording of its own.
_CRITICAL_LIMIT_NOTE = (
    "Decision support only. This limit is advisory and is superseded by "
    "the program-specific allowables, drawing requirements, and process "
    "specifications applied by the MRB. " + CRITICAL_LIMIT_SCOPE
)

_CRITICAL_LIMIT_BASIS = (
    "Largest value still satisfying the target under a real forward "
    "evaluation: the root-find is backed off to the safe side and "
    "re-verified, so this is not an interpolation of the scan curve."
)



# How far the FE *strength* outputs can be trusted. Defined once and quoted
# verbatim by the NCR summary and the Streamlit app, so the warning a
# reviewer reads on an NCR attachment is the warning an engineer saw in the
# app. The figures behind it are in docs/interpreting_results.md
# ("How far to trust each number") and docs/internal/VALIDATION.md.
#
# Said in full, because where the FE is accurate and where it is not depends
# on the laminate and the loading. Plain text, no Markdown, so JSON
# consumers and the PDF get the same words. tests/test_fe_strength_caveat.py
# re-derives every number quoted here and fails if one stops being true.
FE_STRENGTH_CAVEAT = (
    "FE strength retention is indicative, not an allowable, and should not "
    "be used to override the analytical knockdown. On multidirectional "
    "laminates in compression it came within about 16% of measured strength "
    "on three studies (8 coupons, over-predicting by at most about 15%), "
    "but on a fourth it over-predicted retained strength by up to about 54%: "
    "that study's surface dents and humps have no mesh of their own and were "
    "run as pairs of embedded wrinkles. On "
    "unidirectional laminates in compression it was conservative on all 16 "
    "coupons of four studies, by up to about 66%; on the nine glass/epoxy "
    "coupons of a fifth, scored against a supplier's pristine strength, it "
    "ran from about 29% below the measurement to 12% above it, "
    "over-predicting on 5. It responds to a wrinkle's angle but not its "
    "size, so it cannot tell a severe wrinkle from a mild one at the same "
    "angle. In tension it is a first-ply "
    "(damage-onset) estimate: against the measured damage onset of one "
    "study's coupons it was unsafe on 10 of 12, by up to about 224%, and up "
    "to about 32% low on the others. For an embedded wrinkle under flat "
    "surfaces no FE strength path is offered at all: the two size-aware "
    "candidates, the progressive-damage peak load and the load at "
    "cohesive-zone delamination onset, were scored on the same cases and "
    "were unsafe by up to about 74% and 139% on two multidirectional "
    "compression studies, about 23% and 74% on a wet lay-up unidirectional "
    "carbon laminate, and about 536% and 83% against the measured tension "
    "damage onset; on the UD glass series the peak load ran from about "
    "29% below the measurement to 10% above it and the delamination-onset "
    "load was above it on all nine coupons, by up to about 73%, neither "
    "responding to the wrinkle's depth. Use the analytical knockdown there."
)

#: Shown with the results of a cohesive-zone run in the app.
#: tests/test_research_outputs.py re-derives its numbers from the ledger.
COHESIVE_ZONE_CAVEAT = (
    "The load at delamination onset is a research output, not an allowable. "
    "Against measured compressive strength it was unsafe on all seven "
    "multidirectional coupons of two studies, by up to 139%, and against "
    "measured tension damage onset on 4 of 12 coupons, by up to 83%."
)

PROGRESSIVE_DAMAGE_CAVEAT = (
    "Progressive-damage strength is a research output, not an allowable. "
    "Against measured compressive strength it over-predicted all seven "
    "multidirectional coupons of two studies, by 7% to 74%; on the nine "
    "unidirectional glass/epoxy coupons of a third it ran from 29% below the "
    "measurement to 10% above it. In tension it often finds no peak at all "
    "and is then the stress at the end of the load ramp."
)


def build_analysis_summary(
    *,
    defect: dict,
    engineering: dict,
    reference: str | None = None,
    prepared_by: str | None = None,
    notes: str | None = None,
    tool_version: str | None = None,
    critical_limit: dict | None = None,
    config: AnalysisConfig | None = None,
    warnings: Sequence[str] = (),
) -> dict:
    """Assemble a wrinkle-analysis validation summary for an NCR.

    Produces the *technical validation only* — the wrinkle geometry, the
    affected laminate, the WrinkleFE engineering analysis, the cited
    criteria, and a *recommended* (non-binding) disposition path. It
    carries no QMS/admin fields (NCR number, part/serial, work order, MRB
    sign-off): that paperwork lives on the NCR this is attached to.

    Parameters
    ----------
    defect : dict
        As-analyzed wrinkle + laminate.  Recognised keys:
        ``amplitude_mm``, ``wavelength_mm``, ``width_mm``, ``morphology``,
        ``loading``, ``ply_thickness_mm``, ``n_plies``, ``layup``,
        ``material_name``, ``manufacturing_process`` (issue #445; a
        process outside the validated scope carries
        :func:`~wrinklefe.core.process.process_scope_caveat`).
    engineering : dict
        WrinkleFE results.  Recognised keys: ``analytical_knockdown``,
        ``analytical_strength_MPa``, ``damage_index``, ``max_angle_deg``,
        ``effective_angle_deg``, ``morphology_factor``,
        ``load_path_eccentricity_ratio`` and ``bending_dominated`` (issue
        #439), ``bending_bound_applied``, ``governing_bound``,
        ``bending_knockdown`` and ``kink_band_knockdown`` (issue #452; a
        flagged result carries
        :func:`~wrinklefe.core.eccentricity.bending_caveat`: the bound's
        caveat when it was applied, :data:`BENDING_REGIME_CAVEAT` when it
        was not),
        ``gate_scope_caveat`` (issue #445; the analysis's warning for a
        penetration-gate preset used outside its fit),
        ``analytical_path`` (issue #455; the model that produced
        ``analytical_knockdown``: ``'kink_band'``, ``'two_mechanism'``
        or ``'penetration_gate'``, see
        :func:`wrinklefe.core.margins.analytical_path`; inferred from the
        loading when absent, which is wrong only for a gate run), an
        optional ``fe`` sub-dict (``modulus_retention``,
        ``modulus_retention_global``, ``retention_factors``,
        ``retention_degenerate`` (criteria whose retention is undefined
        rather than low -- see ``AnalysisResults.retention_degenerate``),
        ``critical_criterion``, ``critical_mode``, ``critical_ply``), and
        an optional ``progressive`` sub-dict (``knockdown``,
        ``strength_MPa``, ``pristine_strength_MPa``, and optionally
        ``converged``, ``reached_peak`` and ``warnings``, which are
        printed beside the numbers) present only when a
        progressive-damage run was performed.
    reference : str, optional
        Free-text label tying this attachment to its NCR (e.g. the NCR
        number or part reference).  Optional by design.
    prepared_by : str, optional
        Who ran the analysis.
    notes : str, optional
        Free-text engineering notes.
    tool_version : str, optional
        WrinkleFE version string, recorded for traceability. Defaults to
        the real installed version (``wrinklefe.__version__``); pass an
        explicit value only to override it (e.g. in tests).
    critical_limit : dict, optional
        Acceptance limit from an inverse goal-seek
        (:func:`wrinklefe.goalseek.find_critical_value`, issue #280) —
        the largest defect size that still meets the target.  Recognised
        keys: ``parameter``, ``parameter_units``, ``direction``,
        ``objective``, ``target``, ``target_units``, ``critical_value``,
        ``achieved_knockdown``, ``achieved_strength_MPa``, ``method``
        (``'analytical'`` | ``'fe'``), ``n_evaluations``, ``rtol``.
        Omitted entirely when ``None`` (the default), so a summary only
        carries a limit when one was actually computed **for this
        configuration** — a limit derived for different inputs must never
        ride along on an NCR attachment.  ``critical_value`` must be the
        engine's conservative, forward-verified value, never the raw
        ``brentq`` root.
    config : AnalysisConfig, optional
        The configuration that was run.  The summary then lists every
        setting in use that is not at its default, the load and the mesh of
        a finite-element run, and carries the whole configuration in its
        JSON form.  Leave it out only when there is none: without it two
        different analyses can carry the same inputs section (issue #600).
    warnings : sequence of str, optional
        What a reader has to know before using the numbers, printed above
        them.  Pass
        :meth:`AnalysisResults.validity_warnings()
        <wrinklefe.analysis.AnalysisResults.validity_warnings>`.

    Returns
    -------
    dict
        The structured validation summary.  JSON-serialisable.
    """

    def _clean(val: str | None, default: str) -> str:
        if val is None or (isinstance(val, str) and not val.strip()):
            return default
        return str(val).strip()

    date = datetime.now(timezone.utc).date().isoformat()

    kd = float(engineering.get("analytical_knockdown", 1.0))
    di = float(engineering.get("damage_index", 0.0))
    loading = defect.get("loading")
    # Issue #445. Absent means "unspecified", the behaviour from before
    # the input existed.
    process = parse_process(
        defect.get("manufacturing_process") or "unspecified"
    )
    process_caveat = process_scope_caveat(process)
    gate_caveat = engineering.get("gate_scope_caveat") or None

    disposition = recommend_disposition(kd, di, loading=loading)
    # Issue #455: reporting only; the disposition above does not read it.
    margin_block = _summary_validation_margin(defect, engineering, kd)

    fe = engineering.get("fe") or None
    fe_block: dict | None = None
    criteria = [
        "WrinkleFE closed-form knockdown model (effective fibre-"
        "misalignment / morphology-factor formulation) — analytical "
        "residual strength and damage index.",
    ]
    if engineering.get("bending_bound_applied"):
        governing = engineering.get("governing_bound")
        criteria.append(
            "Eccentric-column bending bound for a wrinkle that moves the "
            "load path, (t_c/t_0) / (1 + 6 e/t_c); the analytical knockdown "
            "is the "
            "lower of it and the kink-band knockdown (issues #452, #565)"
            + (f" — governing: {governing}." if governing else ".")
        )
    if fe:
        retention = fe.get("retention_factors") or {}
        undefined = set(fe.get("retention_degenerate") or [])
        # An undefined retention is stored as 0. The smallest is taken over
        # the others, and is ``None`` when there are none.
        min_ret = min(
            (value for name, value in retention.items()
             if name not in undefined), default=None)
        fe_block = {
            "modulus_retention": fe.get("modulus_retention"),
            "modulus_retention_global": fe.get("modulus_retention_global"),
            "min_strength_retention": min_ret,
            "retention_factors": retention,
            # Present only when a criterion's pristine baseline cannot
            # fail, which makes its retention an undefined ratio rather
            # than a low one (see AnalysisResults.retention_degenerate).
            "retention_degenerate": fe.get("retention_degenerate") or [],
            "critical_criterion": fe.get("critical_criterion"),
            "critical_mode": fe.get("critical_mode"),
            "critical_ply": fe.get("critical_ply"),
            "caveat": FE_STRENGTH_CAVEAT,
        }
        crit = fe.get("critical_criterion")
        if crit:
            criteria.append(
                f"3D finite-element ply failure evaluation — governing "
                f"criterion: {crit}"
                + (f" (mode: {fe.get('critical_mode')})"
                   if fe.get("critical_mode") else "")
                + "."
            )

    prog = engineering.get("progressive") or None
    progressive_block: dict | None = None
    if prog:
        progressive_block = {
            "knockdown": prog.get("knockdown"),
            "strength_MPa": prog.get("strength_MPa"),
            "pristine_strength_MPa": prog.get("pristine_strength_MPa"),
            # A run that did not converge, or whose ramp ended before the
            # load peaked, says so beside its numbers.
            "converged": prog.get("converged"),
            "reached_peak": prog.get("reached_peak"),
            "warnings": list(prog.get("warnings") or []),
            "caveat": PROGRESSIVE_DAMAGE_CAVEAT,
        }
        criteria.append(
            "Progressive-damage (ply-discount) finite-element strength, a "
            "research output — peak carried nominal stress, wrinkled vs "
            "pristine coupon."
        )

    critical_block: dict | None = None
    if critical_limit:
        critical_block = {
            "parameter": critical_limit.get("parameter"),
            "parameter_units": critical_limit.get("parameter_units"),
            "direction": critical_limit.get("direction"),
            "objective": critical_limit.get("objective"),
            "target": critical_limit.get("target"),
            "target_units": critical_limit.get("target_units"),
            "critical_value": critical_limit.get("critical_value"),
            "achieved_knockdown": critical_limit.get("achieved_knockdown"),
            "achieved_strength_MPa": critical_limit.get(
                "achieved_strength_MPa"
            ),
            "method": critical_limit.get("method"),
            "n_evaluations": critical_limit.get("n_evaluations"),
            "rtol": critical_limit.get("rtol"),
            "basis": _CRITICAL_LIMIT_BASIS,
            "note": _CRITICAL_LIMIT_NOTE,
        }
        _limit_units = critical_block["parameter_units"]
        _target_units = critical_block["target_units"]
        criteria.append(
            "Inverse goal-seek acceptance limit — bracketed root-find on "
            f"{_fmt(critical_block['objective'])} against "
            f"{_fmt(critical_block['parameter'])}, target "
            f"{_fmt(critical_block['target'])}"
            + (f" {_target_units}" if _target_units else "")
            + f", answer backed off to the safe side and verified by a "
            f"forward evaluation ({_fmt(critical_block['method'])} path, "
            f"{_fmt(critical_block['n_evaluations'])} evaluations, rtol "
            f"{_fmt(critical_block['rtol'])})"
            + (f"; limit in {_limit_units}." if _limit_units else ".")
        )

    if margin_block and margin_block["status"] == "fitted":
        criteria.append(
            "Regime-conditional validation margin — "
            f"{1.0 - float(margin_block['coverage']):.0%} quantile of "
            "measured / predicted knockdown over the validation cases in "
            f"the same regime (n = {margin_block['n']}), from a "
            "two-component Gaussian-mixture (fat-tail) fit, after Elhajjar "
            "(2025), Scientific Reports 15:25977."
        )

    criteria.append(
        "Generic severity banding in this summary is advisory only and is "
        "superseded by the program-specific allowables, drawing "
        "requirements, and process specifications applied by the MRB."
    )

    summary = {
        "report_type": "Wrinkle Analysis Validation Summary",
        "intended_use": (
            "Engineering validation attachment to a Nonconformance "
            "Report (NCR). Not a standalone NCR."
        ),
        "tool": "WrinkleFE",
        "header": {
            "date": date,
            "reference": _clean(reference, "(not specified)"),
            "prepared_by": _clean(prepared_by, "(not specified)"),
            # Default to the real installed version; the parameter is
            # kept as an explicit override (e.g. for tests) — issue #261.
            "tool_version": _clean(tool_version, _wrinklefe_version),
        },
        "provenance": build_provenance(),
        "wrinkle_geometry": {
            "amplitude_mm": defect.get("amplitude_mm"),
            "wavelength_mm": defect.get("wavelength_mm"),
            "envelope_half_width_mm": defect.get("width_mm"),
            "morphology": defect.get("morphology"),
            "loading_condition": loading,
        },
        "laminate": {
            "material": defect.get("material_name"),
            "ply_thickness_mm": defect.get("ply_thickness_mm"),
            "n_plies": defect.get("n_plies"),
            "layup_deg": defect.get("layup"),
            "layup_contracted": _contracted_or_none(defect.get("layup")),
            "manufacturing_process": process.value,
        },
        # ``None`` when no configuration was supplied (issue #600).
        "analysis_inputs": (
            describe_inputs(config, finite_elements=fe_block is not None)
            if config is not None else None
        ),
        "engineering_analysis": {
            "warnings": [str(text) for text in warnings],
            "analytical_knockdown": kd,
            "residual_strength_pct": round(kd * 100.0, 2),
            "predicted_strength_MPa": engineering.get(
                "analytical_strength_MPa"
            ),
            "predicted_strength_basis": _strength_basis(defect.get("layup")),
            "damage_index_D": di,
            "max_fibre_misalignment_deg": engineering.get("max_angle_deg"),
            "effective_fibre_angle_deg": engineering.get(
                "effective_angle_deg"
            ),
            "morphology_factor": engineering.get("morphology_factor"),
            # Issue #439. ``None`` when the caller did not supply them.
            "load_path_eccentricity_ratio": engineering.get(
                "load_path_eccentricity_ratio"
            ),
            "bending_dominated": bool(engineering.get("bending_dominated")),
            "bending_regime_caveat": bending_caveat(
                bool(engineering.get("bending_dominated")),
                bool(engineering.get("bending_bound_applied")),
                engineering.get("governing_bound"),
            ),
            # Issue #452: which compression bound set the knockdown.
            # ``None`` when the caller did not supply them (or tension).
            "bending_bound_applied": bool(
                engineering.get("bending_bound_applied")
            ),
            "governing_bound": engineering.get("governing_bound"),
            "bending_knockdown": engineering.get("bending_knockdown"),
            "kink_band_knockdown": engineering.get("kink_band_knockdown"),
            # Issue #445: reporting only.
            "process_out_of_scope": process_caveat is not None,
            "process_scope_caveat": process_caveat,
            "gate_out_of_scope": gate_caveat is not None,
            "gate_scope_caveat": gate_caveat,
            # Issue #455: the margin on analytical_knockdown and its
            # regime. ``None`` only when no layup was supplied.
            "validation_margin": margin_block,
            "finite_element": fe_block,
            "progressive_damage": progressive_block,
        },
        # Acceptance limit from an inverse goal-seek (issue #280). Always
        # present as a key, ``None`` unless a limit was computed for THIS
        # configuration — same convention as ``finite_element``.
        "critical_limit": critical_block,
        "criteria_cited": criteria,
        "load_case_scope": LOAD_CASE_SCOPE,
        "disposition_recommendation": {
            "severity": disposition["severity"],
            "recommended_path": disposition["recommended_path"],
            "rationale": disposition["rationale"],
            "required_approvals": disposition["required_approvals"],
            "is_final_disposition": False,
            "note": (
                "Decision support only. The Material Review Board reviews, "
                "may modify, and approves the final disposition against "
                "the controlling drawing and program allowables."
            ),
        },
        "notes": _clean(notes, "(none)"),
        "disclaimer": (
            "This validation summary was prepared with WrinkleFE "
            "decision-support tooling and is intended as an attachment to "
            "a Nonconformance Report. The analysis and recommendation are "
            "advisory and do not constitute a final material disposition. "
            "A qualified Material Review Board must review, may modify, "
            "and formally approve the disposition."
        ),
    }
    return summary


def _summary_validation_margin(
    defect: dict, engineering: dict, kd: float,
) -> dict | None:
    """The validation margin on the analytical knockdown (issue #455).

    ``None`` when no usable layup was supplied: the laminate regime, and
    so the margin, is then unknown.
    """
    angles = defect.get("layup")
    if isinstance(angles, str):
        try:
            angles = parse_layup(angles)
        except ValueError:
            return None
    if not angles:
        return None
    loading = defect.get("loading") or "compression"
    path = engineering.get("analytical_path") or (
        "two_mechanism" if str(loading).lower().strip() == "tension"
        else "kink_band"
    )
    regime = regime_for(
        path, loading, [float(a) for a in angles],
        bending_regime(
            bool(engineering.get("bending_dominated")),
            engineering.get("governing_bound"),
        ),
    )
    block: dict = {"applies_to": "analytical_knockdown"}
    block.update(lookup_margin(regime).to_dict(knockdown=kd))
    return block


def _margin_lines(block: dict | None) -> list[str]:
    """Markdown lines for the validation-margin block (issue #455)."""
    if block is None:
        return ["- Validation margin: not determined (no layup supplied)"]
    regime = block["regime"]["label"]
    n = block["n"]
    if block["status"] == "fitted":
        factor = float(block["margin_factor"])
        quantile = 1.0 - float(block["coverage"])
        if factor >= 1.0:
            head = (
                f"- Validation margin: **{factor:.2f}** (no reduction: "
                f"the regime's fitted {quantile:.0%} quantile of measured / "
                f"predicted is {_fmt(block.get('ratio_quantile'))}, above 1)"
            )
        else:
            head = (
                f"- Validation margin: **{_fmt(factor)}** (fitted so "
                f"{block['coverage']:.0%} of the regime's {n} validation "
                f"cases are conservative)  ·  knockdown times that factor "
                f"**{_fmt(block.get('margined_knockdown'))}**, for "
                f"reference only"
            )
    else:
        head = (
            f"- Validation margin: **insufficient evidence** ({n} "
            f"validation case{'' if n == 1 else 's'} in this regime; at "
            f"least {block['min_cases']} needed)"
        )
    return [head, f"- Margin regime: {regime} (n = {n})"]


def _strength_basis(layup: Any) -> str:
    """What the summary's MPa strength is the strength of.

    ``"laminate"`` when no layup was given: nothing says otherwise.
    """
    from wrinklefe.analysis import strength_basis

    if not layup:
        return "laminate"
    if isinstance(layup, str):
        try:
            layup = parse_layup(layup)
        except ValueError:
            return "0-degree ply"  # unreadable: do not claim more
    return strength_basis([float(a) for a in layup])


def _contracted_or_none(layup: Any) -> str | None:
    """Contracted notation for an angle list, or ``None`` if unavailable."""
    if not layup:
        return None
    try:
        return to_contracted_layup(layup)
    except (ValueError, TypeError):
        return None


def _fmt(value: Any, default: str = "—") -> str:
    if value is None or value == "":
        return default
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(str(v) for v in value) + "]"
    return str(value)


class _UserLine(NamedTuple):
    """A line that ends in text somebody typed.

    The PDF keeps *text* as it is: Markdown markers in a note are the
    engineer's own characters, not formatting (issue #586).
    """

    label: str
    text: str
    end: str = ""


def render_summary_markdown(summary: dict) -> str:
    """Render a :func:`build_analysis_summary` as Markdown.

    Produces a concise validation attachment an engineer can staple to
    an NCR — geometry, laminate, analysis, criteria, and the non-binding
    recommended disposition. No QMS/admin or MRB sign-off block.

    Parameters
    ----------
    summary : dict
        A report produced by :func:`build_analysis_summary`.

    Returns
    -------
    str
        Markdown text.
    """
    return "\n".join(
        line if isinstance(line, str)
        else f"{line.label}{line.text}{line.end}"
        for line in _summary_lines(summary)
    )


def _summary_lines(summary: dict) -> list[str | _UserLine]:
    """The Markdown lines of a summary, those with typed text marked."""
    h = summary["header"]
    geo = summary["wrinkle_geometry"]
    lam = summary["laminate"]
    ea = summary["engineering_analysis"]
    dr = summary["disposition_recommendation"]

    lines: list[str | _UserLine] = []
    lines.append("# Wrinkle Analysis Validation Summary")
    lines.append("")
    lines.append(f"_{summary['intended_use']}_")
    lines.append("")
    lines.append(f"**Date:** {_fmt(h['date'])}  ")
    lines.append(_UserLine("**Reference:** ", _fmt(h["reference"]), "  "))
    lines.append(_UserLine("**Prepared by:** ", _fmt(h["prepared_by"]), "  "))
    lines.append(f"**WrinkleFE version:** {_fmt(h['tool_version'])}")
    lines.append("")
    lines.append("## 1. As-analyzed wrinkle geometry")
    lines.append("")
    lines.append(f"- Amplitude: {_fmt(geo['amplitude_mm'])} mm")
    lines.append(f"- Wavelength: {_fmt(geo['wavelength_mm'])} mm")
    lines.append(
        f"- Envelope half-width: {_fmt(geo['envelope_half_width_mm'])} mm"
    )
    lines.append(f"- Morphology: {_fmt(geo['morphology'])}")
    lines.append(f"- Loading condition: {_fmt(geo['loading_condition'])}")
    lines.append("")
    lines.append("## 2. Affected laminate")
    lines.append("")
    lines.append(_UserLine("- Material: ", _fmt(lam["material"])))
    lines.append(
        f"- Ply thickness: {_fmt(lam['ply_thickness_mm'])} mm  "
        f"·  Plies: {_fmt(lam['n_plies'])}"
    )
    contracted = lam.get("layup_contracted")
    if contracted:
        lines.append(f"- Layup: {contracted}")
        lines.append(f"- Layup (deg, expanded): {_fmt(lam['layup_deg'])}")
    else:
        lines.append(f"- Layup (deg): {_fmt(lam['layup_deg'])}")
    process_value = lam.get("manufacturing_process")
    if process_value and process_value != "unspecified":
        lines.append(
            f"- Manufacturing process: {parse_process(process_value).label}"
        )
    lines.append("")
    # Absent from a summary built before it existed.
    inputs = summary.get("analysis_inputs")
    if inputs:
        lines.append("**Analysis settings**")
        lines.append("")
        lines.extend(
            f"- {item['label']}: {item['value']}"
            for item in inputs["settings"]
        )
        lines.append(
            "- Every other setting in use: the default of WrinkleFE "
            f"{_fmt(h['tool_version'])}"
        )
        lines.append("")
    lines.append("## 3. Engineering analysis (WrinkleFE)")
    lines.append("")
    # Ahead of the numbers they qualify.
    for warning in ea.get("warnings") or []:
        title, _, text = warning.partition(": ")
        lines.append(
            f"> **{title}:** {text}" if text else f"> **Warning:** {title}")
        lines.append("")
    # Issue #445: ahead of the numbers it qualifies.
    if ea.get("process_out_of_scope"):
        lines.append(
            "> **Process outside the validated scope:** "
            f"{ea.get('process_scope_caveat')}"
        )
        lines.append("")
    lines.append(
        f"- Analytical knockdown: **{_fmt(ea['analytical_knockdown'])}** "
        f"({_fmt(ea['residual_strength_pct'])}% residual strength)"
    )
    # Issue #455. A summary built before the margin existed has no key and
    # renders no line: the margin is read from the table at build time.
    if "validation_margin" in ea:
        lines.extend(_margin_lines(ea["validation_margin"]))
    lines.append(
        f"- Predicted strength: {_fmt(ea['predicted_strength_MPa'])} MPa"
        if ea.get("predicted_strength_basis", "laminate") == "laminate"
        else "- Predicted strength: none (the layup has no 0° ply)"
        if ea["predicted_strength_basis"] == "no 0-degree ply"
        else f"- 0° ply strength: {_fmt(ea['predicted_strength_MPa'])} MPa "
        "(not the laminate's: apply the knockdown to the laminate's own "
        "pristine strength)"
    )
    lines.append(f"- Damage index D: **{_fmt(ea['damage_index_D'])}**")
    lines.append(
        f"- Max fibre misalignment: "
        f"{_fmt(ea['max_fibre_misalignment_deg'])}°"
    )
    lines.append(
        f"- Effective fibre angle: "
        f"{_fmt(ea['effective_fibre_angle_deg'])}°"
    )
    lines.append(
        f"- Morphology factor: {_fmt(ea['morphology_factor'])}"
    )
    if ea.get("load_path_eccentricity_ratio") is not None:
        lines.append(
            f"- Load-path eccentricity e/t: "
            f"{_fmt(ea['load_path_eccentricity_ratio'])}"
        )
    if ea.get("governing_bound"):
        # Issue #452.
        bound = f"- Governing bound: {_fmt(ea['governing_bound'])}"
        if ea.get("bending_knockdown") is not None:
            bound += (
                f" (kink-band {_fmt(ea.get('kink_band_knockdown'))}, "
                f"eccentric-column bending {_fmt(ea['bending_knockdown'])})"
            )
        lines.append(bound)
    if ea.get("bending_dominated"):
        lines.append("")
        # A summary from before #452 carries no caveat choice; it predates
        # the bound, so the not-applied warning is the faithful one.
        lines.append(
            "> **Bending-dominated:** "
            f"{ea.get('bending_regime_caveat') or BENDING_REGIME_CAVEAT}"
        )
    elif ea.get("bending_regime_caveat"):
        # Below the flag threshold, but the bending bound set the
        # knockdown (issue #565).
        lines.append("")
        lines.append(
            f"> **Bending bound governs:** {ea['bending_regime_caveat']}"
        )
    if ea.get("gate_out_of_scope"):
        lines.append("")
        lines.append(
            "> **Gate outside its fit:** "
            f"{ea.get('gate_scope_caveat')}"
        )
    margin = ea.get("validation_margin")
    if margin:
        lines.append("")
        lines.append(
            "> **Validation margin:** "
            f"{margin.get('definition', MARGIN_DEFINITION)}"
        )
    fe_block = ea.get("finite_element")
    if fe_block:
        lines.append("")
        lines.append("**Finite-element evaluation**")
        lines.append("")
        lines.append(
            f"- Modulus retention (local σ₁₁ proxy): "
            f"{_fmt(fe_block['modulus_retention'])}"
        )
        if fe_block.get("modulus_retention_global") is not None:
            lines.append(
                f"- Modulus retention (global coupon E_x/E_x0): "
                f"{_fmt(fe_block['modulus_retention_global'])}"
            )
        undefined = fe_block.get("retention_degenerate") or []
        smallest = fe_block["min_strength_retention"]
        lines.append(
            "- Min strength retention: "
            + ("undefined, not zero" if undefined and smallest is None
               else _fmt(smallest))
            + (f" (undefined for {', '.join(undefined)})"
               if undefined and smallest is not None else "")
        )
        lines.append(
            f"- Governing criterion: "
            f"{_fmt(fe_block['critical_criterion'])}"
            f" (mode: {_fmt(fe_block['critical_mode'])}, "
            f"ply: {_fmt(fe_block['critical_ply'])})"
        )
        # A summary built before the caveat existed has no key; it still
        # gets the warning, because the number it qualifies is the same.
        lines.append("")
        lines.append(
            f"> **Caveat:** {fe_block.get('caveat', FE_STRENGTH_CAVEAT)}"
        )
    # Acceptance limit (issue #280). Rendered as a sub-block of section 3
    # rather than a section of its own: it is only present when a limit was
    # computed, and a conditionally-renumbered section would make two
    # attachments of the same case cite different section numbers.
    cl_block = summary.get("critical_limit")
    if cl_block:
        p_unit = (
            f" {cl_block['parameter_units']}"
            if cl_block.get("parameter_units") else ""
        )
        t_unit = (
            f" {cl_block['target_units']}"
            if cl_block.get("target_units") else ""
        )
        extreme = (
            "Smallest" if cl_block.get("direction") == "increasing"
            else "Largest"
        )
        lines.append("")
        lines.append("**Acceptance limit (goal-seek)**")
        lines.append("")
        lines.append(
            f"- {extreme} acceptable {_fmt(cl_block['parameter'])}: "
            f"**{_fmt(cl_block['critical_value'])}**{p_unit}"
        )
        lines.append(
            f"- Criterion: {_fmt(cl_block['objective'])} ≥ "
            f"{_fmt(cl_block['target'])}{t_unit}"
        )
        achieved = f"- Achieved at that value: knockdown " \
                   f"{_fmt(cl_block['achieved_knockdown'])}"
        if cl_block.get("achieved_strength_MPa") is not None:
            achieved += (
                f"  ·  {_fmt(cl_block['achieved_strength_MPa'])} MPa"
            )
        lines.append(achieved)
        lines.append(
            f"- Method: {_fmt(cl_block['method'])} path, "
            f"{_fmt(cl_block['n_evaluations'])} forward evaluations, "
            f"rtol {_fmt(cl_block['rtol'])}"
        )
        lines.append(f"- Basis: {_fmt(cl_block['basis'])}")
        lines.append("")
        lines.append(f"> {cl_block['note']}")
    # Last in the section: a research output (its caveat says why).
    prog_block = ea.get("progressive_damage")
    if prog_block:
        lines.append("")
        lines.append(
            "**Research output, not for the disposition: "
            "Progressive-damage evaluation**"
        )
        lines.append("")
        lines.append(
            f"- Progressive knockdown: "
            f"**{_fmt(prog_block['knockdown'])}**"
        )
        lines.append(
            f"- Predicted strength: "
            f"{_fmt(prog_block['strength_MPa'])} MPa"
        )
        lines.append(
            f"- Pristine strength: "
            f"{_fmt(prog_block['pristine_strength_MPa'])} MPa"
        )
        for warning in prog_block.get("warnings") or []:
            lines.append("")
            lines.append(f"> **Warning:** {warning[:1].upper()}{warning[1:]}")
        lines.append("")
        lines.append(
            "> **Caveat:** "
            f"{prog_block.get('caveat', PROGRESSIVE_DAMAGE_CAVEAT)}"
        )
    lines.append("")
    lines.append("## 4. Criteria cited")
    lines.append("")
    for c in summary["criteria_cited"]:
        lines.append(f"- {c}")
    lines.append("")
    lines.append("## 5. Recommended disposition (NON-BINDING)")
    lines.append("")
    # Ahead of the severity it qualifies. A summary from before the key
    # existed still gets the line: its numbers cover the same loads.
    lines.append(
        "> **Load cases covered:** "
        f"{summary.get('load_case_scope') or LOAD_CASE_SCOPE}"
    )
    lines.append("")
    lines.append(f"- **Severity:** {_fmt(dr['severity'])}")
    lines.append(f"- **Recommended path:** {_fmt(dr['recommended_path'])}")
    lines.append(f"- **Rationale:** {_fmt(dr['rationale'])}")
    lines.append(
        f"- **Required approvals:** "
        f"{_fmt(dr['required_approvals'])}"
    )
    lines.append("")
    lines.append(f"> {dr['note']}")
    lines.append("")
    lines.append("## 6. Notes")
    lines.append("")
    lines.extend(
        _UserLine("", note)
        for note in _fmt(summary["notes"]).splitlines()
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(f"_{summary['disclaimer']}_")
    lines.append("")
    return lines


# A4 portrait page geometry (inches) and 1-inch margins.
_PDF_PAGE_W = 8.27
_PDF_PAGE_H = 11.69
_PDF_MARGIN = 0.9
# Per-line style: fontsize (pt), bold, italic, x-indent (in), gap-before (in).
_PDF_STYLES = {
    "title": (17.0, True, False, 0.0, 0.0),
    "h2": (12.5, True, False, 0.0, 0.22),
    "subhead": (10.0, True, False, 0.0, 0.10),
    "bullet": (9.5, False, False, 0.18, 0.0),
    "quote": (9.5, False, True, 0.22, 0.06),
    "table": (8.5, False, False, 0.10, 0.0),
    "rule": (9.5, False, False, 0.0, 0.06),
    "normal": (9.5, False, False, 0.0, 0.0),
    "disclaimer": (8.0, False, True, 0.0, 0.10),
}


def _classify_md_line(line: str | _UserLine) -> tuple[str, str]:
    """Map one Markdown line to a (style-kind, plain-text) pair."""
    if isinstance(line, _UserLine):
        if not (line.label or line.text.strip()):
            return "blank", ""
        kind = "bullet" if line.label.startswith("- ") else "normal"
        label = _strip_md_inline(line.label.removeprefix("- "))
        return kind, label + line.text
    raw = line.rstrip()
    stripped = raw.strip()
    if stripped == "":
        return "blank", ""
    if stripped.startswith("# "):
        return "title", stripped[2:].strip()
    if stripped.startswith("## "):
        return "h2", stripped[3:].strip()
    if stripped.startswith(("---", "***", "___")) and set(
        stripped
    ) <= {"-", "*", "_"}:
        return "rule", ""
    if stripped.startswith(">"):
        return "quote", _strip_md_inline(stripped[1:].strip())
    if stripped.startswith("|"):
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        non_empty = [c for c in cells if c]
        if non_empty and all(set(c) <= {"-", ":"} for c in non_empty):
            return "rule", ""
        widths = (26, 16, 16, 12)
        out = []
        for i, c in enumerate(cells):
            w = widths[i] if i < len(widths) else 14
            out.append(c.ljust(w))
        return "table", " ".join(out).rstrip()
    if stripped.startswith("- "):
        return "bullet", _strip_md_inline(stripped[2:].strip())
    if (
        stripped.startswith("_")
        and stripped.endswith("_")
        and len(stripped) > 2
    ):
        return "disclaimer", _strip_md_inline(stripped)
    if (
        stripped.startswith("**")
        and stripped.endswith("**")
        and "**" not in stripped[2:-2]
    ):
        return "subhead", _strip_md_inline(stripped)
    return "normal", _strip_md_inline(stripped)


def _strip_md_inline(text: str) -> str:
    """Drop inline Markdown emphasis markers for flat PDF text."""
    return (
        text.replace("**", "")
        .replace("`", "")
        .replace("__", "")
        .strip("_")
    )


def render_summary_pdf(summary: dict) -> bytes:
    """Render a validation summary as a paginated PDF.

    Uses Matplotlib's PDF backend (already a project dependency, headless-
    safe) so no extra packages are required. The structured Markdown form
    is laid out in a monospaced font with automatic word-wrap and
    pagination.

    Parameters
    ----------
    summary : dict
        A report produced by :func:`build_analysis_summary`.

    Returns
    -------
    bytes
        The PDF document.
    """
    import io as _io
    import textwrap

    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    lines = _summary_lines(summary)
    usable_w = _PDF_PAGE_W - 2 * _PDF_MARGIN
    usable_h = _PDF_PAGE_H - 2 * _PDF_MARGIN

    # Pre-compute wrapped, styled physical lines: (kind, text, fs, bold,
    # italic, indent_in, gap_in, line_h_in).
    items: list[tuple] = []
    for line in lines:
        kind, text = _classify_md_line(line)
        if kind == "blank":
            items.append(("blank", "", 9.5, False, False, 0.0, 0.0, 0.11))
            continue
        fs, bold, italic, indent, gap = _PDF_STYLES[kind]
        line_h = fs / 72.0 * 1.55
        if kind == "rule":
            items.append(
                ("rule", "", fs, False, False, 0.0, gap, line_h)
            )
            continue
        char_w = fs * 0.60 / 72.0  # monospace advance, inches
        max_chars = max(8, int((usable_w - indent) / char_w))
        if kind == "table":
            wrapped = [text]  # keep table rows intact (monospaced)
        else:
            wrapped = textwrap.wrap(
                text, width=max_chars, break_long_words=True
            ) or [""]
        for j, seg in enumerate(wrapped):
            items.append(
                (
                    kind,
                    seg,
                    fs,
                    bold,
                    italic,
                    indent,
                    gap if j == 0 else 0.0,
                    line_h,
                )
            )

    buf = _io.BytesIO()
    fig: Any | None = None
    cursor = 0.0  # inches consumed from the top of the usable area

    def _new_page(pdf: Any) -> Any:
        f = Figure(figsize=(_PDF_PAGE_W, _PDF_PAGE_H))
        return f

    with PdfPages(buf) as pdf:
        fig = _new_page(pdf)
        for kind, text, fs, bold, italic, indent, gap, line_h in items:
            need = gap + line_h
            if cursor + need > usable_h:
                pdf.savefig(fig)
                fig = _new_page(pdf)
                cursor = 0.0
            cursor += gap
            y = 1.0 - (_PDF_MARGIN + cursor + line_h * 0.5) / _PDF_PAGE_H
            if kind == "rule":
                xa = _PDF_MARGIN / _PDF_PAGE_W
                xb = (_PDF_PAGE_W - _PDF_MARGIN) / _PDF_PAGE_W
                fig.add_artist(
                    Line2D(
                        [xa, xb],
                        [y, y],
                        transform=fig.transFigure,
                        color="0.4",
                        linewidth=0.6,
                    )
                )
            elif text:
                x = (_PDF_MARGIN + indent) / _PDF_PAGE_W
                fig.text(
                    x,
                    y,
                    text,
                    fontsize=fs,
                    fontweight="bold" if bold else "normal",
                    fontstyle="italic" if italic else "normal",
                    family="monospace",
                    va="center",
                    ha="left",
                    # "$450 ... $1200" is money, not mathematics.
                    parse_math=False,
                )
            cursor += line_h
        pdf.savefig(fig)

    return buf.getvalue()


def export_summary(
    summary: dict,
    filepath: str | Path,
    *,
    fmt: str = "md",
) -> None:
    """Write a validation summary (from :func:`build_analysis_summary`).

    Parameters
    ----------
    summary : dict
        The structured validation summary.
    filepath : str or Path
        Output path.
    fmt : {'md', 'json', 'pdf'}
        ``'md'`` writes the rendered Markdown form (default); ``'json'``
        writes the structured report; ``'pdf'`` writes a paginated PDF.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "json":
        filepath.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    elif fmt == "md":
        filepath.write_text(
            render_summary_markdown(summary), encoding="utf-8"
        )
    elif fmt == "pdf":
        filepath.write_bytes(render_summary_pdf(summary))
    else:
        raise ValueError(
            f"Unsupported fmt {fmt!r}; use 'md', 'json', or 'pdf'."
        )
