"""Command-line interface for WrinkleFE.

Provides subcommands for running analyses, comparing morphologies,
performing parametric sweeps, and listing available materials.

Entry point registered in ``pyproject.toml`` as ``wrinklefe``.

Usage
-----
::

    wrinklefe analyze --amplitude 0.366 --morphology concave --verbose
    wrinklefe compare --amplitude 0.366 --wavelength 16.0
    wrinklefe sweep --parameter amplitude --min 0.183 --max 0.549 --steps 5
    wrinklefe converge --levels 4 --qoi max_fi
    wrinklefe stochastic --distribution amplitude:normal:0.5:0.05
    wrinklefe critical --parameter amplitude --target-knockdown 0.85
    wrinklefe materials
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import textwrap
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from wrinklefe.analysis import AnalysisConfig, AnalysisResults
    from wrinklefe.core.material import OrthotropicMaterial
    from wrinklefe.goalseek import GoalSeekEvaluation

from wrinklefe.core.eccentricity import ONE_SIDED_TROUGH_ADVICE
from wrinklefe.core.layup import parse_layup
from wrinklefe.core.morphology import (
    CLOSED_FORM_SHAPES,
    DECAY_FLOOR_MORPHOLOGIES,
    MORPHOLOGY_PHASES,
    SINGLE_WRINKLE_MODES,
)
from wrinklefe.core.process import ManufacturingProcess

# Single source of truth for the morphology names the CLI accepts. Pulled
# straight from ``core.morphology`` so the CLI can never drift from the
# engine / Streamlit app (see issue #83).
MORPHOLOGY_CHOICES = sorted(set(MORPHOLOGY_PHASES.keys()) | SINGLE_WRINKLE_MODES)

# The same with the shapes that have a closed form only, for the commands
# that can run on the closed form alone. ``converge`` needs a mesh, and
# ``compare`` runs every morphology at one --amplitude, which is the half
# height of a wave and the full height of a rod, a dent or a hump.
ALL_MORPHOLOGY_CHOICES = sorted([*MORPHOLOGY_CHOICES, *CLOSED_FORM_SHAPES])

# Transverse (through-width) envelope modes exposed on ``analyze`` (#300 /
# #375). Kept in sync with ``AnalysisConfig.transverse_mode`` validation.
TRANSVERSE_MODE_CHOICES = ("uniform", "gaussian_decay", "sinusoidal_y", "elliptical")

# Geometry/profile flags on ``sweep`` / ``compare`` that participate in the
# config-file precedence (issue #375): each is given an ``argparse.SUPPRESS``
# default so an explicit flag overrides a ``--config`` file while a flag left
# off inherits the file value. Runtime flags (analytical_only, parallel,
# outputs, verbose, and the sweep parameter/range) keep ordinary defaults and
# always drive the run.
_SWEEP_CONFIG_FLAGS = (
    "morphology", "amplitude_profile", "amplitude_profile_decay_length",
    "amplitude_profile_axis",
)
_COMPARE_CONFIG_FLAGS = (
    "amplitude", "wavelength", "width", "amplitude_profile",
    "amplitude_profile_decay_length", "amplitude_profile_axis",
)
# Geometry flags on ``critical`` (issue #280). Same SUPPRESS invariant:
# the search flags (--parameter/--target-*/--bracket/--rtol/...) are
# runtime flags and keep ordinary defaults.
_CRITICAL_CONFIG_FLAGS = (
    "amplitude", "wavelength", "width", "morphology", "loading",
    "material", "angles", "nx", "ny", "nz_per_ply", "applied_strain",
)

# Per-run JSON layouts for --output-json. "legacy" (top-level
# 'wrinklefe_version') is deprecated since 1.3 and stays the default for
# that release only; "structured" is the schema-versioned document of
# wrinklefe.io.results. The two share no result paths (see wrinklefe.io).
JSON_SCHEMA_CHOICES = ("legacy", "structured")


#: The options that name a file to write, over all subcommands.
_OUTPUT_PATH_FLAGS = (
    "output_json", "output_csv", "save_results", "save_config",
    "save_plot", "save_czm_figure",
)


def _output_path_problem(path: Path) -> str | None:
    """Why *path* cannot be written, or ``None``.

    A missing folder is no problem: the exports create it.
    """
    if os.path.isdir(path):
        return "it is a directory"
    if os.path.exists(path):
        return None if os.access(path, os.W_OK) else "it is not writable"
    folder = next((p for p in path.absolute().parents if os.path.exists(p)), None)
    if folder is None or not os.path.isdir(folder):
        return f"{folder or path.parent} is not a directory"
    return None if os.access(folder, os.W_OK) else f"{folder} is not writable"


def _check_output_paths(args: argparse.Namespace) -> None:
    """Exit with status 2, before any solve, if an output path is unusable."""
    bad = False
    for dest in _OUTPUT_PATH_FLAGS:
        value = getattr(args, dest, None)
        problem = None if value is None else _output_path_problem(Path(value))
        if problem is not None:
            print(
                f"error: cannot write --{dest.replace('_', '-')} {value!r}: "
                f"{problem}",
                file=sys.stderr,
            )
            bad = True
    if bad:
        sys.exit(2)


@contextmanager
def _exporting(flag: str, failed: list[str]) -> Iterator[None]:
    """Report a failed export and carry on, so the others are still written.

    Whatever the error, the solve behind the results may have taken hours.
    *flag* is added to *failed*, for the exit status.
    """
    try:
        yield
    except Exception as exc:
        print(f"error: could not write {flag}: {exc}", file=sys.stderr)
        failed.append(flag)


def _save_figure(fig, path: str) -> None:
    """Save a figure, creating its folder like the other exports."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def _add_json_schema_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json-schema", choices=JSON_SCHEMA_CHOICES, default="legacy",
        dest="json_schema",
        help=(
            "Layout of each run in --output-json. 'legacy' (default) is "
            "deprecated and will be removed in 2.0, when 'structured' (the "
            "schema-versioned document of wrinklefe.io.results) becomes "
            "the only layout. The two share no result paths."
        ),
    )


def _per_run_json(result: AnalysisResults, json_schema: str) -> dict:
    """One run in the requested --output-json layout."""
    if json_schema == "structured":
        from wrinklefe.io.results import results_to_dict

        return results_to_dict(result)
    from wrinklefe.io.export import _legacy_results_dict

    return _legacy_results_dict(result)


def _announce_legacy_json(json_schema: str, fe_ran: bool = False) -> None:
    """Tell a CLI user, once per write, that the legacy layout is going."""
    if json_schema == "legacy":
        print(
            "note: --output-json wrote the legacy layout, which is "
            "deprecated and will be removed in 2.0; pass --json-schema "
            "structured for the schema-versioned layout"
            + (
                ", the only one with the FE strength and modulus retentions."
                if fe_ran else "."
            ),
            file=sys.stderr,
        )


def _fe_retentions(result: AnalysisResults) -> tuple[float | None, float | None]:
    """FE strength and global modulus retention of one run.

    The strength retention is the smallest over the failure criteria.
    ``None`` stands for a value the run does not have: no FE solve, an
    undefined ratio (``retention_degenerate``), a failed modulus solve, or
    the strength retention of a cohesive-zone run, which computes none.
    """
    if result.field_results is None:
        return None, None
    undefined = result.retention_degenerate or {}
    strength = min(
        (float(value) for name, value in (result.retention_factors or {}).items()
         if not undefined.get(name)),
        default=None,
    )
    modulus = (
        None if result.modulus_retention_global_failed
        else float(result.modulus_retention_global)
    )
    return strength, modulus


#: Table headings of the two :func:`_fe_retentions` columns.
_FE_HEADINGS = f" {'FE strength':>12} {'FE modulus':>12}"


def _fe_cells(result: AnalysisResults) -> str:
    """The two :func:`_fe_retentions` values under :data:`_FE_HEADINGS`."""
    return "".join(
        f" {'n/a' if value is None else format(value, '.4f'):>12}"
        for value in _fe_retentions(result)
    )


def _print_fe_note() -> None:
    """Say what the printed :func:`_fe_retentions` values are."""
    print(textwrap.fill(
        "FE strength and FE modulus are retentions: the wrinkled laminate's "
        "first-ply load factor and modulus over the flat laminate's. The "
        "other results are closed-form. FE strength is indicative, not an "
        "allowable: see docs/interpreting_results.md.",
        width=72, initial_indent="  ", subsequent_indent="  ",
    ))


def _resolve_version() -> str:
    """Return the installed package version, or the source fallback.

    Reads :func:`importlib.metadata.version` so ``wrinklefe --version``
    always matches the installed distribution rather than a hard-coded
    string (issue #375). Falls back to the package ``__version__`` when the
    distribution metadata is unavailable (e.g. running from a source tree
    that was never installed).
    """
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as _pkg_version

    try:
        return _pkg_version("wrinklefe")
    except PackageNotFoundError:  # pragma: no cover - source-tree fallback
        from wrinklefe import __version__

        return __version__


def _print_strength_note(config: AnalysisConfig) -> None:
    """Say what a table's MPa column is, unless it is the laminate's."""
    from wrinklefe.analysis import (
        NO_ZERO_PLY_BASIS,
        NO_ZERO_PLY_CAVEAT,
        PLY_STRENGTH_NOTE,
        strength_basis,
    )

    basis = strength_basis(config.angles)
    if basis != "laminate":
        # The note says to apply the knockdown, the caveat not to use it.
        outside = basis == NO_ZERO_PLY_BASIS and config.penetration_gate is None
        print(textwrap.fill(
            NO_ZERO_PLY_CAVEAT if outside else PLY_STRENGTH_NOTE, width=72,
            initial_indent="  ", subsequent_indent="  ",
        ))


def _normalize_morphology(value: str) -> str:
    """Normalise a ``--morphology`` argument to its canonical engine name.

    The engine spells the tool-flat morphology ``tool_flat`` (underscore),
    but a hyphenated ``tool-flat`` is the natural CLI spelling (issue #371),
    so accept both.  Applied as the argparse ``type=`` callable, which runs
    *before* the ``choices`` membership check, so the canonical
    :data:`MORPHOLOGY_CHOICES` list stays authoritative and an unknown name
    still exits with code 2.
    """
    return value.replace("-", "_")


def _strain_follows_loading(base: AnalysisConfig, overrides: dict) -> dict:
    """Point an inherited strain in the direction an explicit ``--loading`` asks.

    A ``--config`` file stores ``applied_strain`` with its sign, so
    ``--loading tension`` on top of a compression file would otherwise
    inherit ``-0.01`` and contradict itself (``AnalysisConfig`` rejects
    that). When ``--loading`` is given without ``--strain`` and the file
    has no ``load_state``, keep the file's strain magnitude but give it the
    new loading's sign. An explicit ``--strain`` is left for the config's
    own sign check.
    """
    if (
        "loading" not in overrides
        or "applied_strain" in overrides
        or base.load_state is not None
    ):
        return overrides
    tension = str(overrides["loading"]).lower().strip() == "tension"
    magnitude = abs(float(base.applied_strain))
    return {**overrides, "applied_strain": magnitude if tension else -magnitude}


def _build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser with subcommands."""
    parser = argparse.ArgumentParser(
        prog="wrinklefe",
        description=(
            "WrinkleFE -- Finite element analysis of wrinkled composite laminates "
            "with advanced failure theories."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {_resolve_version()}",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ------------------------------------------------------------------ #
    # analyze
    # ------------------------------------------------------------------ #
    p_analyze = subparsers.add_parser(
        "analyze",
        help="Run a single wrinkle analysis",
        description="Run an analytical or full FE analysis for a single configuration.",
    )
    p_analyze.add_argument(
        "--amplitude", type=float, default=0.366,
        help=(
            "Wrinkle half-amplitude A in mm: peak displacement of the "
            "wrinkled mid-surface from the flat reference, so "
            "z(x) = A*cos(2*pi*x/lambda) and the peak-to-trough height "
            "is 2A. For rod, dent and hump: the full height of the bump "
            "(default: 0.366)"
        ),
    )
    p_analyze.add_argument(
        "--wavelength", type=float, default=16.0,
        help=(
            "Wrinkle wavelength lambda in mm: spatial period of the "
            "cos(2*pi*(x - x0)/lambda) carrier (crest-to-crest "
            "distance). For rod, dent and hump: twice the length of the "
            "bump; for strip: its length. Must be > 0 (default: 16.0)"
        ),
    )
    p_analyze.add_argument(
        "--width", type=float, default=12.0,
        help=(
            "Wrinkle envelope decay length w in mm about the centre x0 "
            "(Gaussian 1/e length in exp(-(x-x0)^2/w^2)). "
            "Refused for rod, dent, hump and strip, whose envelope follows "
            "from --wavelength. Must be > 0 (default: 12.0)"
        ),
    )
    p_analyze.add_argument(
        "--morphology", type=_normalize_morphology, default="stack",
        choices=ALL_MORPHOLOGY_CHOICES,
        help=(
            "Wrinkle morphology type (default: stack). "
            f"One of: {', '.join(ALL_MORPHOLOGY_CHOICES)} "
            "(``tool-flat`` is accepted as an alias for ``tool_flat``). "
            "For ``tool_flat`` the surface resin pockets auto-enable on the "
            "FE path and the amplitude is bounded by "
            "0.8 * surface_transition_plies * ply_thickness / nz_per_ply "
            "(divided by the profile's trough depth fraction when only the "
            "bottom face is pinned). "
            "rod (a wrinkle over a rod, with a resin pocket at the tool "
            "face), dent, hump and strip (plies over a strip inside the "
            "laminate; tension only) have a closed-form knockdown only, so "
            "no finite-element analysis is run for them. "
            + ONE_SIDED_TROUGH_ADVICE
        ),
    )
    p_analyze.add_argument(
        "--wrinkled-face", type=str, default="top", dest="wrinkled_face",
        choices=["top", "bottom"],
        help=(
            "rod, dent, hump and strip only: the face with the bump, or the "
            "face the plies above a strip are counted from (default: top, "
            "the last ply of the layup). It matters for an unsymmetric "
            "layup only. The other morphologies refuse 'bottom'; "
            "--surface-pocket-side names the flat face of tool_flat."
        ),
    )
    p_analyze.add_argument(
        "--strip-plies-above", type=int, default=None,
        dest="strip_plies_above", metavar="N",
        help=(
            "strip only, and required for it: number of plies between the "
            "strip and --wrinkled-face. For strips at several depths run "
            "each and take the lowest knockdown."
        ),
    )
    p_analyze.add_argument(
        "--decay-floor", type=float, default=0.0, dest="decay_floor",
        help=(
            "Fraction of the amplitude, in [0, 1], left at the outer "
            "surfaces (graded), at the far face (rod) or at --wrinkled-face "
            "(strip) (default: 0). The other morphologies do not use it and "
            "refuse a value."
        ),
    )
    p_analyze.add_argument(
        "--amplitude-profile", type=str, default="constant",
        choices=["constant", "gaussian", "linear"],
        dest="amplitude_profile",
        help=(
            "Spatially varying in-plane modulation of the wrinkle "
            "amplitude A, applied on top of the wrinkle's own "
            "longitudinal envelope (default: constant). "
            "'gaussian' multiplies A by exp(-(s/d)^2); 'linear' by "
            "max(0, 1-|s|/d); 's' is the coordinate from the wrinkle "
            "centre along --amplitude-profile-axis and 'd' is "
            "--amplitude-profile-decay-length. It shapes the FE "
            "mesh; the analytical knockdown uses the full A."
        ),
    )
    p_analyze.add_argument(
        "--amplitude-profile-decay-length", type=float, default=None,
        dest="amplitude_profile_decay_length",
        help=(
            "Length scale d in mm controlling the Gaussian sigma / "
            "linear-decay extent. Must be > 0 when set. Ignored when "
            "--amplitude-profile=constant. Defaults to the wrinkle's "
            "own envelope width."
        ),
    )
    p_analyze.add_argument(
        "--amplitude-profile-axis", type=str, default="x",
        choices=["x", "y"],
        dest="amplitude_profile_axis",
        help=(
            "In-plane axis along which the amplitude modulation runs "
            "(default: x). Use 'y' for an independent transverse "
            "tapering of A that does not stack with the existing "
            "longitudinal envelope on x."
        ),
    )
    p_analyze.add_argument(
        "--loading", type=str, default="compression",
        choices=["compression", "tension"],
        help="Loading mode (default: compression)",
    )
    p_analyze.add_argument(
        "--material", type=str, default=None,
        help="Material name from MaterialLibrary (default: IM7_8552)",
    )
    p_analyze.add_argument(
        "--angles", "--layup", type=str, default=None, dest="angles",
        help=(
            "Ply layup. Accepts an explicit comma-separated list "
            "(e.g. '0,45,-45,90') or contracted notation "
            "(e.g. '[0/45/-45/90]_3s', '[0/±45/90]s'). "
            "Default: quasi-isotropic [0/45/-45/90]_3s"
        ),
    )
    p_analyze.add_argument(
        "--interface-1", type=int, default=None, dest="interface_1",
        help=(
            "Zero-based ply interface index for the first wrinkle. "
            "Must satisfy 0 <= index < n_plies. When omitted, auto-"
            "derived from the layup (mid-thickness interior interface)."
        ),
    )
    p_analyze.add_argument(
        "--interface-2", type=int, default=None, dest="interface_2",
        help=(
            "Zero-based ply interface index for the second wrinkle. "
            "Must satisfy 0 <= index < n_plies. When omitted, auto-"
            "derived from the layup (mid-thickness interior interface)."
        ),
    )
    p_analyze.add_argument(
        "--nx", type=int, default=36,
        help="Mesh divisions in x (default: 36)",
    )
    p_analyze.add_argument(
        "--ny", type=int, default=4,
        help="Mesh divisions in y (default: 4)",
    )
    p_analyze.add_argument(
        "--strain", type=float, default=-0.01,
        help=(
            "Applied nominal strain (default: 1%% in the --loading "
            "direction, i.e. -0.01 compression / +0.01 tension; an "
            "explicit value must agree in sign with --loading)"
        ),
    )
    p_analyze.add_argument(
        "--delta-T", type=float, default=0.0, dest="delta_T",
        metavar="DEG_C",
        help=(
            "Uniform temperature change FROM the stress-free (cure) state, "
            "in deg C (default: 0.0, no thermal load). SIGN CONVENTION: "
            "delta_T = T_service - T_stress_free, so a cure cool-down is "
            "NEGATIVE — a 177 C cure taken to 22 C service is "
            "--delta-T -155. A positive value means the laminate is hotter "
            "than its stress-free state. Adds the CLT thermal resultants to "
            "the ABD solve and, on the FE path, the element thermal "
            "initial-strain load vector, so cure-induced residual stress "
            "shows up in the ply stresses, the first-ply-failure report "
            "and the FE failure indices. The retention baseline runs at "
            "the same temperature; the measured modulus does not (a "
            "residual load offset is not a stiffness change)."
        ),
    )
    p_analyze.add_argument(
        "--solver", type=str, default="direct",
        choices=["direct", "iterative"],
        help="Linear solver type (default: direct)",
    )
    p_analyze.add_argument(
        "--fe", action=argparse.BooleanOptionalAction, default=None,
        help=(
            "Force a full FE solve (--fe) or skip it (--no-fe). "
            "Default: FE on unless overridden."
        ),
    )
    p_analyze.add_argument(
        "--analytical-only", action="store_true", default=False,
        help=(
            "Run analytical predictions only, skipping the FE solve."
        ),
    )
    p_analyze.add_argument(
        "-v", "--verbose", action="store_true", default=False,
        help=(
            "Show detailed pipeline progress (sets the 'wrinklefe' "
            "logger to DEBUG with a stderr handler)"
        ),
    )
    p_analyze.add_argument(
        "--output-json", type=str, default=None,
        help="Export results to JSON file at specified path",
    )
    _add_json_schema_arg(p_analyze)
    p_analyze.add_argument(
        "--save-results", type=str, default=None, dest="save_results",
        metavar="PATH",
        help=(
            "Archive the COMPLETE result to PATH (conventionally .wfr) so it "
            "can be reloaded later without re-solving: per-Gauss-point "
            "stress/strain, failure indices and modes, and the cohesive "
            "damage/separation/traction fields, all losslessly. This is a "
            "different thing from --output-json, which writes a small report "
            "with large arrays reduced to summary statistics. Reload with "
            "wrinklefe.io.archive.load_results."
        ),
    )

    # ------------------------------------------------------------------ #
    # CZM (cohesive zone modelling) flags. Off by default; when
    # --enable-czm is absent every other czm flag is silently ignored so
    # the legacy ``analyze`` behaviour is bit-identical.
    # ------------------------------------------------------------------ #
    p_analyze.add_argument(
        "--enable-czm", action="store_true", default=False,
        dest="enable_czm",
        help=(
            "Research output, not a design value: enable cohesive zone "
            "modelling of delamination. "
            "Inserts zero-thickness cohesive interface elements at ply "
            "boundaries and switches the FE solve from the linear "
            "StaticSolver to Newton-Raphson. Run time is ~5-20x longer; "
            "produces damage field output and energy dissipation per "
            "interface."
        ),
    )
    p_analyze.add_argument(
        "--czm-GIc", type=float, default=None, dest="czm_GIc",
        help=(
            "Mode-I fracture toughness G_Ic in N/mm. Defaults to the "
            "material's GIc when omitted."
        ),
    )
    p_analyze.add_argument(
        "--czm-GIIc", type=float, default=None, dest="czm_GIIc",
        help=(
            "Mode-II fracture toughness G_IIc in N/mm. Defaults to the "
            "material's GIIc when omitted."
        ),
    )
    p_analyze.add_argument(
        "--czm-sigma-max", type=float, default=None, dest="czm_sigma_max",
        help=(
            "Mode-I peak interface strength sigma_max in MPa. Defaults "
            "to the material's sigma_max when omitted."
        ),
    )
    p_analyze.add_argument(
        "--czm-tau-max", type=float, default=None, dest="czm_tau_max",
        help=(
            "Mode-II peak interface strength tau_max in MPa. Defaults "
            "to the material's tau_max when omitted."
        ),
    )
    p_analyze.add_argument(
        "--czm-interfaces", type=str, default="near_crest",
        dest="czm_interfaces",
        help=(
            "Which ply interfaces receive cohesive elements. Accepts "
            "'near_crest' (default), 'all', or a comma-separated list "
            "of interface indices (e.g. '11,12')."
        ),
    )
    p_analyze.add_argument(
        "--czm-load-increments", type=int, default=100,
        dest="czm_load_increments",
        help=(
            "Number of Newton-Raphson load increments for the CZM "
            "solve (default: 100)."
        ),
    )
    p_analyze.add_argument(
        "--czm-newton-tol", type=float, default=1.0e-4,
        dest="czm_newton_tol",
        help="Newton-Raphson residual tolerance (default: 1e-4).",
    )
    p_analyze.add_argument(
        "--save-czm-figure", type=str, default=None,
        dest="save_czm_figure",
        help=(
            "When --enable-czm is set, save the CZM overview figure "
            "(2x2 dashboard) to this path. Matplotlib infers the "
            "format from the file extension (.png, .pdf, .svg)."
        ),
    )

    # ------------------------------------------------------------------ #
    # Config file save / load (issue #259).
    # ------------------------------------------------------------------ #
    p_analyze.add_argument(
        "--config", type=str, default=None, dest="config",
        help=(
            "Load an AnalysisConfig from a JSON (or .yaml/.yml, if PyYAML "
            "is installed) file written by --save-config. Any analyze flag "
            "given on the same command line overrides the file value; flags "
            "left off take the file value."
        ),
    )
    p_analyze.add_argument(
        "--save-config", type=str, default=None, dest="save_config",
        help=(
            "Write the effective configuration (after applying any --config "
            "file and CLI overrides) to this path as JSON (or YAML for a "
            ".yaml/.yml extension) and continue with the analysis."
        ),
    )

    # ------------------------------------------------------------------ #
    # Wrinkle-defect capabilities (issue #346): surface the AnalysisConfig
    # fields shipped by the resin-pocket / progressive-damage / penetration-
    # gate / off-mid-plane-wrinkle work so ``analyze`` — and, via their own
    # ``--config`` flags (issue #375), ``sweep`` / ``compare`` — can express
    # them. Added BEFORE the SUPPRESS loop below so
    # they inherit the config-file precedence for free (a flag left off keeps
    # the --config value; a flag passed overrides it). The long tail of finer
    # knobs stays reachable through --config.
    # ------------------------------------------------------------------ #
    p_analyze.add_argument(
        "--wrinkle-z-position", type=float, default=None,
        dest="wrinkle_z_position",
        help=(
            "Through-thickness position of the single-wrinkle decay centre "
            "as a fraction of the laminate thickness T: 0.0 = bottom "
            "surface, 0.5 = midplane (default), 1.0 = top surface. Must be "
            "in [0, 1]. Consulted by the graded morphology path, AND by "
            "--gate on every morphology (the gate's position factor is a "
            "steep function of z; moving off the midplane is "
            "less conservative). Ignored for stack/convex/concave/uniform "
            "only when no gate is set."
        ),
    )
    p_analyze.add_argument(
        "--gate", type=str, default=None, dest="gate",
        choices=["li2024-moulded", "li2025-vacbag"],
        help=(
            "Use the two-parameter (theta, D/T) penetration-gate knockdown "
            "instead of the Budiansky-Fleck kink-band path, selecting a "
            "calibrated preset: 'li2024-moulded' (AC318/S6C10 moulded, "
            "Dataset E) or 'li2025-vacbag' (AC318/S6C10 vacuum-bag, Dataset "
            "F). With --morphology uniform in compression the eccentric "
            "bending bound still applies and the lower of the two is "
            "reported. UD-scoped -- do not use for multidirectional/blocked "
            "laminates. For a custom GateParameters, use --config."
        ),
    )
    p_analyze.add_argument(
        "--process", type=str, default="unspecified",
        dest="manufacturing_process",
        choices=[p.value.replace("_", "-") for p in ManufacturingProcess],
        help=(
            "How the laminate was made (issue #445). The knockdown models "
            "have been validated on prepreg laminates (autoclave, press and "
            "vacuum-bag cures); any other process, wet-layup included, adds "
            "an out-of-scope warning to the summary and the exports. Also "
            "checked against --gate's fitted process. Reporting only: no "
            "number changes. Default: unspecified."
        ),
    )
    p_analyze.add_argument(
        "--resin-pocket", action="store_true", default=False,
        dest="resin_pocket",
        help=(
            "Enable the crest resin-pocket material zone (FE-only). Tags the "
            "hex elements inside the cosine resin lens at the wrinkle crest "
            "and blends in an isotropic epoxy card, capturing the soft, "
            "fibre-free inclusion the machined insert leaves. Forces the FE "
            "path; no effect on the analytical path."
        ),
    )
    p_analyze.add_argument(
        "--surface-resin-pockets", action="store_true", default=False,
        dest="surface_resin_pockets",
        help=(
            "Enable surface resin pockets for a tool-flat outer surface "
            "(FE-only). Tags the transition elements that span the gap "
            "between the flat surface and the outermost undulating ply and "
            "blends in the resin card. Requires a tool-flat morphology "
            "(stack/convex/concave, or graded with decay_floor=0). Forces "
            "the FE path. NOTE: for --morphology tool-flat the pockets "
            "AUTO-ENABLE (they are its defining physics) — this flag is only "
            "needed for the legacy morphologies, where the pockets are "
            "inherently small (~0.06 ply thickness at the defaults)."
        ),
    )
    p_analyze.add_argument(
        "--surface-pocket-side", type=str, default="top",
        dest="surface_pocket_side", choices=["top", "bottom", "both"],
        help=(
            "Which tool-flat surface(s) receive surface resin pockets: "
            "'top' (+z, default), 'bottom' (-z), or 'both'. Consulted when "
            "--surface-resin-pockets is set or --morphology tool-flat is "
            "selected (it doubles as the pinned tool_side)."
        ),
    )
    p_analyze.add_argument(
        "--surface-transition-plies", type=int, default=2,
        dest="surface_transition_plies",
        help=(
            "tool_flat morphology only: number of plies over which the "
            "wrinkle amplitude ramps from the full-amplitude core to the "
            "flat pinned surface (default: 2, must be >= 1). Fewer plies "
            "deepen the pockets but tighten the amplitude bound "
            "0.8 * surface_transition_plies * ply_thickness / nz_per_ply "
            "(the transition elements must not invert; with only the "
            "bottom face pinned the bound is divided by the profile's "
            "trough depth fraction)."
        ),
    )
    p_analyze.add_argument(
        "--tool-flat-free-face-fraction", type=float, default=1.0,
        dest="tool_flat_free_face_fraction",
        help=(
            "tool_flat morphology with one pinned face only: the fraction "
            "of the amplitude left at the free face (default: 1.0, the "
            "full-amplitude core; in [0, 1]). Below 1 the core decays "
            "toward the free face, as for a wrinkle formed over a rod "
            "against the tool: sharpest next to the flat face, a gentle "
            "bump on the other. FE geometry only."
        ),
    )
    p_analyze.add_argument(
        "--vf-gradient", action="store_true", default=False,
        dest="vf_gradient",
        help=(
            "Enable the compaction-driven fibre-volume-fraction / "
            "ply-thickness gradient (FE-only, issue #379). Derives a local "
            "Vf per element from the deformed element height "
            "(Vf = vf_nominal * h0/h, fibre content conserved) and scales "
            "the ply stiffnesses and CTEs by the micromechanics Vf ratio; "
            "Poisson ratios and all strengths stay at the preset values. "
            "Requires --morphology tool-flat (use --surface-pocket-side "
            "both for the two-caul-plate case); supersedes the binary "
            "surface resin pockets. Forces the FE path."
        ),
    )
    p_analyze.add_argument(
        "--vf-nominal", type=float, default=None, dest="vf_nominal",
        help=(
            "Fibre volume fraction the material card represents — the "
            "anchor of the Vf ratio. Omit to use the documented value for "
            "the library system (e.g. 0.60 for IM7/8552, 0.66 for "
            "IM6G/3501-6). Required for a material card with no documented "
            "Vf. Only consulted with --vf-gradient."
        ),
    )
    p_analyze.add_argument(
        "--vf-fiber", type=str, default=None, dest="vf_fiber",
        help=(
            "Fibre constituent preset for the Vf ratio (e.g. IM7, AS4, "
            "T800S, S2_GLASS). Omit to use the documented constituent for "
            "the library system. Only consulted with --vf-gradient."
        ),
    )
    p_analyze.add_argument(
        "--vf-matrix", type=str, default=None, dest="vf_matrix",
        help=(
            "Matrix constituent preset for the Vf ratio (e.g. EPOXY_8552, "
            "EPOXY_3501_6, or an isotropic material-library card such as "
            "EPOXY_S6C10). Omit to use the documented constituent for the "
            "library system. Only consulted with --vf-gradient."
        ),
    )
    p_analyze.add_argument(
        "--progressive", action="store_true", default=False,
        dest="progressive",
        help=(
            "Research output, not a design value: run the progressive-damage "
            "load-stepping solve to an ultimate strength (FE-only). Populates the progressive "
            "strength/knockdown fields; this is the only path that carries "
            "UD compression past first-ply failure. Forces the FE path; not "
            "combinable with --enable-czm."
        ),
    )
    p_analyze.add_argument(
        "--increments", type=int, default=15, dest="increments",
        help=(
            "Number of load increments for the --progressive solve "
            "(default: 15). Only consulted when --progressive is set."
        ),
    )

    # ------------------------------------------------------------------ #
    # Through-width (transverse / y) wrinkle surface (issue #300 CLI
    # exposure, #375). FE-only: a non-uniform mode forces the FE path and
    # is rejected together with a multi-wrinkle 'wrinkles' list or CZM
    # (AnalysisConfig validation surfaces those as clean CLI errors).
    # Added BEFORE the SUPPRESS loop so they inherit the --config precedence.
    # ------------------------------------------------------------------ #
    p_analyze.add_argument(
        "--transverse-mode", type=str, default="uniform",
        dest="transverse_mode", choices=list(TRANSVERSE_MODE_CHOICES),
        help=(
            "Through-width (transverse y) wrinkle-surface envelope "
            "(default: uniform, the bare x-only wrinkle). 'gaussian_decay' "
            "decays the amplitude toward the specimen edges, 'sinusoidal_y' "
            "ripples it across the width, and 'elliptical' confines it to a "
            "mid-width patch. FE-ONLY: any non-uniform mode forces the FE "
            "path and is not combinable with a multi-wrinkle config or CZM."
        ),
    )
    p_analyze.add_argument(
        "--transverse-span", type=float, default=None,
        dest="transverse_span",
        help=(
            "Specimen width span_y in mm seen by the transverse envelope. "
            "Must be > 0. Defaults to the meshed domain width. Ignored when "
            "--transverse-mode=uniform."
        ),
    )
    p_analyze.add_argument(
        "--transverse-width", type=float, default=None,
        dest="transverse_width",
        help=(
            "Transverse localization half-width width_y in mm: the Gaussian "
            "1/e length for 'gaussian_decay' and the ellipse half-width for "
            "'elliptical' (ignored by 'uniform'/'sinusoidal_y'). Must be > 0. "
            "Defaults to span_y / 4 (a localized mid-width patch)."
        ),
    )

    # ------------------------------------------------------------------ #
    # Ergonomics (issue #375): mesh/thickness knobs and a per-run CSV that
    # were previously config-only. --ply-thickness sets the laminate T and
    # therefore the penetration gate's D/T. Added BEFORE the SUPPRESS loop.
    # ------------------------------------------------------------------ #
    p_analyze.add_argument(
        "--nz-per-ply", type=int, default=1, dest="nz_per_ply",
        help="Mesh divisions per ply through-thickness (default: 1).",
    )
    p_analyze.add_argument(
        "--ply-thickness", type=float, default=0.183, dest="ply_thickness",
        help=(
            "Single-ply thickness in mm (default: 0.183). Sets the laminate "
            "thickness T = n_plies * ply_thickness and hence the penetration "
            "gate's D/T ratio."
        ),
    )
    p_analyze.add_argument(
        "--output-csv", type=str, default=None, dest="output_csv",
        help=(
            "Write the run to a one-row tidy CSV (full float precision, "
            "matching the sweep/compare CSV schema); the stdout summary is "
            "still printed."
        ),
    )

    # Config-file precedence (issue #259): give every analyze option a
    # SUPPRESS default so ``vars(args)`` contains only the flags the user
    # actually passed. ``_cmd_analyze`` starts from the --config file (or
    # the AnalysisConfig defaults) and overrides only those explicit flags,
    # so a flag left off the command line keeps the file's value. Scoped to
    # the analyze subparser only — the other subcommands keep their
    # ordinary defaults.
    for _action in p_analyze._actions:
        if _action.dest != "help":
            _action.default = argparse.SUPPRESS

    # ------------------------------------------------------------------ #
    # compare
    # ------------------------------------------------------------------ #
    p_compare = subparsers.add_parser(
        "compare",
        help="Compare wrinkle morphologies",
        description=(
            "Run the analysis for several morphologies (default: stack, "
            "convex and concave) and compare."
        ),
    )
    p_compare.add_argument(
        "--morphologies", type=str, default="stack,convex,concave",
        dest="morphologies",
        help=(
            "Comma-separated morphologies to compare, any of "
            + ", ".join(MORPHOLOGY_CHOICES)
            + " (default: stack,convex,concave). tool_flat is the "
            "morphology for one-sided surface troughs; its FE mesh limits "
            "the amplitude (see 'wrinklefe analyze --help')."
        ),
    )
    p_compare.add_argument(
        "--amplitude", type=float, default=0.366,
        help=(
            "Wrinkle half-amplitude A in mm: peak displacement of the "
            "wrinkled mid-surface from the flat reference, so "
            "z(x) = A*cos(2*pi*x/lambda) and the peak-to-trough height "
            "is 2A (default: 0.366)"
        ),
    )
    p_compare.add_argument(
        "--wavelength", type=float, default=16.0,
        help=(
            "Wrinkle wavelength lambda in mm: spatial period of the "
            "cos(2*pi*(x - x0)/lambda) carrier (crest-to-crest "
            "distance). Must be > 0 (default: 16.0)"
        ),
    )
    p_compare.add_argument(
        "--width", type=float, default=12.0,
        help=(
            "Wrinkle envelope decay length w in mm about the centre x0 "
            "(Gaussian 1/e length in exp(-(x-x0)^2/w^2)). "
            "Must be > 0 (default: 12.0)"
        ),
    )
    p_compare.add_argument(
        "--amplitude-profile", type=str, default="constant",
        choices=["constant", "gaussian", "linear"],
        dest="amplitude_profile",
        help=(
            "Spatially varying in-plane amplitude modulation applied to "
            "every morphology compared (default: constant). See "
            "`wrinklefe analyze --help` for the full definition."
        ),
    )
    p_compare.add_argument(
        "--amplitude-profile-decay-length", type=float, default=None,
        dest="amplitude_profile_decay_length",
        help=(
            "Decay length d in mm for --amplitude-profile. Must be > 0 "
            "when set. Defaults to the wrinkle's own envelope width."
        ),
    )
    p_compare.add_argument(
        "--amplitude-profile-axis", type=str, default="x",
        choices=["x", "y"],
        dest="amplitude_profile_axis",
        help="Axis for --amplitude-profile (default: x).",
    )
    p_compare.add_argument(
        "--analytical-only", action=argparse.BooleanOptionalAction, default=True,
        help=(
            "Run analytical predictions only and skip the FE solve "
            "(default). Use --no-analytical-only to run the full FE "
            "comparison for every morphology compared."
        ),
    )
    p_compare.add_argument(
        "--output-json", type=str, default=None, dest="output_json",
        help=(
            "Write the comparison results to a JSON file (array of "
            "per-run objects matching 'analyze --output-json'); the "
            "stdout table is still printed"
        ),
    )
    _add_json_schema_arg(p_compare)
    p_compare.add_argument(
        "--output-csv", type=str, default=None, dest="output_csv",
        help=(
            "Write the comparison results to a tidy CSV (one row per "
            "morphology, full float precision); the stdout table is "
            "still printed"
        ),
    )
    p_compare.add_argument(
        "-v", "--verbose", action="store_true", default=False,
        help=(
            "Show detailed pipeline progress (sets the 'wrinklefe' "
            "logger to DEBUG with a stderr handler)"
        ),
    )
    p_compare.add_argument(
        "--config", type=str, default=None, dest="config",
        help=(
            "Load an AnalysisConfig from a JSON (or .yaml/.yml) file as the "
            "base for the comparison -- so all three morphologies are run "
            "over the file's laminate, material, mesh and gate. Any geometry "
            "flag given on the same command line overrides the file value; "
            "flags left off keep the file value. The three morphologies "
            "(stack/convex/concave) always override the file's morphology."
        ),
    )
    # Config-file precedence for the geometry/profile flags (issue #375):
    # a SUPPRESS default means ``vars(args)`` holds only the ones the user
    # actually passed, so an explicit flag overrides the ``--config`` file
    # while a flag left off inherits the file value.
    for _action in p_compare._actions:
        if _action.dest in _COMPARE_CONFIG_FLAGS:
            _action.default = argparse.SUPPRESS

    # ------------------------------------------------------------------ #
    # sweep
    # ------------------------------------------------------------------ #
    p_sweep = subparsers.add_parser(
        "sweep",
        help="Parametric sweep over a single parameter",
        description="Sweep a wrinkle parameter and report strength vs. parameter.",
    )
    p_sweep.add_argument(
        "--parameter", type=str, required=True,
        help=(
            "Numeric AnalysisConfig field to sweep "
            "(e.g. amplitude, wavelength, width, applied_strain)"
        ),
    )
    p_sweep.add_argument(
        "--min", type=float, required=True, dest="sweep_min",
        help="Minimum parameter value",
    )
    p_sweep.add_argument(
        "--max", type=float, required=True, dest="sweep_max",
        help="Maximum parameter value",
    )
    p_sweep.add_argument(
        "--steps", type=int, default=10,
        help="Number of sweep steps (default: 10)",
    )
    p_sweep.add_argument(
        "--output-json", type=str, default=None, dest="output_json",
        help=(
            "Write the sweep results to a JSON file (array of per-run "
            "objects matching 'analyze --output-json'); the stdout "
            "table is still printed"
        ),
    )
    _add_json_schema_arg(p_sweep)
    p_sweep.add_argument(
        "--output-csv", type=str, default=None, dest="output_csv",
        help=(
            "Write the sweep results to a tidy CSV (one row per run, "
            "full float precision); the stdout table is still printed"
        ),
    )
    p_sweep.add_argument(
        "--morphology", type=_normalize_morphology, default="stack",
        choices=ALL_MORPHOLOGY_CHOICES,
        help=(
            "Morphology for the sweep (default: stack). "
            f"One of: {', '.join(ALL_MORPHOLOGY_CHOICES)}. rod, dent, hump "
            "and strip have a closed form only; a strip needs a --config "
            "file with its loading and its depth."
        ),
    )
    p_sweep.add_argument(
        "--amplitude-profile", type=str, default="constant",
        choices=["constant", "gaussian", "linear"],
        dest="amplitude_profile",
        help=(
            "Spatially varying in-plane amplitude modulation held "
            "fixed across the sweep (default: constant). See "
            "`wrinklefe analyze --help` for the full definition."
        ),
    )
    p_sweep.add_argument(
        "--amplitude-profile-decay-length", type=float, default=None,
        dest="amplitude_profile_decay_length",
        help=(
            "Decay length d in mm for --amplitude-profile. Must be > 0 "
            "when set. Defaults to the wrinkle's own envelope width."
        ),
    )
    p_sweep.add_argument(
        "--amplitude-profile-axis", type=str, default="x",
        choices=["x", "y"],
        dest="amplitude_profile_axis",
        help="Axis for --amplitude-profile (default: x).",
    )
    p_sweep.add_argument(
        "--analytical-only", action=argparse.BooleanOptionalAction, default=True,
        help=(
            "Run analytical predictions only for each sweep value "
            "(default). Use --no-analytical-only to run a full FE "
            "sweep (slow)."
        ),
    )
    p_sweep.add_argument(
        "--parallel", type=int, default=1, metavar="N",
        help=(
            "Number of worker processes for the per-value solves "
            "(default: 1 = sequential; 0 = all CPU cores). Each sweep "
            "value is an independent analysis, so a full FE sweep "
            "scales nearly linearly with workers. Peak memory scales "
            "with N x the per-solve footprint — size N by available "
            "RAM for fine meshes."
        ),
    )
    p_sweep.add_argument(
        "-v", "--verbose", action="store_true", default=False,
        help=(
            "Show detailed pipeline progress (sets the 'wrinklefe' "
            "logger to DEBUG with a stderr handler)"
        ),
    )
    p_sweep.add_argument(
        "--config", type=str, default=None, dest="config",
        help=(
            "Load an AnalysisConfig from a JSON (or .yaml/.yml) file as the "
            "base for the sweep, so the sweep runs over the file's laminate, "
            "material, mesh and gate (e.g. a UD laminate through the "
            "penetration gate) instead of the default IM7/8552 quasi-iso "
            "laminate. The --parameter/--min/--max/--steps flags drive the "
            "variation over that base; any geometry flag given on the same "
            "command line overrides the file value."
        ),
    )
    # Config-file precedence for the geometry/profile flags (issue #375):
    # a SUPPRESS default means ``vars(args)`` holds only the ones the user
    # actually passed, so an explicit flag overrides the ``--config`` file
    # while a flag left off inherits the file value.
    for _action in p_sweep._actions:
        if _action.dest in _SWEEP_CONFIG_FLAGS:
            _action.default = argparse.SUPPRESS

    # ------------------------------------------------------------------ #
    # converge
    # ------------------------------------------------------------------ #
    p_converge = subparsers.add_parser(
        "converge",
        help="Run a mesh-convergence study",
        description=(
            "Run the FE analysis at successively refined meshes, report "
            "the per-level QoI table, and recommend the coarsest mesh "
            "within a tolerance of the finest level."
        ),
    )
    p_converge.add_argument(
        "--amplitude", type=float, default=0.366,
        help="Wrinkle half-amplitude A in mm (default: 0.366)",
    )
    p_converge.add_argument(
        "--wavelength", type=float, default=16.0,
        help="Wrinkle wavelength lambda in mm (default: 16.0)",
    )
    p_converge.add_argument(
        "--width", type=float, default=12.0,
        help="Wrinkle envelope width w in mm (default: 12.0)",
    )
    p_converge.add_argument(
        "--morphology", type=str, default="stack",
        choices=MORPHOLOGY_CHOICES,
        help="Wrinkle morphology (default: stack)",
    )
    p_converge.add_argument(
        "--loading", type=str, default="compression",
        choices=["compression", "tension"],
        help="Loading condition (default: compression)",
    )
    p_converge.add_argument(
        "--material", type=str, default=None,
        help="Material name from MaterialLibrary (default: IM7/8552)",
    )
    p_converge.add_argument(
        "--angles", "--layup", type=str, default=None, dest="angles",
        help="Layup, contracted (e.g. '[0/45/-45/90]s') or comma-separated",
    )
    p_converge.add_argument(
        "--nx", type=int, default=12,
        help="Level-0 elements along the length (default: 12)",
    )
    p_converge.add_argument(
        "--ny", type=int, default=6,
        help="Level-0 elements across the width (default: 6)",
    )
    p_converge.add_argument(
        "--nz-per-ply", type=int, default=1, dest="nz_per_ply",
        help="Level-0 elements per ply through-thickness (default: 1)",
    )
    p_converge.add_argument(
        "--strain", type=float, default=None,
        help=(
            "Applied strain (default: 1%% in the --loading direction, i.e. "
            "-0.01 compression / +0.01 tension; an explicit value must "
            "agree in sign with --loading)"
        ),
    )
    p_converge.add_argument(
        "--levels", type=int, default=4,
        help="Number of refinement levels (default: 4)",
    )
    p_converge.add_argument(
        "--tolerance", type=float, default=0.01,
        help="Relative QoI tolerance for the recommendation (default: 0.01)",
    )
    p_converge.add_argument(
        "--refine", type=str, default="nx,nz_per_ply",
        help=(
            "Comma-separated mesh axes to refine, from nx, ny, "
            "nz_per_ply (default: nx,nz_per_ply)"
        ),
    )
    p_converge.add_argument(
        "--qoi", type=str, default="max_fi",
        choices=["max_fi", "modulus_retention", "strength_retention",
                 "max_damage"],
        help="Quantity of interest per level (default: max_fi)",
    )
    p_converge.add_argument(
        "--save-plot", type=str, default=None,
        help="Save the QoI-vs-DOF convergence plot to this path",
    )
    p_converge.add_argument(
        "-v", "--verbose", action="store_true", default=False,
        help=(
            "Show detailed pipeline progress (sets the 'wrinklefe' "
            "logger to DEBUG with a stderr handler)"
        ),
    )

    # ------------------------------------------------------------------ #
    # stochastic
    # ------------------------------------------------------------------ #
    p_stochastic = subparsers.add_parser(
        "stochastic",
        help="Monte-Carlo / LHS uncertainty propagation",
        description=(
            "Propagate input distributions through the analytical (or FE) "
            "wrinkle analysis and report percentile knockdowns/strengths -- "
            "the 'P5 knockdown under measurement uncertainty' number. These "
            "are model-INPUT-propagation statistics, NOT CMH-17 A-/B-basis "
            "allowables (see the printed disclaimer)."
        ),
    )
    p_stochastic.add_argument(
        "--config", type=str, default=None, dest="config",
        help=(
            "Load the deterministic base AnalysisConfig from a JSON (or "
            ".yaml/.yml) file. Every non-sampled field is held at its file "
            "value. When omitted, the AnalysisConfig defaults are used."
        ),
    )
    p_stochastic.add_argument(
        "--distribution", action="append", default=None, dest="distribution",
        metavar="FIELD:DIST:P1:P2", required=True,
        help=(
            "Sample an AnalysisConfig field from a distribution. Repeatable. "
            "Format 'FIELD:DIST:P1:P2' where DIST is one of normal|uniform|"
            "lognormal: 'amplitude:normal:0.5:0.05' (mean, std), "
            "'wavelength:uniform:12:20' (lo, hi), "
            "'amplitude:lognormal:-0.7:0.2' (mu, sigma of the underlying "
            "normal). At least one --distribution is required."
        ),
    )
    p_stochastic.add_argument(
        "--n-samples", type=int, default=1000, dest="n_samples",
        help="Number of samples (default: 1000; the analytical path is fast).",
    )
    p_stochastic.add_argument(
        "--seed", type=int, default=None, dest="seed",
        help=(
            "Sampler seed. A fixed seed makes the whole run reproducible "
            "(same samples, same percentiles). Default: unseeded."
        ),
    )
    p_stochastic.add_argument(
        "--method", type=str, default="lhs", choices=["lhs", "mc"],
        help=(
            "Sampling method: 'lhs' (Latin-hypercube, default, lower "
            "variance) or 'mc' (plain Monte-Carlo)."
        ),
    )
    p_stochastic.add_argument(
        "--analytical-only", action=argparse.BooleanOptionalAction,
        default=True, dest="analytical_only",
        help=(
            "Run only the analytical path per sample (default). Use "
            "--no-analytical-only for the full FE pipeline per sample "
            "(prohibitive beyond small --n-samples; pair with --parallel)."
        ),
    )
    p_stochastic.add_argument(
        "--parallel", type=int, default=1, metavar="N", dest="parallel",
        help=(
            "Worker processes for the per-sample runs (default: 1 = "
            "in-process; 0 = all CPU cores). Sampling always happens in the "
            "parent, so results are identical for any worker count."
        ),
    )
    p_stochastic.add_argument(
        "--output-json", type=str, default=None, dest="output_json",
        help=(
            "Write the percentile summary and per-sample arrays to a JSON "
            "file; the stdout summary is still printed."
        ),
    )
    p_stochastic.add_argument(
        "--output-csv", type=str, default=None, dest="output_csv",
        help=(
            "Write one row per sample (each sampled input plus knockdown, "
            "strength and modulus knockdown) to a tidy CSV; the stdout "
            "summary is still printed."
        ),
    )
    p_stochastic.add_argument(
        "-v", "--verbose", action="store_true", default=False,
        help=(
            "Show detailed pipeline progress (sets the 'wrinklefe' "
            "logger to DEBUG with a stderr handler)"
        ),
    )

    # ------------------------------------------------------------------ #
    # critical
    # ------------------------------------------------------------------ #
    p_critical = subparsers.add_parser(
        "critical",
        help="Inverse goal-seek: maximum acceptable defect size",
        description=(
            "Find the largest wrinkle amplitude (or any other float "
            "AnalysisConfig field) that still meets a target knockdown or "
            "allowable strength -- the number an inspection criterion or "
            "an NCR disposition is written around. The answer is verified "
            "by a real forward evaluation, and the search refuses with an "
            "actionable message when the curve admits no unique root."
        ),
    )
    p_critical.add_argument(
        "--config", type=str, default=None, dest="config",
        help=(
            "Load the base AnalysisConfig from a JSON (or .yaml/.yml) file "
            "-- laminate, material, mesh and gate. Any geometry flag given "
            "on the same command line overrides the file value; flags left "
            "off keep the file value."
        ),
    )
    p_critical.add_argument(
        "--amplitude", type=float, default=0.366,
        help="Wrinkle half-amplitude A in mm (default: 0.366)",
    )
    p_critical.add_argument(
        "--wavelength", type=float, default=16.0,
        help="Wrinkle wavelength lambda in mm (default: 16.0)",
    )
    p_critical.add_argument(
        "--width", type=float, default=12.0,
        help="Wrinkle envelope width w in mm (default: 12.0)",
    )
    p_critical.add_argument(
        "--morphology", type=_normalize_morphology, default="stack",
        choices=ALL_MORPHOLOGY_CHOICES,
        help=(
            "Wrinkle morphology (default: stack). For rod, dent and hump "
            "the amplitude is the full height of the bump; a strip needs a "
            "--config file with its depth."
        ),
    )
    p_critical.add_argument(
        "--loading", type=str, default="compression",
        choices=["compression", "tension"],
        help="Loading condition (default: compression)",
    )
    p_critical.add_argument(
        "--material", type=str, default=None,
        help="Material name from MaterialLibrary (default: IM7/8552)",
    )
    p_critical.add_argument(
        "--angles", "--layup", type=str, default=None, dest="angles",
        help="Layup, contracted (e.g. '[0/45/-45/90]s') or comma-separated",
    )
    p_critical.add_argument(
        "--nx", type=int, default=36,
        help="Elements along the length (default: 36; FE path only)",
    )
    p_critical.add_argument(
        "--ny", type=int, default=4,
        help="Elements across the width (default: 4; FE path only)",
    )
    p_critical.add_argument(
        "--nz-per-ply", type=int, default=1, dest="nz_per_ply",
        help="Elements per ply through-thickness (default: 1; FE path only)",
    )
    p_critical.add_argument(
        "--strain", type=float, default=-0.01, dest="applied_strain",
        help=(
            "Applied strain (default: 1%% in the --loading direction, "
            "i.e. -0.01 compression / +0.01 tension; an explicit value "
            "must agree in sign with --loading)"
        ),
    )
    p_critical.add_argument(
        "--parameter", type=str, default="amplitude",
        help=(
            "Float AnalysisConfig field to search (default: amplitude). "
            "Integer mesh/ply-count fields are not root-findable -- use "
            "'converge' or 'sweep' for those."
        ),
    )
    _critical_target = p_critical.add_mutually_exclusive_group(required=True)
    _critical_target.add_argument(
        "--target-knockdown", type=float, default=None,
        dest="target_knockdown",
        help="Target knockdown factor in (0, 1), e.g. 0.85",
    )
    _critical_target.add_argument(
        "--target-strength", type=float, default=None, metavar="MPA",
        dest="target_strength_MPa",
        help=(
            "Target as an absolute strength in MPa (unidirectional "
            "layups only); root-finds the "
            "'strength_MPa' objective directly"
        ),
    )
    p_critical.add_argument(
        "--objective", type=str, default="knockdown",
        choices=["knockdown", "strength_MPa", "modulus_knockdown",
                 "onset_knockdown", "modulus_retention_global"],
        help=(
            "Quantity the target applies to (default: knockdown). "
            "'strength_MPa' needs the target as --target-strength; "
            "'onset_knockdown' is tension-only and unvalidated: "
            "do not use it to set an acceptance limit (issue #463); "
            "'modulus_retention_global' requires the FE path."
        ),
    )
    p_critical.add_argument(
        "--bracket", type=float, nargs=2, default=None, metavar=("LO", "HI"),
        help=(
            "Restrict the search to [LO, HI] instead of the auto-resolved "
            "range. Both bounds are still clamped by the tool_flat and "
            "mesh-inversion limits."
        ),
    )
    p_critical.add_argument(
        "--max-value", type=float, default=None, dest="max_value",
        help="Upper search bound when --bracket is not given",
    )
    p_critical.add_argument(
        "--scan-points", type=int, default=9, dest="scan_points",
        help=(
            "Points in the bounded scan that measures direction and "
            "monotonicity (>= 3, default: 9)"
        ),
    )
    p_critical.add_argument(
        "--rtol", type=float, default=1e-3,
        help="Relative tolerance on the searched parameter (default: 1e-3)",
    )
    p_critical.add_argument(
        "--analytical-only", action=argparse.BooleanOptionalAction,
        default=None, dest="analytical_only",
        help=(
            "Root-find on the analytical path only. Default: analytical "
            "unless the config enables an FE-only feature (CZM, resin "
            "pockets, progressive damage, non-uniform transverse mode), "
            "which forces the FE path. Use --no-analytical-only to force "
            "the full FE pipeline -- about 25 forward evaluations at the "
            "default --scan-points 9, each one 4 linear solves. Pass "
            "--bracket LO HI --scan-points 3 to cut that to about 15. "
            "Root-finding is inherently sequential, so there is no "
            "--parallel."
        ),
    )
    p_critical.add_argument(
        "--save-config", type=str, default=None, dest="save_config",
        help=(
            "Write the config at the critical value to this path -- the "
            "run to attach to a disposition; the stdout summary is still "
            "printed"
        ),
    )
    p_critical.add_argument(
        "--save-plot", type=str, default=None, dest="save_plot",
        help=(
            "Save the objective-vs-parameter scan plot to this path; the "
            "stdout summary is still printed"
        ),
    )
    p_critical.add_argument(
        "--output-json", type=str, default=None, dest="output_json",
        help=(
            "Write the search result (critical value, scan curve, "
            "evaluation ledger, critical_config) to a JSON file; the "
            "stdout summary is still printed"
        ),
    )
    _add_json_schema_arg(p_critical)
    p_critical.add_argument(
        "--output-csv", type=str, default=None, dest="output_csv",
        help=(
            "Write one row per forward evaluation to a tidy CSV, matching "
            "the 'sweep' schema; the stdout summary is still printed"
        ),
    )
    p_critical.add_argument(
        "-v", "--verbose", action="store_true", default=False,
        help=(
            "Show detailed pipeline progress (sets the 'wrinklefe' "
            "logger to DEBUG with a stderr handler)"
        ),
    )
    # Config-file precedence for the geometry flags (issue #375's
    # invariant): a SUPPRESS default means ``vars(args)`` holds only the
    # ones the user actually passed.
    for _action in p_critical._actions:
        if _action.dest in _CRITICAL_CONFIG_FLAGS:
            _action.default = argparse.SUPPRESS

    # ------------------------------------------------------------------ #
    # materials
    # ------------------------------------------------------------------ #
    subparsers.add_parser(
        "materials",
        help="List available materials in MaterialLibrary",
        description="Display all built-in and loaded materials with key properties.",
    )

    return parser


# ====================================================================== #
# Subcommand handlers
# ====================================================================== #

def _parse_czm_interfaces(value: str | None):
    """Parse --czm-interfaces into the form ``AnalysisConfig`` expects.

    Accepts the two sentinel strings ``"near_crest"`` / ``"all"`` (passed
    through verbatim) and a comma-separated list of non-negative
    integers (returned as a ``list[int]``). Anything else is a fatal
    CLI error so the user gets a clear message rather than a deep
    validation traceback.
    """
    if value is None:
        return "near_crest"
    s = value.strip()
    if s in ("near_crest", "all"):
        return s
    # Otherwise treat as comma-separated list of ints.
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        print(
            "error: --czm-interfaces must be 'near_crest', 'all', or "
            "a comma-separated list of interface indices",
            file=sys.stderr,
        )
        sys.exit(2)
    try:
        return [int(p) for p in parts]
    except ValueError:
        print(
            f"error: --czm-interfaces could not parse {value!r} as a "
            "list of integers",
            file=sys.stderr,
        )
        sys.exit(2)


def _parse_angles(angles_str: str | None) -> list[float] | None:
    """Parse a layup string into a list of ply angles (degrees).

    Accepts both an explicit comma/semicolon/newline-separated list
    (e.g. ``0,45,-45,90``) and contracted notation
    (e.g. ``[0/45/-45/90]_3s``) via the shared
    :func:`wrinklefe.core.layup.parse_layup` parser. On a malformed
    layup, prints a clear error and exits with a non-zero status.
    """
    if angles_str is None:
        return None
    try:
        return parse_layup(angles_str)
    except ValueError as exc:
        print(f"error: invalid layup: {exc}", file=sys.stderr)
        sys.exit(2)


def _material_by_name(name: str | None) -> OrthotropicMaterial | None:
    """The library card for ``--material``, or ``None`` when it is unset.

    An unknown name prints the names the library has and exits with
    status 2, like every other bad argument; ``MaterialLibrary.get``
    raises ``KeyError``, which used to reach the user as a traceback.
    """
    from wrinklefe.core.material import MaterialLibrary

    if name is None:
        return None
    library = MaterialLibrary()
    try:
        return library.get(name)
    except KeyError:
        available = ", ".join(library.list_names())
        print(
            f"error: unknown material {name!r}. Available: {available}. "
            "Run 'wrinklefe materials' for their properties.",
            file=sys.stderr,
        )
        sys.exit(2)


def _cmd_analyze(args: argparse.Namespace) -> None:
    """Handle the ``analyze`` subcommand.

    Config-file precedence (issue #259): the analyze subparser uses
    ``argparse.SUPPRESS`` defaults, so ``vars(args)`` contains only the
    flags the user actually passed. We start from the ``--config`` file
    (or the ``AnalysisConfig`` defaults when there is no file) and apply
    each explicitly-passed flag as an override — a flag left off keeps the
    file's value.
    """
    from wrinklefe.analysis import (
        AnalysisConfig,
        WrinkleAnalysis,
        _reject_closed_form_shape_on_fe,
        check_field_in_use,
        replace_config,
    )

    present = vars(args)

    def given(name: str) -> bool:
        return name in present

    # Base config: a --config file, or None (fall back to dataclass
    # defaults built by the constructor below).
    base: AnalysisConfig | None = None
    if given("config"):
        try:
            base = AnalysisConfig.load(args.config)
        except (OSError, ValueError, ImportError) as exc:
            print(f"error: could not load --config: {exc}", file=sys.stderr)
            sys.exit(2)

    # Direct field overrides from explicitly-passed flags. ``strain`` and
    # ``material`` / ``angles`` map onto renamed / parsed config fields.
    overrides: dict = {}
    _direct = (
        "amplitude", "wavelength", "width", "morphology",
        "amplitude_profile", "amplitude_profile_decay_length",
        "amplitude_profile_axis", "loading", "interface_1", "interface_2",
        "nx", "ny", "solver", "verbose", "delta_T",
        "wrinkled_face", "strip_plies_above", "decay_floor",
    )
    for name in _direct:
        if given(name):
            overrides[name] = getattr(args, name)
    if given("strain"):
        overrides["applied_strain"] = args.strain
    if given("material"):
        overrides["material"] = _material_by_name(args.material)
    if given("angles"):
        overrides["angles"] = _parse_angles(args.angles)

    # CZM overrides. Each maps to its AnalysisConfig field; --enable-czm is
    # a store_true so it only appears when set.
    if given("enable_czm"):
        overrides["enable_czm"] = True
    if given("czm_interfaces"):
        overrides["czm_interfaces"] = _parse_czm_interfaces(args.czm_interfaces)
    for name in ("czm_GIc", "czm_GIIc", "czm_sigma_max", "czm_tau_max",
                 "czm_newton_tol"):
        if given(name):
            overrides[name] = getattr(args, name)
    if given("czm_load_increments"):
        overrides["czm_n_load_increments"] = args.czm_load_increments

    # Wrinkle-defect capabilities (issue #346). Each maps onto its
    # AnalysisConfig field and composes with --config / --save-config.
    if given("wrinkle_z_position"):
        overrides["wrinkle_z_position"] = args.wrinkle_z_position
    if given("gate"):
        from wrinklefe.core.penetration_gate import (
            GATE_LI2024_MOULDED,
            GATE_LI2025_VACBAG,
        )
        gate_map = {
            "li2024-moulded": GATE_LI2024_MOULDED,
            "li2025-vacbag": GATE_LI2025_VACBAG,
        }
        overrides["penetration_gate"] = gate_map[args.gate]
    if given("manufacturing_process"):
        overrides["manufacturing_process"] = args.manufacturing_process
    if given("resin_pocket"):
        overrides["enable_resin_pocket"] = True
    if given("surface_resin_pockets"):
        overrides["enable_surface_resin_pockets"] = True
    if given("surface_pocket_side"):
        overrides["surface_pocket_side"] = args.surface_pocket_side
    if given("surface_transition_plies"):
        overrides["surface_transition_plies"] = args.surface_transition_plies
    if given("tool_flat_free_face_fraction"):
        overrides["tool_flat_free_face_fraction"] = (
            args.tool_flat_free_face_fraction
        )
    if given("vf_gradient"):
        overrides["enable_vf_gradient"] = True
    for name in ("vf_nominal", "vf_fiber", "vf_matrix"):
        if given(name):
            overrides[name] = getattr(args, name)
    if given("progressive"):
        overrides["enable_progressive_damage"] = True
    if given("increments"):
        overrides["progressive_n_increments"] = args.increments

    # Transverse (through-width) surface (issue #300 / #375) and ergonomic
    # mesh/thickness knobs. Each maps onto its AnalysisConfig field and
    # composes with --config / --save-config.
    if given("transverse_mode"):
        overrides["transverse_mode"] = args.transverse_mode
    if given("transverse_span"):
        overrides["transverse_span"] = args.transverse_span
    if given("transverse_width"):
        overrides["transverse_width"] = args.transverse_width
    if given("nz_per_ply"):
        overrides["nz_per_ply"] = args.nz_per_ply
    if given("ply_thickness"):
        overrides["ply_thickness"] = args.ply_thickness

    # Resolve analytical-only vs. full FE intent.
    #
    # Precedence (highest first):
    #   1. --enable-czm, --resin-pocket, --surface-resin-pockets,
    #      --vf-gradient or --progressive (or a config with any of them on)
    #      -> force FE.
    #      These are FE-only features that would silently no-op under
    #      analytical_only, so they take precedence over --analytical-only
    #      / --no-fe just as CZM does (issue #346).
    #   2. --analytical-only                       -> skip FE
    #   3. --fe / --no-fe                          -> FE / analytical-only
    #   4. a morphology with a closed form only    -> skip FE, and say so
    #   5. --config file's analytical_only value   -> inherit
    #   6. default                                 -> full FE solve
    enable_czm_eff = overrides.get("enable_czm", False) or (
        base is not None and base.enable_czm
    )
    transverse_eff = (
        overrides.get("transverse_mode", "uniform") != "uniform"
        or (base is not None and base.transverse_mode != "uniform")
    )
    fe_feature_eff = enable_czm_eff or transverse_eff or (
        overrides.get("enable_resin_pocket", False)
        or overrides.get("enable_surface_resin_pockets", False)
        or overrides.get("enable_progressive_damage", False)
        or overrides.get("enable_vf_gradient", False)
        or (
            base is not None and (
                base.enable_resin_pocket
                # tool_flat switches its pockets on itself and saves them
                # in the file; it still has a closed-form knockdown.
                or (
                    base.enable_surface_resin_pockets
                    and base.morphology != "tool_flat"
                )
                or base.enable_progressive_damage
                or base.enable_vf_gradient
            )
        )
    )
    morphology = overrides.get(
        "morphology", "stack" if base is None else base.morphology
    )
    if fe_feature_eff:
        analytical_only = False
        if given("analytical_only") or (given("fe") and args.fe is False):
            # The request is overridden, not refused (issue #346); say so,
            # or the user waits on an FE solve they asked not to run.
            print(
                "note: the analytical-only request (--analytical-only / "
                "--no-fe) is ignored because an FE-only feature is on "
                "(cohesive zones, a resin pocket, a fibre-volume gradient, "
                "progressive damage or a transverse envelope); running "
                "the FE path.",
                file=sys.stderr,
            )
    elif given("analytical_only"):
        analytical_only = True
    elif given("fe") and args.fe is True:
        analytical_only = False
    elif given("fe") and args.fe is False:
        analytical_only = True
    elif morphology in CLOSED_FORM_SHAPES:
        analytical_only = True
        if base is None or not base.analytical_only:
            print(
                f"note: morphology {morphology!r} has a closed-form "
                "knockdown only; no finite-element analysis is run.",
                file=sys.stderr,
            )
    elif base is not None:
        analytical_only = base.analytical_only
    else:
        analytical_only = False
    overrides["analytical_only"] = analytical_only

    try:
        if base is None:
            config = AnalysisConfig(**overrides)
            if given("width"):
                check_field_in_use(config, "width")
        else:
            config = replace_config(
                base, **_strain_follows_loading(base, overrides)
            )
        if (
            given("decay_floor") and config.decay_floor != 0.0
            and config.wrinkles is None
            and config.morphology not in DECAY_FLOOR_MORPHOLOGIES
        ):
            raise ValueError(
                f"decay_floor is ignored for morphology="
                f"{config.morphology!r}: only "
                f"{', '.join(DECAY_FLOOR_MORPHOLOGIES)} have one, so "
                "--decay-floor would change nothing."
            )
        if not analytical_only:
            _reject_closed_form_shape_on_fe(config)
    except (ValueError, KeyError, NotImplementedError) as exc:
        print(f"error: invalid configuration: {exc}", file=sys.stderr)
        sys.exit(2)

    enable_czm = config.enable_czm

    # Persist the effective config before running, if requested.
    if given("save_config"):
        try:
            config.save(args.save_config)
        except (OSError, ValueError, ImportError) as exc:
            print(f"error: could not write --save-config: {exc}",
                  file=sys.stderr)
            sys.exit(2)
        print(f"Effective configuration written to: {args.save_config}")

    analysis = WrinkleAnalysis(config)
    try:
        result = analysis.run(analytical_only=analytical_only)
    except Exception as exc:  # pragma: no cover - exercised via tests/CLI
        print(f"error: analysis failed: {exc}", file=sys.stderr)
        sys.exit(1)

    print(result.summary())

    # Extra CZM section: AnalysisResults.summary() already prints the
    # core CZM metrics (max/mean damage, energy, convergence) but it
    # does not break out crack length or # interfaces above the 0.5
    # threshold. Emit those here so the CLI surface matches the
    # Streamlit "Cohesive Zone Modeling Results" block.
    if enable_czm and result.czm_damage is not None and result.czm_damage.size:
        _print_czm_extras(result)

    # A non-converged CZM solve is not an error (partial results are still
    # returned), but the actionable tuning hint must be prominent on
    # stderr rather than buried in the summary body.
    if enable_czm and result.czm_converged is False and result.czm_failure_hint:
        print(
            f"warning: CZM solve did not fully converge — "
            f"{result.czm_failure_hint}",
            file=sys.stderr,
        )

    # Optional CZM figure export.
    if enable_czm and given("save_czm_figure") and args.save_czm_figure is not None:
        if result.czm_damage is None or not result.czm_damage.size:
            print(
                "warning: --save-czm-figure ignored, no CZM damage data "
                "was produced (the solve may have failed to insert "
                "cohesive elements).",
                file=sys.stderr,
            )
        else:
            try:
                from wrinklefe.viz import czm_overview_figure
                fig = czm_overview_figure(result)
                _save_figure(fig, args.save_czm_figure)
                print(f"\nCZM overview figure saved to: {args.save_czm_figure}")
                # Close to free memory and keep matplotlib's "too many open
                # figures" warning quiet when the CLI is scripted.
                import matplotlib.pyplot as _plt
                _plt.close(fig)
            except Exception as exc:  # pragma: no cover - exercised via tests
                print(
                    f"warning: failed to save CZM figure: {exc}",
                    file=sys.stderr,
                )

    # Archive the full result if requested (issue #277). Before the JSON
    # export below so a failure here cannot be mistaken for a report
    # problem, and so the expensive thing is on disk first.
    failed: list[str] = []
    if given("save_results") and args.save_results is not None:
        from wrinklefe.io.archive import save_results as _save_archive

        with _exporting("--save-results", failed):
            _archive_path = _save_archive(result, args.save_results)
            print(
                f"\nFull result archived to: {_archive_path} "
                f"({_archive_path.stat().st_size / 1024:.0f} KB) — reload with "
                f"wrinklefe.io.archive.load_results"
            )

    # Export to JSON if requested
    if given("output_json") and args.output_json is not None:
        import json as _json

        json_schema = getattr(args, "json_schema", "legacy")
        with _exporting("--output-json", failed):
            _out = Path(args.output_json)
            _out.parent.mkdir(parents=True, exist_ok=True)
            _out.write_text(
                _json.dumps(_per_run_json(result, json_schema), indent=2),
                encoding="utf-8",
            )
            print(f"\nResults exported to: {args.output_json}")
            _announce_legacy_json(json_schema, result.field_results is not None)

    # Export a one-row tidy CSV if requested (issue #375), reusing the
    # sweep/compare per-run writer so the schema matches.
    if given("output_csv") and args.output_csv is not None:
        failed += _write_batch_outputs(
            [("", "", config.morphology, result)],
            None,
            args.output_csv,
        )
    if failed:
        sys.exit(1)


def _print_czm_extras(result) -> None:
    """Print CZM crack length / damaged-interface counts after the summary.

    ``AnalysisResults.summary()`` already covers max/mean damage, energy,
    convergence, and the interface list. This helper appends the two
    extras the Streamlit UI also exposes so the CLI and web surfaces
    show the same set of CZM metrics.
    """
    damage = result.czm_damage
    # Per-element damage = mean across Gauss points. An interface "fails"
    # if any of its elements exceed the 0.5 threshold.
    damage_per_elem = np.asarray(damage).mean(axis=1) if damage.ndim == 2 else np.asarray(damage)
    n_above_half = int(np.sum(damage_per_elem > 0.5))

    crack_per_iface = result.czm_crack_length_per_interface or {}

    print()
    print("  Cohesive Zone Modeling extras (research output):")
    print(f"    Elements with damage > 0.5: {n_above_half}")
    if crack_per_iface:
        for iface, length in sorted(crack_per_iface.items()):
            print(f"    Crack length, interface {iface}: {length:.4e} mm")
    else:
        print("    Crack length per interface: (none)")


def _cmd_compare(args: argparse.Namespace) -> None:
    """Handle the ``compare`` subcommand.

    Config-file precedence (issue #375): when ``--config`` is given the file
    supplies the base laminate/material/mesh/gate and every explicitly-passed
    geometry flag overrides it; the three compared morphologies always drive
    the ``morphology`` field. Without ``--config`` the behaviour is unchanged.
    """
    from wrinklefe.analysis import (
        AnalysisConfig,
        WrinkleAnalysis,
        replace_config,
    )

    present = vars(args)

    def given(name: str) -> bool:
        return name in present

    _geom_defaults: dict = {
        "amplitude": 0.366, "wavelength": 16.0, "width": 12.0,
        "amplitude_profile": "constant",
        "amplitude_profile_decay_length": None,
        "amplitude_profile_axis": "x",
    }
    overrides = {n: getattr(args, n) for n in _geom_defaults if given(n)}
    overrides["verbose"] = args.verbose

    try:
        if getattr(args, "config", None):
            base = AnalysisConfig.load(args.config)
            config = replace_config(
                base, **_strain_follows_loading(base, overrides)
            )
        else:
            config = AnalysisConfig(**{**_geom_defaults, **overrides})
    except (OSError, ValueError, KeyError, ImportError,
            NotImplementedError) as exc:
        print(f"error: could not build configuration: {exc}", file=sys.stderr)
        sys.exit(2)

    try:
        morphologies = _parse_morphologies(args.morphologies)
        all_results = WrinkleAnalysis.compare_morphologies(
            config,
            morphologies=morphologies,
            analytical_only=args.analytical_only,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)

    # Print comparison table
    show_fe = not args.analytical_only
    rule = 72 + (len(_FE_HEADINGS) if show_fe else 0)
    print("=" * rule)
    print("  WrinkleFE Morphology Comparison")
    print("=" * rule)
    print(f"  Amplitude:  {config.amplitude:.3f} mm")
    print(f"  Wavelength: {config.wavelength:.1f} mm")
    print(f"  Width:      {config.width:.1f} mm")
    print()
    print(f"  {'Morphology':<12} {'M_f':>8} {'theta_max':>10} {'theta_eff':>10} "
          f"{'Damage':>8} {'Knockdown':>10} {'Strength':>10}"
          f"{_FE_HEADINGS if show_fe else ''}")
    print(f"  {'':.<12} {'':.<8} {'(deg)':>10} {'(deg)':>10} "
          f"{'D':>8} {'':>10} {'(MPa)':>10}")
    print("-" * rule)

    for morph in morphologies:
        r = all_results[morph]
        print(
            f"  {morph:<12} {r.morphology_factor:>8.4f} "
            f"{np.degrees(r.max_angle_rad):>10.2f} "
            f"{np.degrees(r.effective_angle_rad):>10.2f} "
            f"{r.damage_index:>8.4f} "
            f"{r.analytical_knockdown:>10.4f} "
            f"{r.analytical_strength_MPa:>10.1f}"
            f"{_fe_cells(r) if show_fe else ''}"
        )

    print("=" * rule)

    # Ranking
    ranked = sorted(
        all_results.items(), key=lambda x: x[1].analytical_knockdown,
        reverse=True,
    )
    basis = ", by the closed-form knockdown" if show_fe else ""
    print(f"\n  Ranking (strongest to weakest{basis}):")
    for i, (morph, r) in enumerate(ranked, 1):
        print(f"    {i}. {morph:<10} {r.analytical_knockdown:.4f}")
    print()
    _print_strength_note(config)
    if show_fe:
        _print_fe_note()

    if _write_batch_outputs(
        [
            ("morphology", morph, morph, all_results[morph])
            for morph in morphologies
        ],
        args.output_json,
        args.output_csv,
        args.json_schema,
    ):
        sys.exit(1)


def _parse_morphologies(text: str) -> tuple[str, ...]:
    """Parse ``compare --morphologies`` (issue #471): comma-separated
    names, case-insensitive, duplicates dropped in first-seen order."""
    names: list[str] = []
    for raw in text.split(","):
        name = raw.strip().lower()
        if not name:
            continue
        if name not in MORPHOLOGY_CHOICES:
            raise ValueError(
                f"unknown morphology {raw.strip()!r} in --morphologies; "
                f"choose from {', '.join(MORPHOLOGY_CHOICES)}"
            )
        if name not in names:
            names.append(name)
    if not names:
        raise ValueError("--morphologies needs at least one morphology")
    return tuple(names)


def _write_batch_outputs(
    rows: list[tuple[str, float | str, str, AnalysisResults]],
    output_json: str | None,
    output_csv: str | None,
    json_schema: str = "legacy",
) -> list[str]:
    """Write sweep/compare batch results to JSON and/or CSV (issue #266).

    Parameters
    ----------
    rows : list of (parameter_name, parameter_value, morphology, results)
        One entry per run, in output order.
    output_json : str or None
        Path for a JSON array of per-run objects, each in the
        ``analyze --output-json`` layout chosen by ``json_schema``.
    output_csv : str or None
        Path for a tidy CSV (one row per run, full float precision):
        ``parameter_name, parameter_value, morphology, knockdown,
        predicted_strength_MPa, max_failure_index, governing_criterion,
        strength_basis, knockdown_basis, fe_load_factor,
        fe_strength_retention, fe_modulus_retention``. The index,
        criterion and load factor refer to first-ply failure of the
        wrinkled laminate, and the retentions are those of
        :func:`_fe_retentions`; all are empty without an FE report.
    json_schema : {"legacy", "structured"}
        Per-run JSON layout (see :data:`JSON_SCHEMA_CHOICES`).

    Returns
    -------
    list of str
        The options whose file could not be written (:func:`_exporting`).
    """
    import csv
    import json

    failed: list[str] = []
    if output_json is not None:
        with _exporting("--output-json", failed):
            payload = [_per_run_json(r, json_schema) for _, _, _, r in rows]
            path = Path(output_json)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"\nResults written to: {path}")
            _announce_legacy_json(
                json_schema, any(r.field_results is not None for *_, r in rows)
            )

    if output_csv is not None:
        from wrinklefe.io.results import _fe_first_ply_failure

        fieldnames = [
            "parameter_name", "parameter_value", "morphology",
            "knockdown", "predicted_strength_MPa",
            "max_failure_index", "governing_criterion",
            "strength_basis", "knockdown_basis", "fe_load_factor",
            "fe_strength_retention", "fe_modulus_retention",
        ]
        with _exporting("--output-csv", failed):
            path = Path(output_csv)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for name, value, morphology, r in rows:
                    report = _fe_first_ply_failure(r)
                    wrinkled = report["wrinkled"] if report else {}
                    fe_strength, fe_modulus = _fe_retentions(r)
                    writer.writerow({
                        "parameter_name": name,
                        "parameter_value": value,
                        "morphology": morphology,
                        # repr() keeps full float precision; rounding stays a
                        # display-only concern of the stdout table.
                        "knockdown": repr(float(r.analytical_knockdown)),
                        "predicted_strength_MPa": repr(
                            float(r.analytical_strength_MPa)
                        ),
                        "max_failure_index": wrinkled.get("failure_index"),
                        "governing_criterion": wrinkled.get("criterion"),
                        "strength_basis": r.analytical_strength_basis,
                        "knockdown_basis": "analytical",
                        "fe_load_factor": wrinkled.get("load_factor"),
                        "fe_strength_retention": fe_strength,
                        "fe_modulus_retention": fe_modulus,
                    })
            print(f"\nResults written to: {path}")
    return failed


def _cmd_sweep(args: argparse.Namespace) -> None:
    """Handle the ``sweep`` subcommand.

    Config-file precedence (issue #375): when ``--config`` is given the file
    supplies the base laminate/material/mesh/gate (so a UD amplitude sweep
    through the penetration gate is reachable from the CLI) and every
    explicitly-passed geometry flag overrides it; the ``--parameter``/range
    flags drive the variation. Without ``--config`` the behaviour is unchanged.
    """
    from wrinklefe.analysis import (
        AnalysisConfig,
        WrinkleAnalysis,
        replace_config,
    )

    # Validate the range/steps before burning any compute (issue #298).
    if args.sweep_min >= args.sweep_max:
        print(
            f"error: --min ({args.sweep_min}) must be less than --max "
            f"({args.sweep_max})",
            file=sys.stderr,
        )
        sys.exit(2)
    if args.steps < 2:
        print(
            f"error: --steps must be >= 2 (got {args.steps})",
            file=sys.stderr,
        )
        sys.exit(2)
    if args.parallel < 0:
        print(
            f"error: --parallel must be >= 0 (got {args.parallel}; "
            "0 = all CPU cores)",
            file=sys.stderr,
        )
        sys.exit(2)

    values = np.linspace(args.sweep_min, args.sweep_max, args.steps)

    present = vars(args)

    def given(name: str) -> bool:
        return name in present

    _geom_defaults: dict = {
        "morphology": "stack", "amplitude_profile": "constant",
        "amplitude_profile_decay_length": None,
        "amplitude_profile_axis": "x",
    }
    overrides = {n: getattr(args, n) for n in _geom_defaults if given(n)}
    overrides["verbose"] = args.verbose

    try:
        if getattr(args, "config", None):
            base = AnalysisConfig.load(args.config)
            config = replace_config(
                base, **_strain_follows_loading(base, overrides)
            )
        else:
            config = AnalysisConfig(**{**_geom_defaults, **overrides})
    except (OSError, ValueError, KeyError, ImportError,
            NotImplementedError) as exc:
        print(f"error: could not build configuration: {exc}", file=sys.stderr)
        sys.exit(2)

    # parametric_sweep raises AttributeError for an unknown field name;
    # catch it (and any config/solve error) and exit cleanly with a
    # message instead of a raw traceback, matching _cmd_analyze.
    try:
        results = WrinkleAnalysis.parametric_sweep(
            config,
            parameter=args.parameter,
            values=values.tolist(),
            analytical_only=args.analytical_only,
            n_workers=args.parallel,
        )
    except (AttributeError, ValueError, NotImplementedError) as exc:
        print(f"error: sweep failed: {exc}", file=sys.stderr)
        sys.exit(2)

    show_fe = not args.analytical_only
    rule = 60 + (len(_FE_HEADINGS) if show_fe else 0)
    print("=" * rule)
    print(f"  WrinkleFE Parametric Sweep: {args.parameter}")
    print(f"  Morphology: {config.morphology}")
    print("=" * rule)
    print()
    print(
        f"  {args.parameter:>14} {'Knockdown':>12} {'Strength (MPa)':>16} "
        f"{'Damage':>10}{_FE_HEADINGS if show_fe else ''}"
    )
    print("-" * rule)

    for val, r in zip(values, results, strict=True):
        print(
            f"  {val:>14.4f} {r.analytical_knockdown:>12.4f} "
            f"{r.analytical_strength_MPa:>16.1f} {r.damage_index:>10.4f}"
            f"{_fe_cells(r) if show_fe else ''}"
        )

    print("=" * rule)
    _print_strength_note(config)
    if show_fe:
        _print_fe_note()

    if _write_batch_outputs(
        [
            (args.parameter, float(val), config.morphology, r)
            for val, r in zip(values, results, strict=True)
        ],
        args.output_json,
        args.output_csv,
        args.json_schema,
    ):
        sys.exit(1)


def _cmd_materials(args: argparse.Namespace) -> None:
    """Handle the ``materials`` subcommand."""
    from wrinklefe.core.material import MaterialLibrary

    lib = MaterialLibrary()
    names = lib.list_names()

    print("=" * 78)
    print("  WrinkleFE Material Library")
    print("=" * 78)
    print()
    print(f"  {'Name':<20} {'E1 (MPa)':>10} {'E2 (MPa)':>10} {'G12 (MPa)':>10} "
          f"{'Xc (MPa)':>10} {'gamma_Y':>8}")
    print("-" * 78)

    for name in names:
        mat = lib.get(name)
        print(
            f"  {mat.name:<20} {mat.E1:>10.0f} {mat.E2:>10.0f} {mat.G12:>10.0f} "
            f"{mat.Xc:>10.0f} {mat.gamma_Y:>8.4f}"
        )

    print("-" * 78)
    print(f"  Total: {len(names)} materials available")
    print()


# ====================================================================== #
# Entry point
# ====================================================================== #

def _cmd_converge(args: argparse.Namespace) -> None:
    """Handle the ``converge`` subcommand."""
    from wrinklefe.analysis import AnalysisConfig
    from wrinklefe.convergence import mesh_convergence_study

    material = _material_by_name(args.material)
    angles = _parse_angles(args.angles)

    try:
        config = AnalysisConfig(
            amplitude=args.amplitude,
            wavelength=args.wavelength,
            width=args.width,
            morphology=args.morphology,
            loading=args.loading,
            material=material,
            angles=angles,
            nx=args.nx,
            ny=args.ny,
            nz_per_ply=args.nz_per_ply,
            **({} if args.strain is None else {"applied_strain": args.strain}),
        )
    except (ValueError, NotImplementedError) as exc:
        print(f"error: invalid configuration: {exc}", file=sys.stderr)
        sys.exit(2)

    refine = tuple(a.strip() for a in args.refine.split(",") if a.strip())
    try:
        study = mesh_convergence_study(
            config,
            levels=args.levels,
            refine=refine,
            qoi=args.qoi,
            tolerance=args.tolerance,
        )
    except (ValueError, NotImplementedError) as exc:
        print(f"error: convergence study failed: {exc}", file=sys.stderr)
        sys.exit(1)

    print(study.summary())

    if args.save_plot is not None:
        failed: list[str] = []
        with _exporting("--save-plot", failed):
            _save_figure(study.plot().figure, args.save_plot)
            print(f"\nConvergence plot saved to: {args.save_plot}")
        if failed:
            sys.exit(1)


def _parse_distribution_specs(specs: list[str]) -> dict:
    """Parse ``--distribution FIELD:DIST:P1:P2`` specs for ``stochastic``.

    Returns a ``{field: (dist, p1, p2)}`` mapping in exactly the tuple form
    :func:`wrinklefe.stochastic.probabilistic_analysis` accepts
    (``("normal", mean, std)`` / ``("uniform", lo, hi)`` /
    ``("lognormal", mu, sigma)``). Any malformed spec is a fatal CLI error
    (exit 2) with a clear message rather than a deep traceback.
    """
    dists: dict = {}
    for spec in specs:
        parts = spec.split(":")
        if len(parts) != 4:
            print(
                f"error: --distribution {spec!r} must be "
                "'FIELD:DIST:P1:P2' (e.g. 'amplitude:normal:0.5:0.05')",
                file=sys.stderr,
            )
            sys.exit(2)
        field, kind, p1, p2 = (p.strip() for p in parts)
        kind = kind.lower()
        if not field:
            print(
                f"error: --distribution {spec!r} has an empty field name",
                file=sys.stderr,
            )
            sys.exit(2)
        if kind not in ("normal", "uniform", "lognormal"):
            print(
                f"error: --distribution {spec!r}: unknown distribution "
                f"{kind!r}; expected normal, uniform or lognormal",
                file=sys.stderr,
            )
            sys.exit(2)
        try:
            a, b = float(p1), float(p2)
        except ValueError:
            print(
                f"error: --distribution {spec!r}: P1/P2 ({p1!r}, {p2!r}) "
                "must be numbers",
                file=sys.stderr,
            )
            sys.exit(2)
        if field in dists:
            print(
                f"error: --distribution field {field!r} given more than once",
                file=sys.stderr,
            )
            sys.exit(2)
        dists[field] = (kind, a, b)
    return dists


def _cmd_stochastic(args: argparse.Namespace) -> None:
    """Handle the ``stochastic`` subcommand (issue #375 CLI exposure of #301)."""
    from wrinklefe.analysis import AnalysisConfig
    from wrinklefe.stochastic import probabilistic_analysis

    if args.config is not None:
        try:
            base = AnalysisConfig.load(args.config)
        except (OSError, ValueError, ImportError) as exc:
            print(f"error: could not load --config: {exc}", file=sys.stderr)
            sys.exit(2)
    else:
        base = AnalysisConfig()

    distributions = _parse_distribution_specs(args.distribution)

    try:
        prob = probabilistic_analysis(
            base,
            distributions,
            n_samples=args.n_samples,
            seed=args.seed,
            method=args.method,
            analytical_only=args.analytical_only,
            n_workers=args.parallel,
            # The FE values of each sample are only in its results.
            keep_results=not args.analytical_only,
        )
    except (ValueError, TypeError) as exc:
        print(f"error: stochastic analysis failed: {exc}", file=sys.stderr)
        sys.exit(2)

    print(prob.summary())
    if prob.results is not None:
        _print_fe_sample_statistics(prob.results)

    if _write_stochastic_outputs(prob, args.output_json, args.output_csv):
        sys.exit(1)


def _print_fe_sample_statistics(results: Sequence[AnalysisResults]) -> None:
    """Print the spread of the FE retentions over the samples."""
    strength, modulus = zip(*(_fe_retentions(r) for r in results), strict=True)
    for label, column in (
        ("FE strength retention:", strength), ("FE modulus retention:", modulus),
    ):
        values = [value for value in column if value is not None]
        if not values:
            print(f"  {label:<24}not available for any sample")
            continue
        p5, p50, p95 = np.percentile(values, [5.0, 50.0, 95.0])
        missing = len(column) - len(values)
        print(
            f"  {label:<24}mean={np.mean(values):.4f}  P5={p5:.4f}  "
            f"P50={p50:.4f}  P95={p95:.4f}"
            + (f"  ({missing} not available)" if missing else "")
        )
    _print_fe_note()


def _write_stochastic_outputs(prob, output_json, output_csv) -> list[str]:
    """Write stochastic percentiles + per-sample data to JSON and/or CSV.

    Returns the options whose file could not be written.
    """
    import csv
    import json

    from wrinklefe.analysis import strength_basis

    failed: list[str] = []
    percentiles = [1.0, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 99.0]
    input_names = sorted(prob.input_samples)
    basis = strength_basis(prob.base_config.angles)
    # One (strength, modulus) retention pair per sample when the FE ran.
    fe_retentions = (
        None if prob.results is None
        else [_fe_retentions(r) for r in prob.results]
    )

    if output_json is not None:
        payload = {
            "n_samples": prob.n_samples,
            "seed": prob.seed,
            "method": prob.method,
            "analytical_only": prob.analytical_only,
            "knockdown": {
                "mean": prob.knockdown_mean,
                "std": prob.knockdown_std,
                "percentiles": {
                    str(q): float(prob.knockdown_percentile(q))
                    for q in percentiles
                },
            },
            "strength_basis": basis,
            "strength_MPa": {
                "mean": prob.strength_mean,
                "std": prob.strength_std,
                "percentiles": {
                    str(q): float(prob.strength_percentile(q))
                    for q in percentiles
                },
            },
            "samples": {
                "knockdown": [float(x) for x in prob.knockdown],
                "strength_MPa": [float(x) for x in prob.strength_MPa],
                "modulus_knockdown": [
                    float(x) for x in prob.modulus_knockdown
                ],
                **{
                    f"input_{name}": [
                        float(x) for x in prob.input_samples[name]
                    ]
                    for name in input_names
                },
            },
        }
        if fe_retentions is not None:
            payload["samples"].update(
                fe_strength_retention=[pair[0] for pair in fe_retentions],
                fe_modulus_retention=[pair[1] for pair in fe_retentions],
            )
        with _exporting("--output-json", failed):
            path = Path(output_json)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"\nResults written to: {path}")

    if output_csv is not None:
        fieldnames = [
            *(f"input_{name}" for name in input_names),
            "knockdown", "strength_MPa", "modulus_knockdown",
            "strength_basis", "knockdown_basis",
            "fe_strength_retention", "fe_modulus_retention",
        ]
        with _exporting("--output-csv", failed):
            path = Path(output_csv)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for i in range(prob.n_samples):
                    row: dict[str, str | float | None] = {
                        f"input_{name}": repr(float(prob.input_samples[name][i]))
                        for name in input_names
                    }
                    row["knockdown"] = repr(float(prob.knockdown[i]))
                    row["strength_MPa"] = repr(float(prob.strength_MPa[i]))
                    row["strength_basis"] = basis
                    row["knockdown_basis"] = "analytical"
                    row["modulus_knockdown"] = repr(
                        float(prob.modulus_knockdown[i])
                    )
                    if fe_retentions is not None:
                        (row["fe_strength_retention"],
                         row["fe_modulus_retention"]) = fe_retentions[i]
                    writer.writerow(row)
            print(f"\nResults written to: {path}")
    return failed


def _cmd_critical(args: argparse.Namespace) -> None:
    """Handle the ``critical`` subcommand (issue #280).

    Exit codes follow the file's convention: ``2`` when the user handed
    us something we cannot use, ``1`` when the inputs were valid but the
    search produced no answer (including a solver blow-up) or an output
    file could not be written, ``0`` only on a converged,
    forward-verified result.
    """
    from wrinklefe.analysis import (
        AnalysisConfig,
        check_field_in_use,
        replace_config,
    )
    from wrinklefe.goalseek import find_critical_value

    # Pre-flight the search flags before burning any compute (#298).
    if args.bracket is not None and args.bracket[0] >= args.bracket[1]:
        print(
            f"error: --bracket LO ({args.bracket[0]}) must be less than "
            f"HI ({args.bracket[1]})",
            file=sys.stderr,
        )
        sys.exit(2)
    if args.scan_points < 3:
        print(
            f"error: --scan-points must be >= 3 (got {args.scan_points})",
            file=sys.stderr,
        )
        sys.exit(2)
    if args.analytical_only is False:
        print(
            "warning: FE root-finding runs about 25 full solves; expect "
            "several minutes.",
            file=sys.stderr,
        )

    present = vars(args)
    geometry: dict = {}
    for name in _CRITICAL_CONFIG_FLAGS:
        if name not in present:
            continue
        value = getattr(args, name)
        if name == "material":
            geometry["material"] = _material_by_name(value)
        elif name == "angles":
            geometry["angles"] = _parse_angles(value)
        else:
            geometry[name] = value
    geometry["verbose"] = args.verbose

    try:
        if args.config is not None:
            base = AnalysisConfig.load(args.config)
            config = replace_config(
                base, **_strain_follows_loading(base, geometry)
            )
        else:
            config = AnalysisConfig(**geometry)
            if "width" in geometry:
                check_field_in_use(config, "width")
    except (OSError, ValueError, KeyError, ImportError,
            NotImplementedError) as exc:
        print(f"error: invalid configuration: {exc}", file=sys.stderr)
        sys.exit(2)

    # --output-csv needs the per-evaluation results; --output-json only
    # embeds them on the analytical path, where they are cheap (an FE
    # result carries mesh and field arrays).
    keep_results = args.output_csv is not None or (
        args.output_json is not None and args.analytical_only is not False
    )
    if args.output_csv is not None and args.analytical_only is False:
        print(
            "warning: --output-csv retains every FE result in memory "
            "(~25 meshes).",
            file=sys.stderr,
        )

    try:
        result = find_critical_value(
            config,
            parameter=args.parameter,
            target_knockdown=args.target_knockdown,
            target_strength_MPa=args.target_strength_MPa,
            objective=args.objective,
            bracket=(
                None if args.bracket is None
                else (args.bracket[0], args.bracket[1])
            ),
            max_value=args.max_value,
            scan_points=args.scan_points,
            rtol=args.rtol,
            analytical_only=args.analytical_only,
            keep_results=keep_results,
        )
    except (AttributeError, TypeError, NotImplementedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
    except ValueError as exc:
        # Input errors from the goal-seek's validation phase are the
        # user's problem (2); a LinAlgError from a forward solve is a
        # ValueError subclass but is an analysis failure (1).
        code = 1 if isinstance(exc, np.linalg.LinAlgError) else 2
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(code)
    except Exception as exc:  # pragma: no cover - exercised via tests/CLI
        print(f"error: critical-value search failed: {exc}", file=sys.stderr)
        sys.exit(1)

    _print_critical_banner(result, config)

    if result.status != "converged":
        print(f"error: {result.message}", file=sys.stderr)

    failed: list[str] = []
    if args.save_config is not None and result.critical_config is not None:
        with _exporting("--save-config", failed):
            result.critical_config.save(args.save_config)
            print(f"Critical configuration written to: {args.save_config}")

    if args.save_plot is not None:
        with _exporting("--save-plot", failed):
            _save_figure(result.plot().figure, args.save_plot)
            print(f"\nSearch plot saved to: {args.save_plot}")

    failed += _write_critical_outputs(
        result, config, args.output_json, args.output_csv, args.json_schema
    )

    sys.exit(0 if result.status == "converged" and not failed else 1)


def _print_critical_banner(result, config) -> None:
    """Print the search banner, the scan table and the answer."""
    path = "Analytical path" if result.analytical_only else "FE path"
    print("=" * 60)
    print(f"  WrinkleFE Critical-Value Search: {result.parameter}")
    print(
        f"  Morphology: {config.morphology} | Loading: {config.loading} "
        f"| {path}"
    )
    print("=" * 60)
    print()
    unit = " MPa" if result.target_is_strength else ""
    print(
        f"  Objective: {result.objective_name} >= {result.target:.4f}"
        f"{unit}   (direction: {result.direction})"
    )
    if getattr(result, "caveat", None):
        print("  CAVEAT: " + str(result.caveat))
    print(
        f"  Range:     [{result.bounds[0]:.6f}, {result.bounds[1]:.6f}]  "
        f"(lower: {result.bounds_source[0]}, "
        f"upper: {result.bounds_source[1]})"
    )
    spacing = "log-spaced" if result.log_spaced else "linear-spaced"
    print(
        f"  Scan:      {len(result.scan_values)} points, {spacing}, "
        f"{result.sign_changes} sign change"
        f"{'' if result.sign_changes == 1 else 's'}"
    )
    print()
    # An MPa value is the laminate's strength only when a strength was
    # searched for (find_critical_value then requires a UD layup).
    def strength_cell(ev: GoalSeekEvaluation) -> str:
        return f"{ev.strength_MPa:>16.1f} " if result.target_is_strength else ""

    heading = f"{'Strength (MPa)':>16} " if result.target_is_strength else ""
    print(f"  {result.parameter:>14} {'Knockdown':>12} {heading}  phase")
    print("-" * 60)
    for value, ev in zip(result.scan_values, result.scan_evaluations(), strict=True):
        print(
            f"  {value:>14.4f} {ev.knockdown:>12.4f} "
            f"{strength_cell(ev)}  {ev.phase}"
        )
    if result.critical_value is not None:
        # The answer itself, marked so it stands out from the scan grid.
        final = result.evaluations[-1]
        print(
            f"->{final.value:>14.4f} {final.knockdown:>12.4f} "
            f"{strength_cell(final)}  {final.phase}"
        )
    print("-" * 60)
    print()
    if result.status == "converged":
        extreme = "Largest" if result.direction == "decreasing" else "Smallest"
        print(
            f"  {extreme} acceptable {result.parameter}: "
            f"{result.critical_value:.6f}"
        )
        print(
            f"  Achieved {result.objective_name}:  "
            f"{result.achieved_objective:.6f}  "
            f"(target {result.target:.6f}, rtol {result.rtol:.1e})"
        )
        # The visible proof of the safe-side back-off: never format this
        # to fewer digits than rtol implies.
        print(
            f"  Criterion satisfied: {result.objective_name} "
            f"{result.achieved_objective:.6f} >= {result.target:.6f}"
        )
        if result.message:
            print(f"  Note: {result.message}")
        if result.target_is_strength and result.pristine_reference_MPa:
            print(
                f"  Equivalent knockdown target: "
                f"{result.target / result.pristine_reference_MPa:.6f} "
                f"(pristine reference "
                f"{result.pristine_reference_MPa:.1f} MPa)"
            )
    else:
        print(f"  Status: {result.status} -- no acceptance limit returned")
    print(
        f"  Forward-model evaluations: {result.n_evaluations}   "
        f"({result.runtime_s:.2f} s)"
    )
    print("=" * 60)


def _write_critical_outputs(
    result, config, output_json: str | None, output_csv: str | None,
    json_schema: str = "legacy",
) -> list[str]:
    """Write the critical-value search result to JSON and/or CSV.

    ``json_schema`` sets the layout of the per-run ``runs`` entries.
    Returns the options whose file could not be written."""
    import json

    failed: list[str] = []
    if output_json is not None:
        payload = {
            "parameter": result.parameter,
            "objective": result.objective_name,
            "target": float(result.target),
            "target_is_strength": bool(result.target_is_strength),
            "direction": result.direction,
            "status": result.status,
            "message": result.message,
            "caveat": getattr(result, "caveat", None),
            "critical_value": (
                None if result.critical_value is None
                else float(result.critical_value)
            ),
            "critical_value_root": (
                None if result.critical_value_root is None
                else float(result.critical_value_root)
            ),
            "achieved_objective": (
                None if result.achieved_objective is None
                else float(result.achieved_objective)
            ),
            "achieved_knockdown": (
                None if result.achieved_knockdown is None
                else float(result.achieved_knockdown)
            ),
            "achieved_strength_MPa": (
                None if result.achieved_strength_MPa is None
                else float(result.achieved_strength_MPa)
            ),
            "pristine_reference_MPa": (
                None if result.pristine_reference_MPa is None
                else float(result.pristine_reference_MPa)
            ),
            "bounds": [float(b) for b in result.bounds],
            "bounds_source": list(result.bounds_source),
            "scan_values": [float(v) for v in result.scan_values],
            "scan_objectives": [float(v) for v in result.scan_objectives],
            "sign_changes": int(result.sign_changes),
            "log_spaced": bool(result.log_spaced),
            "rtol": float(result.rtol),
            "analytical_only": bool(result.analytical_only),
            "n_evaluations": int(result.n_evaluations),
            "runtime_s": float(result.runtime_s),
            "critical_config": (
                None if result.critical_config is None
                else result.critical_config.to_dict()
            ),
            "evaluations": [
                {
                    "index": int(ev.index),
                    "value": float(ev.value),
                    "objective": float(ev.objective),
                    "knockdown": float(ev.knockdown),
                    "strength_MPa": float(ev.strength_MPa),
                    "residual": float(ev.residual),
                    "phase": ev.phase,
                    "runtime_s": float(ev.runtime_s),
                }
                for ev in result.evaluations
            ],
        }
        with _exporting("--output-json", failed):
            if result.results is not None:
                payload["runs"] = [
                    _per_run_json(r, json_schema) for r in result.results
                ]
            path = Path(output_json)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"\nResults written to: {path}")
            if result.results is not None:
                _announce_legacy_json(json_schema, not result.analytical_only)

    if output_csv is not None and result.results is not None:
        # Delegate to the shared batch writer so the row schema matches
        # 'sweep' / 'compare' / 'analyze' exactly.
        failed += _write_batch_outputs(
            [
                (result.parameter, float(ev.value), config.morphology, run)
                for ev, run in zip(result.evaluations, result.results, strict=True)
            ],
            None,
            output_csv,
        )
    return failed


def _configure_logging(verbose: bool) -> None:
    """Attach a stderr handler to the package logger for ``--verbose``.

    The library itself never configures handlers (standard logging
    etiquette); the CLI is the application, so handler setup lives here.
    Without ``--verbose`` the logger is left untouched and the default
    output is unchanged.
    """
    if not verbose:
        return
    pkg_logger = logging.getLogger("wrinklefe")
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(levelname)s %(name)s: %(message)s")
    )
    pkg_logger.addHandler(handler)
    pkg_logger.setLevel(logging.DEBUG)


def main(argv: Sequence[str] | None = None) -> None:
    """Main CLI entry point.

    Parameters
    ----------
    argv : sequence of str, optional
        Command-line arguments.  If ``None``, uses ``sys.argv[1:]``.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    _configure_logging(getattr(args, "verbose", False))
    _check_output_paths(args)

    handlers = {
        "analyze": _cmd_analyze,
        "compare": _cmd_compare,
        "sweep": _cmd_sweep,
        "converge": _cmd_converge,
        "stochastic": _cmd_stochastic,
        "critical": _cmd_critical,
        "materials": _cmd_materials,
    }

    handler = handlers.get(args.command)
    if handler is None:
        parser.print_help()
        sys.exit(1)

    handler(args)


if __name__ == "__main__":
    main()
