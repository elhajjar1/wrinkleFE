"""``wrinklefe.analysis`` is a package (issue #509).

The 6,800-line ``analysis.py`` was split into private submodules as a pure
move: the closed-form models, the configuration, the checks it runs on
itself, the results, the FE failure report and the pipeline, itself in
five parts.  ``wrinklefe.analysis`` is still the one place to import from.
This module pins that:

1. every name the single module defined is still importable from the
   package, and so is everything it imported from the rest of wrinklefe;
2. the submodules depend on each other in one direction only;
3. the whole package logs under the name it always had.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

import wrinklefe.analysis as analysis

_PACKAGE_DIR = Path(analysis.__file__).parent

#: Functions, classes and constants ``analysis.py`` defined.
_DEFINED = """
    AnalysisConfig AnalysisResults CONFIG_VERSION ONSET_ESTIMATE_CAVEAT
    WrinkleAnalysis WrinkleSpec _ALPHA_CONF _A_REF _BETA_ANGLE
    _BETA_BLOCK _D0 _DEFAULT_STRAIN_MAGNITUDE _DELTA_T_MAX
    _FE_ONLY_FEATURES _FE_REPORT_CANDIDATES _FE_REPORT_FAILED_TOL
    _FE_REPORT_WIDENINGS _GAMMA_Y_FLOOR _GAMMA_Y_UD
    _NUMERICAL_ERRORS _N_PROFILE_PTS _RETENTION_DEGENERATE_RATIO
    _THETA_CRIT _UD_DOMINATED_FRACTION _UnsetStrain _confined_fraction
    _effective_gamma_Y _elements_failed_at _end_strain _fe_failure_report
    _free_thermal_strain _gate_from_jsonable
    _gate_to_jsonable _is_ud_dominated _is_unidirectional
    _iterative_solver_kwargs _laminate_modulus_knockdown
    _material_from_jsonable _material_to_jsonable
    _max_consecutive_zero_plies _mechanical_bcs
    _plane_stress_qbar_tilted
    _profile_modulus_knockdown _profile_proportional_kd
    _reaction_solve_duplicates_mechanical
    _reject_fe_only_under_analytical _replace_swept
    _resolve_sweep_workers _sweep_run_one _ud_kink_strain_budget
    _zero_ply_fraction estimate_wavelength_from_amplitude
""".split()

#: Added to a submodule since the split.
_ADDED_SINCE = """
    _PROGRESSIVE_RAMP_FACTOR _progressive_ramp_strain _GIIC_REF
    _check_closed_form_angles _REQUIRED_MATERIAL_KEYS
    _UNUSED_WITH_WRINKLES _mid_interfaces _wrinkle_geometry_lines
    check_field_in_use replace_config strength_basis PLY_STRENGTH_NOTE _brief
    _UD_BLEND_START _UD_BLEND_END _ud_blend_weight _layup_gamma_Y
    _peak_angle_gamma_Y NO_ZERO_PLY_BASIS NO_ZERO_PLY_CAVEAT
    _zero_ply_stiffness_share _N_STRENGTH_PTS
    _reject_closed_form_shape_on_fe _shape_geometry_lines
    _SIGMA33_RATIO_LIMIT
""".split()

#: The configuration's checks, one function per concern since the
#: 940-line ``AnalysisConfig._validate`` was split.
_VALIDATORS = """
    _validate_laminate _validate_wrinkle_geometry _validate_loading
    _validate_closed_form_shape _validate_placement _validate_mesh_and_solver
    _validate_analytical_model _validate_resin_pockets
    _validate_tool_flat _validate_vf_gradient
    _validate_progressive_damage _validate_czm _validate_wrinkle_list
""".split()

#: What ``analysis.py`` imported from the rest of the package, and which
#: was therefore importable from ``wrinklefe.analysis`` as well.
_IMPORTED_FROM_WRINKLEFE = """
    BoundaryHandler Cohesive8Element CohesiveProperties CzmDamageHistory
    CzmDamageRecorder FailureCriterion FailureEvaluator FieldResults
    GATE_PRESETS GateParameters GaussianSinusoidal GlobalAssembler
    Laminate LaminateFailureReport LoadState MORPHOLOGY_PHASES
    MaterialLibrary MeshData NewtonRaphsonSolver OrthotropicMaterial
    SINGLE_WRINKLE_MODES StaticSolver WrinkleConfiguration WrinkleMesh
    WrinklePlacement WrinkleProfile WrinkleSurface3D
    build_delamination_report insert_cohesive_interface
    make_initial_state parse_process penetration_gate_kd
    rotate_stiffness_3d tool_flat_amplitude_bounds validate_ply_angle
""".split()

#: Which sibling submodules each submodule may import from.
_MAY_IMPORT = {
    "_analytical": set(),
    "_wrinkle_spec": set(),
    "_validation": {"_wrinkle_spec"},
    "_config": {"_validation", "_wrinkle_spec"},
    "_results": {"_analytical", "_config"},
    "_fe_report": set(),
    # The pipeline, in the order its parts build on each other.
    "_common": {"_config"},
    "_mesh_zones": {"_common"},
    "_evaluation": {"_common", "_fe_report", "_mesh_zones", "_results"},
    "_czm_path": {"_common", "_evaluation", "_results"},
    "_analytical_path": {"_analytical", "_common", "_config", "_results"},
    "_pipeline": {
        "_analytical_path", "_common", "_config", "_czm_path", "_results",
        "_validation",
    },
}

#: The classes ``WrinkleAnalysis`` is assembled from since the 3,000-line
#: pipeline module was split, in the order of its MRO.
_PIPELINE_PARTS = """
    _CzmPathMixin _EvaluationMixin _MeshZonesMixin _AnalyticalPathMixin
    _AnalysisPart
""".split()


def test_the_public_api_is_where_it_was():
    from wrinklefe.analysis import (  # noqa: F401
        AnalysisConfig,
        AnalysisResults,
        WrinkleAnalysis,
        WrinkleSpec,
        estimate_wavelength_from_amplitude,
    )

    assert analysis.CONFIG_VERSION == 1
    assert "unvalidated" in analysis.ONSET_ESTIMATE_CAVEAT


@pytest.mark.parametrize("name", _DEFINED + _ADDED_SINCE)
def test_everything_the_single_module_defined_is_importable(name):
    assert hasattr(analysis, name), name


@pytest.mark.parametrize("name", _IMPORTED_FROM_WRINKLEFE)
def test_what_the_single_module_imported_is_still_reachable(name):
    """``from wrinklefe.analysis import LoadState`` worked before the
    split, so it has to work after it."""
    assert hasattr(analysis, name), name


def test_the_lists_above_are_not_stale():
    """A name added to a submodule has to be re-exported, or it exists
    only under a private path."""
    defined = set()
    for path in _PACKAGE_DIR.glob("_*.py"):
        if path.name == "__init__.py":
            continue
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                defined.add(node.name)
            elif isinstance(node, ast.Assign):
                defined.update(
                    t.id for t in node.targets if isinstance(t, ast.Name)
                )
            elif isinstance(node, ast.AnnAssign) and isinstance(
                node.target, ast.Name
            ):
                defined.add(node.target.id)
    defined.discard("logger")
    assert defined == (
        set(_DEFINED) | set(_ADDED_SINCE) | set(_VALIDATORS)
        | set(_PIPELINE_PARTS) | {"validate_config"}
    )


def test_a_name_is_one_object_by_either_path():
    for module, name in [
        ("_config", "AnalysisConfig"),
        ("_wrinkle_spec", "WrinkleSpec"),
        ("_config", "WrinkleSpec"),
        ("_validation", "validate_config"),
        ("_validation", "_reject_fe_only_under_analytical"),
        ("_results", "AnalysisResults"),
        ("_pipeline", "WrinkleAnalysis"),
        ("_analytical", "estimate_wavelength_from_amplitude"),
        ("_fe_report", "_fe_failure_report"),
    ]:
        submodule = importlib.import_module(f"wrinklefe.analysis.{module}")
        assert getattr(analysis, name) is getattr(submodule, name)


@pytest.mark.parametrize("module", sorted(_MAY_IMPORT))
def test_the_submodules_depend_on_each_other_one_way(module):
    """The configuration and the closed-form models stand alone; only the
    pipeline sees everything.  An import the other way is how a cycle
    starts."""
    tree = ast.parse((_PACKAGE_DIR / f"{module}.py").read_text())
    # An import under ``if TYPE_CHECKING:`` never runs, so it cannot start
    # a cycle: the checks annotate their argument as ``AnalysisConfig``
    # without importing the module that calls them.
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and ast.unparse(node.test) == "TYPE_CHECKING":
            node.body = []
    siblings = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "wrinklefe.analysis":
                siblings.add("the package itself")
            elif node.module.startswith("wrinklefe.analysis."):
                siblings.add(node.module.rsplit(".", 1)[1])
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("wrinklefe.analysis"):
                    siblings.add(alias.name)
    assert siblings <= _MAY_IMPORT[module]


def test_the_analysis_class_is_assembled_from_its_parts_in_order():
    """Each part inherits the one it calls into, so the order is fixed and
    no part needs a stub for another's methods."""
    names = [cls.__name__ for cls in analysis.WrinkleAnalysis.__mro__]
    assert names == ["WrinkleAnalysis", *_PIPELINE_PARTS, "object"]
    assert analysis.WrinkleAnalysis.__module__ == "wrinklefe.analysis._pipeline"


def test_every_method_is_defined_in_exactly_one_part():
    seen: dict[str, str] = {}
    for cls in analysis.WrinkleAnalysis.__mro__[:-1]:
        for name, value in vars(cls).items():
            if callable(value) or isinstance(value, staticmethod):
                assert name not in seen, (name, seen.get(name), cls.__name__)
                seen[name] = cls.__name__
    # The entry points stay on the class users import.
    for name in ("run", "compare_morphologies", "parametric_sweep"):
        assert seen[name] == "WrinkleAnalysis"
    assert len(seen) >= 30


def test_no_module_is_longer_than_the_issue_allows():
    """Issue #509 asks for modules of about 1,500 lines at most.  The
    single module was 6,845."""
    for path in _PACKAGE_DIR.glob("*.py"):
        assert len(path.read_text().splitlines()) < 1500, path.name


def test_no_submodule_was_left_out_of_the_dependency_table():
    found = {p.stem for p in _PACKAGE_DIR.glob("_*.py")} - {"__init__"}
    assert found == set(_MAY_IMPORT)


def test_the_package_logs_under_one_name():
    """Log filters and tests address ``wrinklefe.analysis``; a submodule
    logging as ``wrinklefe.analysis._pipeline`` would still propagate,
    but a record's name would change."""
    assert analysis.logger.name == "wrinklefe.analysis"
    for module in _MAY_IMPORT:
        submodule = importlib.import_module(f"wrinklefe.analysis.{module}")
        logger = getattr(submodule, "logger", None)
        if logger is not None:
            assert logger is analysis.logger
