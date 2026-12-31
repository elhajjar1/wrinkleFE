"""The configuration's checks, one function per concern (issue #509).

``AnalysisConfig._validate`` was a single 940-line method.  It is now
``wrinklefe.analysis._validation``: twelve functions, called in the order
the method ran them.  The move was pure, and this module pins the two
things a later edit could break without any existing test noticing:

1. the order of the checks, which decides the error a user sees when
   several fields are wrong;
2. that each check sits in the function named for its concern, so the
   functions can be read, and called, on their own.
"""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import pytest

import wrinklefe.analysis as analysis
from wrinklefe.analysis import AnalysisConfig, WrinkleSpec
from wrinklefe.analysis import _validation as validation

_ORDER = [
    "_validate_laminate",
    "_validate_wrinkle_geometry",
    "_validate_loading",
    "_validate_closed_form_shape",
    "_validate_placement",
    "_validate_mesh_and_solver",
    "_validate_analytical_model",
    "_validate_resin_pockets",
    "_validate_tool_flat",
    "_validate_vf_gradient",
    "_validate_progressive_damage",
    "_validate_czm",
    "_validate_wrinkle_list",
]

# One field per concern, set to a value its check refuses.
_ONE_BAD_FIELD = [
    ("_validate_laminate", "angles", [400.0] + [0.0] * 23, "angles"),
    ("_validate_wrinkle_geometry", "amplitude", -1.0, "amplitude"),
    ("_validate_wrinkle_geometry", "wavelength", 0.0, "wavelength"),
    ("_validate_wrinkle_geometry", "morphology", "wavy", "morphology"),
    ("_validate_wrinkle_geometry", "decay_floor", 1.5, "decay_floor"),
    ("_validate_wrinkle_geometry", "amplitude_profile", "cubic", "amplitude_profile"),
    ("_validate_wrinkle_geometry", "transverse_span", -2.0, "transverse_span"),
    ("_validate_loading", "loading", "shear", "loading"),
    ("_validate_loading", "applied_strain", float("inf"), "applied_strain"),
    ("_validate_loading", "delta_T", 5000.0, "delta_T"),
    ("_validate_closed_form_shape", "wrinkled_face", "left", "wrinkled_face"),
    ("_validate_closed_form_shape", "strip_plies_above", 3, "strip_plies_above"),
    ("_validate_placement", "interface_1", 999, "interface_1"),
    ("_validate_mesh_and_solver", "nx", 0, "nx"),
    ("_validate_mesh_and_solver", "solver", "magic", "solver"),
    ("_validate_mesh_and_solver", "iterative_maxiter", 0, "iterative_maxiter"),
    ("_validate_analytical_model", "kink_band_quadratic_coeff", float("nan"),
     "kink_band_quadratic_coeff"),
    ("_validate_analytical_model", "penetration_gate", "strict", "penetration_gate"),
    ("_validate_analytical_model", "manufacturing_process", "knitting",
     "manufacturing_process"),
    ("_validate_resin_pockets", "enable_resin_pocket", "yes", "enable_resin_pocket"),
    ("_validate_resin_pockets", "surface_pocket_side", "left", "surface_pocket_side"),
    ("_validate_tool_flat", "surface_transition_plies", 0, "surface_transition_plies"),
    ("_validate_tool_flat", "tool_flat_free_face_fraction", 2.0,
     "tool_flat_free_face_fraction"),
    ("_validate_vf_gradient", "enable_vf_gradient", 1, "enable_vf_gradient"),
    ("_validate_vf_gradient", "vf_max", 1.5, "vf_max"),
    ("_validate_progressive_damage", "progressive_n_increments", 0,
     "progressive_n_increments"),
    ("_validate_progressive_damage", "progressive_residual_factor", 2.0,
     "progressive_residual_factor"),
    ("_validate_czm", "czm_law", "exponential", "czm_law"),
    ("_validate_czm", "czm_GIc", -0.1, "czm_GIc"),
    ("_validate_czm", "czm_newton_tol", 0.0, "czm_newton_tol"),
    ("_validate_wrinkle_list", "wrinkles", [], "wrinkles"),
]


@pytest.fixture
def cfg() -> AnalysisConfig:
    return AnalysisConfig()


def _calls(function_name: str) -> list[str]:
    tree = ast.parse(Path(validation.__file__).read_text())
    (function,) = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == function_name
    ]
    return [
        statement.value.func.id
        for statement in function.body
        if isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Call)
        and isinstance(statement.value.func, ast.Name)
    ]


# ----------------------------------------------------------------------
# 1. The order
# ----------------------------------------------------------------------

def test_the_checks_run_in_the_order_the_method_ran_them():
    assert _calls("validate_config") == _ORDER


def test_validate_config_does_nothing_but_call_the_checks():
    tree = ast.parse(Path(validation.__file__).read_text())
    (function,) = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "validate_config"
    ]
    assert ast.get_docstring(function)
    assert len(function.body) == 1 + len(_ORDER)


def test_the_config_method_hands_over_to_validate_config():
    import inspect

    source = inspect.getsource(AnalysisConfig._validate)
    assert source.rstrip().endswith("validate_config(self)")


@pytest.mark.parametrize(
    "fields, reported",
    [
        # geometry before mesh
        ({"amplitude": -1.0, "nx": 0}, "amplitude"),
        # geometry before loading
        ({"amplitude": -1.0, "loading": "shear"}, "amplitude"),
        # loading before mesh
        ({"loading": "shear", "nx": 0}, "loading"),
        # mesh before cohesive zones
        ({"nx": 0, "czm_GIc": -1.0}, "nx"),
        # progressive damage before cohesive zones
        ({"progressive_n_increments": 0, "czm_law": "exponential"},
         "progressive_n_increments"),
        # cohesive zones before the wrinkle list
        ({"czm_law": "exponential", "wrinkles": []}, "czm_law"),
        # the laminate before everything
        ({"angles": [400.0] + [0.0] * 23, "amplitude": -1.0}, "angles"),
    ],
)
def test_the_earlier_concern_is_the_error_reported(fields, reported):
    with pytest.raises(ValueError) as excinfo:
        AnalysisConfig(**fields)
    message = str(excinfo.value)
    assert f"AnalysisConfig.{reported}" in message
    for other in set(fields) - {reported}:
        assert f"AnalysisConfig.{other} " not in message


# ----------------------------------------------------------------------
# 2. Each check is where its name says
# ----------------------------------------------------------------------

def test_a_valid_config_passes_every_check_on_its_own(cfg):
    for name in _ORDER:
        assert getattr(validation, name)(cfg) is None
    assert validation.validate_config(cfg) is None


@pytest.mark.parametrize(
    "check, field, value, named",
    _ONE_BAD_FIELD,
    ids=[f"{check[10:]}-{field}" for check, field, _, _ in _ONE_BAD_FIELD],
)
def test_a_bad_field_is_refused_by_its_own_check_and_no_other(
    cfg, check, field, value, named
):
    setattr(cfg, field, value)
    with pytest.raises(ValueError, match=named):
        getattr(validation, check)(cfg)
    for other in _ORDER:
        if other != check:
            getattr(validation, other)(cfg)
    with pytest.raises(ValueError, match=named):
        validation.validate_config(cfg)


def test_a_material_that_is_not_a_card_is_a_type_error(cfg):
    cfg.material = "IM7_8552"
    with pytest.raises(TypeError, match="AnalysisConfig.material"):
        validation._validate_laminate(cfg)


def test_the_wrinkle_list_check_accepts_real_specs(cfg):
    cfg.wrinkles = [WrinkleSpec(0.2, 10.0, 5.0, ply_interface=3)]
    validation._validate_wrinkle_list(cfg)
    cfg.wrinkles = [WrinkleSpec(0.2, 10.0, 5.0, ply_interface=len(cfg.angles))]
    with pytest.raises(ValueError, match="ply_interface"):
        validation._validate_wrinkle_list(cfg)
    cfg.wrinkles = [(0.2, 10.0, 5.0, 3)]
    with pytest.raises(ValueError, match="must be a WrinkleSpec"):
        validation._validate_wrinkle_list(cfg)


def test_the_process_check_still_normalises_the_field(cfg):
    """The one check that writes: a process given by another spelling is
    stored as its canonical value."""
    from wrinklefe.core.process import ManufacturingProcess

    member = next(iter(ManufacturingProcess))
    cfg.manufacturing_process = member.value.upper()
    validation._validate_analytical_model(cfg)
    assert cfg.manufacturing_process == member.value


def test_an_fe_only_feature_on_the_analytical_path_is_a_loading_error(cfg):
    """The guard shared with ``WrinkleAnalysis.run`` is called from the
    loading check, where the method had it."""
    cfg.analytical_only = True
    cfg.enable_czm = True
    with pytest.raises(ValueError, match="requires the FE path"):
        validation._validate_loading(cfg)
    validation._validate_czm(cfg)


# ----------------------------------------------------------------------
# 3. The package after the move
# ----------------------------------------------------------------------

def test_the_moved_names_are_one_object_by_either_path():
    assert analysis.validate_config is validation.validate_config
    assert analysis._DELTA_T_MAX == validation._DELTA_T_MAX == 1000.0
    assert analysis._FE_ONLY_FEATURES is validation._FE_ONLY_FEATURES
    assert (
        analysis._reject_fe_only_under_analytical
        is validation._reject_fe_only_under_analytical
    )


def test_wrinkle_spec_is_the_class_the_config_stores():
    from wrinklefe.analysis import _config, _wrinkle_spec

    assert WrinkleSpec is _wrinkle_spec.WrinkleSpec is _config.WrinkleSpec
    assert dataclasses.is_dataclass(WrinkleSpec)
    cfg = AnalysisConfig(wrinkles=[WrinkleSpec(0.2, 10.0, 5.0, ply_interface=3)])
    assert isinstance(cfg.wrinkles[0], WrinkleSpec)


@pytest.mark.parametrize("module", ["_config", "_validation", "_wrinkle_spec"])
def test_neither_half_is_longer_than_the_issue_allows(module):
    """Issue #509 asks for modules of about 1,500 lines at most; the
    configuration was 2,170 with its checks inside it."""
    path = Path(analysis.__file__).parent / f"{module}.py"
    assert len(path.read_text().splitlines()) < 1500
