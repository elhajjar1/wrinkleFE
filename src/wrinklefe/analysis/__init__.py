"""High-level analysis pipeline for wrinkled composite laminates.

Provides :class:`WrinkleAnalysis`, a one-stop orchestrator that chains:

1. Laminate definition (material + stacking sequence)
2. Wrinkle geometry and morphology configuration
3. Mesh generation
4. Static FE solve
5. Failure evaluation
6. Optional buckling analysis
7. Optional Monte Carlo / Jensen gap statistics

This module is the primary user-facing entry point for typical workflows.
All lower-level modules (core, elements, solver, failure, statistics) are
accessed through this pipeline.

Examples
--------
Minimal compression analysis::

    >>> from wrinklefe.analysis import WrinkleAnalysis, AnalysisConfig
    >>> config = AnalysisConfig(
    ...     amplitude=0.366, wavelength=16.0, width=12.0,
    ...     morphology="concave", loading="compression",
    ... )
    >>> analysis = WrinkleAnalysis(config)
    >>> result = analysis.run()  # doctest: +SKIP
    >>> print(result.summary())  # doctest: +SKIP

References
----------
- Elhajjar, R. (2025). Scientific Reports, 15:25977 (fat-tail statistics).
- Jin, L. et al. (2026). Thin-Walled Structures, 219:114237 (wrinkle geometry).
- Budiansky, B. & Fleck, N.A. (1993). J. Mech. Phys. Solids, 41(1), 183-211.
"""

from __future__ import annotations

import logging

# Every name the single-module ``analysis.py`` defined is re-exported,
# the private helpers included: tests and downstream code import them
# from here.
from wrinklefe.analysis._analytical import (  # noqa: F401
    _A_REF,
    _ALPHA_CONF,
    _BETA_ANGLE,
    _BETA_BLOCK,
    _D0,
    _GAMMA_Y_FLOOR,
    _GAMMA_Y_UD,
    _N_PROFILE_PTS,
    _N_STRENGTH_PTS,
    _THETA_CRIT,
    _UD_BLEND_END,
    _UD_BLEND_START,
    _UD_DOMINATED_FRACTION,
    NO_ZERO_PLY_BASIS,
    NO_ZERO_PLY_CAVEAT,
    ONSET_ESTIMATE_CAVEAT,
    PLY_STRENGTH_NOTE,
    _check_closed_form_angles,
    _confined_fraction,
    _effective_gamma_Y,
    _is_ud_dominated,
    _is_unidirectional,
    _laminate_modulus_knockdown,
    _layup_gamma_Y,
    _max_consecutive_zero_plies,
    _peak_angle_gamma_Y,
    _plane_stress_qbar_tilted,
    _profile_modulus_knockdown,
    _profile_proportional_kd,
    _ud_blend_weight,
    _ud_kink_strain_budget,
    _zero_ply_fraction,
    _zero_ply_stiffness_share,
    estimate_wavelength_from_amplitude,
    strength_basis,
)
from wrinklefe.analysis._analytical_path import (  # noqa: F401
    _GIIC_REF,
    _SIGMA33_RATIO_LIMIT,
    _AnalyticalPathMixin,
)
from wrinklefe.analysis._common import (  # noqa: F401
    _PROGRESSIVE_RAMP_FACTOR,
    _AnalysisPart,
    _end_strain,
    _free_thermal_strain,
    _iterative_solver_kwargs,
    _mechanical_bcs,
    _progressive_ramp_strain,
    _reaction_solve_duplicates_mechanical,
)
from wrinklefe.analysis._config import (  # noqa: F401
    _DEFAULT_STRAIN_MAGNITUDE,
    _REQUIRED_MATERIAL_KEYS,
    _UNUSED_WITH_WRINKLES,
    CONFIG_VERSION,
    AnalysisConfig,
    _brief,
    _gate_from_jsonable,
    _gate_to_jsonable,
    _material_from_jsonable,
    _material_to_jsonable,
    _mid_interfaces,
    _UnsetStrain,
    check_field_in_use,
    replace_config,
)
from wrinklefe.analysis._czm_path import _CzmPathMixin  # noqa: F401
from wrinklefe.analysis._evaluation import (  # noqa: F401
    _RETENTION_DEGENERATE_RATIO,
    _EvaluationMixin,
)
from wrinklefe.analysis._fe_report import (  # noqa: F401
    _FE_REPORT_CANDIDATES,
    _FE_REPORT_FAILED_TOL,
    _FE_REPORT_WIDENINGS,
    _NUMERICAL_ERRORS,
    _elements_failed_at,
    _fe_failure_report,
)
from wrinklefe.analysis._mesh_zones import _MeshZonesMixin  # noqa: F401
from wrinklefe.analysis._pipeline import (  # noqa: F401
    WrinkleAnalysis,
    _replace_swept,
    _resolve_sweep_workers,
    _sweep_run_one,
)
from wrinklefe.analysis._results import (  # noqa: F401
    AnalysisResults,
    _shape_geometry_lines,
    _wrinkle_geometry_lines,
)
from wrinklefe.analysis._validation import (  # noqa: F401
    _DELTA_T_MAX,
    _FE_ONLY_FEATURES,
    _reject_closed_form_shape_on_fe,
    _reject_fe_only_under_analytical,
    _validate_analytical_model,
    _validate_closed_form_shape,
    _validate_czm,
    _validate_laminate,
    _validate_loading,
    _validate_mesh_and_solver,
    _validate_placement,
    _validate_progressive_damage,
    _validate_resin_pockets,
    _validate_tool_flat,
    _validate_vf_gradient,
    _validate_wrinkle_geometry,
    _validate_wrinkle_list,
    validate_config,
)
from wrinklefe.analysis._wrinkle_spec import WrinkleSpec  # noqa: F401

# What the single module imported from the rest of the package was
# reachable as ``wrinklefe.analysis.<name>`` too (``LoadState``,
# ``OrthotropicMaterial``, ...). Kept, so an import written against the
# old module still works.
from wrinklefe.core.cohesive_mesh import insert_cohesive_interface  # noqa: F401
from wrinklefe.core.laminate import Laminate, LoadState  # noqa: F401
from wrinklefe.core.layup import validate_ply_angle  # noqa: F401
from wrinklefe.core.material import MaterialLibrary, OrthotropicMaterial  # noqa: F401
from wrinklefe.core.mesh import MeshData, WrinkleMesh  # noqa: F401
from wrinklefe.core.morphology import (  # noqa: F401
    CLOSED_FORM_SHAPES,
    MORPHOLOGY_PHASES,
    SINGLE_WRINKLE_MODES,
    WrinkleConfiguration,
    WrinklePlacement,
    tool_flat_amplitude_bounds,
)
from wrinklefe.core.penetration_gate import (  # noqa: F401
    GATE_PRESETS,
    GateParameters,
    penetration_gate_kd,
)
from wrinklefe.core.process import parse_process  # noqa: F401

# Experimental, and only exported from here: no analysis path uses it
# (tests/test_short_beam.py checks that).
from wrinklefe.core.short_beam import screen_short_beam  # noqa: F401
from wrinklefe.core.transforms import rotate_stiffness_3d  # noqa: F401
from wrinklefe.core.wrinkle import (  # noqa: F401
    GaussianSinusoidal,
    WrinkleProfile,
    WrinkleSurface3D,
)
from wrinklefe.elements.cohesive8 import (  # noqa: F401
    Cohesive8Element,
    CohesiveProperties,
    make_initial_state,
)
from wrinklefe.failure.base import FailureCriterion  # noqa: F401
from wrinklefe.failure.delamination import build_delamination_report  # noqa: F401
from wrinklefe.failure.evaluator import FailureEvaluator, LaminateFailureReport  # noqa: F401
from wrinklefe.solver.assembler import GlobalAssembler  # noqa: F401
from wrinklefe.solver.boundary import BoundaryHandler  # noqa: F401
from wrinklefe.solver.czm_history import CzmDamageHistory, CzmDamageRecorder  # noqa: F401
from wrinklefe.solver.nonlinear import NewtonRaphsonSolver  # noqa: F401
from wrinklefe.solver.results import FieldResults  # noqa: F401
from wrinklefe.solver.static import StaticSolver  # noqa: F401

#: The package's one logger. The submodules ask for it by name, so every
#: record still comes from ``wrinklefe.analysis``.
logger = logging.getLogger(__name__)
