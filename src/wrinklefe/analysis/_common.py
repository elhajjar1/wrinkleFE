"""What every part of the pipeline shares.

The base of the classes ``WrinkleAnalysis`` is assembled from, and the
small helpers more than one of them uses to set up an FE solve: the
iterative solver's options, the end displacement with a thermal load,
and the mechanical boundary conditions.

Import from :mod:`wrinklefe.analysis`, not from this module.
"""

from __future__ import annotations

import logging

from wrinklefe.analysis._config import (
    AnalysisConfig,
)
from wrinklefe.core.laminate import Laminate, LoadState
from wrinklefe.core.mesh import MeshData
from wrinklefe.solver.boundary import BoundaryHandler

# One logger for the whole package: the name predates the split, and
# log filters and tests address it.
logger = logging.getLogger("wrinklefe.analysis")


class _AnalysisPart:
    """What each part of the pipeline can rely on: the configuration.

    ``WrinkleAnalysis`` is assembled from several classes, one per
    concern, so that no module holds the whole pipeline.  They are not
    used on their own.
    """

    config: AnalysisConfig


def _iterative_solver_kwargs(cfg: AnalysisConfig) -> dict:
    """Map the iterative-solver ``AnalysisConfig`` fields to
    :class:`~wrinklefe.solver.static.StaticSolver` keyword arguments.

    The controls are inert on the direct path but are threaded through
    every solver built from ``cfg`` so the iterative path is fully driven
    by the config (issue #265).
    """
    return {
        "iterative_rtol": cfg.iterative_rtol,
        "iterative_maxiter": cfg.iterative_maxiter,
        "ilu_drop_tol": cfg.ilu_drop_tol,
        "ilu_fill_factor": cfg.ilu_fill_factor,
        "preconditioner": cfg.preconditioner,
    }


def _free_thermal_strain(cfg: AnalysisConfig, laminate: Laminate) -> float:
    """Axial strain the flat laminate takes when it cools freely.

    Its mid-plane ``eps_x`` by lamination theory under ``delta_T`` and no
    load: the strain a coupon with free ends has before any load is
    applied.  Zero without a thermal load.

    ``applied_strain`` is the strain applied to that cooled, free coupon
    (issue #505), so a displacement-controlled solve holds its loaded end
    at ``(applied_strain + this) * length``.  Holding it at
    ``applied_strain * length`` instead restrains the contraction and
    leaves out the residual stress it sets up: about 32 MPa in the
    0-degree plies of a quasi-isotropic IM7/8552 laminate at -155 deg C.

    The wrinkled coupon is given the same end displacement as its flat
    baseline.  Its own free contraction differs from the flat laminate's
    only through the fibre angle over the wrinkle, a second-order effect.
    """
    if cfg.delta_T == 0.0:
        return 0.0
    return float(
        laminate.midplane_strains(LoadState(delta_T=cfg.delta_T))[0]
    )


def _end_strain(cfg: AnalysisConfig, laminate: Laminate) -> float:
    """Strain the loaded end is displaced by, from the stress-free length:
    ``applied_strain`` on top of the free thermal strain."""
    return float(cfg.applied_strain) + _free_thermal_strain(cfg, laminate)


def _mechanical_bcs(
    cfg: AnalysisConfig, mesh: MeshData, laminate: Laminate
) -> list:
    """Boundary conditions for the mechanical load the config asks for.

    ``AnalysisConfig.load_state`` (issue #275), when set, is the whole
    mechanical load: its resultants become the self-equilibrated traction
    set of
    :meth:`~wrinklefe.solver.boundary.BoundaryHandler.load_state_to_bcs`.
    Otherwise the uniaxial displacement BCs from ``applied_strain`` are
    used.  With a thermal load the loaded end is displaced by
    :func:`_end_strain`, so the strain is applied to the cooled, free
    coupon; without one this is ``applied_strain``, bit-identical to
    before.

    Shared by the wrinkled run and its pristine retention baseline so the
    two are always solved under the same load.
    """
    if cfg.load_state is not None:
        return BoundaryHandler.load_state_to_bcs(cfg.load_state, mesh)
    return BoundaryHandler.compression_bcs(
        mesh, applied_strain=_end_strain(cfg, laminate)
    )


def _reaction_solve_duplicates_mechanical(cfg: AnalysisConfig) -> bool:
    """Would the reaction-modulus solve just redo the mechanical solve?

    ``_reaction_modulus`` solves its own compression problem to get the
    global reaction. That problem is the *same* one the run has already
    solved exactly when two things hold:

    - ``delta_T == 0``. ``_reaction_modulus`` is deliberately
      thermal-free (it reports a modulus, and a cure residual would show
      up as a spurious stiffness change -- issue #273 Stage 2), so a
      thermal run's mechanical solve carries a load vector the reaction
      solve must not have. The stiffness is the same either way; only
      the displacement differs.
    - ``load_state is None``. Otherwise ``_mechanical_bcs`` returns the
      traction set of the load state (issue #275) rather than the
      uniaxial ``compression_bcs`` the reaction solve uses.

    The CZM path needs no test here: it returns from ``run`` before
    retention factors are computed, so its Newton displacement never
    reaches this code.

    Measured on a 2,560-element run with both conditions true, the two
    solves produce a bit-identical displacement field (max |du| = 0.0)
    and a stiffness with no differing entries.
    """
    return cfg.delta_T == 0.0 and cfg.load_state is None
