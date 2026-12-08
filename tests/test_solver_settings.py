"""Solver constructors reject settings that apply no load, fail nothing, or crash.

The settings were coerced with ``int()``/``float()`` and, apart from two
progressive-damage checks, never bounded.  Before this:

* ``NewtonRaphsonSolver(n_increments=0)`` applied no load and reported
  ``converged=True``; ``max_newton_iter=0`` crashed with an
  ``UnboundLocalError``; NaN tolerances were accepted.
* ``ProgressiveDamageSolver`` with a NaN ``applied_strain`` returned a
  peak stress of 0 (NaN passed the ``== 0.0`` check); a NaN
  ``fi_threshold`` failed no element and returned the elastic "peak"; a
  negative ``Gc_fiber`` was clamped by the snap-back guard; and
  ``max_equilibrium_iters=0`` raised an ``AssertionError``.
* ``ArcLengthSolver`` accepted a zero, negative or NaN arc length and zero
  step counts.

``AnalysisConfig`` already validates the settings it passes, so analysis
results are unchanged.
"""

from __future__ import annotations

import numpy as np
import pytest

from wrinklefe.core.laminate import Laminate
from wrinklefe.core.material import OrthotropicMaterial
from wrinklefe.core.mesh import WrinkleMesh
from wrinklefe.solver.arclength import ArcLengthSolver
from wrinklefe.solver.assembler import GlobalAssembler
from wrinklefe.solver.boundary import BoundaryHandler
from wrinklefe.solver.nonlinear import NewtonRaphsonSolver
from wrinklefe.solver.progressive_damage import ProgressiveDamageSolver

NON_FINITE = [np.nan, np.inf, -np.inf]


@pytest.fixture(scope="module")
def setup():
    lam = Laminate.from_angles([0, 90, 90, 0], OrthotropicMaterial(), 0.183)
    mesh = WrinkleMesh(lam, None, Lx=8.0, Ly=2.0, nx=4, ny=1).generate()
    return lam, mesh


def _newton(setup, **kw):
    lam, mesh = setup
    return NewtonRaphsonSolver(
        assembler=GlobalAssembler(mesh, lam),
        bc_handler=BoundaryHandler(mesh),
        boundary_conditions=BoundaryHandler.compression_bcs(
            mesh, applied_strain=-0.005
        ),
        **kw,
    )


def _arc(setup, **kw):
    lam, mesh = setup
    return ArcLengthSolver(
        GlobalAssembler(mesh, lam), BoundaryHandler(mesh), [], **kw
    )


def _progressive(setup, **kw):
    lam, mesh = setup
    return ProgressiveDamageSolver(
        mesh, lam, **{"applied_strain": -0.02, "n_increments": 3, **kw}
    )


class TestNewtonRaphson:
    @pytest.mark.parametrize("name", ["n_increments", "max_newton_iter"])
    def test_zero_count_is_rejected(self, setup, name):
        with pytest.raises(ValueError, match=f"{name} must be >= 1"):
            _newton(setup, **{name: 0})

    @pytest.mark.parametrize(
        "name", ["tol_residual", "tol_absolute", "tol_displacement"]
    )
    @pytest.mark.parametrize("value", [*NON_FINITE, -1e-6])
    def test_bad_tolerance_is_rejected(self, setup, name, value):
        with pytest.raises(ValueError, match=f"{name} must be finite and non-negative"):
            _newton(setup, **{name: value})

    def test_defaults_still_solve(self, setup):
        out = _newton(setup, n_increments=1).solve()
        assert out["converged"]
        assert np.abs(out["displacement"]).max() > 0


class TestArcLength:
    @pytest.mark.parametrize(
        "name, minimum",
        [("n_arc_steps", 1), ("max_newton_iter", 1), ("max_halvings_per_step", 0)],
    )
    def test_count_below_minimum_is_rejected(self, setup, name, minimum):
        with pytest.raises(ValueError, match=f"{name} must be >= {minimum}"):
            _arc(setup, **{name: minimum - 1})

    @pytest.mark.parametrize("value", [*NON_FINITE, 0.0, -0.1])
    def test_bad_arc_length_is_rejected(self, setup, value):
        with pytest.raises(ValueError, match="arc_length must be finite and positive"):
            _arc(setup, arc_length=value)

    @pytest.mark.parametrize("name", ["tol_residual", "tol_absolute"])
    def test_bad_tolerance_is_rejected(self, setup, name):
        with pytest.raises(ValueError, match=f"{name} must be finite"):
            _arc(setup, **{name: np.nan})

    def test_defaults_are_accepted(self, setup):
        assert _arc(setup, max_halvings_per_step=0).arc_length == 0.1


class TestProgressiveDamage:
    @pytest.mark.parametrize("value", NON_FINITE)
    def test_non_finite_strain_is_rejected(self, setup, value):
        with pytest.raises(ValueError, match="applied_strain must be finite"):
            _progressive(setup, applied_strain=value)

    def test_zero_strain_is_still_rejected(self, setup):
        with pytest.raises(ValueError, match="applied_strain must be non-zero"):
            _progressive(setup, applied_strain=0.0)

    @pytest.mark.parametrize("name", ["fi_threshold", "Gc_fiber"])
    @pytest.mark.parametrize("value", [*NON_FINITE, 0.0, -5.0])
    def test_bad_positive_setting_is_rejected(self, setup, name, value):
        with pytest.raises(ValueError, match=f"{name} must be finite and positive"):
            _progressive(setup, **{name: value})

    def test_non_finite_temperature_is_rejected(self, setup):
        with pytest.raises(ValueError, match="delta_T must be finite"):
            _progressive(setup, delta_T=np.nan)

    @pytest.mark.parametrize("name", ["n_increments", "max_equilibrium_iters"])
    def test_zero_count_is_rejected(self, setup, name):
        with pytest.raises(ValueError, match=f"{name} must be >= 1"):
            _progressive(setup, **{name: 0})
