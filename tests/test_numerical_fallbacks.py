"""Fallbacks catch numerical failures, not programming errors (issue #511).

Four places in the library caught every ``Exception`` and carried on:

* the laminate-level failure report, which logged one line and left
  ``failure_report`` as ``None``, so a bug there removed the report and
  silently changed what the JSON export's ``load_factor`` means;
* the local and global modulus-retention estimates, which fall back to 1.0
  and set a ``*_failed`` flag;
* the optimiser refinement in ``WrinkleProfile.max_angle``.

Each now catches arithmetic errors, ``RuntimeError`` and ``ValueError``
(which ``LinAlgError`` subclasses).  A ``TypeError`` or ``AttributeError``
is a bug and propagates.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pytest

import wrinklefe.core.wrinkle as wrinkle_module
from wrinklefe.analysis import _NUMERICAL_ERRORS, AnalysisConfig, WrinkleAnalysis
from wrinklefe.core.wrinkle import GaussianSinusoidal
from wrinklefe.failure.evaluator import FailureEvaluator

QI = [0, 45, -45, 90, 90, -45, 45, 0]


def _raiser(error: Exception):
    def boom(*args, **kwargs):
        raise error
    return boom


def _run(**kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return WrinkleAnalysis(AnalysisConfig(angles=QI, **kwargs)).run()


def test_what_counts_as_numerical():
    for caught in (ZeroDivisionError, FloatingPointError, OverflowError,
                   RuntimeError, ValueError, np.linalg.LinAlgError):
        assert issubclass(caught, _NUMERICAL_ERRORS), caught
    for bug in (TypeError, AttributeError, KeyError, IndexError, NameError,
                AssertionError):
        assert not issubclass(bug, _NUMERICAL_ERRORS), bug


# ----------------------------------------------------------------------
# Laminate-level failure report (thermal analytical run: no FE needed)
# ----------------------------------------------------------------------

class TestLaminateReport:
    KWARGS = dict(analytical_only=True, delta_T=-155.0)

    @pytest.mark.parametrize(
        "error", [np.linalg.LinAlgError("singular"), ZeroDivisionError("x"),
                  ValueError("bad laminate")],
    )
    def test_numerical_failure_is_logged_with_a_traceback(
        self, monkeypatch, caplog, error
    ):
        monkeypatch.setattr(FailureEvaluator, "evaluate_laminate", _raiser(error))
        with caplog.at_level(logging.WARNING, logger="wrinklefe.analysis"):
            result = _run(**self.KWARGS)
        assert result.failure_report is None
        records = [r for r in caplog.records
                   if "Laminate-level (CLT) failure evaluation failed" in r.message]
        assert len(records) == 1 and records[0].exc_info is not None

    @pytest.mark.parametrize(
        "error", [TypeError("bug"), AttributeError("bug"), KeyError("bug")]
    )
    def test_programming_error_propagates(self, monkeypatch, error):
        monkeypatch.setattr(FailureEvaluator, "evaluate_laminate", _raiser(error))
        with pytest.raises(type(error)):
            _run(**self.KWARGS)

    def test_singular_laminate_stiffness_is_a_numerical_failure(
        self, monkeypatch, caplog
    ):
        """The load is found from the inverse ABD matrix, inside the same
        guard."""
        from wrinklefe.core.laminate import Laminate

        monkeypatch.setattr(
            Laminate, "abd_inverse", _raiser(np.linalg.LinAlgError("singular"))
        )
        with caplog.at_level(logging.WARNING, logger="wrinklefe.analysis"):
            result = _run(**self.KWARGS)
        assert result.failure_report is None


# ----------------------------------------------------------------------
# Modulus retention (FE run on a small mesh)
# ----------------------------------------------------------------------

class TestModulusRetention:
    KWARGS = dict(nx=8, ny=2)

    def test_numerical_failure_falls_back_and_is_flagged(self, monkeypatch):
        monkeypatch.setattr(
            WrinkleAnalysis, "_local_modulus_retention",
            _raiser(ZeroDivisionError("zero strain energy")),
        )
        result = _run(**self.KWARGS)
        assert result.modulus_retention == 1.0
        assert result.modulus_retention_failed is True

    @pytest.mark.parametrize("method", ["_local_modulus_retention",
                                        "_reaction_modulus"])
    def test_programming_error_propagates(self, monkeypatch, method):
        monkeypatch.setattr(WrinkleAnalysis, method, _raiser(TypeError("bug")))
        with pytest.raises(TypeError, match="bug"):
            _run(**self.KWARGS)


# ----------------------------------------------------------------------
# WrinkleProfile.max_angle
# ----------------------------------------------------------------------

class TestMaxAngle:
    def _profile(self):
        return GaussianSinusoidal(amplitude=0.4, wavelength=16.0, width=12.0)

    def test_optimiser_failure_keeps_the_grid_value(self, monkeypatch):
        expected = self._profile().max_angle()
        monkeypatch.setattr(
            wrinkle_module, "minimize_scalar", _raiser(RuntimeError("no bracket"))
        )
        # The 4096-point grid is within 1e-6 of the refined maximum.
        assert self._profile().max_angle() == pytest.approx(expected, rel=1e-6)

    def test_programming_error_propagates(self, monkeypatch):
        monkeypatch.setattr(
            wrinkle_module, "minimize_scalar", _raiser(TypeError("bug"))
        )
        with pytest.raises(TypeError, match="bug"):
            self._profile().max_angle()
