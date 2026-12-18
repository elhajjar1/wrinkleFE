"""The laminate-level failure report is evaluated at the applied load.

``AnalysisResults.failure_report`` is first-ply failure of the flat
(pristine) laminate by classical lamination theory.  Its load used to be a
nominal ``Nx = applied_strain * 1000`` N/mm, marked "approximate" in the
code: for a typical laminate about 1 % of the load the applied strain
implies.  So the exported ``load_factor`` was around 200, the per-ply
failure indices around 0.004, and neither referred to the applied strain.
With ``load_state`` set, the report ignored it.

The load is now the uniaxial resultant that strains the mid-plane by
``applied_strain`` (or the ``load_state``), so a load factor of 0.70 means
the pristine laminate's first ply fails at 70 % of the applied strain.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis
from wrinklefe.core.laminate import LoadState
from wrinklefe.core.material import MaterialLibrary
from wrinklefe.failure.evaluator import FailureEvaluator
from wrinklefe.io.results import (
    FIRST_PLY_FAILURE_BASIS,
    SCHEMA_VERSION,
    results_to_dict,
)

QI = [0, 45, -45, 90, 90, -45, 45, 0]


def _analysis(**kwargs) -> WrinkleAnalysis:
    base = dict(amplitude=0.366, wavelength=16.0, width=12.0, angles=QI,
                material=MaterialLibrary().get("IM7_8552"),
                ply_thickness=0.183)
    base.update(kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return WrinkleAnalysis(AnalysisConfig(**base))


def _report(analysis: WrinkleAnalysis):
    lam = analysis._build_laminate()
    return FailureEvaluator.default_criteria().evaluate_laminate(
        lam, analysis._clt_load_state(lam)
    )


class TestTheLoad:
    @pytest.mark.parametrize("strain, loading", [(-0.01, "compression"),
                                                 (-0.004, "compression"),
                                                 (0.006, "tension")])
    def test_strains_the_mid_plane_by_the_applied_strain(self, strain, loading):
        analysis = _analysis(applied_strain=strain, loading=loading)
        lam = analysis._build_laminate()
        load = analysis._clt_load_state(lam)
        assert lam.midplane_strains(load)[0] == pytest.approx(strain, rel=1e-12)
        assert (load.Ny, load.Nxy, load.Mx, load.My, load.Mxy) == (0,) * 5

    def test_unsymmetric_laminate_too(self):
        """With bending-extension coupling the compliance is the full
        inverse-ABD entry, not 1 / A11."""
        analysis = _analysis(angles=[0, 0, 45, 90], applied_strain=-0.003)
        lam = analysis._build_laminate()
        assert not lam.is_symmetric
        load = analysis._clt_load_state(lam)
        assert lam.midplane_strains(load)[0] == pytest.approx(-0.003, rel=1e-12)

    def test_is_the_load_state_when_one_is_given(self):
        state = LoadState(Nx=-800.0, Nxy=250.0)
        analysis = _analysis(load_state=state, delta_T=-100.0)
        load = analysis._clt_load_state(analysis._build_laminate())
        assert (load.Nx, load.Ny, load.Nxy) == (-800.0, 0.0, 250.0)
        assert load.delta_T == -100.0
        # The config's own state is not modified.
        assert state.delta_T == 0.0


class TestTheReport:
    def test_ud_compression_fails_at_the_compressive_strength(self):
        """For a UD laminate the answer is known: sigma_11 = E1 * strain, and
        LaRC05 kinks a pristine ply at exactly -Xc."""
        mat = MaterialLibrary().get("IM7_8552")
        analysis = _analysis(angles=[0] * 8, applied_strain=-0.004)
        fpf = _report(analysis).fpf["larc05"]
        assert fpf["mode"] == "fiber_kinking"
        assert fpf["load_factor"] == pytest.approx(
            mat.Xc / (mat.E1 * 0.004), rel=1e-6
        )

    def test_ud_tension_fails_at_the_tensile_strength(self):
        mat = MaterialLibrary().get("IM7_8552")
        analysis = _analysis(angles=[0] * 8, applied_strain=0.004,
                             loading="tension")
        fpf = _report(analysis).fpf["larc05"]
        assert fpf["mode"] == "fiber_tension"
        assert fpf["load_factor"] == pytest.approx(
            mat.Xt / (mat.E1 * 0.004), rel=1e-6
        )

    def test_load_factor_is_a_factor_on_the_applied_strain(self):
        """Half the strain, twice the load factor: both name the same
        failure strain."""
        full = _report(_analysis(applied_strain=-0.01)).fpf["larc05"]
        half = _report(_analysis(applied_strain=-0.005)).fpf["larc05"]
        assert half["load_factor"] == pytest.approx(
            2.0 * full["load_factor"], rel=1e-9
        )
        # A quasi-isotropic IM7/8552 laminate: first ply fails at 0.70 %.
        assert 0.01 * full["load_factor"] == pytest.approx(0.0070, abs=0.0003)

    def test_does_not_depend_on_the_wrinkle(self):
        """It is the pristine laminate: label it, do not read it as the
        wrinkled answer."""
        small = _report(_analysis(amplitude=0.1))
        large = _report(_analysis(amplitude=0.8))
        np.testing.assert_array_equal(
            small.ply_failure_indices["larc05"],
            large.ply_failure_indices["larc05"],
        )


@pytest.fixture(scope="module")
def payload():
    analysis = _analysis(nx=10, ny=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = analysis.run(analytical_only=False)
    return results_to_dict(result), _report(analysis)


class TestTheExport:
    def test_first_ply_failure_names_its_basis(self, payload):
        data, _ = payload
        assert data["schema_version"] == SCHEMA_VERSION
        # The basis key arrived in schema 1.8.
        assert tuple(map(int, SCHEMA_VERSION.split("."))) >= (1, 8)
        assert data["first_ply_failure"]["basis"] == FIRST_PLY_FAILURE_BASIS
        assert FIRST_PLY_FAILURE_BASIS == "pristine_laminate_clt"

    def test_values_are_at_the_applied_load(self, payload):
        data, report = payload
        expected = report.fpf["larc05"]["load_factor"]
        assert data["first_ply_failure"]["load_factor"] == pytest.approx(
            expected, rel=1e-12
        )
        # Order one, not the ~200 the nominal load gave.
        assert 0.3 < data["first_ply_failure"]["load_factor"] < 3.0
        assert max(row["max_FI"] for row in data["per_ply"]) > 0.3

    def test_analytical_run_has_no_first_ply_failure(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = _analysis(analytical_only=True).run()
        data = results_to_dict(result)
        assert data["first_ply_failure"] is None
        assert data["analytical"]["analytical_knockdown"] == pytest.approx(
            result.analytical_knockdown
        )

    @pytest.mark.parametrize("analytical_only", [True, False])
    def test_there_is_no_top_level_load_factor(self, analytical_only):
        """Until schema 2.0 one key held the pristine laminate's first-ply
        load factor on an FE run and the analytical knockdown on an
        analytical one.  Both are of order one, so the number did not say
        which it was.  Each is read by its own name now (issue #512)."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = _analysis(analytical_only=analytical_only).run()
        data = results_to_dict(result)
        assert "load_factor" not in data
        assert int(data["schema_version"].split(".")[0]) >= 2
