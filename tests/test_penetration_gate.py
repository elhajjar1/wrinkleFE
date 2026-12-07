"""Tests for the two-parameter (theta, D/T) penetration-gate model (D.3)."""

from __future__ import annotations

import numpy as np
import pytest

from wrinklefe.core.penetration_gate import (
    GATE_LI2024_MOULDED,
    GATE_LI2025_VACBAG,
    GateParameters,
    angle_floor,
    calibrate_gate,
    penetration_gate_kd,
    position_factor,
    predict_from_geometry,
)

# Full F grid including the position case S-A-2 (theta, D/T, z, KD).
F_GRID_POS = [
    (10.3, 0.122, 0.5, 0.891), (20.1, 0.122, 0.5, 0.629),
    (30.2, 0.122, 0.5, 0.472), (20.1, 0.081, 0.5, 0.943),
    (20.1, 0.041, 0.5, 1.000), (20.1, 0.122, 10.0 / 14.0, 0.981),
]

# Li (2024/2025) single-wrinkle grids, Datasets E and F (theta_deg, D/T, KD).
F_GRID = [
    (10.3, 0.122, 0.891), (20.1, 0.122, 0.629), (30.2, 0.122, 0.472),
    (20.1, 0.081, 0.943), (20.1, 0.041, 1.000),
]
E_GRID = [
    (4.9, 0.025, 0.907), (10.6, 0.026, 0.823), (16.0, 0.026, 0.758),
    (16.7, 0.056, 0.612), (15.8, 0.079, 0.523), (16.5, 0.083, 0.545),
    (14.2, 0.105, 0.506), (16.6, 0.042, 0.657), (15.9, 0.059, 0.558),
]


class TestGateParameters:
    def test_rejects_nonpositive(self):
        with pytest.raises(ValueError):
            GateParameters(gamma_Y=0.0, dt0=0.1, p=4.0)
        with pytest.raises(ValueError):
            GateParameters(gamma_Y=0.3, dt0=-1.0, p=4.0)


class TestGateModel:
    def test_shallow_limit_no_knockdown(self):
        # D/T -> 0 => gate S -> 0 => KD -> 1 regardless of angle.
        kd = penetration_gate_kd(30.0, 1e-6, GATE_LI2025_VACBAG)
        assert kd == pytest.approx(1.0, abs=1e-3)

    def test_deep_limit_is_angle_floor(self):
        # Large D/T => S = 1 => KD = KD_angle(theta).
        p = GATE_LI2025_VACBAG
        kd = penetration_gate_kd(20.0, 5.0, p)
        assert kd == pytest.approx(angle_floor(20.0, p.gamma_Y), rel=1e-6)

    def test_monotonic_in_penetration(self):
        # At fixed angle, deeper penetration cannot raise the knockdown.
        dts = np.linspace(0.0, 0.3, 20)
        kd = penetration_gate_kd(np.full_like(dts, 20.0), dts,
                                 GATE_LI2025_VACBAG)
        assert np.all(np.diff(kd) <= 1e-9)

    def test_monotonic_in_angle(self):
        # At fixed penetration, a steeper wrinkle knocks down at least as
        # much.
        ths = np.linspace(1.0, 40.0, 20)
        kd = penetration_gate_kd(ths, np.full_like(ths, 0.122),
                                 GATE_LI2025_VACBAG)
        assert np.all(np.diff(kd) <= 1e-9)

    def test_scalar_returns_float(self):
        assert isinstance(
            penetration_gate_kd(20.0, 0.1, GATE_LI2025_VACBAG), float
        )


def _mae_pass(grid, params):
    errs = [abs(penetration_gate_kd(th, dt, params) - kd) / kd
            for th, dt, kd in grid]
    return float(np.mean(errs)), sum(1 for e in errs if e <= 0.20)


class TestCalibration:
    def test_presets_reproduce_li_fits(self):
        # The shipped presets must hit the documented accuracy.
        mae_e, npass_e = _mae_pass(E_GRID, GATE_LI2024_MOULDED)
        mae_f, npass_f = _mae_pass(F_GRID, GATE_LI2025_VACBAG)
        assert mae_e < 0.05 and npass_e == len(E_GRID)
        assert mae_f < 0.10 and npass_f == len(F_GRID)

    def test_calibrate_recovers_good_fit(self):
        pytest.importorskip("scipy")
        th, dt, kd = zip(*F_GRID, strict=True)
        params = calibrate_gate(th, dt, kd, name="F_refit")
        mae, npass = _mae_pass(F_GRID, params)
        assert mae < 0.10 and npass == len(F_GRID)

    def test_gate_beats_angle_only_on_F(self):
        # The two-parameter gate must beat an angle-only fit on F (the
        # whole point of the (theta, D/T) model).
        mae_gate, _ = _mae_pass(F_GRID, GATE_LI2025_VACBAG)
        # Angle-only: dt0 tiny so S=1 everywhere (pure angle floor).
        angle_only = GateParameters(gamma_Y=GATE_LI2025_VACBAG.gamma_Y,
                                    dt0=1e-6, p=1.0)
        mae_angle, _ = _mae_pass(F_GRID, angle_only)
        assert mae_gate < mae_angle


class TestGeometryAndPipeline:
    def test_predict_from_geometry_matches_F_S_M_2(self):
        # A=0.75, L=12.9, 14 plies x 0.44 -> theta~20deg, D/T~0.122.
        kd = predict_from_geometry(0.75, 12.9, 14, 0.44, GATE_LI2025_VACBAG)
        assert kd == pytest.approx(0.629, abs=0.05)

    def test_pipeline_uses_gate(self):
        from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis
        from wrinklefe.core.material import MaterialLibrary
        mat = MaterialLibrary().get("AC318_S6C10_vacbag")
        common = dict(amplitude=0.75, wavelength=12.9, width=6.45,
                      morphology="graded", loading="compression",
                      material=mat, angles=[0.0] * 14, ply_thickness=0.44)
        gated = WrinkleAnalysis(
            AnalysisConfig(**common, penetration_gate=GATE_LI2025_VACBAG)
        ).run(analytical_only=True)
        baseline = WrinkleAnalysis(AnalysisConfig(**common)).run(
            analytical_only=True)
        # The gate result matches the standalone predictor and differs
        # from the Budiansky-Fleck baseline.
        assert gated.analytical_knockdown == pytest.approx(
            predict_from_geometry(0.75, 12.9, 14, 0.44, GATE_LI2025_VACBAG),
            abs=1e-6)
        assert gated.analytical_knockdown != pytest.approx(
            baseline.analytical_knockdown, abs=1e-3)
        assert gated.analytical_strength_MPa == pytest.approx(
            mat.Xc * gated.analytical_knockdown, rel=1e-6)

    def test_pipeline_rejects_bad_gate(self):
        from wrinklefe.analysis import AnalysisConfig
        with pytest.raises(ValueError):
            AnalysisConfig(penetration_gate="not a gate")


class TestPositionFactor:
    def test_factor_limits(self):
        # 1 at mid-plane, 0 at either surface.
        assert position_factor(0.5, GATE_LI2025_VACBAG) == pytest.approx(1.0)
        assert position_factor(0.0, GATE_LI2025_VACBAG) == pytest.approx(0.0)
        assert position_factor(1.0, GATE_LI2025_VACBAG) == pytest.approx(0.0)

    def test_factor_one_when_unset(self):
        # No position_q -> factor 1 everywhere (position-independent).
        g = GateParameters(0.5, 0.1, 4.0)  # position_q is None
        for z in (0.1, 0.5, 0.9):
            assert position_factor(z, g) == pytest.approx(1.0)

    def test_near_surface_is_milder(self):
        # Moving the wrinkle off mid-plane raises the knockdown (milder).
        mid = penetration_gate_kd(20.1, 0.122, GATE_LI2025_VACBAG, 0.5)
        above = penetration_gate_kd(20.1, 0.122, GATE_LI2025_VACBAG,
                                    10.0 / 14.0)
        assert above > mid

    def test_full_F_with_position(self):
        # All 6 F cases (incl. S-A-2) within +/-20 %.
        errs = [abs(penetration_gate_kd(th, dt, GATE_LI2025_VACBAG, z) - kd)
                / kd for th, dt, z, kd in F_GRID_POS]
        assert np.mean(errs) < 0.08
        assert all(e <= 0.20 for e in errs)

    def test_rejects_bad_position_q(self):
        with pytest.raises(ValueError):
            GateParameters(0.5, 0.1, 4.0, position_q=-1.0)


class TestGateMultiWrinkle:
    """Gate x AnalysisConfig.wrinkles interaction (issue #342).

    The gate previously read theta from the wrinkle specs but D/T from
    the leftover scalar ``cfg.amplitude`` — a silently wrong knockdown
    (0.98 instead of 0.64 on the repro below). The gate now evaluates
    per spec (theta_i, A_i/T, z_i from the spec's ply interface) and
    takes the weakest-link minimum.
    """

    @staticmethod
    def _cfg(wrinkles, **overrides):
        from wrinklefe.analysis import AnalysisConfig

        base = dict(
            angles=[0.0] * 14, ply_thickness=0.44, morphology="graded",
            loading="compression", penetration_gate=GATE_LI2025_VACBAG,
            wrinkles=wrinkles, analytical_only=True,
        )
        base.update(overrides)
        return AnalysisConfig(**base)

    @staticmethod
    def _kd(cfg) -> float:
        from wrinklefe.analysis import WrinkleAnalysis

        return float(
            WrinkleAnalysis(cfg).run(analytical_only=True)
            .analytical_knockdown
        )

    def test_issue_342_repro_uses_spec_amplitude(self):
        """The issue's exact repro: D/T must come from the spec
        (kd ~ 0.643), not the leftover scalar default (kd ~ 0.984)."""
        from wrinklefe.analysis import WrinkleSpec

        cfg = self._cfg([
            WrinkleSpec(amplitude=0.75, wavelength=12.9, width=6.45,
                        ply_interface=6, phase_offset=0.0),
        ])
        kd = self._kd(cfg)
        assert kd == pytest.approx(0.6427, abs=2e-4)
        assert kd < 0.7  # loudly not the stale-amplitude 0.98 value

    def test_single_spec_matches_scalar_gate_config(self):
        """One spec at the midplane boundary reproduces the scalar-config
        gate exactly (same theta, D/T and z)."""
        from wrinklefe.analysis import AnalysisConfig, WrinkleSpec

        kd_multi = self._kd(self._cfg([
            WrinkleSpec(amplitude=0.75, wavelength=12.9, width=6.45,
                        ply_interface=6),
        ]))
        scalar = AnalysisConfig(
            amplitude=0.75, wavelength=12.9, width=6.45,
            angles=[0.0] * 14, ply_thickness=0.44, morphology="graded",
            loading="compression", penetration_gate=GATE_LI2025_VACBAG,
            wrinkle_z_position=7.0 / 14.0,
            analytical_only=True,
        )
        assert kd_multi == pytest.approx(self._kd(scalar), rel=1e-12)

    def test_weakest_link_governs(self):
        """Adding a milder (near-surface) wrinkle must not raise the
        knockdown above the severe midplane wrinkle's own value."""
        from wrinklefe.analysis import WrinkleSpec

        severe = WrinkleSpec(amplitude=0.75, wavelength=12.9, width=6.45,
                             ply_interface=6)
        mild = WrinkleSpec(amplitude=0.75, wavelength=12.9, width=6.45,
                           ply_interface=9)
        kd_severe = self._kd(self._cfg([severe]))
        kd_mild = self._kd(self._cfg([mild]))
        kd_both = self._kd(self._cfg([mild, severe]))
        assert kd_mild > kd_severe
        assert kd_both == pytest.approx(kd_severe, rel=1e-12)

    def test_per_spec_position_factor_engaged(self):
        """A near-surface spec (interface 9 of 14 -> z = 10/14) rides the
        gate's P(z) to the measured S-A-2-style mildness."""
        from wrinklefe.analysis import WrinkleSpec

        kd = self._kd(self._cfg([
            WrinkleSpec(amplitude=0.75, wavelength=12.9, width=6.45,
                        ply_interface=9),
        ]))
        assert kd == pytest.approx(0.9812, abs=2e-4)

    def test_scalar_amplitude_is_ignored(self):
        """The leftover scalar amplitude/wavelength must have no effect
        on a multi-wrinkle gate knockdown."""
        from wrinklefe.analysis import WrinkleSpec

        spec = [WrinkleSpec(amplitude=0.75, wavelength=12.9, width=6.45,
                            ply_interface=6)]
        kd_default = self._kd(self._cfg(spec))
        kd_other = self._kd(
            self._cfg(spec, amplitude=1.9, wavelength=40.0, width=3.0)
        )
        assert kd_default == pytest.approx(kd_other, rel=1e-12)


class TestZPositionReachesEveryMorphology:
    """``wrinkle_z_position`` is gate-relevant regardless of morphology.

    The parameter's docstring, CLI help and README row all used to say it
    was "ignored for stack/convex/concave/uniform".  That is true only when
    no penetration gate is set: the gate branch in
    ``_apply_penetration_gate`` returns before any morphology dispatch and
    passes ``cfg.wrinkle_z_position`` straight into the position factor.

    Measured on the 14-ply UD vacuum-bag case from the README, the
    difference between z = 0.5 and z = 0.9 is 0.6427 vs 0.9999 knockdown —
    120 MPa of allowable, always in the non-conservative direction.  These
    tests pin that the coupling exists (so the docs cannot drift back to
    calling it inert) and that it vanishes when the gate is off.
    """

    @staticmethod
    def _knockdown(z, gate, morphology):
        from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis
        from wrinklefe.core.material import MaterialLibrary

        cfg = AnalysisConfig(
            amplitude=0.75, wavelength=12.9, width=6.45,
            morphology=morphology,
            material=MaterialLibrary().get("AC318_S6C10_vacbag"),
            angles=[0.0] * 14, ply_thickness=0.44,
            analytical_only=True,
            penetration_gate=gate,
            wrinkle_z_position=z,
        )
        # The gate's own value (``kink_band_knockdown`` on the gate path).
        # On `uniform` this is a whole-thickness wave at e/t ~ 0.13, so the
        # eccentric-column bending bound of issue #452 caps the final
        # ``analytical_knockdown`` at ~0.58 whatever z is: a separate
        # mechanism, pinned in tests/test_bending_bound.py.
        return WrinkleAnalysis(cfg).run(analytical_only=True).kink_band_knockdown

    @pytest.mark.parametrize(
        "morphology", ["uniform", "stack", "concave", "graded"]
    )
    def test_gate_makes_z_position_matter_on_every_morphology(self, morphology):
        from wrinklefe.core.penetration_gate import GATE_LI2025_VACBAG

        mid = self._knockdown(0.5, GATE_LI2025_VACBAG, morphology)
        off = self._knockdown(0.9, GATE_LI2025_VACBAG, morphology)
        assert off > 1.5 * mid, (
            f"{morphology}: gate position factor must respond to "
            f"wrinkle_z_position (got {mid:.4f} at z=0.5, {off:.4f} at z=0.9)"
        )

    @pytest.mark.parametrize("morphology", ["uniform", "stack"])
    def test_without_a_gate_z_position_is_genuinely_inert(self, morphology):
        """The half of the documented claim that IS true."""
        vals = [self._knockdown(z, None, morphology) for z in (0.1, 0.5, 0.9)]
        assert vals[0] == pytest.approx(vals[1], rel=1e-12)
        assert vals[1] == pytest.approx(vals[2], rel=1e-12)
