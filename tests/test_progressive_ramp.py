"""The automatic progressive-damage ramp follows the loading (issue #531).

Left to itself (``progressive_max_strain=None``) the load-stepping solver
ramps to 1.8 times the fibre failure strain so that the ramp brackets the
peak load.  The failure strain used was the **compressive** one whatever
the loading.  IM7/8552 fails at 0.70 % in compression and 1.36 % in
tension, so a tension ramp ended at 1.26 %: a pristine baseline never
failed, its reported "strength" was the stress at the end of the ramp, and
the knockdown divided by a number that was not a strength.

The ramp is now sized from ``Xt / E1`` in tension.  Compression ramps are
the same number to the last bit, and the pipeline and
``validation/size_aware_fe_study.py`` size theirs with one function.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from wrinklefe.analysis import (
    _PROGRESSIVE_RAMP_FACTOR,
    AnalysisConfig,
    WrinkleAnalysis,
    _progressive_ramp_strain,
)
from wrinklefe.core.laminate import Laminate
from wrinklefe.core.material import MaterialLibrary
from wrinklefe.solver.progressive_damage import ProgressiveDamageResult

_ROOT = Path(__file__).resolve().parents[1]
_LIBRARY = MaterialLibrary()
_MATERIALS = sorted(_LIBRARY.list_names())


def _config(material_name: str, loading: str, **kwargs) -> AnalysisConfig:
    return AnalysisConfig(
        material=_LIBRARY.get(material_name), loading=loading,
        angles=[0.0, 45.0, 90.0, -45.0, -45.0, 90.0, 45.0, 0.0], **kwargs,
    )


def _laminate(cfg: AnalysisConfig) -> Laminate:
    return Laminate.from_angles(cfg.angles, cfg.material, cfg.ply_thickness)


class TestRampStrain:
    def test_the_factor_is_what_it_was(self):
        assert _PROGRESSIVE_RAMP_FACTOR == 1.8

    @pytest.mark.parametrize("name", _MATERIALS)
    def test_tension_is_sized_from_the_tensile_failure_strain(self, name):
        cfg = _config(name, "tension")
        material = cfg.material
        ramp = _progressive_ramp_strain(cfg, _laminate(cfg))
        assert ramp == 1.8 * (material.Xt / material.E1)
        # the point of the ramp: it passes the strain at which fibres fail
        assert ramp > material.Xt / material.E1

    @pytest.mark.parametrize("name", _MATERIALS)
    def test_compression_is_the_same_number_to_the_last_bit(self, name):
        """``1.8 * (Xc / E1)``, in that order: the expression the pipeline
        used before, which differs from ``1.8 * Xc / E1`` in the last bit
        for some materials."""
        cfg = _config(name, "compression")
        material = cfg.material
        eps_f = material.Xc / material.E1
        assert _progressive_ramp_strain(cfg, _laminate(cfg)) == -(1.8 * eps_f)

    def test_the_old_tension_ramp_stopped_short_for_im7_8552(self):
        material = _LIBRARY.get("IM7_8552")
        old = 1.8 * material.Xc / material.E1
        assert old == pytest.approx(0.0126, abs=1e-4)
        assert old < material.Xt / material.E1 == pytest.approx(
            0.01357, abs=1e-5
        )

    @pytest.mark.parametrize(
        "loading, sign", [("tension", 1.0), ("compression", -1.0)]
    )
    def test_an_explicit_end_strain_wins(self, loading, sign):
        cfg = _config("IM7_8552", loading, progressive_max_strain=0.025)
        assert _progressive_ramp_strain(cfg, _laminate(cfg)) == sign * 0.025

    @pytest.mark.parametrize("strain", [0.001, 0.004, 0.02])
    def test_the_applied_strain_sets_only_the_sign(self, strain):
        """The ramp does not scale with ``applied_strain``; the linear
        solve uses that, the ramp has its own end."""
        material = _LIBRARY.get("IM7_8552")
        tension = _config("IM7_8552", "tension", applied_strain=strain)
        compression = _config(
            "IM7_8552", "compression", applied_strain=-strain
        )
        assert _progressive_ramp_strain(
            tension, _laminate(tension)
        ) == 1.8 * (material.Xt / material.E1)
        assert _progressive_ramp_strain(
            compression, _laminate(compression)
        ) == -(1.8 * (material.Xc / material.E1))

    def test_it_is_sized_from_the_first_ply(self):
        """As before: the first ply's material sets the ramp."""
        stiff, soft = _LIBRARY.get("IM7_8552"), _LIBRARY.get("S2_GLASS_EPOXY")
        cfg = _config("IM7_8552", "tension")
        laminate = Laminate.from_angles([0.0, 0.0], soft, 0.183)
        assert _progressive_ramp_strain(cfg, laminate) == 1.8 * (
            soft.Xt / soft.E1
        )
        assert soft.Xt / soft.E1 != stiff.Xt / stiff.E1


class TestReachedPeak:
    """``ProgressiveDamageResult.reached_peak``: did the load come down
    before the ramp ended?  The pipeline's status and the validation
    study's ledger rows both read it."""

    def test_a_load_that_came_down_peaked(self):
        result = ProgressiveDamageResult(
            peak_stress=420.0,
            history=[(0.01, 300.0), (0.02, 420.0), (0.03, 250.0)],
        )
        assert result.reached_peak is True

    def test_a_load_still_rising_did_not(self):
        result = ProgressiveDamageResult(
            peak_stress=420.0,
            history=[(0.01, 300.0), (0.02, 380.0), (0.03, 420.0)],
        )
        assert result.reached_peak is False

    def test_a_first_failure_load_above_every_sample_is_a_peak(self):
        """A pristine coupon fails between two increments: the
        interpolated first-failure load is the peak, and the samples
        after it are lower."""
        result = ProgressiveDamageResult(
            peak_stress=2326.0,
            history=[(0.012, 2057.0), (0.014, 240.0), (0.016, 274.0)],
        )
        assert result.reached_peak is True

    def test_rounding_in_the_last_sample_is_not_a_peak(self):
        last = 420.0
        result = ProgressiveDamageResult(
            peak_stress=last * (1.0 + 1.0e-12),
            history=[(0.01, 300.0), (0.02, last)],
        )
        assert result.reached_peak is False

    def test_no_history_is_not_a_peak(self):
        assert ProgressiveDamageResult(peak_stress=0.0).reached_peak is False


class TestCaveat:
    """What goes out beside every progressive-damage number."""

    def test_it_says_tension_is_not_validated(self):
        from wrinklefe.io.export import PROGRESSIVE_DAMAGE_CAVEAT

        assert "All of that is in compression." in PROGRESSIVE_DAMAGE_CAVEAT
        assert (
            "In tension it has not been validated as a strength"
            in PROGRESSIVE_DAMAGE_CAVEAT
        )
        assert "number of load increments" in PROGRESSIVE_DAMAGE_CAVEAT
        assert "without reaching a peak" in PROGRESSIVE_DAMAGE_CAVEAT

    def test_the_calibration_it_quotes_is_a_compression_one(self):
        """The crack-band calibration the caveat quotes is run by
        ``validation/validate_li_progressive.py``, which loads its
        coupons in compression."""
        source = (
            _ROOT / "validation" / "validate_li_progressive.py"
        ).read_text()
        assert "applied_strain=-target" in source


class TestOneFunction:
    """The pipeline and the validation study cannot drift apart: neither
    spells the rule out for itself."""

    @pytest.mark.parametrize("path", [
        "src/wrinklefe/analysis/_pipeline.py",
        "validation/size_aware_fe_study.py",
    ])
    def test_the_caller_uses_the_helper(self, path):
        source = (_ROOT / path).read_text()
        tree = ast.parse(source)
        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_progressive_ramp_strain"
        ]
        assert len(calls) == 1
        # ... and no longer has its own "1.8 x" expression in code
        constants = [
            node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and node.value == 1.8
        ]
        assert constants == []


def _run(loading: str, angles, **kwargs):
    return WrinkleAnalysis(AnalysisConfig(
        amplitude=0.3, wavelength=12.0, width=8.0, morphology="stack",
        loading=loading, material=_LIBRARY.get("IM7_8552"),
        angles=angles, ply_thickness=0.183,
        domain_length=24.0, domain_width=4.0, nx=10, ny=2, nz_per_ply=1,
        enable_progressive_damage=True, progressive_n_increments=16,
        **kwargs,
    )).run()


@pytest.mark.slow
class TestEndToEnd:
    def test_a_unidirectional_baseline_in_tension_reports_xt(self):
        """The acceptance case of issue #531."""
        result = _run("tension", [0.0] * 8)
        material = _LIBRARY.get("IM7_8552")
        assert result.progressive_pristine_strength_MPa == pytest.approx(
            material.Xt, rel=1e-3
        )
        assert result.progressive_reached_peak is True
        assert result.progressive_status["pristine"][
            "failed_at_increment"
        ] is not None
        assert result.progressive_warnings() == []
        # 2,160 MPa and a knockdown of 0.488 before: the end of the ramp
        assert result.progressive_knockdown == pytest.approx(
            result.progressive_strength_MPa / material.Xt, rel=1e-3
        )

    def test_the_default_matches_the_same_ramp_set_by_hand(self):
        material = _LIBRARY.get("IM7_8552")
        default = _run("tension", [0.0] * 8)
        by_hand = _run(
            "tension", [0.0] * 8,
            progressive_max_strain=1.8 * (material.Xt / material.E1),
        )
        assert default.progressive_history == by_hand.progressive_history
        assert (
            default.progressive_strength_MPa
            == by_hand.progressive_strength_MPa
        )

    def test_compression_is_the_same_ramp_as_before(self):
        material = _LIBRARY.get("IM7_8552")
        result = _run("compression", [0.0] * 8)
        last_strain = result.progressive_history[-1][0]
        assert abs(last_strain) == pytest.approx(
            1.8 * (material.Xc / material.E1), rel=1e-12
        )
        assert result.progressive_reached_peak is True
