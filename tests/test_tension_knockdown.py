"""The analytical tension knockdown on steep wrinkles (issue #454).

Dataset M (Elhajjar & Shams 2016) showed the two-mechanism tension
model collapsing on steep wrinkles (pre-floor KD 0.01-0.44 against a
measured 0.40-0.78) with the compression floor setting every
prediction, unsafely. These tests pin the three corrections that stop
the collapse at its source and the removal of the floor:

1. a graded ply's curvature decays with the same factor as its angle;
2. each interlaminar traction is bounded by its interface strength;
3. the in-situ shear strength is never below the lamina S12;
4. the tension KD no longer depends on the compression strain budget.
"""

from __future__ import annotations

import math

import pytest

import wrinklefe.analysis._analytical_path as analytical_path
from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis
from wrinklefe.core.material import MaterialLibrary

_ML = MaterialLibrary()
_MD = [0, 45, 90, -45, 0, 45, -45, 0]
_MD = _MD + _MD[::-1]


def _cfg(**overrides) -> AnalysisConfig:
    """Dataset M-MD-1-like coupon: steep (30 deg) graded wrinkle."""
    kw = dict(
        amplitude=0.8, wavelength=8.7062, width=4.6, morphology="graded",
        loading="tension", material=_ML.get("T700GC_2510_AGATE"),
        angles=_MD, ply_thickness=0.152, analytical_only=True,
    )
    kw.update(overrides)
    return AnalysisConfig(**kw)


def _kd0(theta: float, cfg: AnalysisConfig, scale: float = 1.0) -> float:
    kd, _ = WrinkleAnalysis._tension_knockdown_analytical(
        theta, cfg, _return_kd0_only=True, amplitude_scale=scale)
    return kd


def test_a_flat_graded_ply_carries_no_crest_curvature():
    """A ply the grading leaves flat (B_p = 0: zero angle AND zero
    amplitude) keeps its full strength. Before #454 it was charged the
    crest curvature and its KD_oop (0.175 here)."""
    cfg = _cfg()
    assert _kd0(0.0, cfg, scale=0.0) == 1.0
    # The peak ply is unchanged by the scale argument's default.
    theta = math.atan(2 * math.pi * cfg.amplitude / cfg.wavelength)
    assert _kd0(theta, cfg) == _kd0(theta, cfg, scale=1.0)


def test_ply_curvature_scales_the_interlaminar_stress():
    """At a fixed angle, halving the ply's amplitude can only raise (or
    keep) its knockdown: less curvature, less interlaminar stress."""
    cfg = _cfg(amplitude=0.1, wavelength=16.0, width=12.0)
    theta = math.radians(1.0)
    assert _kd0(theta, cfg, scale=0.5) >= _kd0(theta, cfg, scale=1.0)


@pytest.mark.parametrize("amplitude", [0.05, 0.3, 0.8, 2.0])
def test_interlaminar_traction_is_bounded_by_the_interface_strength(
        amplitude):
    """KD_oop >= 1/sqrt(2) however steep the wrinkle: past the interface
    strength the interface delaminates and sheds the traction."""
    cfg = _cfg(amplitude=amplitude, morphology="stack")
    theta = math.atan(2 * math.pi * amplitude / cfg.wavelength)
    _, mech = WrinkleAnalysis._tension_knockdown_analytical(theta, cfg)
    assert mech["kd_oop"] >= 1.0 / math.sqrt(2.0) - 1e-12


def test_below_the_interface_strength_kd_oop_is_unchanged():
    """Dataset B, A = 0.1215 mm: sigma33 is below Yt, KD_oop governs and
    keeps its pre-#454 value (laminate KD 0.8065 against 0.77 measured)."""
    angles = [0, 45, 90, -45, 0, 45, -45, 0]
    cfg = AnalysisConfig(
        amplitude=0.1215, wavelength=8.2, width=0.75 * 8.2,
        morphology="uniform", loading="tension",
        material=_ML.get("T700_2510"), angles=angles + angles[::-1],
        ply_thickness=0.152, analytical_only=True,
    )
    res = WrinkleAnalysis(cfg).run(analytical_only=True)
    assert res.tension_mechanisms["kd_oop"] == pytest.approx(0.726, abs=5e-4)
    assert res.tension_mechanisms["mode"].startswith("OOP")
    assert res.analytical_knockdown == pytest.approx(0.8065, abs=5e-4)


def test_in_situ_shear_is_never_below_the_lamina_strength():
    """A [0]16 block is far past the thin-ply range: the thin-ply
    formula alone gives S12_is = 66.5 MPa, below the lamina's own
    154.4 MPa. The matrix KD now uses S12, the lower bound."""
    mat = _ML.get("T700GC_2510_AGATE")
    cfg = _cfg(angles=[0] * 16, morphology="stack")
    theta = math.radians(25.0)
    _, mech = WrinkleAnalysis._tension_knockdown_analytical(theta, cfg)
    s, c = math.sin(theta), math.cos(theta)
    yt_is = 1.12 * math.sqrt(2.0) * mat.Yt
    expected = 1.0 / math.sqrt((s * s / yt_is) ** 2
                               + (s * c / mat.S12) ** 2) / mat.Xt
    assert mech["kd_matrix"] == pytest.approx(expected, rel=1e-12)


def test_tension_does_not_depend_on_the_compression_strain_budget(
        monkeypatch):
    """The compression floor is gone, so recalibrating the kink-band
    gamma_Y (e.g. issue #451) cannot move a tension prediction."""
    def knockdown(cfg: AnalysisConfig) -> float:
        return WrinkleAnalysis(cfg).run(analytical_only=True).analytical_knockdown

    cfgs = [_cfg(), _cfg(angles=[0] * 16), _cfg(morphology="stack")]
    in_compression = _cfg(loading="compression")
    before = [knockdown(c) for c in cfgs]
    compression_before = knockdown(in_compression)

    # Patched where the pipeline looks the function up.
    monkeypatch.setattr(
        analytical_path, "_effective_gamma_Y", lambda angles: 0.5
    )
    assert [knockdown(c) for c in cfgs] == before
    # The patch has to reach the model, or the line above proves nothing:
    # the same change does move a compression prediction.
    assert knockdown(in_compression) != pytest.approx(
        compression_before, rel=0.05
    )


def test_steep_graded_wrinkle_no_longer_collapses():
    """The pre-floor tension KD of Dataset M-UD-10 was 0.010 (the floor
    then held it at 0.539, measured 0.544). It is now the tension
    model's own value: 0.42 after issue #454, 0.37 since issue #567
    gave the two surface plies 1/16 of the wrinkle (they were flat, at
    KD 1; they now sit at the bounded delamination value 0.707)."""
    cfg = _cfg(amplitude=0.28, wavelength=3.4, width=1.7, angles=[0] * 16)
    kd = WrinkleAnalysis(cfg).run(analytical_only=True).analytical_knockdown
    assert kd == pytest.approx(0.3660, abs=5e-4)


# ----------------------------------------------------------------------
# Issue #567: the graded taper reaches zero at the laminate surfaces
# ----------------------------------------------------------------------

def _graded_tension_kd(angles, **overrides) -> float:
    kw = dict(angles=[float(a) for a in angles], morphology="graded",
              loading="tension", amplitude=0.8, analytical_only=True)
    kw.update(overrides)
    return float(WrinkleAnalysis(AnalysisConfig(**kw))
                 .run(analytical_only=True).analytical_knockdown)


@pytest.mark.parametrize("angles, expected, before", [
    ([0, 90, 90, 0], 0.979591, 1.0),
    ([0, 45, -45, 90, 90, -45, 45, 0], 0.996581, 1.0),
    ([0] * 2, 0.492712, 1.0),
    ([0] * 4, 0.473463, 0.633),
    ([0] * 24, 0.356304, 0.392),
])
def test_issue_567_example_outer_zero_plies_lose_strength(
        angles, expected, before):
    """The issue's own example: a 0.8 mm graded wrinkle in tension, with
    every other input at its default. With the taper zero at the centres
    of the outer plies, [0/90]s, [0/+-45/90]s and [0]_2 returned exactly
    1.000. The values are pinned as regression baselines: no test data
    stand behind them."""
    kd = _graded_tension_kd(angles)
    assert kd == pytest.approx(expected, abs=5e-6)
    assert kd < before


_OUTER_ZERO_LAYUPS = [
    [0, 0],
    [0, 90, 0],
    [0, 90, 90, 0],
    [0, 90, 90, 90, 90, 0],
    [0, 45, -45, 90, 90, -45, 45, 0],
    [0, 45, -45, 90] * 2 + [90, -45, 45, 0] * 2,
    [0, 45, 90, -45, 0, 45, -45, 0] * 2,
    [0] + [90] * 20 + [0],
    [0] * 16,
]


@pytest.mark.parametrize("angles", _OUTER_ZERO_LAYUPS,
                         ids=lambda a: f"n{len(a)}")
@pytest.mark.parametrize("amplitude", [0.01, 0.05, 0.25, 0.8])
@pytest.mark.parametrize("wavelength", [8.0, 16.0, 40.0])
def test_outer_zero_plies_never_report_exactly_one(
        angles, amplitude, wavelength):
    """Property (issue #567): a graded wrinkle with a non-zero amplitude
    lowers the tension strength of every layup whose outer plies are at
    0 degrees. The outer plies keep 1 / n of the wrinkle, so they are
    never left flat. Holds wherever the wrinkle's decay scale,
    max(wavelength / 2, amplitude), reaches the laminate surfaces: here
    4 mm or more against a half-thickness of at most 2.1 mm."""
    cfg = AnalysisConfig(
        angles=[float(a) for a in angles], morphology="graded",
        loading="tension", amplitude=amplitude, wavelength=wavelength,
        width=wavelength, analytical_only=True)
    assert max(cfg.wavelength / 2.0, cfg.amplitude) >= (
        len(angles) * cfg.ply_thickness / 2.0)
    kd = float(WrinkleAnalysis(cfg).run(analytical_only=True)
               .analytical_knockdown)
    assert 0.0 < kd < 1.0


def test_outer_ply_keeps_one_nth_of_the_wrinkle():
    """The taper is zero at the surface, not at the centre of the outer
    ply: with the only 0-degree plies at the surfaces, the laminate
    knockdown is the single-ply knockdown at 1 / n of the peak angle and
    amplitude, weighted by the 0-degree stiffness share."""
    angles = [0.0, 90.0, 90.0, 0.0]
    cfg = AnalysisConfig(angles=angles, morphology="graded",
                         loading="tension", amplitude=0.8,
                         analytical_only=True)
    theta = math.atan(2 * math.pi * cfg.amplitude / cfg.wavelength)
    kd0 = _kd0(theta / len(angles), cfg, scale=1.0 / len(angles))
    assert kd0 < 1.0
    mat = cfg.material
    f0 = 2 * mat.E1 / (2 * mat.E1 + 2 * mat.E2)
    assert _graded_tension_kd(angles) == pytest.approx(
        f0 * kd0 + 1.0 - f0, rel=1e-12)


def test_surface_plies_beyond_the_decay_scale_stay_unloaded():
    """What issue #567 did not change. When the decay scale is shorter
    than the half-thickness (a 2 mm wavelength in a 4 mm laminate), the
    taper ends inside the laminate and surface 0-degree plies beyond it
    stay flat: the tension result is still exactly 1. The docs say so
    (theory.md, section 3)."""
    angles = [0] + [90] * 20 + [0]
    assert _graded_tension_kd(angles, amplitude=0.4, wavelength=2.0,
                              width=2.0) == 1.0
    assert _graded_tension_kd(angles, amplitude=0.4, wavelength=6.0,
                              width=6.0) < 1.0
