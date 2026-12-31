"""The closed-form strength of one wrinkle does not depend on the model
length (issue #564).

The ``graded`` compression knockdown was averaged over ``domain_length``,
so a longer model gave a milder number for the same wrinkle, and the load
line of the load-path eccentricity joined the two ends of the model, so a
wave with no envelope changed its eccentricity, and its governing bound,
with where the model was cut. The average is now taken on a window of
:data:`~wrinklefe.core.wrinkle.CLOSED_FORM_WINDOW_WAVELENGTHS` wavelengths
about the wrinkle, and the eccentricity is measured from the flat
laminate. These tests pin that, from the issue's own examples, and pin
what was deliberately left on the model length.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from wrinklefe.analysis import (
    AnalysisConfig,
    WrinkleAnalysis,
    WrinkleSpec,
    _profile_proportional_kd,
)
from wrinklefe.core.eccentricity import load_path_eccentricity
from wrinklefe.core.mesh import WrinkleMesh
from wrinklefe.core.wrinkle import CLOSED_FORM_WINDOW_WAVELENGTHS


def _run(**kwargs):
    return WrinkleAnalysis(
        AnalysisConfig(analytical_only=True, **kwargs)
    ).run()


def _no_envelope(domain_length: float, amplitude: float = 0.8):
    """The issue's second example at a larger amplitude: a ``uniform``
    wave whose envelope is 20 wavelengths wide, which is what
    ``core.fit`` gives a sinusoid."""
    return _run(morphology="uniform", width=20 * 16.0,
                domain_length=domain_length, amplitude=amplitude)


# ----------------------------------------------------------------------
# The constant
# ----------------------------------------------------------------------


def test_the_window_is_the_default_model_length():
    """Why no pinned prediction moved: every validation recipe on these
    paths runs at the default length, which is the window."""
    assert CLOSED_FORM_WINDOW_WAVELENGTHS == 3.0
    cfg = AnalysisConfig(wavelength=7.0)
    assert cfg.domain_length == CLOSED_FORM_WINDOW_WAVELENGTHS * 7.0


def test_the_window_sets_the_average_and_not_the_eccentricity(monkeypatch):
    """The strength average is taken over the window. The eccentricity is
    only searched on it, and the crest is at its middle."""
    from wrinklefe.analysis import _analytical_path

    graded = _run(morphology="graded", angles=[0.0] * 16)
    wave = _no_envelope(48.0)
    monkeypatch.setattr(
        _analytical_path, "CLOSED_FORM_WINDOW_WAVELENGTHS", 3.5
    )
    graded_longer = _run(morphology="graded", angles=[0.0] * 16)
    wave_longer = _no_envelope(48.0)
    # A longer window holds more straight laminate.
    assert graded_longer.analytical_knockdown > (
        graded.analytical_knockdown + 0.02
    )
    assert wave_longer.load_path_eccentricity_mm == pytest.approx(
        wave.load_path_eccentricity_mm, rel=1e-9
    )


# ----------------------------------------------------------------------
# The graded strength average
# ----------------------------------------------------------------------


@pytest.mark.parametrize("angles, expected", [
    ([0.0] * 16, 0.5622),   # the issue's example; 0.4439 to 0.9284 before
    (None, 0.8353),         # the default 24-ply quasi-isotropic laminate
])
def test_graded_knockdown_does_not_depend_on_the_model_length(
    angles, expected
):
    values = [
        float(_run(morphology="graded", angles=angles,
                   domain_length=length).analytical_knockdown)
        for length in (32.0, 48.0, 96.0, 300.0)
    ]
    # 48 mm is the default (three wavelengths of 16 mm): its value is
    # the one every length now returns.
    assert values[1] == pytest.approx(expected, abs=5e-5)
    assert values == pytest.approx([values[1]] * 4, rel=1e-12)


@pytest.mark.parametrize("amplitude, wavelength, width", [
    (0.366, 16.0, 12.0), (1.0, 8.0, 4.0), (0.05, 3.0, 2.25),
])
def test_the_strength_average_is_a_converged_integral(
        amplitude, wavelength, width):
    """The average over x is an integral, not a sample: against the
    trapezoid rule on a grid fifty times as fine, one ply at a time."""
    n_plies, t, gamma = 8, 0.2, 0.032
    kd = _profile_proportional_kd(
        amplitude, wavelength, width, 3 * wavelength, t, n_plies, gamma,
        np.arctan(2 * np.pi * amplitude / wavelength))
    x = np.linspace(-1.5 * wavelength, 1.5 * wavelength, 300001)
    k = 2 * np.pi / wavelength
    slope = amplitude * np.exp(-(x / width) ** 2) * (
        2 * x / width ** 2 * np.cos(k * x) + k * np.sin(k * x))
    scale = max(wavelength / 2, amplitude)
    total = 0.0
    for p in range(n_plies):
        z = (p + 0.5 - n_plies / 2) * t
        phi = np.exp(-0.5 * (z / scale) ** 2)
        f = 1.0 / (1.0 + phi * np.abs(np.arctan(slope)) / gamma)
        total += float(np.sum(0.5 * (f[1:] + f[:-1]))) / (x.size - 1)
    assert kd == pytest.approx(total / n_plies, abs=5e-6)


def test_graded_knockdown_follows_the_wavelength_not_the_model():
    """The window is three of the wrinkle's own wavelengths."""
    short = _run(morphology="graded", angles=[0.0] * 16, wavelength=12.0,
                 domain_length=120.0)
    default = _run(morphology="graded", angles=[0.0] * 16, wavelength=12.0)
    assert default.config.domain_length == 36.0
    assert float(short.analytical_knockdown) == pytest.approx(
        float(default.analytical_knockdown), rel=1e-12
    )


def test_the_modulus_knockdown_still_follows_the_model_length():
    """It is a gauge-length effect, so it was left on ``domain_length``:
    the issue's own figures."""
    values = [
        float(_run(morphology="graded", angles=[0.0] * 16,
                   domain_length=length).analytical_modulus_knockdown)
        for length in (32.0, 48.0, 96.0, 300.0)
    ]
    assert values == pytest.approx([0.8735, 0.9109, 0.9533, 0.9846], abs=5e-5)


# ----------------------------------------------------------------------
# The load-path eccentricity
# ----------------------------------------------------------------------


def test_uniform_wave_eccentricity_does_not_depend_on_the_cut():
    """The issue's second example. Measured between the ends of the
    model these four lengths gave e = 1.0, 1.7, 2.0 and 1.0 times the
    amplitude. The offset of a whole-thickness wave from the flat
    laminate is its amplitude, wherever the model is cut."""
    results = [_no_envelope(length) for length in (40.0, 44.0, 48.0, 56.0)]
    at_default = results[2]
    assert at_default.load_path_eccentricity_mm == pytest.approx(
        0.8, rel=1e-9
    )
    # The eccentric column of the default 24 x 0.183 mm laminate.
    assert float(at_default.analytical_knockdown) == pytest.approx(
        1.0 / (1.0 + 6.0 * 0.8 / (24 * 0.183)), rel=1e-9
    )
    for res in results:
        assert res.load_path_eccentricity_ratio == pytest.approx(
            at_default.load_path_eccentricity_ratio, rel=1e-9
        )
        assert res.governing_bound == "bending"
        assert res.bending_dominated
        assert res.whole_thickness_wave
        assert float(res.bending_knockdown) == pytest.approx(
            float(at_default.bending_knockdown), rel=1e-9
        )
        assert float(res.analytical_knockdown) == pytest.approx(
            float(at_default.analytical_knockdown), rel=1e-9
        )


def test_at_the_default_length_the_window_is_the_model():
    """Bit for bit."""
    res = _run(morphology="uniform", angles=[0.0] * 16)
    cfg = res.config
    whole = load_path_eccentricity(
        res.laminate, res.wrinkle_config, cfg.domain_length, cfg.domain_width
    )
    windowed = load_path_eccentricity(
        res.laminate, res.wrinkle_config, cfg.domain_length, cfg.domain_width,
        window_length=CLOSED_FORM_WINDOW_WAVELENGTHS * cfg.wavelength,
    )
    assert dataclasses.asdict(windowed) == dataclasses.asdict(whole)
    assert res.load_path_eccentricity_mm == whole.e_mm


def test_a_direct_call_without_a_window_finds_the_same_crest():
    """The window is only the stretch of x that is searched, so a direct
    call needs none to return what the analysis reports."""
    res = _no_envelope(40.0)
    cfg = res.config
    whole = load_path_eccentricity(
        res.laminate, res.wrinkle_config, cfg.domain_length, cfg.domain_width
    )
    windowed = load_path_eccentricity(
        res.laminate, res.wrinkle_config, cfg.domain_length, cfg.domain_width,
        window_length=CLOSED_FORM_WINDOW_WAVELENGTHS * cfg.wavelength,
    )
    assert windowed.e_mm == res.load_path_eccentricity_mm
    assert whole.e_mm == pytest.approx(windowed.e_mm, rel=1e-9)
    # The position is reported in the model's coordinates: the crest at
    # the middle of the 40 mm model.
    assert windowed.x_mm == pytest.approx(20.0, abs=1e-9)
    assert whole.x_mm == pytest.approx(20.0, abs=1e-9)


def _two_waves(width: float, domain_length: float = 0.0):
    specs = [
        WrinkleSpec(amplitude=0.366, wavelength=16.0, width=width,
                    ply_interface=11, phase_offset=0.0),
        WrinkleSpec(amplitude=0.2, wavelength=12.0, width=width,
                    ply_interface=5, phase_offset=1.0),
    ]
    return _run(morphology="uniform", wrinkles=specs,
                domain_length=domain_length)


@pytest.mark.parametrize("domain_length", [0.0, 44.0, 200.0])
def test_a_multi_wrinkle_layout_is_searched_over_the_whole_model(
    domain_length,
):
    """No window is applied to a ``wrinkles`` layout: its waves are
    placed in the model's coordinates."""
    res = _two_waves(width=320.0, domain_length=domain_length)
    cfg = res.config
    whole = load_path_eccentricity(
        res.laminate, res.wrinkle_config, cfg.domain_length, cfg.domain_width
    )
    assert res.load_path_eccentricity_mm == whole.e_mm
    assert res.load_path_eccentricity_mm > 0.0


def test_a_multi_wrinkle_layout_with_envelopes_is_insensitive_to_the_length():
    """Any model that holds the crests finds the same offset."""
    default = _two_waves(width=8.0)
    longer = _two_waves(width=8.0, domain_length=200.0)
    assert default.config.domain_length == pytest.approx(51.82, abs=0.01)
    assert longer.load_path_eccentricity_ratio == pytest.approx(
        default.load_path_eccentricity_ratio, rel=0.01
    )
    assert default.load_path_eccentricity_ratio == pytest.approx(
        0.1157, abs=5e-4
    )


# ----------------------------------------------------------------------
# A window longer than the model
# ----------------------------------------------------------------------


def test_a_window_longer_than_the_model_is_not_shortened():
    """A 20 mm model of a 16 mm wave is shorter than the 48 mm window.
    The closed form describes the wrinkle as specified, so it returns
    what the default model returns, for both quantities."""
    graded = _run(morphology="graded", angles=[0.0] * 16, domain_length=20.0)
    assert float(graded.analytical_knockdown) == pytest.approx(
        float(_run(morphology="graded", angles=[0.0] * 16)
              .analytical_knockdown),
        rel=1e-12,
    )
    short = _no_envelope(20.0)
    default = _no_envelope(48.0)
    assert short.load_path_eccentricity_ratio == pytest.approx(
        default.load_path_eccentricity_ratio, rel=1e-9
    )
    assert short.governing_bound == default.governing_bound == "bending"
    assert float(short.analytical_knockdown) == pytest.approx(
        float(default.analytical_knockdown), rel=1e-9
    )


def test_a_shifted_grid_reads_the_same_wrinkle():
    """``deformed_nodes(x_origin=...)`` samples the wrinkle the model
    holds on another stretch of x: where the two grids overlap, the
    nodes are the same."""
    res = _run(morphology="uniform", angles=[0.0] * 8, width=20 * 16.0)
    cfg = res.config
    assert cfg.domain_length == 48.0

    def grid(length, nx, x_origin):
        gen = WrinkleMesh(
            laminate=res.laminate, wrinkle_config=res.wrinkle_config,
            Lx=length, Ly=cfg.domain_width, nx=nx, ny=2, nz_per_ply=1,
        )
        nodes, _ = gen.deformed_nodes(x_origin=x_origin)
        return nodes.reshape(-1, 3, nx + 1, 3)

    model = grid(48.0, 48, 0.0)
    inner = grid(24.0, 24, 12.0)      # the middle half of the model
    outer = grid(72.0, 72, -12.0)     # 12 mm beyond each end of it
    np.testing.assert_allclose(inner, model[:, :, 12:37], atol=1e-12)
    np.testing.assert_allclose(outer[:, :, 12:61], model, atol=1e-12)
    # Beyond the model the wave carries on: the surface is not flat.
    assert np.ptp(outer[-1, 0, :12, 2]) > 0.1
