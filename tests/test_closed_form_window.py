"""The closed-form strength of one wrinkle does not depend on the model
length (issue #564).

The ``graded`` compression knockdown was averaged over ``domain_length``,
so a longer model gave a milder number for the same wrinkle, and the load
line of the load-path eccentricity joined the two ends of the model, so a
wave with no envelope changed its eccentricity, and its governing bound,
with where the model was cut. Both are now measured on a window of
:data:`~wrinklefe.core.wrinkle.CLOSED_FORM_WINDOW_WAVELENGTHS` wavelengths
about the wrinkle. These tests pin that, from the issue's own examples,
and pin what was deliberately left on the model length.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis, WrinkleSpec
from wrinklefe.core.eccentricity import load_path_eccentricity
from wrinklefe.core.mesh import WrinkleMesh
from wrinklefe.core.wrinkle import CLOSED_FORM_WINDOW_WAVELENGTHS


def _run(**kwargs):
    return WrinkleAnalysis(
        AnalysisConfig(analytical_only=True, **kwargs)
    ).run()


def _no_envelope(domain_length: float):
    """The issue's second example: a ``uniform`` wave whose envelope is
    20 wavelengths wide, which is what ``core.fit`` gives a sinusoid."""
    return _run(morphology="uniform", width=20 * 16.0,
                domain_length=domain_length)


# ----------------------------------------------------------------------
# The constant
# ----------------------------------------------------------------------


def test_the_window_is_the_default_model_length():
    """Why no pinned prediction moved: every validation recipe on these
    paths runs at the default length, which is the window."""
    assert CLOSED_FORM_WINDOW_WAVELENGTHS == 3.0
    cfg = AnalysisConfig(wavelength=7.0)
    assert cfg.domain_length == CLOSED_FORM_WINDOW_WAVELENGTHS * 7.0


def test_one_constant_sets_both_windows(monkeypatch):
    """The strength average and the eccentricity read the same name."""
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
    # 1.75 wavelengths from a crest the wave crosses its mean line, so
    # the load line of a wave with no envelope sits there, one amplitude
    # from the crest and not two.
    assert wave_longer.load_path_eccentricity_ratio == pytest.approx(
        0.5 * wave.load_path_eccentricity_ratio, rel=0.02
    )


# ----------------------------------------------------------------------
# The graded strength average
# ----------------------------------------------------------------------


@pytest.mark.parametrize("angles, expected", [
    ([0.0] * 16, 0.5630),   # the issue's example; 0.4439 to 0.9284 before
    (None, 0.8356),         # the default 24-ply quasi-isotropic laminate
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
    model these four lengths gave e/t = 0.083, 0.142, 0.166 and 0.083,
    and the kink-band governed at the first and the last."""
    results = [_no_envelope(length) for length in (40.0, 44.0, 48.0, 56.0)]
    at_default = results[2]
    assert at_default.load_path_eccentricity_ratio == pytest.approx(
        0.1662, abs=5e-5
    )
    assert float(at_default.analytical_knockdown) == pytest.approx(
        0.5007, abs=5e-5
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
    """Bit for bit: this is what keeps the validation ledger where it
    was."""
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


def test_a_direct_call_without_a_window_uses_the_ends_of_the_model():
    """``load_path_eccentricity`` keeps its old meaning unless the caller
    passes the window; with it, it returns what the analysis reports."""
    res = _no_envelope(40.0)
    cfg = res.config
    whole = load_path_eccentricity(
        res.laminate, res.wrinkle_config, cfg.domain_length, cfg.domain_width
    )
    assert whole.ratio == pytest.approx(0.0833, abs=5e-5)
    windowed = load_path_eccentricity(
        res.laminate, res.wrinkle_config, cfg.domain_length, cfg.domain_width,
        window_length=CLOSED_FORM_WINDOW_WAVELENGTHS * cfg.wavelength,
    )
    assert windowed.ratio == pytest.approx(0.1662, abs=5e-5)
    assert windowed.e_mm == res.load_path_eccentricity_mm
    # The position is reported in the model's coordinates: the crest at
    # the middle of the 40 mm model.
    assert windowed.x_mm == pytest.approx(20.0, abs=0.1)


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
def test_a_multi_wrinkle_layout_is_measured_between_the_ends_of_the_model(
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
    """Where every wave has faded before the ends of the model, the
    ends are in the far field and the length does not matter."""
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
    # Measured between the ends of the 20 mm model it read 0.142.
    cfg = short.config
    whole = load_path_eccentricity(
        short.laminate, short.wrinkle_config, cfg.domain_length,
        cfg.domain_width,
    )
    assert whole.ratio == pytest.approx(0.1422, abs=5e-5)
    assert short.load_path_eccentricity_ratio == pytest.approx(
        0.1662, abs=5e-5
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
