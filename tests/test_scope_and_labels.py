"""Warnings and labels the December 2026 audit found missing or wrong."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis
from wrinklefe.core.penetration_gate import GATE_LI2024_MOULDED
from wrinklefe.core.process import gate_scope_caveat

QI8 = [0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]


def _caveat(**scope):
    return gate_scope_caveat(
        GATE_LI2024_MOULDED, GATE_LI2024_MOULDED.fitted_materials[0],
        "unspecified", **scope)


def test_a_gate_is_a_model_of_unidirectional_compression():
    assert _caveat() is None
    assert "in tension" in _caveat(loading="tension")
    assert "not unidirectional" in _caveat(unidirectional=False)
    both = _caveat(loading="tension", unidirectional=False)
    assert "in tension and on a laminate" in both


@pytest.mark.parametrize(("fields", "flagged"), [
    (dict(angles=[0.0] * 14), False),
    (dict(angles=QI8), True),
    (dict(angles=[0.0] * 14, loading="tension"), True),
])
def test_an_analysis_flags_it(fields, flagged):
    from wrinklefe.core.material import MaterialLibrary

    material = MaterialLibrary().get(GATE_LI2024_MOULDED.fitted_materials[0])
    result = WrinkleAnalysis(AnalysisConfig(
        amplitude=0.3, material=material,
        penetration_gate=GATE_LI2024_MOULDED, **fields,
    )).run(analytical_only=True)
    assert result.gate_out_of_scope is flagged


@pytest.mark.parametrize(("floor", "loading", "warns"), [
    (1.0, "compression", True), (0.5, "compression", False),
    (1.0, "tension", False),
])
def test_a_whole_thickness_graded_wave_warns(floor, loading, warns, caplog):
    with caplog.at_level(logging.WARNING, logger="wrinklefe"):
        WrinkleAnalysis(AnalysisConfig(
            amplitude=0.4, morphology="graded", decay_floor=floor,
            loading=loading)).run(analytical_only=True)
    assert any("morphology='uniform'" in r.getMessage()
               for r in caplog.records) is warns


def test_a_stochastic_study_names_what_it_averaged():
    from wrinklefe.stochastic import ProbabilisticResults

    values = np.array([0.6, 0.7])
    text = ProbabilisticResults(
        base_config=AnalysisConfig(amplitude=0.3), input_samples={},
        knockdown=values, strength_MPa=1000.0 * values,
        modulus_knockdown=values, n_samples=2, seed=0, method="lhs",
        analytical_only=False,
    ).summary()
    assert "full FE" not in text
    assert "analytical (the FE also ran" in text


@pytest.mark.viz
@pytest.mark.parametrize(("morphology", "shift"), [
    ("stack", 0.0), ("convex", 0.25), ("concave", -0.25),
])
def test_the_dual_wrinkle_plot_shows_the_phase_offset(morphology, shift):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from wrinklefe.core.morphology import WrinkleConfiguration
    from wrinklefe.core.wrinkle import GaussianSinusoidal
    from wrinklefe.viz.plots_2d import plot_dual_wrinkle_profiles

    profile = GaussianSinusoidal(
        amplitude=0.3, wavelength=16.0, width=400.0, center=0.0)
    configuration = WrinkleConfiguration.from_morphology_name(
        morphology, profile, interface1=3, interface2=4)
    ax = plot_dual_wrinkle_profiles(configuration, n_points=20001)
    crests = []
    for line in ax.get_lines()[:2]:
        x, z = line.get_data()
        near = np.abs(x) < 8.0
        crests.append(x[near][np.argmax(z[near])])
    plt.close("all")
    assert crests[1] - crests[0] == pytest.approx(shift * 16.0, abs=0.1)


def test_the_wrinkle_plot_names_and_draws_every_wrinkle():
    """Issue #588: the lower wrinkle was labelled "Upper", and a third one
    was left out."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from wrinklefe.core.morphology import (
        WrinkleConfiguration,
        WrinklePlacement,
    )
    from wrinklefe.core.wrinkle import GaussianSinusoidal
    from wrinklefe.viz import plot_dual_wrinkle_profiles

    heights = {1: 0.1, 3: 0.05, 5: 0.2}
    for interfaces in ((1,), (1, 5), (1, 3, 5)):
        ax = plot_dual_wrinkle_profiles(WrinkleConfiguration([
            WrinklePlacement(
                profile=GaussianSinusoidal(
                    amplitude=heights[k], wavelength=16.0, width=12.0,
                    center=24.0),
                ply_interface=k, phase_offset=0.0)
            for k in interfaces
        ]), n_points=2001)
        drawn = {
            line.get_label(): float(np.max(line.get_ydata()))
            for line in ax.get_lines() if line.get_label()[0] != "_"
        }
        assert drawn == {
            f"Wrinkle at interface {k}": pytest.approx(heights[k], rel=1e-3)
            for k in interfaces
        }
        shaded = [c.get_label() for c in ax.collections]
        assert shaded == (["Interface gap"] if len(interfaces) == 2 else [])
        plt.close(ax.figure)


def test_the_profile_plot_takes_a_through_width_surface():
    """Issue #588: the profile of a through-width result has no domain()."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from wrinklefe.core.wrinkle import GaussianSinusoidal, WrinkleSurface3D
    from wrinklefe.viz import plot_wrinkle_profile

    section = GaussianSinusoidal(
        amplitude=0.3, wavelength=16.0, width=12.0, center=24.0)
    surface = WrinkleSurface3D(
        section, transverse_mode="gaussian_decay", width_y=5.0, span_y=20.0)
    drawn, expected = (
        plot_wrinkle_profile(p).get_lines()[0].get_ydata()
        for p in (surface, section)
    )
    plt.close("all")
    np.testing.assert_array_equal(drawn, expected)


def test_every_2d_plot_is_exported():
    """Issue #588: plot_failure_mode_breakdown was not."""
    from wrinklefe import viz
    from wrinklefe.viz import plots_2d

    public = {name for name in vars(plots_2d) if name.startswith("plot_")}
    assert "plot_failure_mode_breakdown" in public
    assert public <= set(viz.__all__)
