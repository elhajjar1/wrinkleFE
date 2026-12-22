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
