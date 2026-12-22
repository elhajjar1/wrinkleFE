"""Nominal stress is the reaction over the loaded face, not a bounding box.

A wrinkle that moves an outer surface makes the bounding box taller than
the laminate. Dividing by the box reported a long gentle wave as having
lost 39 % of its stiffness, where it loses 1 %.
"""

from __future__ import annotations

import pytest

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis

QI8 = [0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]


def _run(**fields):
    return WrinkleAnalysis(AnalysisConfig(
        angles=QI8, ny=2, nz_per_ply=1, domain_width=5.0, **fields)).run()


@pytest.mark.parametrize("fields", [
    dict(amplitude=0.0, nx=4),
    dict(amplitude=0.2, morphology="graded"),
    dict(amplitude=0.2, morphology="uniform"),
    dict(amplitude=0.1, morphology="tool_flat"),
    dict(amplitude=0.5, wavelength=60.0, width=60.0, morphology="uniform"),
])
def test_the_loaded_face_has_the_laminates_section(fields):
    """No ply changes thickness at the ends, so the area is width x t."""
    mesh = _run(**fields).mesh
    assert mesh.loaded_face_area() == pytest.approx(5.0 * 8 * 0.183, rel=2e-2)


def test_a_long_wave_keeps_its_stiffness():
    """Slopes of 3 degrees cost about 1 %. It reported 0.61, and the local
    estimate from the fibre stress, which needs no area, 0.987."""
    result = _run(amplitude=0.5, wavelength=60.0, width=60.0,
                  morphology="uniform")
    height = result.mesh.domain_size[2]
    assert height > 1.5 * 8 * 0.183  # the box is far taller than the part
    assert result.modulus_retention_global == pytest.approx(
        result.modulus_retention, abs=0.005)
    assert result.modulus_retention_global > 0.98


def test_the_progressive_stress_uses_the_same_section():
    """The first point of the ramp is elastic: stress = E x strain."""
    result = WrinkleAnalysis(AnalysisConfig(
        angles=[0.0] * 8, amplitude=0.2, morphology="uniform", nx=12, ny=2,
        domain_width=5.0, enable_progressive_damage=True,
        progressive_n_increments=20)).run()
    strain, stress = next(
        point for point in result.progressive_history if point[0] != 0.0)
    modulus = abs(stress / strain)
    assert modulus == pytest.approx(
        result.modulus_retention_global * result.laminate.Ex, rel=0.01)
