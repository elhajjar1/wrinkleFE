"""Nominal stress is the reaction over the loaded face, not a bounding box.

A wrinkle that moves an outer surface makes the bounding box taller than
the laminate. Dividing by the box reported a long gentle wave as having
lost 39 % of its stiffness, where it loses 15 %.
"""

from __future__ import annotations

import logging

import numpy as np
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


def _long_wave(nx: int):
    return _run(amplitude=0.5, wavelength=60.0, width=60.0,
                morphology="uniform", nx=nx)


def test_a_long_wave_matches_beam_theory():
    """A thin part that undulates as a whole stretches by straightening:
    axial force N at offset z bends it by N z, so the compliance grows by
    d11 <z^2> beside a11, whatever the wavelength."""
    result = _long_wave(144)
    mesh = result.mesh
    height = mesh.domain_size[2]
    assert height > 1.5 * 8 * 0.183  # the box is far taller than the part

    x = np.unique(np.round(mesh.nodes[:, 0], 9))
    z = [mesh.nodes[np.isclose(mesh.nodes[:, 0], xi), 2].mean() for xi in x]
    offset = np.interp(np.linspace(x[0], x[-1], 4001), x, z)
    compliance = np.linalg.inv(result.laminate.abd_matrix())
    expected = 1.0 / (
        1.0 + compliance[3, 3] * offset.var() / compliance[0, 0])

    assert expected == pytest.approx(0.853, abs=0.002)
    assert result.modulus_retention_global == pytest.approx(expected, rel=0.01)
    # The local estimate, from the fibre stress, needs no area.
    assert result.modulus_retention_global == pytest.approx(
        result.modulus_retention, abs=0.005)


@pytest.mark.parametrize(("nx", "warns"), [(36, True), (123, False)])
def test_elements_longer_than_the_laminate_is_thick_are_reported(
        nx, warns, caplog):
    """180 mm of a 1.46 mm laminate needs 123."""
    with caplog.at_level(logging.WARNING, logger="wrinklefe"):
        _long_wave(nx)
    messages = [r.getMessage() for r in caplog.records
                if "too coarse for the bending" in r.getMessage()]
    assert bool(messages) == warns
    assert all("nx >= 123" in m for m in messages)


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
