"""Every wrinkle profile's analytical derivatives agree with finite differences.

The profiles carry hand-derived ``slope`` and ``curvature`` closed forms (and
:class:`WrinkleSurface3D` a gradient and a curvature tensor built from the
transverse modulation's derivatives). Only the Gaussian-sinusoid's were
exercised by the suite; a sign or factor slip in any of the others would
have gone unnoticed. Each is checked here against central differences of
the displacement it differentiates.

Points within a hair of an envelope kink (the triangular envelope's apex
and feet) and the elliptical modulation's support edge, where the slope is
infinite, are excluded: the derivatives do not exist there.
"""

from __future__ import annotations

import numpy as np
import pytest

from wrinklefe.core.wrinkle import (
    GaussianBump,
    GaussianSinusoidal,
    PureSinusoidal,
    RectangularSinusoidal,
    TriangularSinusoidal,
    WrinkleSurface3D,
)

H = 1e-4  # finite-difference step [mm]
CENTER = 5.0
AMPLITUDE, WAVELENGTH, WIDTH = 0.4, 16.0, 12.0


def _d1(f, x):
    return (f(x + H) - f(x - H)) / (2.0 * H)


def _d2(f, x):
    return (f(x + H) - 2.0 * f(x) + f(x - H)) / H**2


def _sample(profile, kinks=()):
    lo, hi = profile.domain()
    x = np.linspace(max(lo, CENTER - 60.0), min(hi, CENTER + 60.0), 4001)
    for k in kinks:
        x = x[np.abs(x - k) > 10.0 * H]
    return x


PROFILES = [
    pytest.param(GaussianSinusoidal, (), id="gaussian_sinusoidal"),
    pytest.param(RectangularSinusoidal, (), id="rectangular_sinusoidal"),
    pytest.param(
        TriangularSinusoidal,
        (CENTER, CENTER - WIDTH, CENTER + WIDTH),
        id="triangular_sinusoidal",
    ),
    pytest.param(PureSinusoidal, (), id="pure_sinusoidal"),
    pytest.param(GaussianBump, (), id="gaussian_bump"),
]


@pytest.mark.parametrize("cls, kinks", PROFILES)
def test_slope_matches_finite_difference(cls, kinks):
    p = cls(AMPLITUDE, WAVELENGTH, WIDTH, center=CENTER)
    x = _sample(p, kinks)
    analytic = p.slope(x)
    scale = np.max(np.abs(analytic))
    assert scale > 0
    np.testing.assert_allclose(
        analytic, _d1(p.displacement, x), rtol=0, atol=1e-6 * scale
    )


@pytest.mark.parametrize("cls, kinks", PROFILES)
def test_curvature_matches_finite_difference(cls, kinks):
    p = cls(AMPLITUDE, WAVELENGTH, WIDTH, center=CENTER)
    x = _sample(p, kinks)
    analytic = p.curvature(x)
    scale = np.max(np.abs(analytic))
    assert scale > 0
    np.testing.assert_allclose(
        analytic, _d2(p.displacement, x), rtol=0, atol=1e-3 * scale
    )


@pytest.mark.parametrize("cls, kinks", PROFILES)
def test_max_angle_is_the_steepest_slope(cls, kinks):
    p = cls(AMPLITUDE, WAVELENGTH, WIDTH, center=CENTER)
    lo, hi = p.domain()
    x = np.linspace(max(lo, CENTER - 60.0), min(hi, CENTER + 60.0), 200001)
    assert p.max_angle() == pytest.approx(
        np.max(np.arctan(np.abs(p.slope(x)))), rel=1e-6
    )


SPAN_Y, WIDTH_Y = 20.0, 6.0


@pytest.mark.parametrize(
    "mode", ["uniform", "gaussian_decay", "sinusoidal_y", "elliptical"]
)
def test_surface_gradient_and_curvature_match_finite_differences(mode):
    surface = WrinkleSurface3D(
        GaussianSinusoidal(AMPLITUDE, WAVELENGTH, WIDTH),
        mode, width_y=WIDTH_Y, span_y=SPAN_Y,
    )
    xs = np.linspace(-20.0, 20.0, 81)
    ys = np.linspace(-1.0, SPAN_Y + 1.0, 89)
    if mode == "elliptical":
        # Inside the support: the slope is infinite at its edge.
        ys = ys[np.abs(ys - SPAN_Y / 2.0) < 0.98 * WIDTH_Y]
    X, Y = (a.ravel() for a in np.meshgrid(xs, ys))
    z = surface.displacement

    gx, gy = surface.gradient(X, Y)
    np.testing.assert_allclose(gx, _d1(lambda v: z(v, Y), X), atol=1e-7)
    np.testing.assert_allclose(gy, _d1(lambda v: z(X, v), Y), atol=1e-7)

    K = np.asarray(surface.curvature_tensor(X, Y))
    assert K.shape == (X.size, 2, 2)
    kxy = (
        z(X + H, Y + H) - z(X + H, Y - H) - z(X - H, Y + H) + z(X - H, Y - H)
    ) / (4.0 * H * H)
    np.testing.assert_allclose(K[:, 0, 0], _d2(lambda v: z(v, Y), X),
                               atol=1e-4)
    np.testing.assert_allclose(K[:, 1, 1], _d2(lambda v: z(X, v), Y),
                               atol=1e-4)
    np.testing.assert_allclose(K[:, 0, 1], kxy, atol=1e-4)
    np.testing.assert_array_equal(K[:, 0, 1], K[:, 1, 0])
