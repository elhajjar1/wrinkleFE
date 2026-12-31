"""Tests for the delamination-onset tension knockdown prediction.

The two-mechanism tension model reports an *ultimate* fibre-failure
knockdown via :attr:`AnalysisResults.analytical_knockdown`.  Embedded
wrinkles also exhibit an *onset* (first-load-drop) event corresponding
to delamination initiation at the curved 0-block interface, reported
via :attr:`AnalysisResults.analytical_onset_knockdown`.  The onset
event is estimated from a mode I energy criterion on the interlaminar
tension already computed by the OOP block, using ``material.GIc``.
(An interlaminar shear term and its mode II contribution were dropped:
the shear stress was not dimensionally consistent.)

References
----------
- Mukhopadhyay, S., Jones, M. I., & Hallett, S. R. (2015).  Tensile
  failure of laminates containing an embedded wrinkle; numerical and
  experimental study.  *Composites Part A* 77, 219-228.
"""

from __future__ import annotations

import dataclasses

import pytest

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis
from wrinklefe.core.material import MaterialLibrary

pytestmark = pytest.mark.integration

# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------


def _mukhopadhyay_angles() -> list[float]:
    """Mukhopadhyay (2015) layup ``[+45_2/90_2/-45_2/0_2]_3s`` (48 plies)."""
    half = [45, 45, 90, 90, -45, -45, 0, 0] * 3
    return half + list(reversed(half))


@pytest.fixture
def material():
    """IM7/8552 from the built-in library (provides GIc and GIIc)."""
    return MaterialLibrary().get("IM7_8552")


def _embedded_wrinkle_config(material, **overrides) -> AnalysisConfig:
    """Embedded-wrinkle tension config for the Mukhopadhyay layup.

    The defaults are the ledger's ``C-TENS-2``, the milder of the two
    severities that delaminated before they failed.
    """
    defaults = dict(
        amplitude=0.28827,
        wavelength=11.7,
        width=8.775,
        morphology="graded",
        loading="tension",
        material=material,
        angles=_mukhopadhyay_angles(),
        ply_thickness=0.125,  # 48 plies x 0.125 mm = 6 mm total
        nx=4,
        ny=2,
        nz_per_ply=1,
        domain_width=10.0,
        applied_strain=0.005,
        analytical_only=True,
        verbose=False,
    )
    defaults.update(overrides)
    return AnalysisConfig(**defaults)


# ----------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------


class TestOnsetMukhopadhyay:
    """The onset KD is populated and consistent with the ultimate KD."""

    def test_onset_in_valid_range(self, material):
        """Onset KD is in (0.4, 1.0) for an embedded wrinkle."""
        cfg = _embedded_wrinkle_config(material)
        result = WrinkleAnalysis(cfg).run()

        assert result.analytical_onset_knockdown is not None
        assert 0.4 < result.analytical_onset_knockdown < 1.0

    def test_onset_strictly_below_ultimate(self, material):
        """Onset KD is strictly less than the ultimate KD."""
        cfg = _embedded_wrinkle_config(material)
        result = WrinkleAnalysis(cfg).run()

        assert result.analytical_onset_knockdown is not None
        assert (
            result.analytical_onset_knockdown
            < result.analytical_knockdown
        )

    def test_onset_monotonic_in_amplitude(self, material):
        """Onset KD decreases monotonically as the wrinkle grows.

        Covers the three Mukhopadhyay tension severities (``C-TENS-1`` to
        ``C-TENS-3``: A = 0.160, 0.288 and 0.399 mm).
        """
        onsets = []
        for amp in [0.159639, 0.28827, 0.399202]:
            cfg = _embedded_wrinkle_config(material, amplitude=amp)
            result = WrinkleAnalysis(cfg).run()
            assert result.analytical_onset_knockdown is not None
            onsets.append(result.analytical_onset_knockdown)

        assert onsets[0] > onsets[1] > onsets[2], (
            f"Onset KD must decrease with amplitude, got {onsets}"
        )

    def test_onset_in_mechanisms_dict(self, material):
        """The mechanisms dict carries a ``kd_onset`` entry."""
        cfg = _embedded_wrinkle_config(material)
        result = WrinkleAnalysis(cfg).run()

        assert result.tension_mechanisms is not None
        assert "kd_onset" in result.tension_mechanisms
        assert result.tension_mechanisms["kd_onset"] == pytest.approx(
            result.analytical_onset_knockdown
        )


class TestOnsetGuards:
    """Onset is ``None`` when a prerequisite is missing."""

    def test_onset_none_when_giclc_missing(self, material):
        """Onset is ``None`` when ``material.GIc`` is None."""
        stripped = dataclasses.replace(material, GIc=None, GIIc=None)
        cfg = _embedded_wrinkle_config(stripped)
        result = WrinkleAnalysis(cfg).run()

        assert result.analytical_onset_knockdown is None

    def test_onset_none_when_only_giicl_missing(self, material):
        """Onset is ``None`` when only ``GIIc`` is missing."""
        stripped = dataclasses.replace(material, GIIc=None)
        cfg = _embedded_wrinkle_config(stripped)
        result = WrinkleAnalysis(cfg).run()

        assert result.analytical_onset_knockdown is None

    def test_onset_none_for_compression(self, material):
        """Onset is ``None`` for compression loading."""
        cfg = _embedded_wrinkle_config(
            material, loading="compression", applied_strain=-0.005
        )
        result = WrinkleAnalysis(cfg).run()

        assert result.analytical_onset_knockdown is None


# ----------------------------------------------------------------------
# The out-of-plane mechanism and the onset estimate use sigma_33 only
# ----------------------------------------------------------------------


def _oop_inputs(cfg: AnalysisConfig) -> tuple[float, float]:
    """``(sigma_33 at Xt, 0-block thickness)`` from the config alone."""
    import numpy as np

    from wrinklefe.analysis import _max_consecutive_zero_plies

    t_b = _max_consecutive_zero_plies(cfg.angles) * cfg.ply_thickness
    kappa = (2.0 * np.pi / cfg.wavelength) ** 2 * cfg.amplitude
    return float(cfg.material.Xt * t_b * kappa), float(t_b)


def test_oop_knockdown_is_the_sigma33_term_alone():
    """``KD_oop = [1 + min(sigma_33 / Yt, 1)^2]^(-1/2)``: no interlaminar
    shear term.  Checked on a short-wavelength wrinkle, where the dropped
    term (which grew as ``1 / lambda^3``) used to reach its cap first."""
    import numpy as np

    lib = MaterialLibrary()
    cfg = AnalysisConfig(
        amplitude=0.01, wavelength=3.0, width=1.5, morphology="uniform",
        loading="tension", material=lib.get("IM7_8552"),
        angles=_mukhopadhyay_angles(), ply_thickness=0.125,
        analytical_only=True,
    )
    r = WrinkleAnalysis(cfg).run()
    sigma33, t_b = _oop_inputs(cfg)
    assert sigma33 < cfg.material.Yt          # below the cap
    # The dropped term would have been at its cap here.
    tau13_old = cfg.material.Xt * t_b * (2.0 * np.pi / cfg.wavelength) ** 3 * cfg.amplitude
    assert tau13_old > cfg.material.S12
    expected = 1.0 / np.sqrt(1.0 + (sigma33 / cfg.material.Yt) ** 2)
    assert r.tension_mechanisms["kd_oop"] == pytest.approx(expected, rel=1e-12)
    assert expected > 1.0 / np.sqrt(2.0) + 1e-3


def test_onset_estimate_is_the_mode_one_closed_form():
    """The 0-ply onset factor is ``min(1, 1 / sqrt(R_I))`` with
    ``R_I = sigma_33^2 * pi * a / (2 * E3 * GIc)`` and ``a`` the 0-block
    thickness; the laminate value is its stiffness-weighted form, capped
    just below the ultimate."""
    import numpy as np

    lib = MaterialLibrary()
    mat = lib.get("IM7_8552")
    cfg = AnalysisConfig(
        amplitude=0.4, wavelength=10.0, width=5.0, morphology="uniform",
        loading="tension", material=mat, angles=_mukhopadhyay_angles(),
        ply_thickness=0.125, analytical_only=True,
    )
    r = WrinkleAnalysis(cfg).run()
    sigma33, t_b = _oop_inputs(cfg)
    r_one = sigma33 ** 2 * np.pi * t_b / (2.0 * mat.E3) / mat.GIc
    lam = min(1.0, 1.0 / np.sqrt(r_one))
    f0 = r.tension_mechanisms["f_0"]
    expected = min(f0 * lam + (1.0 - f0), 0.999 * r.analytical_knockdown)
    assert r.analytical_onset_knockdown == pytest.approx(expected, rel=1e-9)

