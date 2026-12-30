"""The finite elements do not predict the short-beam strength lost to a
wrinkle, and this keeps the record of that true.

``validation/short_beam_fe_study.py`` models the short-beam shear tests of
Li et al. (2027). The flat specimen follows beam theory; the wrinkled ones
lose a few per cent where the tests lost 29 and 45 %. If a change to the
model closes that gap, the slow test fails, and "Short-beam shear" in
``docs/internal/VALIDATION.md`` has to be written again.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study():
    sys.path.insert(0, str(_ROOT / "validation"))
    import short_beam_fe_study

    return short_beam_fe_study


def test_the_flat_specimen_follows_beam_theory(study):
    """The mid-plane shear stress is 3 % under beam theory: the profile
    through a beam this short is a little flatter than a parabola."""
    assert study.solve("coarse").beam_ratio == pytest.approx(1.0, abs=0.035)


def test_the_lens_resin_is_as_strong_in_shear_as_the_plies(study):
    """The recorded reason for the miss: the model holds no weak phase."""
    assert study.RESIN.S13 == study.PLY.S13


@pytest.mark.slow
@pytest.mark.parametrize("specimen", ["4-4", "4-5"])
def test_the_wrinkled_model_misses_the_measured_loss(study, specimen):
    measured = study.SPECIMENS[specimen][2]
    coarse, fine = (study.loss(mesh, specimen) for mesh in ("coarse", "fine"))
    assert fine == pytest.approx(coarse, abs=2.0), "converged, in points"
    for predicted in (fine, study.loss_larc05("fine", specimen)):
        assert -15.0 < predicted < 0.0
        assert predicted > 0.5 * measured, "less than half the measured loss"
