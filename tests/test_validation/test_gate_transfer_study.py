"""The gate-transfer claims of issue #435, pinned.

``docs/internal/VALIDATION.md`` ("Gate transfer to new materials") states:

* the shipped penetration-gate presets do not transfer blind to UD carbon,
  on the pooled sets (Shi, Thor, Pilato) and on the quarantined one: the
  vacuum-bag preset is unsafe on every case and the moulded preset is
  conservative on every case, by up to 82 %;
* re-fitting ``gamma_Y`` to one wrinkled test predicted Pilato's other
  cases well, and missed Shi's and Thor's by up to a quarter;
* it failed on Krishnappa & Gururaja's 18 configurations, where the fitted
  ``gamma_Y`` is not a material constant, even within one wrinkle
  position. That dataset is quarantined (issue #445), so it is reported
  on its own and the one-test question stays open.

These tests fail if the gate or the ledger changes in a way that makes
any of those statements untrue.
"""

from __future__ import annotations

import dataclasses
import statistics
import sys
from pathlib import Path

import pytest

from wrinklefe.core.penetration_gate import GATE_LI2024_MOULDED, GATE_LI2025_VACBAG

_ROOT = Path(__file__).resolve().parents[2]
_LARGE = "L Krishnappa (2024)"


@pytest.fixture(scope="module")
def study():
    sys.path.insert(0, str(_ROOT / "validation"))
    import gate_transfer_study

    return gate_transfer_study


@pytest.fixture(scope="module")
def cases(study):
    data = study.carbon_cases()
    assert sum(len(v) for v in data.values()) == 28
    assert len(data[_LARGE]) == 18
    return data


@pytest.fixture(scope="module")
def pooled(study, cases):
    """The carbon sets the ledger does not quarantine."""
    held_out = study.quarantined_labels()
    return {k: v for k, v in cases.items() if k not in held_out}


def test_only_the_wet_layup_set_is_quarantined(study, pooled):
    assert study.quarantined_labels() == {_LARGE}
    assert sum(len(v) for v in pooled.values()) == 10


def test_blind_presets_miss_new_carbon_in_opposite_directions(
        study, cases, pooled):
    """The vacuum-bag preset is unsafe on every case; the moulded preset
    is unsafe on none and up to 82 % conservative. (Until Dataset E was
    put on the source's 1216 MPa pristine strength, the moulded preset
    was unsafe on 7 of the 10, by up to +97 %.)"""
    vacbag = dataclasses.replace(GATE_LI2025_VACBAG, position_q=None)
    moulded = [e for c in pooled.values()
               for e in study.blind_errors(c, GATE_LI2024_MOULDED)]
    assert sum(e > 0.5 for e in moulded) == 0
    assert max(moulded) == pytest.approx(-0.4, abs=0.2)
    assert min(moulded) == pytest.approx(-82.2, abs=0.5)
    assert sum(e < -5.0 for e in moulded) == 9
    assert all(e > 0.5 for c in pooled.values()
               for e in study.blind_errors(c, vacbag))
    # The quarantined set, on its own, agrees.
    held = study.blind_errors(cases[_LARGE], GATE_LI2024_MOULDED)
    assert sum(e > 0.5 for e in held) == 0
    assert max(held) == pytest.approx(-10.8, abs=0.5)
    assert all(e > 0.5 for e in study.blind_errors(cases[_LARGE], vacbag))


def test_one_test_calibration_works_on_pilato(study, cases):
    """Pilato (5 cases): small errors, stable gamma_Y. (With the preset
    shape fitted before Dataset E's re-normalisation this held on Shi as
    well; see the next test.)"""
    errs, gammas, failed = study.anchored_errors(
        cases["K Pilato (2022)"], GATE_LI2024_MOULDED)
    assert failed == 0 and len(errs) == 20
    assert statistics.mean(abs(x) for x in errs) < 6.0
    assert max(abs(x) for x in errs) < 11.0
    assert max(gammas) / min(gammas) < 1.6


def test_one_test_calibration_is_mixed_on_shi_and_thor(study, cases):
    """Shi's three cases and Thor's two: never more than 15% unsafe, but
    misses of 26% and 24% on the conservative side."""
    for label, n, mae, low, high in (
            ("H Shi (2025)", 6, 13.2, -26.1, 13.6),
            ("J Thor (2021)", 2, 18.7, -24.2, 13.1)):
        errs, gammas, failed = study.anchored_errors(
            cases[label], GATE_LI2024_MOULDED)
        assert failed == 0 and len(errs) == n
        assert statistics.mean(abs(x) for x in errs) == pytest.approx(
            mae, abs=0.5)
        assert min(errs) == pytest.approx(low, abs=0.5)
        assert max(errs) == pytest.approx(high, abs=0.5)
        assert max(errs) < 15.0
        assert min(errs) < -20.0
        assert max(gammas) / min(gammas) < 1.6


def test_one_test_calibration_fails_on_the_quarantined_set(study, cases):
    """Krishnappa & Gururaja (18 configurations, one material): no single
    test calibrates the gate, and gamma_Y is not a material constant."""
    errs, gammas, failed = study.anchored_errors(
        cases[_LARGE], GATE_LI2024_MOULDED)
    assert failed == 0 and len(errs) == 18 * 17
    assert statistics.mean(abs(x) for x in errs) > 12.0
    assert sum(x > 15.0 for x in errs) / len(errs) > 0.2
    assert max(errs) > 50.0
    assert max(gammas) / min(gammas) > 3.0


def test_even_one_position_of_the_quarantined_set_calibrates_poorly(
        study, cases):
    """Within WL, WM or WR alone the one-test error is still at least
    twice Pilato's (5 %)."""
    pilato, _gammas, _failed = study.anchored_errors(
        cases["K Pilato (2022)"], GATE_LI2024_MOULDED)
    floor = 2.0 * statistics.mean(abs(x) for x in pilato)
    groups = study.position_groups(cases[_LARGE])
    assert sorted(groups) == ["WL", "WM", "WR"]
    for group in groups.values():
        errs, _gammas, _failed = study.anchored_errors(
            group, GATE_LI2024_MOULDED)
        assert statistics.mean(abs(x) for x in errs) > max(8.0, floor)


def test_the_steep_vacuum_bag_shape_does_not_transfer(study, cases):
    vacbag = dataclasses.replace(GATE_LI2025_VACBAG, position_q=None)
    failed = sum(study.anchored_errors(c, vacbag)[2] for c in cases.values())
    assert failed >= 5  # its penetration term is ~0 on Pilato's wrinkles
