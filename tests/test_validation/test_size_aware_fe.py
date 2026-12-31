"""The size-aware FE study of issue #453 stays what the ledger pins.

Two candidate FE strength measures for embedded flat-surface wrinkles --
the progressive-damage peak load and the load at cohesive-zone (CZM)
delamination onset -- were scored on Datasets C, D, E, L-WM and M against
the first-ply FE they were meant to replace. Neither reached the issue's
bar (a worst case of at most +15 % on every set), so the docs and
``FE_STRENGTH_CAVEAT`` carry an explicit scope exclusion with the measured
numbers. ``validation/size_aware_fe_study.py`` regenerates the study; its
``--ledger`` output is the ``size_aware_fe`` section of ``ledger.json``.

Fast tests keep the exclusion's quoted numbers equal to the pinned ones.
The slow test re-solves a cheap subset through the driver so the pinned
values cannot drift silently: the CZM initiation load (one elastic
increment, seconds per case) on one case of every dataset, and the
progressive peak on one UD coupon and its pristine baseline.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
_LEDGER = json.loads((_HERE / "ledger.json").read_text())
_STUDY = _LEDGER["size_aware_fe"]
_DATASETS = _STUDY["datasets"]

_MEASURES = ("first_ply", "progressive_peak", "czm_initiation")


def _err(pred: float, meas: float) -> float:
    return (pred - meas) / meas * 100.0


def _errors(ds: str, measure: str) -> list[float]:
    return [_err(r[measure], r["measured"]) for r in _DATASETS[ds]["cases"]]


def _worst(ds: str, measure: str) -> float:
    return max(_errors(ds, measure))


def _unsafe(ds: str, measure: str) -> int:
    return sum(e > 0.5 for e in _errors(ds, measure))


# ----------------------------------------------------------------------
# The pinned section is complete and self-consistent
# ----------------------------------------------------------------------

def test_every_scored_case_is_pinned_for_every_measure():
    assert {ds: len(v["cases"]) for ds, v in _DATASETS.items()} == {
        "C": 3, "D": 4, "E": 9, "L-WM": 6, "M": 12,
    }
    for ds, block in _DATASETS.items():
        for row in block["cases"]:
            for m in _MEASURES:
                assert isinstance(row[m], float), (ds, row["case"], m)
            assert isinstance(row["progressive_converged"], bool)
        assert block["absolute_MPa"] == (ds == "M")


def test_knockdowns_are_the_pinned_stresses_over_the_pristine_peak():
    """A knockdown row must be its own MPa values over the dataset's
    pristine progressive peak (CZM initiation capped at 1)."""
    for _ds, block in _DATASETS.items():
        if block["absolute_MPa"]:
            continue
        sp = block["pristine_progressive_MPa"]
        for row in block["cases"]:
            assert row["progressive_peak"] == pytest.approx(
                row["progressive_peak_MPa"] / sp, abs=2e-4)
            assert row["czm_initiation"] == pytest.approx(
                min(row["czm_initiation_MPa"], sp) / sp, abs=2e-4)


def test_dataset_m_rows_are_absolute_onset_stresses():
    for row in _DATASETS["M"]["cases"]:
        assert row["measured"] > 50.0  # MPa, not a knockdown
        assert row["czm_initiation"] == row["czm_initiation_MPa"]
        assert row["progressive_peak"] == row["progressive_peak_MPa"]


def test_the_study_scores_the_same_cases_as_the_head_to_head():
    """Same measurements as ``head_to_head_cases.csv`` (issue #433) for
    C, D and E, so the two tables can be read side by side."""
    import csv

    table = _REPO / "validation" / "head_to_head_cases.csv"
    if not table.exists():
        pytest.skip("a rendered table, not shipped in the sdist")
    rows = list(csv.DictReader(table.read_text().splitlines()))
    h2h = {(r["dataset"], r["case"]): float(r["measured"]) for r in rows}
    for ds, label in (("C", "C Mukhopadhyay comp"), ("D", "D Wang dent/hump"),
                      ("E", "E Li2024 UD comp")):
        for row in _DATASETS[ds]["cases"]:
            # The table is written to four decimals.
            assert h2h[(label, row["case"])] == pytest.approx(
                row["measured"], abs=5.1e-5)


# ----------------------------------------------------------------------
# The exclusion's numbers
# ----------------------------------------------------------------------

def test_neither_measure_meets_the_fifteen_percent_bar():
    for m in ("progressive_peak", "czm_initiation"):
        worst = max(_worst(ds, m) for ds in _DATASETS)
        assert worst > 15.0, (m, worst)


def test_the_worst_cases_sit_where_the_exclusion_says():
    # Multidirectional compression (C, D): both measures unsafe on every
    # case, and worse than the first-ply FE they would replace.
    assert _worst("D", "progressive_peak") == pytest.approx(73.9, abs=2.0)
    assert _worst("D", "czm_initiation") == pytest.approx(138.7, abs=2.0)
    assert _worst("C", "first_ply") == pytest.approx(5.3, abs=1.0)
    assert _worst("D", "first_ply") == pytest.approx(54.4, abs=2.0)
    for ds in "CD":
        for m in ("progressive_peak", "czm_initiation"):
            assert _unsafe(ds, m) == len(_DATASETS[ds]["cases"]), (ds, m)
            assert _worst(ds, m) > _worst(ds, "first_ply"), (ds, m)
    # Wet lay-up (quarantined) L-WM.
    assert _worst("L-WM", "progressive_peak") == pytest.approx(23.1, abs=2.0)
    assert _unsafe("L-WM", "progressive_peak") == 2
    assert _worst("L-WM", "czm_initiation") == pytest.approx(74.0, abs=2.0)
    assert _unsafe("L-WM", "czm_initiation") == 6
    # Tension damage onset (M, on the rod-wrinkle geometry of issue #469):
    # a peak load is not an onset (every coupon unsafe); the CZM onset is
    # conservative on average but unsafe on four coupons.
    assert _worst("M", "progressive_peak") == pytest.approx(535.8, abs=10.0)
    assert _unsafe("M", "progressive_peak") == 12
    assert _worst("M", "czm_initiation") == pytest.approx(83.2, abs=2.0)
    assert _unsafe("M", "czm_initiation") == 4
    assert sum(_errors("M", "czm_initiation")) / 12 < -10.0
    # UD glass (E), with its knockdowns over the source papers' 1216 MPa:
    # the peak load straddles the measurement (it was 25% to 51% below it
    # on all nine while they were over 830 MPa), and the CZM onset is
    # unsafe on every coupon.
    assert _worst("E", "progressive_peak") == pytest.approx(10.3, abs=1.0)
    assert min(_errors("E", "progressive_peak")) == pytest.approx(
        -28.8, abs=1.0)
    assert _unsafe("E", "progressive_peak") == 2
    assert _worst("E", "first_ply") == pytest.approx(11.7, abs=1.0)
    assert _unsafe("E", "first_ply") == 5
    assert _worst("E", "czm_initiation") == pytest.approx(72.7, abs=2.0)
    assert _unsafe("E", "czm_initiation") == 9


def test_most_of_dataset_m_has_no_progressive_peak():
    """In tension many wrinkled coupons keep taking load to the end of the
    ramp, so what is scored as their "peak" is the stress there and
    depends on where the ramp ends (issue #531). The pin says which rows
    that is true of."""
    rows = _DATASETS["M"]["cases"]
    assert all(isinstance(r["progressive_reached_peak"], bool) for r in rows)
    rising = {r["case"] for r in rows if not r["progressive_reached_peak"]}
    assert rising == {
        "M-MD-1", "M-MD-2", "M-MD-3", "M-MD-4", "M-MD-5",
        "M-MD-8", "M-MD-9", "M-UD-10", "M-UD-11",
    }


def test_no_measure_responds_to_depth_on_dataset_e():
    """On E's fixed-angle cases (15.8-16.7 deg) the measured knockdown
    falls from 0.52 to 0.36 with depth; no FE measure falls with it."""
    rows = [r for r in _DATASETS["E"]["cases"] if 15.5 <= r["theta_deg"] <= 17.0]
    assert len(rows) == 6
    rows.sort(key=lambda r: r["size"])
    measured = [r["measured"] for r in rows]
    assert (measured[0], min(measured)) == (0.517, 0.357)
    # The shallowest keeps more than a quarter more than the deepest.
    assert measured[-1] / measured[0] < 0.75
    for m in _MEASURES:
        assert abs(rows[0][m] - rows[-1][m]) < 0.02, m
        vals = [r[m] for r in rows]
        assert max(vals) - min(vals) < 0.1, m


def test_czm_initiation_cannot_see_the_wrinkle_on_multidirectional_coupons():
    """On C and D every interface onset lies above the pristine peak, so
    the capped knockdown is 1.0 on every case. The flat coupon first
    initiates at a loaded end of the model (where the end displacement
    meets the free edge; issue #465), still above the pristine peak."""
    for ds in "CD":
        block = _DATASETS[ds]
        assert all(r["czm_initiation"] == 1.0 for r in block["cases"])
        assert block["near_flat_czm_initiation_MPa"] > block[
            "pristine_progressive_MPa"]
    # On the UD sets the flat coupon never initiates; on M the wrinkle
    # governs (the flat coupon initiates above every wrinkled value).
    for ds in ("E", "L-WM"):
        assert _DATASETS[ds]["near_flat_czm_initiation_MPa"] > 1.0e4
    assert _DATASETS["M"]["near_flat_czm_initiation_MPa"] > max(
        r["czm_initiation_MPa"] for r in _DATASETS["M"]["cases"])


def test_the_caveat_quotes_the_pinned_numbers():
    """The exclusion quotes six worst cases ("about 74% and 139%", ...)
    in a fixed order, then Dataset E's: the range of the peak load and
    the worst case of the CZM onset."""
    from wrinklefe.io.export import FE_STRENGTH_CAVEAT

    tail = FE_STRENGTH_CAVEAT.split("no FE strength path is offered")[1]
    numbers = [int(m) for m in re.findall(r"(\d+)%", tail)]
    expected = [
        max(_worst(ds, "progressive_peak") for ds in "CD"),
        max(_worst(ds, "czm_initiation") for ds in "CD"),
        _worst("L-WM", "progressive_peak"),
        _worst("L-WM", "czm_initiation"),
        _worst("M", "progressive_peak"),
        _worst("M", "czm_initiation"),
        -min(_errors("E", "progressive_peak")),
        _worst("E", "progressive_peak"),
        _worst("E", "czm_initiation"),
    ]
    assert numbers == [round(e) for e in expected]
    assert _unsafe("E", "czm_initiation") == len(_DATASETS["E"]["cases"]) == 9
    assert "was above it on all nine coupons" in tail
    assert "Use the analytical knockdown there." in FE_STRENGTH_CAVEAT


# ----------------------------------------------------------------------
# Re-solve a cheap subset through the driver
# ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def driver():
    sys.path.insert(0, str(_REPO / "validation"))
    sys.path.insert(0, str(_REPO / "scripts"))
    import size_aware_fe_study as module

    return module


def _row(ds: str, case: str) -> dict:
    return next(r for r in _DATASETS[ds]["cases"] if r["case"] == case)


@pytest.mark.slow
@pytest.mark.parametrize(("ds", "case"), [
    ("C", "C-COMP-3"), ("D", "D-DENT-2"), ("E", "E-7"),
    ("L-WM", "L-WM-2-3"), ("M", "M-MD-1"),
])
def test_czm_initiation_load_matches_the_pinned_value(driver, ds, case,
                                                       tmp_path):
    """One elastic CZM increment per case (seconds): the initiation load
    is exact, so the tolerance only absorbs BLAS noise."""
    c = next(c for c in driver.cases(ds) if c.case == case)
    cache = driver.Cache(tmp_path / "cache.json")
    driver.solve_init(c, cache)
    got = cache.get(driver._init_key(c))["sigma_MPa"]
    pinned = _row(ds, case)["czm_initiation_MPa"]
    assert got == pytest.approx(pinned, rel=_STUDY["rel_tolerance"])


@pytest.mark.slow
def test_progressive_peak_matches_the_pinned_value_on_a_ud_coupon(driver,
                                                                   tmp_path):
    """The wrinkled L-WM-4-3 coupon and the flat YC300 baseline (both
    converged runs, about a minute together)."""
    c = next(c for c in driver.cases("L-WM") if c.case == "L-WM-4-3")
    cache = driver.Cache(tmp_path / "cache.json")
    driver.solve_first_and_prog(c, cache, prog=True)
    block = _DATASETS["L-WM"]
    tol = _STUDY["rel_tolerance"]
    prist = cache.get(f"pristine|{c.pristine}")
    assert prist["converged"] is True
    assert prist["peak_MPa"] == pytest.approx(
        block["pristine_progressive_MPa"], rel=tol)
    prog = cache.get(f"prog|L-WM|{c.geometry}")
    assert prog["peak_MPa"] == pytest.approx(
        _row("L-WM", "L-WM-4-3")["progressive_peak_MPa"], rel=tol)
    kd = driver.predictions(c, cache)["(a) prog. peak"]
    assert kd == pytest.approx(_row("L-WM", "L-WM-4-3")["progressive_peak"],
                               rel=tol)
