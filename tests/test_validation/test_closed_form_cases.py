"""One hundred measured coupons through the public API.

``closed_form_cases.json`` holds the size, layup, ply thickness, material
and measured strength of each coupon, and its closed-form prediction. Every
case is built from those values with ``AnalysisConfig`` alone, every other
setting at its default, so these tests say that a user who types in the
published sizes gets the pinned predictions. They also check the ranges
the bending warnings quote.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from wrinklefe.analysis import AnalysisConfig, AnalysisResults, WrinkleAnalysis
from wrinklefe.core.eccentricity import (
    BENDING_BOUND_BELOW_FLAG_CAVEAT,
    BENDING_BOUND_CAVEAT,
)
from wrinklefe.core.layup import parse_layup
from wrinklefe.core.material import MaterialLibrary

_DATA = json.loads(
    (Path(__file__).parent / "closed_form_cases.json").read_text())
_CASES = _DATA["cases"]
_ML = MaterialLibrary()


def _configs(case: dict) -> list[AnalysisConfig]:
    """One configuration, or one per strip for a coupon with several."""
    settings: dict = {
        "morphology": case["morphology"],
        "loading": case["loading"],
        "amplitude": case["amplitude_mm"],
        "wavelength": case["wavelength_mm"],
        "angles": parse_layup(case["layup"]),
        "ply_thickness": case["ply_thickness_mm"],
        "material": _ML.get(case["material"]),
        "analytical_only": True,
    }
    if "width_mm" in case:
        settings["width"] = case["width_mm"]
    return [
        AnalysisConfig(**settings, **strip)
        for strip in (
            [{"strip_plies_above": plies, "decay_floor": kept}
             for plies, kept in case["stations"]]
            if "stations" in case else [{}]
        )
    ]


def _predict(case: dict) -> AnalysisResults:
    results = [WrinkleAnalysis(cfg).run() for cfg in _configs(case)]
    return min(results, key=lambda r: r.analytical_knockdown)


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c["case"])
def test_the_prediction_is_the_pinned_one(case):
    res = _predict(case)
    assert res.analytical_knockdown == pytest.approx(
        case["predicted_kd"], abs=1e-6)
    if case["loading"] == "tension":
        assert res.governing_bound is None
        return
    assert res.kink_band_knockdown == pytest.approx(
        case["kink_band_kd"], abs=1e-6)
    if "bending_kd" not in case:
        # An embedded wrinkle leaves the load path in place.
        assert not res.bending_bound_applied
        assert res.governing_bound == "kink_band"
        return
    assert res.bending_knockdown == pytest.approx(
        case["bending_kd"], abs=1e-6)
    assert res.governing_bound == (
        "bending" if case["bending_kd"] < case["kink_band_kd"]
        else "kink_band")


def test_the_set_is_the_documented_one():
    assert len(_CASES) == len({c["case"] for c in _CASES}) == 100
    assert Counter(c["case"].split("-")[0] for c in _CASES) == {
        "A": 30, "B": 30, "C": 6, "D": 4, "H": 6, "I": 1, "J": 5, "K": 5,
        "M": 13}
    assert Counter(c["morphology"] for c in _CASES) == {
        "rod": 73, "uniform": 10, "graded": 6, "dent": 8, "hump": 2,
        "strip": 1}
    assert set(_DATA["sources"]) == {c["case"].split("-")[0] for c in _CASES}


def test_the_rod_lengths_follow_the_stated_estimate():
    """Datasets A and B: the length is estimated from the height."""
    assert "3.77 h^0.52" in _DATA["notes"]["A, B"]
    for case in _CASES:
        if case["case"][0] in "AB":
            assert case["wavelength_mm"] / 2 == pytest.approx(
                3.77 * case["amplitude_mm"] ** 0.52, rel=1e-9)


def _error(knockdown: float, case: dict) -> float:
    return 100.0 * (knockdown / case["measured_kd"] - 1.0)


def test_the_bending_warnings_quote_these_cases():
    """The ranges in the two warnings of a result the bending bound set."""
    flagged, below = [], []
    for case in _CASES:
        if case["loading"] == "tension":
            continue
        res = _predict(case)
        if res.governing_bound == "bending":
            (flagged if res.bending_dominated else below).append((case, res))

    errors = [_error(r.analytical_knockdown, c) for c, r in flagged]
    kink = [_error(float(r.kink_band_knockdown), c) for c, r in flagged]
    assert len(flagged) == 10
    assert (round(min(errors)), round(max(errors))) == (-23, 20)
    assert (round(min(kink)), round(max(kink))) == (13, 119)
    assert "On the 10 measured cases" in BENDING_BOUND_CAVEAT
    assert "23% conservative to 20% unsafe" in BENDING_BOUND_CAVEAT
    assert "13% to 119% unsafe" in BENDING_BOUND_CAVEAT

    errors = [_error(r.analytical_knockdown, c) for c, r in below]
    assert len(below) == 26
    assert Counter(c["morphology"] for c, _ in below) == {
        "rod": 24, "dent": 2}
    assert (round(min(errors)), round(max(errors))) == (-13, 53)
    assert sum(e > 20.0 for e in errors) == 9
    text = BENDING_BOUND_BELOW_FLAG_CAVEAT
    assert "On the 26 measured cases" in text
    assert "24 of them small wrinkles over a rod" in text
    assert "13% conservative to 53% unsafe" in text
    assert "more than 20% unsafe on 9" in text


def test_a_twenty_percent_dent_is_flagged():
    """Its eccentricity is exactly 0.10 of the thickness, and the rounding
    of the summed ply thicknesses must not decide the flag."""
    for case in _CASES:
        if case["case"] in ("D-DENT-2", "H-MD-20", "H-UD-20"):
            res = _predict(case)
            assert res.load_path_eccentricity_ratio == pytest.approx(0.10)
            assert res.bending_dominated


@pytest.mark.parametrize("plies, ply_thickness", [
    (20, 0.2), (8, 0.183), (24, 0.131)])
def test_rounding_does_not_decide_the_flag(plies, ply_thickness):
    """The dent is a rounding error shallower than 20 % of the thickness,
    which puts the ratio that far below 0.10. The error is put in by hand:
    how the ply thicknesses add up depends on the Python version (from 3.12
    on, ``sum`` compensates for it)."""
    height = 0.2 * plies * ply_thickness * (1.0 - 1e-12)
    res = WrinkleAnalysis(AnalysisConfig(
        morphology="dent", amplitude=height,
        wavelength=11.0, angles=[0.0] * plies, ply_thickness=ply_thickness,
        analytical_only=True)).run()
    ratio = res.load_path_eccentricity_ratio
    assert ratio is not None and 0.10 - 1e-12 < ratio < 0.10
    assert res.bending_dominated
