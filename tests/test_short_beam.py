"""Short-beam shear: the dataset, the compression comparison and the
experimental screening estimate.

All three are kept apart from the validated models, and the tests here
hold them apart: the dataset stays unscored, and no analysis path uses
the estimate.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import json
import math
import re
import statistics
import sys
from pathlib import Path

import pytest

import wrinklefe
from wrinklefe.core.process import ManufacturingProcess
from wrinklefe.core.short_beam import (
    SHORT_BEAM_CAVEAT,
    SHORT_BEAM_LI2027,
    calibrate_short_beam,
    screen_short_beam,
    short_beam_retention,
    smallest_noticeable_loss,
)

_ROOT = Path(__file__).resolve().parents[1]
_VALIDATION = _ROOT / "validation"
_SRC = Path(wrinklefe.__file__).parent
_STUDY = "li_2027_ud_glass_insert_wrinkles"

#: Li (2027), Table 3 with the sizes of Table 2: case, thickness, insert
#: height and length, modulus and its CoV, strength and its CoV, and the
#: strength deviation as printed (%).
_TABLE_3 = [
    ("4-1", 4, 0.5, 11.4, 5.56, 3.51, 78.92, 2.55, -0.22),
    ("4-2", 4, 0.5, 5.6, 5.38, 3.83, 79.27, 0.94, -0.21),
    ("4-3", 4, 0.5, 3.6, 5.62, 7.49, 79.04, 3.19, -0.07),
    ("4-4", 4, 1.0, 7.4, 4.76, 4.27, 55.82, 7.43, -29.43),
    ("4-5", 4, 1.5, 11.0, 2.82, 6.78, 43.29, 9.94, -45.27),
    ("6-4", 6, 1.0, 7.4, 5.48, 2.43, 68.38, 3.32, -11.77),
    ("6-5", 6, 1.5, 11.0, 3.83, 7.32, 51.53, 2.55, -33.51),
    ("8-4", 8, 1.0, 7.4, 5.96, 1.98, 73.45, 4.03, -3.11),
    ("8-5", 8, 1.5, 11.0, 5.92, 4.89, 61.24, 6.12, -19.21),
    ("8-6", 8, 2.0, 44.0, 2.28, 3.88, 23.34, 9.04, -69.21),
    ("8-7", 8, 2.0, 22.5, 1.96, 4.54, 41.67, 7.21, -45.03),
    ("8-8", 8, 2.0, 15.0, 3.95, 1.76, 52.79, 4.33, -30.36),
]


@pytest.fixture(scope="module")
def loader():
    sys.path.insert(0, str(_VALIDATION))
    import short_beam_data

    return short_beam_data


@pytest.fixture(scope="module")
def study(loader):
    return loader.load_study(_STUDY)


@pytest.fixture
def document(loader):
    return copy.deepcopy(json.loads(loader.DATA_FILE.read_text(encoding="utf-8")))


# --- The dataset -------------------------------------------------------


def test_the_cases_match_the_papers_table(study):
    rows = [
        (c.case, c.thickness_mm, c.insert_height_mm, c.insert_length_mm,
         c.modulus_GPa, c.modulus_cov_pct, c.strength_MPa, c.strength_cov_pct)
        for c in study.cases
    ]
    assert rows == [row[:-1] for row in _TABLE_3]
    assert all(c.repeats == 5 and c.span_mm == 4 * c.thickness_mm for c in study.cases)
    plies = {c.thickness_mm: (c.plies_above, c.plies_below) for c in study.cases}
    assert plies == {4: (5, 5), 6: (7, 8), 8: (10, 10)}
    pristine = {c.thickness_mm: c.pristine_strength_MPa for c in study.cases}
    assert pristine == {4: 79.1, 6: 77.5, 8: 75.8}


def test_derived_retentions_match_the_printed_ones_except_4_2(study):
    """0.015: the paper rounds, and works from unrounded strengths."""
    off = {}
    for case, row in zip(study.cases, _TABLE_3, strict=True):
        derived = 100 * (case.retention - 1)
        if abs(derived - row[-1]) > 0.015:
            off[case.case] = (derived, row[-1])
    assert list(off) == ["4-2"]
    derived, printed = off["4-2"]
    assert derived == pytest.approx(-printed, abs=0.015)
    assert any("4-2" in note for note in study.info["source_errors"])


def test_the_stated_angle_is_the_chord_angle(study):
    assert study.info["geometry"]["angle_convention"] == "chord"
    for c in study.cases:
        chord = math.degrees(math.atan(2 * c.insert_height_mm / c.insert_length_mm))
        assert chord == pytest.approx(c.stated_angle_deg, abs=0.6)


def test_the_conditions_of_the_test_are_recorded(study):
    info = study.info
    assert info["geometry"]["basis"] == "designed"
    assert info["pristine"]["basis"] == "borrowed"
    assert info["quality"]["porosity"] == {"value_pct": None, "upper_bound_pct": 2.0}
    assert info["quality"]["fibre_volume_fraction"] == 0.56
    assert len(info["test"]["departures"]) == 2
    ManufacturingProcess(info["process"]["route"])


def _case(document, index=0):
    return document["studies"][0]["cases"][index]


@pytest.mark.parametrize(("breakage", "message"), [
    (lambda d: _case(d).pop("span_mm"), "case 4-1: missing span_mm"),
    (lambda d: _case(d).update(retention_pct=-0.22), "unknown field retention_pct"),
    (lambda d: _case(d).update(strength_MPa=78920.0), "case 4-1: retention"),
    (lambda d: _case(d).update(strength_MPa=float("nan")), "strength_MPa must be"),
    (lambda d: _case(d).update(strength_MPa=None), "strength_MPa must be"),
    (lambda d: _case(d).update(repeats=4.5), "repeats must be"),
    (lambda d: _case(d).update(insert_height_mm=4.0), "as high as the laminate"),
    (lambda d: _case(d, 1).update(case="4-1"), "share a name"),
    (lambda d: d["units"].update(strength="psi"), "units must be"),
    (lambda d: d["studies"][0].pop("doi"), "missing doi"),
    (lambda d: d["studies"][0].update(cases=[]), "no cases"),
    (lambda d: d["studies"][0]["quality"].pop("porosity"), "missing porosity"),
    (lambda d: d["studies"][0]["geometry"].update(basis="guessed"), "'guessed' is not one"),
    (lambda d: d["studies"][0]["pristine"].update(source=None), "source must not be null"),
    (lambda d: d["studies"].append(d["studies"][0]), "two studies share"),
])
def test_the_loader_rejects_a_malformed_file(loader, document, breakage, message):
    breakage(document)
    with pytest.raises(ValueError, match=re.escape(message)):
        loader.parse_studies(document)


def test_a_second_study_may_leave_out_what_its_source_does_not_report(loader, document):
    second = copy.deepcopy(document["studies"][0])
    second["name"] = "another"
    second["material"]["card"] = None
    second["cases"][0].update(modulus_GPa=None, modulus_cov_pct=None, strength_cov_pct=None)
    document["studies"].append(second)
    assert [s.name for s in loader.parse_studies(document)] == [_STUDY, "another"]


def test_the_dataset_stays_unscored():
    """Not in the ledger, and unknown to every script that counts, plots
    or fits validation cases."""
    ledger = (_ROOT / "tests" / "test_validation" / "ledger.json").read_text()
    for trace in ("s10409-026-60364", "short_beam", "short-beam", "D2344", _STUDY):
        assert trace.lower() not in ledger.lower(), trace

    # The loader, the comparison with compression and the FE study, which
    # is recorded as a negative result. None of them counts or fits a case.
    own = {"short_beam_data.py", "short_beam_vs_compression.py",
           "short_beam_fe_study.py"}
    scripts = [*_VALIDATION.glob("*.py"), *(_ROOT / "scripts").glob("*.py")]
    users = {p.name for p in scripts if "short_beam" in p.read_text(encoding="utf-8")}
    assert users == own
    assert "short_beam" not in (_SRC / "core" / "validation_margins.json").read_text()


# --- The same wrinkles in compression ----------------------------------


def test_short_beam_against_compression(loader):
    import short_beam_vs_compression as study

    pairs = study.shared_wrinkles()
    assert {p.short_beam.case: p.compression_case for p in pairs} == {
        "4-4": "4.2-s-4", "4-5": "4.2-s-5", "6-4": "6.3-s-4",
        "6-5": "6.3-s-5", "8-4": "8.4-s-4", "8-5": "8.4-s-5",
    }
    order = ["4-5", "6-5", "4-4", "8-5", "6-4", "8-4"]
    assert study.rank_order(pairs, "shear_retention") == order
    assert study.rank_order(pairs, "compression_retention") == order
    # The mildest in both: next to nothing in shear, more than half in
    # compression (545 MPa against the supplier's 1216 MPa).
    mildest = next(p for p in pairs if p.short_beam.case == "8-4")
    assert 1 - mildest.shear_retention == pytest.approx(0.031, abs=0.001)
    assert 1 - mildest.compression_retention == pytest.approx(0.552, abs=0.001)
    assert all(p.compression_retention < p.shear_retention for p in pairs)


# --- The screening estimate --------------------------------------------


def test_the_preset_is_the_fit_to_the_dataset(study):
    cases = study.cases
    p = SHORT_BEAM_LI2027
    fit = calibrate_short_beam(
        [c.insert_height_mm for c in cases],
        [c.insert_length_mm for c in cases],
        [c.thickness_mm for c in cases],
        [c.span_mm for c in cases],
        [c.retention for c in cases],
        height_threshold=p.height_threshold,
        typical_cov=round(statistics.mean(c.strength_cov_pct for c in cases)) / 100,
        typical_repeats=cases[0].repeats,
        name=p.name, study=p.study, fitted_materials=p.fitted_materials,
        fitted_process=p.fitted_process,
    )
    for attr in ("loss_coefficient", "largest_fit_error", "largest_loo_error"):
        assert getattr(p, attr) == pytest.approx(getattr(fit, attr), abs=5e-4)
    rounded = dataclasses.replace(
        fit, loss_coefficient=p.loss_coefficient,
        largest_fit_error=p.largest_fit_error, largest_loo_error=p.largest_loo_error,
    )
    assert rounded == p
    assert study.info["material"]["card"] in p.fitted_materials
    assert study.info["process"]["route"] == p.fitted_process.value


def test_the_errors_are_as_stated(study):
    errors = [
        abs(short_beam_retention(c.insert_height_mm, c.insert_length_mm, c.thickness_mm)
            - c.retention)
        for c in study.cases
    ]
    assert max(errors) == pytest.approx(SHORT_BEAM_LI2027.largest_fit_error, abs=5e-4)
    assert statistics.mean(errors) == pytest.approx(0.021, abs=5e-4)


def test_leave_one_out_is_a_refit_without_the_case():
    """The closed form against refitting, on a small made-up set."""
    h, length, t = [1.0, 1.0, 1.5], [4.0, 8.0, 16.0], [4.0] * 3
    span, k = [16.0] * 3, [0.9, 0.6, 0.45]
    whole = calibrate_short_beam(h, length, t, span, k)
    misses = []
    for i in range(3):
        rest = [[v for j, v in enumerate(a) if j != i] for a in (h, length, t, span, k)]
        misses.append(abs(
            short_beam_retention(h[i], length[i], t[i], span[i],
                                 calibrate_short_beam(*rest)) - k[i]
        ))
    assert whole.largest_loo_error == pytest.approx(max(misses))


def test_the_form():
    c = SHORT_BEAM_LI2027.loss_coefficient
    # At the threshold: no loss, also when the ratio only rounds to it.
    assert short_beam_retention(0.5, 11.4, 4.0) == 1.0
    assert short_beam_retention(0.3, 11.4, 2.4) == 1.0
    assert short_beam_retention(0.0, 11.4, 4.0) == 1.0
    # Above it: the share of the span, up to the whole span.
    assert short_beam_retention(1.0, 8.0, 4.0) == pytest.approx(1 - c / 2)
    assert short_beam_retention(1.0, 8.0, 4.0, span=32.0) == pytest.approx(1 - c / 4)
    assert short_beam_retention(1.0, 100.0, 4.0) == pytest.approx(1 - c)


@pytest.mark.parametrize("bad", [
    {"wrinkle_height": float("nan")}, {"wrinkle_height": -0.1},
    {"wrinkle_height": 8.0}, {"wrinkle_length": 0.0}, {"thickness": float("inf")},
    {"span": 0.0}, {"cov": 5.0}, {"cov": 0.0}, {"repeats": 1},
])
def test_bad_inputs_are_rejected(bad):
    good = {"wrinkle_height": 1.0, "wrinkle_length": 7.4, "thickness": 8.0}
    with pytest.raises(ValueError):
        screen_short_beam(**(good | bad))


def test_calibration_rejects_what_it_cannot_fit():
    with pytest.raises(ValueError, match="above the height threshold"):
        calibrate_short_beam([0.4, 1.0], [5, 5], [4, 4], [16, 16], [1.0, 0.8])
    with pytest.raises(ValueError, match="span-to-thickness"):
        calibrate_short_beam([1, 1], [5, 5], [4, 4], [16, 20], [0.9, 0.8])
    with pytest.raises(ValueError, match="equally long"):
        calibrate_short_beam([1, 1], [5], [4, 4], [16, 16], [0.9, 0.8])


def test_the_noticeable_loss_rule():
    # t(0.975, 8) = 2.306; five coupons a set at 5 %.
    assert smallest_noticeable_loss(0.05, 5) == pytest.approx(
        2.306 * 0.05 * (2 / 5) ** 0.5, rel=1e-3)
    assert smallest_noticeable_loss(0.05, 10) < smallest_noticeable_loss(0.05, 5)
    assert smallest_noticeable_loss(0.10, 5) == pytest.approx(
        2 * smallest_noticeable_loss(0.05, 5))


def test_noticed_and_missed_agree_with_the_tests_it_was_fitted_to(study):
    """In-sample, so a consistency check and not evidence."""
    for c in study.cases:
        result = screen_short_beam(c.insert_height_mm, c.insert_length_mm, c.thickness_mm)
        assert result.in_fitted_range, c.case
        measured = 1 - c.retention > result.smallest_noticeable_loss
        assert result.noticeable == measured, c.case


def test_scatter_and_repeats_can_change_the_answer():
    clean = screen_short_beam(1.0, 7.4, 6.0)
    noisy = screen_short_beam(1.0, 7.4, 6.0, cov=0.15, repeats=3)
    assert clean.noticeable and not noisy.noticeable
    assert clean.retention == noisy.retention


@pytest.mark.parametrize(("change", "word"), [
    ({"thickness": 10.0, "wrinkle_height": 2.0, "wrinkle_length": 10.0}, "laminate thickness"),
    ({"wrinkle_height": 0.5}, "height / thickness"),
    ({"wrinkle_length": 60.0}, "length / thickness"),
    ({"span": 40.0}, "span / thickness"),
    ({"unidirectional": False}, "unidirectional"),
    ({"mid_thickness": False}, "mid-thickness"),
])
def test_out_of_range_is_flagged_with_its_reason(change, word):
    result = screen_short_beam(
        **({"wrinkle_height": 2.0, "wrinkle_length": 15.0, "thickness": 8.0} | change))
    assert not result.in_fitted_range
    assert len(result.outside_range) == 1 and word in result.outside_range[0]
    assert word in result.summary()


def test_the_result_says_what_it_is_not():
    result = screen_short_beam(1.0, 7.4, 8.0)
    assert result.caveat == SHORT_BEAM_CAVEAT
    assert SHORT_BEAM_CAVEAT in result.summary()
    for claim in ("Experimental", "twelve coupon", "not validated", "not a part's",
                  "porosity", "compression strength"):
        assert claim in SHORT_BEAM_CAVEAT
    assert "Li et al. (2027)" in result.summary()


def test_no_analysis_path_uses_the_estimate():
    """If this fails, something now depends on an unvalidated estimate."""
    allowed = {
        "core/short_beam.py": None,
        # The package re-exports the entry point and nothing more.
        "analysis/__init__.py": 1,
    }
    for path in sorted(_SRC.rglob("*.py")):
        name = path.relative_to(_SRC).as_posix()
        text = path.read_text(encoding="utf-8")
        uses = sum(
            isinstance(node, ast.ImportFrom) and "short_beam" in (node.module or "")
            or isinstance(node, ast.Import)
            and any("short_beam" in alias.name for alias in node.names)
            for node in ast.walk(ast.parse(text))
        )
        if name not in allowed:
            assert uses == 0 and "short_beam" not in text, name
        elif allowed[name] is not None:
            assert uses == allowed[name], name
    assert "short_beam" not in (_ROOT / "app.py").read_text(encoding="utf-8")


def test_short_beam_is_not_a_load_case():
    from wrinklefe.analysis import AnalysisConfig

    for loading in ("short_beam", "shear"):
        with pytest.raises(ValueError):
            AnalysisConfig(amplitude=0.5, wavelength=10.0, width=10.0, loading=loading)


# --- The documentation page --------------------------------------------


def test_the_docs_page_example_and_table(loader, capsys):
    import short_beam_vs_compression as study

    page = (_ROOT / "docs" / "short_beam_shear.md").read_text(encoding="utf-8")
    code = re.search(r"```python\n(.*?)```", page, re.S).group(1)
    exec(compile(code, "docs/short_beam_shear.md", "exec"), {})  # noqa: S102 - our own page
    printed = capsys.readouterr().out
    assert printed.startswith("False\nTrue\n")
    for p in study.shared_wrinkles():
        c = p.short_beam
        row = (f"| {c.case} | {c.thickness_mm:g} | {c.insert_height_mm:.1f} × "
               f"{c.insert_length_mm:g} | {100 * (1 - p.shear_retention):.0f} % | "
               f"{100 * (1 - p.compression_retention):.0f} % |")
        assert row in page, row
