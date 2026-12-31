"""The FE-strength caveat reaches users, and its claims stay true.

Validation showed where the FE strength outputs match measured strength and
where they do not. That was documented only internally while the app and the
NCR summary showed FE strength numbers with no qualification, next to a tool
pitched for scrap/repair/accept decisions.

Two kinds of test:

* **Delivery** (fast): the caveat appears in the NCR summary (data,
  Markdown and therefore PDF) whenever an FE or progressive-damage block
  does, and in the app beside the FE strength metric.
* **Truth** (the FE half is ``slow``): the numbers the caveat quotes are
  still what the code produces. If someone improves the FE path, these fail
  and the caveat gets rewritten instead of going stale in the
  conservative-looking direction, or worse, the other one.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

from wrinklefe.io.export import (
    FE_STRENGTH_CAVEAT,
    PROGRESSIVE_DAMAGE_CAVEAT,
    build_analysis_summary,
    render_summary_markdown,
    render_summary_pdf,
)

_ROOT = Path(__file__).resolve().parent.parent

_DEFECT = {
    "amplitude_mm": 0.5, "wavelength_mm": 16.0, "width_mm": 12.0,
    "morphology": "stack", "loading": "compression",
    "ply_thickness_mm": 0.183, "n_plies": 8,
    "layup": [0, 45, -45, 90, 90, -45, 45, 0], "material_name": "IM7_8552",
}
_ANALYTICAL = {
    "analytical_knockdown": 0.62, "analytical_strength_MPa": 990.0,
    "damage_index": 0.38, "max_angle_deg": 11.0,
    "effective_angle_deg": 9.0, "morphology_factor": 1.0,
}
_FE = {
    "modulus_retention": 0.97, "modulus_retention_global": 0.96,
    "retention_factors": {"larc05": 0.81, "hashin": 0.85},
    "critical_criterion": "larc05", "critical_mode": "fiber_kinking",
    "critical_ply": 3,
}
_PROGRESSIVE = {
    "knockdown": 0.74, "strength_MPa": 1180.0,
    "pristine_strength_MPa": 1590.0,
}


def _summary(*, fe=None, progressive=None) -> dict:
    eng = dict(_ANALYTICAL, fe=fe)
    if progressive is not None:
        eng["progressive"] = progressive
    return build_analysis_summary(defect=dict(_DEFECT), engineering=eng)


def _assessment(summary: dict) -> dict:
    return summary["engineering_analysis"]


# ----------------------------------------------------------------------
# Delivery: the NCR summary
# ----------------------------------------------------------------------

class TestNcrSummary:
    def test_fe_block_carries_the_caveat(self):
        fe_block = _assessment(_summary(fe=dict(_FE)))["finite_element"]
        assert fe_block["caveat"] == FE_STRENGTH_CAVEAT

    def test_fe_caveat_is_rendered_beside_the_fe_numbers(self):
        md = render_summary_markdown(
            _summary(fe=dict(_FE), progressive=dict(_PROGRESSIVE))
        )
        fe_at = md.index("**Finite-element evaluation**")
        caveat_at = md.index(f"> **Caveat:** {FE_STRENGTH_CAVEAT}")
        next_block_at = md.index("**Research output, not for the disposition: ")
        # Inside the FE block: after its numbers, before the next block.
        assert fe_at < caveat_at < next_block_at

    def test_progressive_block_carries_its_own_caveat(self):
        s = _summary(fe=dict(_FE), progressive=dict(_PROGRESSIVE))
        prog = _assessment(s)["progressive_damage"]
        assert prog["caveat"] == PROGRESSIVE_DAMAGE_CAVEAT
        assert f"> **Caveat:** {PROGRESSIVE_DAMAGE_CAVEAT}" in (
            render_summary_markdown(s)
        )

    def test_an_analytical_only_summary_carries_no_fe_caveat(self):
        """The warning qualifies the FE number; with no FE number it would
        only teach readers to skip it."""
        md = render_summary_markdown(_summary(fe=None))
        assert "Caveat:" not in md

    def test_a_summary_from_before_the_caveat_still_renders_it(self):
        """A summary dict saved by an older version has no ``caveat`` key;
        re-rendering it must still warn, because the number is the same."""
        s = _summary(fe=dict(_FE), progressive=dict(_PROGRESSIVE))
        del _assessment(s)["finite_element"]["caveat"]
        del _assessment(s)["progressive_damage"]["caveat"]
        md = render_summary_markdown(s)
        assert FE_STRENGTH_CAVEAT in md
        assert PROGRESSIVE_DAMAGE_CAVEAT in md

    def test_the_pdf_renders_with_the_caveat(self):
        """The PDF is built from the Markdown, so this guards the renderer
        against choking on the quote line rather than re-checking text."""
        pdf = render_summary_pdf(_summary(fe=dict(_FE)))
        assert pdf[:5] == b"%PDF-" and len(pdf) > 1000

    def test_the_caveat_never_changes_the_disposition(self):
        """The disposition stays on the analytical knockdown: adding (or
        omitting) an FE block must not move it."""
        with_fe = _summary(fe=dict(_FE))["disposition_recommendation"]
        without = _summary(fe=None)["disposition_recommendation"]
        assert with_fe["severity"] == without["severity"]


# ----------------------------------------------------------------------
# Delivery: the app
# ----------------------------------------------------------------------

@pytest.mark.viz
def test_the_app_shows_the_caveat_with_fe_results():
    pytest.importorskip("streamlit", reason="Streamlit not installed.")
    import matplotlib

    matplotlib.use("Agg")
    from streamlit.testing.v1 import AppTest

    from wrinklefe.analysis import AnalysisConfig

    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    at = AppTest.from_file(str(_ROOT / "app.py"), default_timeout=300)
    at.session_state["_wf_acknowledged"] = True
    at.run()
    # A coarse FE case, seeded the way an uploaded config is.
    at.session_state["_pending_config"] = AnalysisConfig(
        amplitude=0.4, wavelength=16.0, analytical_only=False,
        nx=8, ny=4, nz_per_ply=1,
    )
    at.run()
    for button in at.button:
        if button.label == "Run analysis":
            button.click()
            break
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["results"].get("fe") is not None
    warnings_shown = [w.value for w in at.warning]
    assert any(FE_STRENGTH_CAVEAT in w for w in warnings_shown), warnings_shown


@pytest.mark.viz
def test_the_app_shows_no_fe_caveat_on_an_analytical_run():
    pytest.importorskip("streamlit", reason="Streamlit not installed.")
    import matplotlib

    matplotlib.use("Agg")
    from streamlit.testing.v1 import AppTest

    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    at = AppTest.from_file(str(_ROOT / "app.py"), default_timeout=300)
    at.session_state["_wf_acknowledged"] = True
    at.run()
    for checkbox in at.checkbox:
        if checkbox.key == "sb_analytical_only":
            checkbox.set_value(True)
    at.run()
    for button in at.button:
        if button.label == "Run analysis":
            button.click()
            break
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert not any(FE_STRENGTH_CAVEAT in w.value for w in at.warning)


# ----------------------------------------------------------------------
# Truth: the caveat's numbers are still what the code produces
# ----------------------------------------------------------------------

def _pct(text: str) -> list[int]:
    return [int(m) for m in re.findall(r"[+]?(\d+)%", text)]


class TestProgressiveClaimsMatchTheLedger:
    """Fast: the progressive caveat quotes pinned ledger values, of the
    model an analysis runs (plain ply discount).  It used to quote the
    crack-band variant, which only a validation script runs."""

    @staticmethod
    def _errors(dataset: str) -> list[float]:
        ledger = json.loads(
            (_ROOT / "tests" / "test_validation" / "ledger.json").read_text()
        )
        return [
            (row["progressive_peak"] / row["measured"] - 1.0) * 100.0
            for row in ledger["size_aware_fe"]["datasets"][dataset]["cases"]
        ]

    def test_the_quoted_errors_are_the_pinned_ones(self):
        """On the glass coupons the peak was below the measurement on all
        nine (25% to 51%) while their knockdowns were strengths over
        830 MPa; over the source papers' 1216 MPa it straddles it."""
        multidirectional = self._errors("C") + self._errors("D")
        glass = self._errors("E")
        assert (len(multidirectional), len(glass)) == (7, 9)
        assert min(multidirectional) > 0.0
        assert min(glass) < 0.0 < max(glass)
        assert sum(e > 0.5 for e in glass) == 2
        assert _pct(PROGRESSIVE_DAMAGE_CAVEAT) == [
            round(min(multidirectional)), round(max(multidirectional)),
            round(-min(glass)), round(max(glass)),
        ]
        assert (f"it ran from {round(-min(glass))}% below the measurement to "
                f"{round(max(glass))}% above it") in PROGRESSIVE_DAMAGE_CAVEAT


class TestFirstPlyClaimOnTheGlassSeriesMatchesTheLedger:
    """Fast: the fifth unidirectional compression study, Li (2024), is not
    re-solved here. Its first-ply retentions are pinned in the size-aware
    study's ledger section, and the caveat quotes their errors."""

    def test_the_quoted_errors_are_the_pinned_ones(self):
        ledger = json.loads(
            (_ROOT / "tests" / "test_validation" / "ledger.json").read_text()
        )
        errs = [
            (row["first_ply"] / row["measured"] - 1.0) * 100.0
            for row in ledger["size_aware_fe"]["datasets"]["E"]["cases"]
        ]
        assert len(errs) == 9
        assert min(errs) == pytest.approx(-28.6, abs=0.5)
        assert max(errs) == pytest.approx(11.7, abs=0.5)
        unsafe = sum(e > 0.5 for e in errs)
        assert unsafe == 5
        assert (
            f"on the nine glass/epoxy coupons of a fifth, scored against a "
            f"supplier's pristine strength, it ran from about "
            f"{round(-min(errs))}% below the measurement to "
            f"{round(max(errs))}% above it, over-predicting on {unsafe}."
        ) in FE_STRENGTH_CAVEAT


# Each claim is re-derived from FE solves (slow). When one stops being true
# the caveat, README.md and docs/interpreting_results.md are rewritten.

def _ses():
    for folder in ("validation", "scripts"):
        sys.path.insert(0, str(_ROOT / folder))
    import strength_error_summary as ses

    return ses


def _errors(label: str) -> dict[str, float]:
    """Signed FE errors of one dataset, on the head-to-head recipes."""
    ses = _ses()
    if label.startswith(("thor_2021", "pilato_2022")):
        return {k: e for k, (_kd, _m, e)
                in ses.fe_larc05_errors_ledger(label).items()}
    if label == "shi":
        return {k: e for k, (_kd, _m, e)
                in ses.fe_larc05_errors_shi().items()}
    if label == "li_2025":
        return {k: e for k, (_kd, _m, e) in ses.fe_larc05_errors().items()}
    cases = next(v for k, v in ses._md_cases().items() if k.startswith(label))
    return {c.case: ses._err(
                ses._fe_retention_kd(c.fe_cfg, **ses._MD_FE_MESH), c.measured)
            for c in cases}


@pytest.mark.slow
@pytest.mark.parametrize(("label", "n", "low", "high"), [
    ("C Mukhopadhyay comp", 3, -3.6, 5.3),
    ("shi", 3, -15.7, 15.0),
    ("thor_2021_qi", 2, 1.6, 14.5),
])
def test_three_multidirectional_studies_are_within_16_percent(
        label, n, low, high):
    """"came within about 16% of measured strength on three studies (8
    coupons, over-predicting by at most about 15%)". Elhajjar's coupons
    were a fourth while their recipe was a whole-thickness wave and their
    strengths were not those of the source's figure; no mesh of a wrinkle
    over a rod has been set up for them."""
    errs = [e for k, e in _errors(label).items() if not k.startswith("H-UD")]
    assert len(errs) == n
    assert min(errs) == pytest.approx(low, abs=1.0)
    assert max(errs) == pytest.approx(high, abs=1.0)
    assert -16.5 < min(errs) and max(errs) < 15.5
    assert "within about 16% of measured strength on three studies (8 " in (
        FE_STRENGTH_CAVEAT)
    assert "over-predicting by at most about 15%" in FE_STRENGTH_CAVEAT


@pytest.mark.slow
def test_the_dents_run_as_a_pair_of_embedded_wrinkles_are_over_predicted():
    """"on a fourth it over-predicted retained strength by up to about 54%:
    that study's surface dents and humps have no mesh of their own and were
    run as pairs of embedded wrinkles"."""
    errs = _errors("D Wang")
    assert max(errs.values()) == pytest.approx(54.4, abs=1.5)
    assert max(errs, key=errs.get) == "D-DENT-2"
    assert "on a fourth it over-predicted retained strength by up to about 54%" in (
        FE_STRENGTH_CAVEAT)
    assert "run as pairs of embedded wrinkles" in FE_STRENGTH_CAVEAT


@pytest.mark.slow
@pytest.mark.parametrize(("label", "n", "low", "high"), [
    ("li_2025", 6, -66.1, -35.9),
    ("shi", 3, -41.2, -39.2),
    ("thor_2021_ud_im7_compression", 2, -21.2, -16.0),
    ("pilato_2022", 5, -18.0, -11.1),
])
def test_four_unidirectional_compression_studies_are_conservative(
        label, n, low, high):
    """"conservative on all 16 coupons of four studies, by up to about
    66%". The fifth, Li (2024), is not conservative throughout: it is
    first_ply in the size-aware study, and
    TestFirstPlyClaimOnTheGlassSeriesMatchesTheLedger pins its claim."""
    errs = [e for k, e in _errors(label).items() if not k.startswith("H-MD")]
    assert len(errs) == n
    assert min(errs) == pytest.approx(low, abs=1.0)
    assert max(errs) == pytest.approx(high, abs=1.0)
    assert max(errs) < 0.0
    assert ("conservative on all 16 coupons of four studies, by up to about "
            "66%") in FE_STRENGTH_CAVEAT


@pytest.mark.slow
def test_the_fe_does_not_see_the_size_of_a_wrinkle():
    """Four Li (2025) wrinkles of 20 degrees, 0.5 to 1.5 mm, measured from
    0.63 to 1.00: the FE gives them all the same retention."""
    rows = _ses().fe_larc05_errors()
    same = [rows[k][0] for k in ("S-M-2", "S-M-4", "S-M-5", "S-A-2")]
    assert max(same) - min(same) < 0.02
