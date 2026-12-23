"""Progressive damage and cohesive zones are shown as research outputs.

Neither did better than first-ply FE against measured compressive strength,
so they come last and say that they are not design values.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis
from wrinklefe.io.export import (
    COHESIVE_ZONE_CAVEAT,
    build_analysis_summary,
    render_summary_markdown,
)

_ROOT = Path(__file__).resolve().parent.parent
_HEADING = "RESEARCH OUTPUTS - not design values"
_SMALL = dict(
    angles=[0.0, 90.0, 90.0, 0.0], amplitude=0.1, nx=6, ny=2,
    domain_length=6.0, wavelength=6.0, width=4.0)


def test_the_text_summary_puts_them_last_under_a_heading():
    cohesive = WrinkleAnalysis(AnalysisConfig(
        **_SMALL, enable_czm=True, czm_n_load_increments=2,
        applied_strain=-0.001)).run().summary()
    assert cohesive.index("First ply failure") < cohesive.index(_HEADING)
    assert cohesive.index(_HEADING) < cohesive.index("Cohesive Zone Modeling")
    progressive = WrinkleAnalysis(AnalysisConfig(
        **_SMALL, enable_progressive_damage=True,
        progressive_n_increments=2)).run().summary()
    assert progressive.index("First ply failure") < progressive.index(_HEADING)
    assert progressive.index(_HEADING) < progressive.index("Progressive Damage")
    assert _HEADING not in WrinkleAnalysis(
        AnalysisConfig(**_SMALL)).run().summary()


def test_the_ncr_summary_puts_it_after_the_acceptance_limit():
    summary = build_analysis_summary(
        defect={"amplitude_mm": 0.5}, engineering={
            "analytical_knockdown": 0.6,
            "progressive": {"knockdown": 0.7, "strength_MPa": 900.0,
                            "pristine_strength_MPa": 1300.0}},
        critical_limit={
            "parameter": "amplitude", "critical_value": 0.2, "target": 0.8,
            "objective": "knockdown", "achieved_knockdown": 0.8})
    text = render_summary_markdown(summary)
    limit = text.index("**Acceptance limit")
    research = text.index("**Research output, not for the disposition")
    assert limit < research < text.index("## 4. Criteria cited")
    assert "ply-discount" in text and "crack-band" not in text


def test_the_cohesive_caveat_quotes_the_ledger():
    sets = json.loads((
        _ROOT / "tests" / "test_validation" / "ledger.json"
    ).read_text(encoding="utf-8"))["size_aware_fe"]["datasets"]

    def errors(*names: str) -> list[float]:
        return [100.0 * (row["czm_initiation"] / row["measured"] - 1.0)
                for name in names for row in sets[name]["cases"]]

    compression, tension = errors("C", "D"), errors("M")
    assert len(compression) == 7 and min(compression) > 0.5
    assert f"by up to {max(compression):.0f}%, and" in COHESIVE_ZONE_CAVEAT
    unsafe = sum(e > 0.5 for e in tension)
    assert f"on {unsafe} of {len(tension)} coupons, by up to " \
        f"{max(tension):.0f}%." in COHESIVE_ZONE_CAVEAT


@pytest.mark.viz
def test_the_app_shows_the_cohesive_caveat():
    pytest.importorskip("streamlit", reason="Streamlit not installed.")
    from streamlit.testing.v1 import AppTest

    def page() -> None:
        import app

        app._render_czm_results({"_result": None, "converged": None})

    at = AppTest.from_function(page, default_timeout=120).run()
    assert not at.exception
    assert "Research outputs" in [s.value for s in at.subheader]
    assert any(COHESIVE_ZONE_CAVEAT in w.value for w in at.warning)
