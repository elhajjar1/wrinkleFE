"""The FE-strength caveat reaches users, and its claims stay true.

Validation showed the FE strength outputs err on the unsafe side where it
matters most: FE LaRC05 over-predicted retained strength on the most severe
Li (2025) wrinkles, and the crack-band progressive-damage model
over-predicted the most severe wrinkle. That was documented only internally
while the app and the NCR summary showed FE strength numbers with no
qualification, next to a tool pitched for scrap/repair/accept decisions.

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
        next_block_at = md.index("**Progressive-damage evaluation**")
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
    """Fast: the progressive caveat quotes pinned ledger values."""

    @pytest.fixture(scope="class")
    @classmethod
    def recipes(cls):
        ledger = json.loads(
            (_ROOT / "tests" / "test_validation" / "ledger.json").read_text()
        )
        return {r["name"]: r for r in ledger["progressive_damage"]["recipes"]}

    @staticmethod
    def _err(case: dict) -> float:
        pred, meas = case["expected_progressive_kd"], case["measured_kd"]
        return (pred - meas) / meas * 100.0

    def test_the_quoted_overshoots_are_the_pinned_ones(self, recipes):
        calibrated = next(
            c for c in recipes["nx16_calibrated"]["cases"]
            if c["case"] == "S-M-2"
        )
        refined = next(
            c for c in recipes["nx36_refined"]["cases"]
            if c["case"] == "S-M-2"
        )
        assert _pct(PROGRESSIVE_DAMAGE_CAVEAT) == [
            round(self._err(calibrated)), round(self._err(refined)),
        ]

    def test_the_milder_wrinkles_really_are_within_a_few_percent(
        self, recipes
    ):
        """The caveat says the milder wrinkles come out "within a few per
        cent". (Before the fibre-angle sign fix they were under-predicted,
        -7% / -3.5%; the sign fix moved them to -2.0% / +0.3%.)"""
        milder = [
            c for c in recipes["nx16_calibrated"]["cases"]
            if c["case"] != "S-M-2"
        ]
        assert milder and all(abs(self._err(c)) < 5.0 for c in milder)

    def test_the_quoted_mesh_is_the_calibrated_one(self, recipes):
        r = recipes["nx16_calibrated"]
        assert f"nx = {r['nx']}, nz_per_ply = {r['nz_per_ply']}" in (
            PROGRESSIVE_DAMAGE_CAVEAT
        )


@pytest.mark.slow
def test_the_fe_larc05_claims_still_hold():
    """Six FE solves. The caveat says the FE over-predicts the two most
    severe wrinkles "by up to about 40%" and under-predicts the milder
    ones; when the FE path changes, this fails and the caveat is rewritten
    to match. (Measured +38.7% worst after the fibre-angle sign fix; the
    mis-handed flank had been inflating wrinkle-zone FI, which partially
    masked the over-prediction.)"""
    sys.path.insert(0, str(_ROOT / "validation"))
    import strength_error_summary as ses

    rows = ses.fe_larc05_errors()
    assert len(rows) == 6
    non_conservative = {k for k, (_kd, _m, e) in rows.items() if e > 0.5}
    # The two most severe: 1.5 mm at 20 deg, and 30 deg.
    assert non_conservative == {"S-M-2", "S-M-3"}, rows
    worst = max(e for _kd, _m, e in rows.values())
    assert 34.0 <= worst <= 44.0, rows
    assert "about 40%" in FE_STRENGTH_CAVEAT
    milder = [e for k, (_kd, _m, e) in rows.items() if k not in non_conservative]
    assert all(e < 0.5 for e in milder), rows


@pytest.mark.slow
def test_the_multidirectional_claim_still_holds():
    """Six FE solves (Dataset H, Shi 2025). The caveat says FE ran
    conservative on this multidirectional study (-12.9% to -5.3%); the
    UD half of the same dataset is all-conservative context in the docs.
    If the FE path changes, this fails and the caveat is rewritten to
    match (exactly like the Li test above)."""
    sys.path.insert(0, str(_ROOT / "validation"))
    sys.path.insert(0, str(_ROOT / "scripts"))
    import strength_error_summary as ses

    rows = ses.fe_larc05_errors_shi()
    md = {k: e for k, (_kd, _m, e) in rows.items() if k.startswith("H-MD")}
    ud = {k: e for k, (_kd, _m, e) in rows.items() if k.startswith("H-UD")}
    assert len(md) == 3 and len(ud) == 3
    # Conservative to near-exact, with headroom for platform noise and
    # small re-pins; a real regression (double-digit unsafe, or the
    # conservative floor collapsing) escapes these bands.
    assert -18.0 <= min(md.values()) <= -8.0, rows
    assert -10.0 <= max(md.values()) <= 0.0, rows
    assert "about -13% to -1% (conservative) on two CFRP" in FE_STRENGTH_CAVEAT
    # The UD half stays conservative (the FE sees the steep local
    # stress concentration this short-span wrinkle produces).
    assert all(e < 0.0 for e in ud.values()), rows


@pytest.mark.slow
def test_the_multidirectional_overprediction_claim_still_holds():
    """Twenty FE solves (Datasets A, C and D in compression, the
    head-to-head of issue #433). The caveat says FE over-predicts
    retained strength on three multidirectional studies "by up to about
    100%"; when the FE path changes, this fails and the caveat is
    rewritten to match."""
    sys.path.insert(0, str(_ROOT / "validation"))
    sys.path.insert(0, str(_ROOT / "scripts"))
    import strength_error_summary as ses

    worst = {}
    for label, cases in ses._md_cases().items():
        if label[0] not in "ACD" or "tens" in label or "onset" in label:
            continue
        errs = [ses._err(ses._fe_retention_kd(cfg, **ses._MD_FE_MESH), kd)
                for _case, _theta, kd, cfg in cases]
        worst[label] = max(errs)
    assert len(worst) == 3, worst
    # Each of the three studies has at least one unsafe miss ...
    assert all(e > 0.5 for e in worst.values()), worst
    # ... and the worst sits near the quoted ~100% (measured +99.7%).
    assert 88.0 <= max(worst.values()) <= 112.0, worst
    assert "by up to about 100%. On a low-quality" in FE_STRENGTH_CAVEAT


@pytest.mark.slow
def test_the_second_conservative_multidirectional_study_still_holds():
    """Two FE solves (Dataset J, Thor 2021, quasi-isotropic). The caveat
    says the FE ran conservative on TWO multidirectional studies, about
    -13% to -1%: Shi (above) and Thor. If the FE path changes, this fails
    and the caveat is rewritten to match."""
    sys.path.insert(0, str(_ROOT / "validation"))
    sys.path.insert(0, str(_ROOT / "scripts"))
    import strength_error_summary as ses

    rows = ses.fe_larc05_errors_ledger("thor_2021_qi")
    errs = [e for _kd, _m, e in rows.values()]
    assert len(errs) == 2
    # Measured -11.9 % and -1.0 %, with headroom for platform noise.
    assert -17.0 <= min(errs) <= -7.0, rows
    assert max(errs) <= 0.5, rows


@pytest.mark.slow
def test_the_ud_carbon_embedded_overprediction_claim_still_holds():
    """Six FE solves (Dataset L, Krishnappa & Gururaja 2024, the embedded
    WM wrinkles). The caveat says the FE over-predicts a wet lay-up UD
    carbon laminate with embedded wrinkles "by up to about 100%"; when
    the FE path changes, this fails and the caveat is rewritten to match.
    Dataset L is quarantined (issue #445), so the caveat names its
    process."""
    sys.path.insert(0, str(_ROOT / "validation"))
    sys.path.insert(0, str(_ROOT / "scripts"))
    import strength_error_summary as ses

    rows = ses.fe_larc05_errors_ledger("krishnappa_2024")
    wm = [e for case, (_kd, _m, e) in rows.items() if "-WM-" in case]
    assert len(wm) == 6
    assert all(e > 0.5 for e in wm), wm  # every embedded case unsafe
    assert 85.0 <= max(wm) <= 115.0, wm  # measured +99.7 %
    assert "up to about 100%" in FE_STRENGTH_CAVEAT
    assert "wet lay-up" in FE_STRENGTH_CAVEAT
