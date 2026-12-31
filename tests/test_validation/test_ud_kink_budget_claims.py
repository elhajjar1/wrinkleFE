"""Claims the docs make about the material-anchored UD kink-band budget (#451).

``docs/internal/VALIDATION.md`` ("UD kink-band strain budget") and
``docs/interpreting_results.md`` quote the kink-band's signed errors on
the UD carbon datasets after the budget moved to ``S12 / Xc``. These
tests recompute them from the ledger so the text cannot drift from the
code.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_LEDGER = json.loads(
    (_ROOT / "tests" / "test_validation" / "ledger.json").read_text())


def _errors(prefix: str, *, case_prefix: tuple[str, ...] = ("",)) -> list[float]:
    ds = next(d for d in _LEDGER["datasets"] if d["name"].startswith(prefix))
    return [(c["expected_analytical_kd"] - c["measured_kd"])
            / c["measured_kd"] * 100.0
            for c in ds["cases"] if c["case"].startswith(case_prefix)]


def test_thor_ud_and_pilato_within_the_acceptance_band():
    """Issue #451 acceptance: signed mean within -25 %, none unsafe."""
    thor = _errors("thor_2021_ud_im7_compression")
    pilato = _errors("pilato_2022")
    assert statistics.mean(thor) == pytest.approx(-16.6, abs=0.05)
    assert statistics.mean(pilato) == pytest.approx(-20.3, abs=0.05)
    assert min(thor) == pytest.approx(-23.2, abs=0.05)
    assert max(thor) == pytest.approx(-10.0, abs=0.05)
    assert min(pilato) == pytest.approx(-22.9, abs=0.05)
    assert max(pilato) == pytest.approx(-16.7, abs=0.05)
    assert all(e < 0.0 for e in thor + pilato)


def test_quarantined_krishnappa_stays_conservative():
    errs = _errors("krishnappa_2024")
    assert statistics.mean(errs) == pytest.approx(-31.7, abs=0.05)
    assert max(errs) < 0.0
    whole = _errors("krishnappa_2024", case_prefix=("L-WL", "L-WR"))
    assert len(whole) == 12
    assert statistics.mean(whole) == pytest.approx(-37.5, abs=0.05)
    assert min(whole) == pytest.approx(-48.0, abs=0.05)
    assert max(whole) == pytest.approx(-23.4, abs=0.05)


def test_shi_ud_dents_keep_the_layup_budget():
    """Shi (H) is UD-dominated but modelled as surface dents, whose kink
    band is averaged over the bump with the layup budget (0.032), not read
    at the peak angle with S12/Xc. The kink band sets the shallowest dent
    and the bending bound the other two. (The peak-angle 'tool_flat'
    recipe before gave -58.9 / -68.4 / -71.0 %.)"""
    shi = _errors("shi_2025_ud")
    assert [round(e, 1) for e in shi] == [1.3, -7.4, -23.4]
    ds = next(d for d in _LEDGER["datasets"]
              if d["name"].startswith("shi_2025_ud"))
    assert ds["morphology"] == "dent"


def test_ud_tension_keeps_its_errors():
    """The UD coupons in tension do not read the kink band at all (issue
    #454 removed the compression floor): their errors are the tension
    model's own. Dataset M's four rod wrinkles are 2 to 3 % unsafe;
    Thor's whole-thickness wave is 45 % conservative."""
    m_ud = _errors("elhajjar_shams_2016_ud")
    assert statistics.mean(m_ud) == pytest.approx(2.8, abs=0.05)
    assert min(m_ud) == pytest.approx(2.1, abs=0.05)
    assert max(m_ud) == pytest.approx(3.4, abs=0.05)
    (thor,) = _errors("thor_2021_ud_im7_tension")
    assert thor == pytest.approx(-44.8, abs=0.05)


def test_analytical_parity_count():
    """94 of the 115 analytical strength cases (quarantined L excluded)
    are within +/-20 % and 10 are more than 20 % unsafe: the headline
    parity figure, which leaves out the first-ply FE and onset series.
    Without the 15 cases the gate presets were fitted to, it is 79 of 100,
    or 89 within +/-25 %. README.md and docs/interpreting_results.md
    quote it. It was 59 of 74 with none more than 20 % unsafe
    while Datasets A and B held 20 values that did not match their
    source's figure."""
    sys.path.insert(0, str(_ROOT / "validation"))
    import plot_all_validation as pav

    held_out = pav.quarantined()
    errors: dict[str, list[float]] = {}
    for label, (fn, _c, _m, _method) in pav.DATASETS.items():
        if pav.is_headline(label) and label not in held_out:
            errors[label] = [100.0 * (p - m) / m for m, p in fn()]
    every = [e for errs in errors.values() for e in errs]
    assert (sum(abs(e) <= 20.0 for e in every), len(every)) == (94, 115)
    unsafe = {k: sum(e > 20.0 for e in v) for k, v in errors.items()}
    assert {k: n for k, n in unsafe.items() if n} == {
        "A Elhajjar comp": 9, "J Thor2021 QI comp": 1}
    fitted = {"E Li2024 UD comp", "F Li2025 UD comp"}
    rest = [e for k, v in errors.items() if k not in fitted for e in v]
    assert len(rest) == 100
    assert sum(abs(e) <= 20.0 for e in rest) == 79
    assert sum(abs(e) <= 25.0 for e in rest) == 89
    assert statistics.mean(rest) == pytest.approx(-1.5, abs=0.05)
    assert max(rest) == pytest.approx(53.3, abs=0.05)
    for name in ("docs/interpreting_results.md", "README.md"):
        text = " ".join((_ROOT / name).read_text().split())
        assert ("94 of the 115 analytical strength cases fall within "
                "±20%") in text, name


def test_headline_figure_holds_only_analytical_strength_series():
    """Every series lands in exactly one figure: first-ply FE and onset
    series in the second, everything else in the headline."""
    sys.path.insert(0, str(_ROOT / "validation"))
    import plot_all_validation as pav

    headline = [lab for lab in pav.DATASETS if pav.is_headline(lab)]
    second = [lab for lab in pav.DATASETS if not pav.is_headline(lab)]
    assert len(headline) + len(second) == len(pav.DATASETS)
    assert all("(FE)" not in lab and "onset" not in lab.lower()
               for lab in headline)
    assert "M ElhajjarShams2016 onset (FE)" in second
    assert "C Mukhopadhyay onset" in second
    for method in ("FE LaRC05 retention", "FE LaRC05 first-ply onset"):
        assert all(pav.DATASETS[lab][3] != method for lab in headline)


def test_docs_quote_the_moves():
    validation = (_ROOT / "docs" / "internal" / "VALIDATION.md").read_text()
    for claim in ("−57.9% → −16.6%", "−77.5% → −20.3%",
                  "−73.6% → −37.5% (dataset −55.8% → −31.7%)",
                  "55 → 58 of 77"):
        assert claim in validation, claim
    guide = (_ROOT / "docs" / "interpreting_results.md").read_text()
    assert "| J Thor, UD carbon (2) | −16.6%, 0 unsafe |" in guide
    assert "| K Pilato, near-UD carbon (5) | −20.3%, 0 unsafe |" in guide
