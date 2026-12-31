"""One-sided surface wrinkles and the morphology that can see them (#461).

The load-path eccentricity of issue #439 is measured on the modelled
geometry. ``graded`` with decay floor 0 keeps both outer surfaces flat,
so a one-sided surface dent modelled that way reads as an embedded
wrinkle and gets neither a bending warning nor a bending bound. ``dent``
is the closed-form shape for it, and ``tool_flat`` the nearest geometry
the finite elements can mesh. No detector was added on ``graded``,
because its inputs overlap the measured embedded wrinkles'. Users are
steered to the one-sided shapes instead, and the validation ledger scores
Shi's dents (Dataset H) as ``dent``, with ``tool_flat`` as the FE recipe.

These tests pin that evidence (the numbers ``docs/interpreting_results.md``
quotes), the no-false-alarm property on the embedded datasets, and the
steering text where the morphology is chosen (CLI and app).
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from pathlib import Path

import pytest

from wrinklefe.analysis import WrinkleAnalysis
from wrinklefe.core.eccentricity import (
    BENDING_REGIME_CAVEAT,
    ECCENTRICITY_REGIME_THRESHOLD,
    ONE_SIDED_TROUGH_ADVICE,
)

_ROOT = Path(__file__).resolve().parents[1]
_LEDGER = json.loads(
    (_ROOT / "tests" / "test_validation" / "ledger.json").read_text())


def _dataset(prefix):
    return next(d for d in _LEDGER["datasets"] if d["name"].startswith(prefix))


def _case_config(prefix, name, *, fe=False, **overrides):
    """The ledger's knockdown recipe for one case, with overrides; its
    finite-element recipe with ``fe=True``."""
    sys.path.insert(0, str(_ROOT / "scripts"))
    from validate import case_config

    ds = _dataset(prefix)
    case = next(c for c in ds["cases"] if c["case"] == name)
    cfg = case_config(ds, case, fe=fe)
    if overrides:
        cfg = dataclasses.replace(cfg, analytical_only=True, **overrides)
    return cfg, case


#: Shi's dents as an embedded wrinkle: a ``graded`` profile at the default
#: mid interfaces, on the sizes of the ``tool_flat`` recipe.
_AS_GRADED = {"fe": True, "morphology": "graded"}


def _run(cfg):
    return WrinkleAnalysis(cfg).run(analytical_only=True)


def _err(pred, meas):
    return (pred - meas) / meas * 100.0


# ----------------------------------------------------------------------
# The gap, and what the steered morphology reports (the docs table)
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("prefix", "case", "graded_et", "graded_err", "trough_et", "trough_err",
     "dent_et", "dent_err", "flagged"),
    [
        ("shi_2025_ud", "H-UD-10", 0.000, 0.1, 0.050, -58.9, 0.05, 1.3,
         False),
        # e/t = depth / (2 T) on UD: 0.10, just on the threshold.
        ("shi_2025_ud", "H-UD-20", 0.000, 11.7, 0.100, -68.3, 0.10, -7.4,
         True),
        ("shi_2025_ud", "H-UD-30", 0.000, 25.7, 0.150, -71.0, 0.15, -23.4,
         True),
        ("shi_2025_md", "H-MD-10", 0.013, 6.4, 0.0565, -40.4, 0.05, -11.1,
         False),
        ("shi_2025_md", "H-MD-20", 0.026, 56.8, 0.113, -19.3, 0.10, -3.7,
         True),
        ("shi_2025_md", "H-MD-30", 0.040, 116.9, 0.170, 9.5, 0.15, -6.2,
         True),
    ],
)
def test_shi_dent_as_graded_tool_flat_and_dent(
        prefix, case, graded_et, graded_err, trough_et, trough_err, dent_et,
        dent_err, flagged):
    trough_cfg, meta = _case_config(prefix, case, fe=True)
    measured = float(meta["measured_kd"])

    graded = _run(_case_config(prefix, case, **_AS_GRADED)[0])
    assert graded.config.morphology == "graded"
    assert graded.load_path_eccentricity_ratio == pytest.approx(
        graded_et, abs=5e-4)
    assert not graded.bending_dominated
    assert "WARNING (bending-dominated" not in graded.summary()
    assert _err(graded.analytical_knockdown, measured) == pytest.approx(
        graded_err, abs=0.05)

    # The finite-element recipe's geometry, read by the closed form.
    trough = _run(trough_cfg)
    assert trough.config.morphology == "tool_flat"
    assert trough.config.surface_pocket_side == "bottom"
    assert trough.load_path_eccentricity_ratio == pytest.approx(
        trough_et, abs=5e-4)
    assert trough.bending_dominated is flagged
    # One face pinned flat: never a whole-thickness wave, so no bound and,
    # when flagged, the regime caveat's advice.
    assert not trough.whole_thickness_wave
    assert not trough.bending_bound_applied
    assert _err(trough.analytical_knockdown, measured) == pytest.approx(
        trough_err, abs=0.05)
    summary = " ".join(trough.summary().split())
    assert ("WARNING (bending-dominated):" in summary) is flagged
    if flagged:
        # The regime caveat (no bound), not the bound's.
        assert " ".join(BENDING_REGIME_CAVEAT.split()[:7]) in summary
        assert "bending bound applied" not in summary

    # The ledger recipe, so this is the pinned knockdown the validation
    # scores, and the bound is part of it.
    dent = _run(_case_config(prefix, case)[0])
    assert dent.config.morphology == "dent"
    assert dent.analytical_knockdown == pytest.approx(
        float(meta["expected_analytical_kd"]), abs=1e-6)
    assert dent.load_path_eccentricity_ratio == pytest.approx(dent_et)
    assert dent.bending_dominated is flagged
    assert dent.bending_bound_applied
    assert _err(dent.analytical_knockdown, measured) == pytest.approx(
        dent_err, abs=0.05)


def test_the_regime_caveat_quotes_the_flagged_troughs():
    """``BENDING_REGIME_CAVEAT`` is what a flagged ``tool_flat`` trough
    gets. Its analytical range is the four flagged Shi troughs on that
    geometry. Its FE range is those troughs' first-ply retention, section
    2b of ``validation/strength_error_summary.py`` (H-UD-20/30 -40.4 /
    -39.2 %, H-MD-20/30 +0.3 / +15.0 %), which needs FE and is not
    re-run here."""
    errs = []
    for prefix in ("shi_2025_ud", "shi_2025_md"):
        for case in _dataset(prefix)["cases"]:
            res = _run(_case_config(prefix, case["case"], fe=True)[0])
            if res.bending_dominated:
                assert not res.whole_thickness_wave
                errs.append(_err(res.analytical_knockdown,
                                 float(case["measured_kd"])))
    assert len(errs) == 4
    assert min(errs) == pytest.approx(-71.0, abs=0.05)
    assert max(errs) == pytest.approx(9.5, abs=0.05)
    caveat = " ".join(BENDING_REGIME_CAVEAT.split())
    assert "about 70% conservative to 10% unsafe" in caveat
    # The two reasons the kink-band errs conservative on these troughs,
    # the honest exception, and the shapes that take the bound.
    assert "peak misalignment angle to the whole cross-section" in caveat
    assert "straighter plies near that face" in caveat
    assert "not always conservative" in caveat
    assert "Prefer FE" in caveat
    assert "'dent', 'hump' or 'rod'" in caveat


@pytest.mark.parametrize("case", ["H-UD-10", "H-UD-20", "H-UD-30"])
def test_on_ud_graded_reads_zero_and_tool_flat_reads_half_the_depth(case):
    """A UD section's centroid is midway between its outer surfaces, so
    ``graded`` (both flat) reads exactly zero at any depth and the
    one-sided trough reads depth / (2 T), as ``dent`` does by rule."""
    cfg, _ = _case_config("shi_2025_ud", case, fe=True)
    thickness = len(cfg.angles) * cfg.ply_thickness
    graded = _run(_case_config("shi_2025_ud", case, **_AS_GRADED)[0])
    assert graded.load_path_eccentricity_mm == pytest.approx(0.0, abs=1e-9)
    trough = _run(cfg)
    assert trough.load_path_eccentricity_ratio == pytest.approx(
        cfg.amplitude / (2.0 * thickness), rel=1e-3)
    dent = _run(_case_config("shi_2025_ud", case)[0])
    assert dent.load_path_eccentricity_ratio == pytest.approx(
        cfg.amplitude / (2.0 * thickness))


@pytest.mark.parametrize(
    ("label", "overrides", "flagged", "whole_thickness"),
    [
        ("uniform", {"morphology": "uniform"}, True, True),
        ("graded, decay centred on the top surface",
         {**_AS_GRADED, "wrinkle_z_position": 1.0}, True, False),
        ("graded, decay centred just below it",
         {**_AS_GRADED, "wrinkle_z_position": 0.9}, False, False),
        ("dent", {"morphology": "dent"}, True, False),
        ("rod", {"morphology": "rod"}, True, False),
        ("tool_flat on the top face",
         {"morphology": "tool_flat", "surface_pocket_side": "top",
          "surface_transition_plies": 10}, True, False),
        ("tool_flat pinned on both faces",
         {"morphology": "tool_flat", "surface_pocket_side": "both",
          "surface_transition_plies": 10}, False, False),
        ("stack", {"morphology": "stack"}, False, False),
        ("convex", {"morphology": "convex"}, False, False),
        ("concave", {"morphology": "concave"}, False, False),
    ],
)
def test_other_morphologies_for_the_same_trough(label, overrides, flagged,
                                               whole_thickness):
    """The docs' "Other choices" list, on Shi's 20% multidirectional
    dent (+56.8% unsafe on ``graded``): a morphology that frees one
    outer surface is flagged; one that keeps both flat is not. The bound
    needs a whole-thickness wave or a single bump."""
    cfg, _ = _case_config("shi_2025_md", "H-MD-20",
                          **{"fe": True, **overrides})
    res = _run(cfg)
    assert res.bending_dominated is flagged, label
    assert res.whole_thickness_wave is whole_thickness, label
    assert res.bending_bound_applied is (
        whole_thickness or label in ("dent", "rod")), label


# ----------------------------------------------------------------------
# No false alarms on genuinely embedded wrinkles
# ----------------------------------------------------------------------


def _embedded_ledger_cases():
    """Every ledger compression case modelled as an embedded wrinkle:
    ``graded``, both outer surfaces flat (Hsiao & Daniel's graded coupon,
    Li 2025, Krishnappa's mid-plane WM strips), all UD.

    Dataset C is multidirectional and
    :func:`test_embedded_head_to_head_wrinkles_are_not_flagged` checks it
    on the same recipe, so it is not counted twice here."""
    out = []
    for ds in _LEDGER["datasets"]:
        if ds["loading"] != "compression" or ds["name"].startswith(
                "mukhopadhyay_2015"):
            continue
        for case in ds["cases"]:
            if case.get("morphology", ds["morphology"]) == "graded":
                out.append((ds["name"].split("_")[0], case["case"]))
    return out


_EMBEDDED_LEDGER = _embedded_ledger_cases()


def test_the_embedded_ledger_set_is_the_documented_one():
    names = {f"{p}:{c}" for p, c in _EMBEDDED_LEDGER}
    assert "hsiao:HD-graded" in names
    assert {f"li:{c}" for c in ("S-M-1", "S-M-2", "S-M-3", "S-M-4",
                                "S-M-5", "S-A-2")} <= names
    assert {f"krishnappa:L-WM-{w}-{n}" for w in (2, 4)
            for n in (1, 2, 3)} <= names
    assert len(names) == 13


@pytest.mark.parametrize(("prefix", "case"), _EMBEDDED_LEDGER)
def test_embedded_ledger_wrinkles_are_not_flagged(prefix, case):
    res = _run(_case_config(prefix, case)[0])
    # All UD: flat surfaces put the centroid exactly mid-thickness.
    assert res.load_path_eccentricity_mm == pytest.approx(0.0, abs=1e-9)
    assert not res.bending_dominated
    assert "WARNING (bending-dominated" not in res.summary()


def _head_to_head_embedded():
    """Datasets C (Mukhopadhyay, ``graded``) and E (Li 2024, ``graded``),
    and the dual-wrinkle meshes (``convex`` and ``concave``) of Dataset D's
    FE recipe: the wrinkles between flat faces of the head-to-head
    scripts."""
    sys.path.insert(0, str(_ROOT / "validation"))
    import strength_error_summary as ses

    out = []
    for label, cases in ses._md_cases().items():
        if label in ("C Mukhopadhyay comp", "D Wang dent/hump"):
            out.extend((label, c.case, c.fe_cfg) for c in cases)
    out.extend(("E Li2024 UD comp", c, cfg)
               for c, _t, _dt, _kd, cfg in ses._li2024_configs())
    return out


def test_embedded_head_to_head_wrinkles_are_not_flagged():
    cases = _head_to_head_embedded()
    assert len(cases) == 3 + 4 + 9
    for label, case, cfg in cases:
        res = _run(cfg)
        assert res.load_path_eccentricity_ratio < 0.03, (label, case)
        assert not res.bending_dominated, (label, case)


def test_no_input_threshold_separates_the_trough_from_embedded_wrinkles():
    """Why there is no detector on ``graded``: measured embedded wrinkles
    reach Shi's 20% trough on each input a user gives (docs and
    VALIDATION.md quote these)."""
    shi, _ = _case_config("shi_2025_md", "H-MD-20")
    krishnappa, _ = _case_config("krishnappa", "L-WM-4-3")
    li, _ = _case_config("li_2025", "S-M-3")

    def a_over_t(cfg):
        return cfg.amplitude / (len(cfg.angles) * cfg.ply_thickness)

    def a_over_l(cfg):
        return cfg.amplitude / cfg.wavelength

    def angle(cfg):
        return math.degrees(math.atan(2 * math.pi * a_over_l(cfg)))

    assert a_over_t(shi) == pytest.approx(0.200, abs=5e-4)
    assert a_over_t(krishnappa) == pytest.approx(0.207, abs=5e-4)
    assert a_over_l(shi) == pytest.approx(0.069, abs=5e-4)
    assert a_over_l(li) == pytest.approx(0.093, abs=5e-4)
    assert angle(shi) == pytest.approx(23.5, abs=0.05)
    assert angle(li) == pytest.approx(30.2, abs=0.05)
    for metric in (a_over_t, a_over_l, angle):
        embedded = max(metric(krishnappa), metric(li))
        assert embedded > metric(shi), metric.__name__
    # Neither embedded case is bending-dominated (checked above), and the
    # trough entered as graded reads as embedded too.
    shi_graded, _ = _case_config("shi_2025_md", "H-MD-20", **_AS_GRADED)
    assert _run(shi_graded).load_path_eccentricity_ratio < (
        ECCENTRICITY_REGIME_THRESHOLD)


# ----------------------------------------------------------------------
# The steering, where the morphology is chosen
# ----------------------------------------------------------------------


def test_the_advice_names_both_morphologies_and_the_tool_face():
    assert "'tool_flat'" in ONE_SIDED_TROUGH_ADVICE
    assert "'graded'" in ONE_SIDED_TROUGH_ADVICE
    assert "not 'both'" in ONE_SIDED_TROUGH_ADVICE
    assert "issue #461" in ONE_SIDED_TROUGH_ADVICE
    # argparse %-formats help strings.
    assert "%" not in ONE_SIDED_TROUGH_ADVICE


def test_cli_morphology_help_carries_the_advice(capsys):
    from wrinklefe.cli import main as cli_main

    with pytest.raises(SystemExit):
        cli_main(["analyze", "--help"])
    out = capsys.readouterr().out
    # argparse re-wraps (and may break at hyphens): compare without
    # whitespace.
    assert "".join(ONE_SIDED_TROUGH_ADVICE.split()) in "".join(out.split())


@pytest.mark.viz
def test_app_morphology_help_carries_the_advice():
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(_ROOT / "app.py"), default_timeout=30)
    at.session_state["expert_mode"] = True
    at.session_state["sb_morphology"] = "graded"
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    morphology = next(sb for sb in at.selectbox if sb.key == "sb_morphology")
    assert ONE_SIDED_TROUGH_ADVICE in morphology.help
    assert "*tool_flat*" in morphology.help
    captions = " ".join(c.value for c in at.caption)
    assert "one-sided surface trough" in captions
    assert "**tool_flat**" in captions
