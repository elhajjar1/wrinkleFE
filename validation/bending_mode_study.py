#!/usr/bin/env python3
"""Issue #439: does a bending-dominated failure mode explain the worst misses?

The largest unsafe misses of the angle-based kink-band model are all high
amplitude-to-thickness wrinkles. Thor et al. (2021) attribute their
wave-1 failure to bending from the wave geometry; Shi et al. (2025) report
buckling participation. This study asks two things, without touching the
shipped models:

1. **Transition metrics.** For every compression case, which geometric
   metric separates the cases the analytical model gets badly wrong?
   Candidates: peak angle, amplitude/thickness, amplitude/wavelength, and
   the *load-path eccentricity* e/t measured on the case's own wrinkle
   geometry.
2. **A prototype bending knockdown.** Treat the wrinkle as an eccentric
   column section: the stiffness-weighted centroid of the laminate at the
   wrinkle is offset by e from the far-field load line, so the outer fibres
   carry ``sigma * (1 + 6 e / t_c)`` over a section of thickness t_c. The
   knockdown at which they reach the pristine strength is::

       KD_bend = (t_c / t_0) / (1 + 6 e / t_c)

   and the prototype predicts ``min(KD_kink, KD_bend)``.

The package has since shipped that bound for whole-thickness waves (issue
#452) and for a wrinkle over a rod, a surface dent and a surface hump, so
the "deployed" column includes it on those cases, and the "kink band"
column shows the knockdown without it. The prototype still differs from
the deployed model where the package compares no bound: on embedded
wrinkles, and on the gate's cases (E, F). The write-up's numbers
(``docs/internal/BENDING_MODE_INVESTIGATION.md``) are the original ones, on
the recipes and the measured values of that time.

The geometry is the shipped one, on each dataset's closed-form recipe:
:func:`wrinklefe.core.eccentricity.load_path_eccentricity` (the ply
boundaries the FE mesh is built on, generated, not solved), or
:func:`wrinklefe.core.eccentricity.single_bump_section` for a rod, a dent
and a hump.

Run::

    python validation/bending_mode_study.py
"""
from __future__ import annotations

import csv
import dataclasses
import json
import statistics
import sys
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "validation"))


LEDGER = REPO / "tests" / "test_validation" / "ledger.json"
OUT_CSV = REPO / "validation" / "bending_mode_cases.csv"

#: Failure modes the source papers report, by dataset label.
REPORTED_MODE = {
    "A Elhajjar comp": "kinking (early kink-band at the severe end)",
    "C Mukhopadhyay comp": "fibre compression below 8-9 deg, delamination above",
    "D Wang dent/hump": "bending at the thinnest section (the 20% dent)",
    "E Li2024 UD comp": "not reported",
    "F Li2025 UD comp": "not reported",
    "H Shi2025 UD comp": "kinking; buckling participation at t/T = 30%",
    "H Shi2025 MD comp": "kinking; buckling participation at t/T = 30%",
    "J Thor2021 QI comp": "wave 1 bending -> delamination; wave 2 kinking",
    "J Thor2021 UD comp": "wave 1 bending -> delamination; wave 2 kinking",
    "K Pilato2022 UD comp": "delamination (paper's FE), fibre breakage post-test",
}


def section_geometry(cfg) -> dict:
    """Eccentricity and thickness of the wrinkled section.

    A thin wrapper over the shipped measurement: the largest offset ``e``
    of the centroid from the far-field load line, the section thickness
    ``t_c`` there, and the far-field thickness ``t_0``.
    """
    from wrinklefe.analysis import WrinkleAnalysis
    from wrinklefe.core.eccentricity import (
        load_path_eccentricity,
        single_bump_section,
    )
    from wrinklefe.core.morphology import SINGLE_BUMP_SHAPES

    if cfg.morphology in SINGLE_BUMP_SHAPES:
        ecc = single_bump_section(
            cfg.morphology, cfg.amplitude,
            len(cfg.angles) * cfg.ply_thickness, cfg.decay_floor,
            cfg.wrinkled_face)
    else:
        kw = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)}
        # Surface resin pockets are a material zone, not geometry, and
        # they are FE-only, so they are switched off here.
        kw.update(analytical_only=True, verbose=False,
                  enable_surface_resin_pockets=False)
        cfg = type(cfg)(**kw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = WrinkleAnalysis(cfg).run(analytical_only=True)
        ecc = load_path_eccentricity(res.laminate, res.wrinkle_config,
                                     cfg.domain_length, cfg.domain_width)
    return {"e": ecc.e_mm, "t_c": ecc.section_thickness_mm,
            "t_0": ecc.thickness_mm}


def kd_bend(geom: dict) -> float:
    e, t_c, t_0 = geom["e"], geom["t_c"], geom["t_0"]
    return (t_c / t_0) / (1.0 + 6.0 * e / t_c)


def compression_cases() -> list[dict]:
    """Every compression case with its config, measurement and errors."""
    import strength_error_summary as ses
    from validate import case_config

    from wrinklefe.analysis import WrinkleAnalysis
    from wrinklefe.core.layup import parse_layup

    h2h = {(r["dataset"], r["case"]): r for r in ses.head_to_head()}
    out = []

    def add(label, case, cfg, thickness, amplitude, wavelength):
        r = h2h[(label, case)]
        deployed = ("gate (fitted)" if label[0] in "EF" else "analytical")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kink = WrinkleAnalysis(cfg).run(
                analytical_only=True).kink_band_knockdown
        fe = r["FE LaRC05"]
        out.append({
            "dataset": label, "case": case, "cfg": cfg,
            "theta_deg": float(r["theta_deg"]),
            "a_over_t": amplitude / thickness,
            "a_over_l": amplitude / wavelength,
            "measured": float(r["measured"]),
            "deployed": float(r[deployed]),
            "analytical": float(r["analytical"]),
            "kink_band": float(kink),
            "fe": None if fe is None else float(fe),
        })

    for label, cases in ses._md_cases().items():
        if "tens" in label or "onset" in label:
            continue
        for c in cases:
            t = len(c.cfg.angles) * c.cfg.ply_thickness
            add(label, c.case, c.cfg, t, c.cfg.amplitude, c.cfg.wavelength)
    for case, _th, _dt, _kd, cfg in ses._li2024_configs():
        add("E Li2024 UD comp", case, cfg,
            len(cfg.angles) * cfg.ply_thickness, cfg.amplitude, cfg.wavelength)

    ledger = json.loads(LEDGER.read_text())
    for prefix, label in (
        ("li_2025", "F Li2025 UD comp"),
        ("shi_2025_ud", "H Shi2025 UD comp"),
        ("shi_2025_md", "H Shi2025 MD comp"),
        ("thor_2021_qi", "J Thor2021 QI comp"),
        ("thor_2021_ud_im7_compression", "J Thor2021 UD comp"),
        ("pilato_2022", "K Pilato2022 UD comp"),
    ):
        ds = next(d for d in ledger["datasets"] if d["name"].startswith(prefix))
        t = len(parse_layup(ds["layup"])) * float(ds["ply_thickness_mm"])
        for case in ds["cases"]:
            cfg = case_config(ds, case)
            add(label, case["case"], cfg, t, cfg.amplitude, cfg.wavelength)
    return out


def _err(pred: float, meas: float) -> float:
    return (pred - meas) / meas * 100.0


def _pct(pred: float | None, meas: float) -> str:
    return "-" if pred is None else f"{_err(pred, meas):+.1f}"


def best_threshold(cases, key, unsafe):
    """Threshold on ``key`` that best separates ``unsafe`` cases."""
    vals = sorted({c[key] for c in cases})
    best = None
    for v in vals:
        wrong = sum((c[key] >= v) != unsafe(c) for c in cases)
        if best is None or wrong < best[1]:
            best = (v, wrong)
    return best


def main() -> None:
    cases = compression_cases()
    for c in cases:
        geom = section_geometry(c["cfg"])
        c.update(geom)
        c["e_over_t"] = geom["e"] / geom["t_0"]
        c["kd_bend"] = kd_bend(geom)
        c["prototype"] = min(c["deployed"], c["kd_bend"])

    print("1. Compression cases: geometry metrics and errors (signed %)")
    print(f"   {'dataset':22s} {'case':16s} {'theta':>6s} {'A/t':>6s} "
          f"{'e/t':>6s} {'meas':>6s} {'kink%':>7s} {'deploy%':>8s} "
          f"{'FE%':>7s} "
          f"{'KDbend':>7s} {'proto%':>7s}")
    for c in cases:
        print(f"   {c['dataset']:22s} {c['case']:16s} {c['theta_deg']:6.1f} "
              f"{c['a_over_t']:6.3f} {c['e_over_t']:6.3f} {c['measured']:6.3f} "
              f"{_err(c['kink_band'], c['measured']):+7.1f} "
              f"{_err(c['deployed'], c['measured']):+8.1f} "
              f"{_pct(c['fe'], c['measured']):>7s} {c['kd_bend']:7.3f} "
              f"{_err(c['prototype'], c['measured']):+7.1f}")

    def unsafe(c):
        return _err(c["kink_band"], c["measured"]) > 15.0

    print("\n2. Which metric separates the unsafe misses of the kink band "
          "alone (> +15 %)?")
    n_bad = sum(unsafe(c) for c in cases)
    print(f"   {n_bad} of {len(cases)} cases are unsafe by more than 15 %")
    for key, name in (("theta_deg", "peak angle (deg)"),
                      ("a_over_t", "amplitude / thickness"),
                      ("a_over_l", "amplitude / wavelength"),
                      ("e_over_t", "eccentricity / thickness")):
        v, wrong = best_threshold(cases, key, unsafe)
        print(f"   {name:26s} best split at >= {v:.3f}: "
              f"{wrong} of {len(cases)} misclassified")

    print("\n3. The kink band alone, the deployed model, the prototype "
          "min(deployed, KD_bend) and the FE")
    for name, key in (("kink band", "kink_band"), ("deployed", "deployed"),
                      ("prototype", "prototype"), ("FE LaRC05", "fe")):
        errs = [_err(c[key], c["measured"]) for c in cases
                if c[key] is not None]
        print(f"   {name:10s} mean {statistics.mean(errs):+6.1f}  "
              f"MAE {statistics.mean(abs(e) for e in errs):5.1f}  "
              f"unsafe {sum(e > 0.5 for e in errs):2d}/{len(errs)}  "
              f"> +15 %: {sum(e > 15 for e in errs)}  worst {max(errs):+6.1f}")

    fields = ["dataset", "case", "theta_deg", "a_over_t", "a_over_l",
              "e_over_t", "e", "t_c", "t_0", "measured", "kink_band",
              "deployed", "analytical", "fe", "kd_bend", "prototype"]
    with OUT_CSV.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields + ["reported_mode"],
                           extrasaction="ignore")
        w.writeheader()
        for c in cases:
            row = {k: ("" if c[k] is None else
                       f"{c[k]:.4f}" if isinstance(c[k], float) else c[k])
                   for k in fields}
            row["reported_mode"] = REPORTED_MODE.get(c["dataset"], "")
            w.writerow(row)
    print(f"\n   per-case table -> {OUT_CSV.relative_to(REPO)}")


if __name__ == "__main__":
    main()
