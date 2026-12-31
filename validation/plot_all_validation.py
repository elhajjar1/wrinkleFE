#!/usr/bin/env python3
"""Validation parity charts: predicted vs experimental knockdown.

Two figures, split so the headline compares one quantity measured one
way:

  * ``fig_all_validation_parity.png`` (the headline): the analytical
    prediction the package reports by default against each case's
    ultimate strength, one point per case. Its pooled count is the one
    the README and the docs quote.
  * ``fig_fe_onset_parity.png``: the first-ply FE retention (Datasets H
    to L) and the damage-onset estimates (Dataset M's first-ply FE
    onset, Mukhopadhyay's analytical onset). FE strength is indicative,
    not the default prediction, and onset is a different measured
    quantity, so these are scored on their own. :func:`is_headline`
    decides which figure a series belongs to.

Every analytical series but Li (2024) and Li (2025) is read from the
validation ledger (``tests/test_validation/ledger.json``): the recipes,
the measured values and where they come from are there, and
``scripts/validate.py`` pins the predictions. Without the quarantined
Dataset L they are the 100 cases of
``tests/test_validation/closed_form_cases.json``.

The rest of this docstring describes the series themselves.

Plots the experimental cases of the WrinkleFE validation database
(Datasets A-F and H-M) on one parity axes, with the +/-20 % pass corridor
around the y = x diagonal. Colour encodes the dataset and marker shape
the model that applies to it:

  * Compression (A, C, D, H, J, K, L) -> the lower of the kink band and,
    for a wrinkle that moves the load path (a whole-thickness wave, a
    wrinkle over a rod, a surface dent or hump), the eccentric bending
    bound.
  * Tension (B, C, I, J, M) -> the two-mechanism model.
  * Datasets H (Shi 2025, surface dents), J (Thor 2021, whole-thickness
    waves), K (Pilato 2022, near-UD industrial wrinkles) and L (Krishnappa
    & Gururaja 2024, UD carbon, 18 strip-induced wrinkles) are shown
    twice: the closed form here, and the first-ply FE LaRC05 retention
    (X markers) in the second figure, on each dataset's ``fe_recipe``.
  * Dataset M (Elhajjar & Shams 2016, tension) -> the closed form against
    each coupon's ultimate, and first-ply FE onset against its measured
    damage onset (the DIC limit point), both over the pristine ultimate.
  * Ledger datasets carrying a ``quarantine`` entry (L: a low-quality wet
    lay-up laminate, issue #445) are drawn with hollow markers and left
    out of the headline count, which is printed for them separately.
  * Li (2024) and Li (2025), UD glass (E, F) -> the two-parameter
    penetration gate ``KD = 1 - (1 - KD_angle(theta)) * S(D/T) * P(z)``,
    which the angle-only models cannot reproduce (the Li grids vary
    knockdown at *fixed* angle).  E uses the moulded preset, F the
    vacuum-bag preset with the through-thickness position factor.
  * Dataset G (Hsiao & Daniel 1996) is not plotted: its wave repeats along
    the whole specimen. The closed form is 46 % too low on its one
    strength; see ``docs/internal/VALIDATION.md``.

A parity plot is used (not KD-vs-D/T) precisely because E and F are
normalised on different pristine strengths (different material
realizations) and cannot share an absolute axis; (KD_exp, KD_pred) pairs
are comparable regardless.

Run::

    python validation/plot_all_validation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis
from wrinklefe.core.penetration_gate import (
    GATE_LI2024_MOULDED,
    GATE_LI2025_VACBAG,
    penetration_gate_kd,
)

# ----------------------------------------------------------------------
# Cases that are not in the ledger
# ----------------------------------------------------------------------

#: Mukhopadhyay (2015) tension, delamination onset: (ledger case, stress at
#: the first load drop in MPa), from Table 4 of the paper. The coupons are
#: those of the ledger's tension cases and so are their sizes and pristine
#: strength; the mildest, C-TENS-1, showed no load drop before it failed.
#: The onsets are not in the ledger, because the analytical onset estimate
#: is unvalidated (issue #463).
C_ONSET_ROWS = [("C-TENS-2", 529.6), ("C-TENS-3", 379.6)]

# Li (2024), Dataset E. The paper gives strengths, not knockdowns, and tested
# no pristine laminate. Its material data are those of Li et al. (2023),
# Mater. Des. 231:112079, Table 3: a compressive strength of 1216 MPa from the
# prepreg supplier, measured on 2 mm coupons. The knockdowns are the Table 4
# strengths over that value, so they carry its thickness difference: no
# pristine laminate of 4.2, 6.3 or 8.4 mm was tested. (Until December 2026
# they were divided by 830 MPa, a value that is in neither paper.)
E_PRISTINE_MPA = 1216.0
E_STRENGTH_MPA = (753.0, 683.0, 629.0, 508.0, 434.0, 452.0, 420.0, 545.0, 463.0)
_E_GEOMETRY = (  # (theta_deg, D/T), cases 6.3-s-1..5, 4.2-s-4/5, 8.4-s-4/5
    (4.9, 0.025), (10.6, 0.026), (16.0, 0.026), (16.7, 0.056), (15.8, 0.079),
    (16.5, 0.083), (14.2, 0.105), (16.6, 0.042), (15.9, 0.059),
)
E_GRID = [  # (theta_deg, D/T, KD_exp)
    (theta, dt, round(strength / E_PRISTINE_MPA, 3))
    for (theta, dt), strength in zip(_E_GEOMETRY, E_STRENGTH_MPA, strict=True)
]

F_GRID = [  # Li (2025), ledger case order: (theta_deg, D/T, z, KD_exp);
    # S-A-2 is the near-surface case.
    (10.3, 0.122, 0.5, 0.891), (20.1, 0.122, 0.5, 0.629),
    (30.2, 0.122, 0.5, 0.472), (20.1, 0.081, 0.5, 0.943),
    (20.1, 0.041, 0.5, 1.000), (20.1, 0.122, 10.0 / 14.0, 0.981),
]


def c_onset_points() -> list[tuple[dict, float, AnalysisConfig]]:
    """Mukhopadhyay's onset points: (ledger case, onset knockdown, recipe)."""
    sys.path.insert(0, str(REPO / "scripts"))
    from validate import case_config

    ds = _ledger_dataset("mukhopadhyay_2015_md_im7_tension")
    cases = {case["case"]: case for case in ds["cases"]}
    return [(cases[name], stress / float(ds["pristine_strength_MPa"]),
             case_config(ds, cases[name]))
            for name, stress in C_ONSET_ROWS]


def dataset_C_onset():
    """Mukhopadhyay (2015) delamination onset -- the analytical estimate.

    It is the lower of a mode I energy criterion and a cap just below the
    ultimate of a laminate whose 0-degree plies all have the peak angle. The
    cap sets both points, so they do not test the energy criterion.
    """
    return [(kd, float(WrinkleAnalysis(cfg).run()
                       .analytical_onset_knockdown))
            for _case, kd, cfg in c_onset_points()]


def dataset_E():
    """Li (2024) UD compression -- penetration gate (moulded), z = mid."""
    return [(kd, penetration_gate_kd(th, dt, GATE_LI2024_MOULDED,
                                     z_position=0.5))
            for th, dt, kd in E_GRID]


def dataset_F():
    """Li (2025) UD compression -- penetration gate (vacuum-bag) + z."""
    return [(kd, penetration_gate_kd(th, dt, GATE_LI2025_VACBAG,
                                     z_position=z))
            for th, dt, z, kd in F_GRID]


def _ledger_dataset(name_prefix: str):
    import json

    ledger = json.loads(
        (REPO / "tests" / "test_validation" / "ledger.json").read_text()
    )
    return next(d for d in ledger["datasets"]
                if d["name"].startswith(name_prefix))


def _ledger_analytical(prefix: str):
    """A ledger dataset's analytical prediction, recipe-exact."""
    sys.path.insert(0, str(REPO / "scripts"))
    from validate import run_case

    ds = _ledger_dataset(prefix)
    return [(float(case["measured_kd"]), run_case(ds, case))
            for case in ds["cases"]]


def dataset_A():
    """Elhajjar (2025) compression, wrinkles over a rod, T700GC/2510."""
    return _ledger_analytical("elhajjar_2025_md_cfrp_compression")


def dataset_B():
    """Elhajjar (2025) tension, the same wrinkles -- two-mechanism."""
    return _ledger_analytical("elhajjar_2025_md_cfrp_tension")


def dataset_C_comp():
    """Mukhopadhyay (2015) compression, embedded wrinkles, IM7/8552."""
    return _ledger_analytical("mukhopadhyay_2015_md_im7_compression")


def dataset_C_tens():
    """Mukhopadhyay (2015) tension ultimate -- two-mechanism."""
    return _ledger_analytical("mukhopadhyay_2015_md_im7_tension")


def dataset_D():
    """Wang (2021) compression, two surface humps and two dents."""
    return _ledger_analytical("wang_2021")


def dataset_H_ud():
    """Shi (2025) UD CFRP, surface dents (no gate preset for it)."""
    return _ledger_analytical("shi_2025_ud")


def dataset_H_md():
    """Shi (2025) multidirectional CFRP, surface dents."""
    return _ledger_analytical("shi_2025_md")


_H_FE_CACHE: dict[str, list] = {}


def _dataset_H_fe(prefix: str):
    """Shi (2025) first-ply FE LaRC05 retention (one 6-solve pass, cached)."""
    if not _H_FE_CACHE:
        sys.path.insert(0, str(REPO / "validation"))
        from strength_error_summary import fe_larc05_errors_shi

        for case, (kd, meas, _e) in fe_larc05_errors_shi().items():
            _H_FE_CACHE.setdefault(case[:4], []).append((meas, kd))
    return _H_FE_CACHE[prefix]


def dataset_I():
    """Calvo (2023) MD CFRP tension, wrinkles over strips at four depths."""
    return _ledger_analytical("calvo_2023")


def dataset_I_fe():
    """Calvo (2023) first-ply FE LaRC05 retention (tension)."""
    sys.path.insert(0, str(REPO / "validation"))
    from strength_error_summary import fe_larc05_errors_calvo

    return [(meas, kd) for kd, meas, _e in fe_larc05_errors_calvo().values()]


def _ledger_fe(prefix: str):
    """A ledger dataset's first-ply FE LaRC05 retention."""
    sys.path.insert(0, str(REPO / "validation"))
    from strength_error_summary import fe_larc05_errors_ledger

    return [(meas, kd)
            for kd, meas, _e in fe_larc05_errors_ledger(prefix).values()]


def dataset_J_qi():
    """Thor (2021) quasi-isotropic IM7/8552, whole-thickness waves -- BF."""
    return _ledger_analytical("thor_2021_qi")


def dataset_J_ud():
    """Thor (2021) UD IM7/8552 -- plain BF (no gate preset for IM7/8552)."""
    return _ledger_analytical("thor_2021_ud_im7_compression")


def dataset_J_ud_tens():
    """Thor (2021) UD IM7/8552 in tension, wave 1 -- two-mechanism."""
    return _ledger_analytical("thor_2021_ud_im7_tension")


def dataset_K():
    """Pilato (2022) near-UD industrial wrinkles -- plain BF."""
    return _ledger_analytical("pilato_2022")


def dataset_L():
    """Krishnappa & Gururaja (2024) UD carbon, 18 strip-induced wrinkles."""
    return _ledger_analytical("krishnappa_2024")


def dataset_L_fe():
    return _ledger_fe("krishnappa_2024")


def dataset_M_md():
    """Elhajjar & Shams (2016) multidirectional tension -- two-mechanism
    against the measured ultimate."""
    return _ledger_analytical("elhajjar_shams_2016_md")


def dataset_M_ud():
    """Elhajjar & Shams (2016) UD tension -- two-mechanism."""
    return _ledger_analytical("elhajjar_shams_2016_ud")


def dataset_M_onset_fe():
    """Dataset M: first-ply FE onset against the measured DIC limit point,
    both over the pristine ultimate (the paper's own normalisation)."""
    sys.path.insert(0, str(REPO / "validation"))
    from strength_error_summary import _m_onset_scored, fe_onset_elhajjar_shams

    fe = fe_onset_elhajjar_shams()
    scored = _m_onset_scored()
    out = []
    for half in ("md", "ud"):
        ds = _ledger_dataset(f"elhajjar_shams_2016_{half}")
        pristine = float(ds["pristine_strength_MPa"])
        for case in ds["cases"]:
            if case["case"] in scored:
                out.append((float(case["measured_onset_kd"]),
                            fe[case["case"]][0] / pristine))
    return out


def dataset_J_qi_fe():
    return _ledger_fe("thor_2021_qi")


def dataset_J_ud_fe():
    return _ledger_fe("thor_2021_ud_im7_compression")


def dataset_K_fe():
    return _ledger_fe("pilato_2022")


def dataset_H_ud_fe():
    return _dataset_H_fe("H-UD")


def dataset_H_md_fe():
    return _dataset_H_fe("H-MD")


# Dataset -> (cases, colour, marker, method label, method family).
DATASETS = {
    "A Elhajjar comp": (dataset_A, "#1f77b4", "o", "kink band / bending"),
    "B Elhajjar tens": (dataset_B, "#17becf", "s", "2-mechanism"),
    "C Mukhopadhyay comp": (dataset_C_comp, "#2ca02c", "o", "kink band"),
    "C Mukhopadhyay tens": (dataset_C_tens, "#98df8a", "s", "2-mechanism"),
    "C Mukhopadhyay onset": (dataset_C_onset, "#bcbd22", "P", "analytical onset"),
    "D Wang dent/hump": (dataset_D, "#9467bd", "^", "kink band / bending"),
    "E Li2024 UD comp": (dataset_E, "#ff7f0e", "D", "penetration gate"),
    "F Li2025 UD comp": (dataset_F, "#d62728", "*", "penetration gate (+pos)"),
    "H Shi2025 UD comp": (dataset_H_ud, "#8c564b", "v", "kink band / bending"),
    "H Shi2025 MD comp": (dataset_H_md, "#e377c2", "v", "kink band / bending"),
    "H Shi2025 UD comp (FE)": (dataset_H_ud_fe, "#8c564b", "X",
                          "FE LaRC05 retention"),
    "H Shi2025 MD comp (FE)": (dataset_H_md_fe, "#e377c2", "X",
                          "FE LaRC05 retention"),
    "I Calvo2023 MD tens": (dataset_I, "#7f7f7f", "h", "2-mechanism"),
    "I Calvo2023 MD tens (FE)": (dataset_I_fe, "#7f7f7f", "X",
                                 "FE LaRC05 retention"),
    "J Thor2021 QI comp": (dataset_J_qi, "#393b79", "p", "kink band / bending"),
    "J Thor2021 QI comp (FE)": (dataset_J_qi_fe, "#393b79", "X",
                                "FE LaRC05 retention"),
    "J Thor2021 UD comp": (dataset_J_ud, "#6b6ecf", "p", "kink band / bending"),
    "J Thor2021 UD comp (FE)": (dataset_J_ud_fe, "#6b6ecf", "X",
                                "FE LaRC05 retention"),
    "J Thor2021 UD tens": (dataset_J_ud_tens, "#6b6ecf", "s",
                           "2-mechanism"),
    "K Pilato2022 UD comp": (dataset_K, "#e7ba52", "<", "kink band / bending"),
    "K Pilato2022 UD comp (FE)": (dataset_K_fe, "#e7ba52", "X",
                                  "FE LaRC05 retention"),
    "L Krishnappa2024 UD comp": (dataset_L, "#000000", ">", "kink band / bending"),
    "L Krishnappa2024 UD comp (FE)": (dataset_L_fe, "#000000", "X",
                                      "FE LaRC05 retention"),
    "M ElhajjarShams2016 MD tens": (dataset_M_md, "#006d77", "s",
                                    "2-mechanism"),
    "M ElhajjarShams2016 UD tens": (dataset_M_ud, "#83c5be", "d",
                                    "2-mechanism"),
    "M ElhajjarShams2016 onset (FE)": (dataset_M_onset_fe, "#006d77", "X",
                                       "FE LaRC05 first-ply onset"),
}


#: Parity series backed by a ledger dataset, by ledger name prefix, so a
#: ledger quarantine reaches them. Li (2024) and Mukhopadhyay's onset
#: points (issue #463) are not in the ledger; Li (2025) is, and is plotted
#: here from its grid.
_LEDGER_SERIES = {
    "A Elhajjar comp": "elhajjar_2025_md_cfrp_compression",
    "B Elhajjar tens": "elhajjar_2025_md_cfrp_tension",
    "C Mukhopadhyay comp": "mukhopadhyay_2015_md_im7_compression",
    "C Mukhopadhyay tens": "mukhopadhyay_2015_md_im7_tension",
    "D Wang dent/hump": "wang_2021_md_cfrp_compression",
    "H Shi2025 UD comp": "shi_2025_ud",
    "H Shi2025 MD comp": "shi_2025_md",
    "H Shi2025 UD comp (FE)": "shi_2025_ud",
    "H Shi2025 MD comp (FE)": "shi_2025_md",
    "I Calvo2023 MD tens": "calvo_2023",
    "I Calvo2023 MD tens (FE)": "calvo_2023",
    "J Thor2021 QI comp": "thor_2021_qi",
    "J Thor2021 QI comp (FE)": "thor_2021_qi",
    "J Thor2021 UD comp": "thor_2021_ud_im7_compression",
    "J Thor2021 UD comp (FE)": "thor_2021_ud_im7_compression",
    "J Thor2021 UD tens": "thor_2021_ud_im7_tension",
    "K Pilato2022 UD comp": "pilato_2022",
    "K Pilato2022 UD comp (FE)": "pilato_2022",
    "L Krishnappa2024 UD comp": "krishnappa_2024",
    "L Krishnappa2024 UD comp (FE)": "krishnappa_2024",
    "M ElhajjarShams2016 MD tens": "elhajjar_shams_2016_md",
    "M ElhajjarShams2016 UD tens": "elhajjar_shams_2016_ud",
    "M ElhajjarShams2016 onset (FE)": "elhajjar_shams_2016_md",
}


def is_headline(label: str) -> bool:
    """True for a series in the headline figure.

    The headline plots the analytical prediction against the ultimate
    strength. First-ply FE series (``(FE)`` in the label) and onset
    series go to the second figure.
    """
    return "(FE)" not in label and "onset" not in label.lower()


def quarantined() -> set[str]:
    """Parity series whose ledger dataset is quarantined (issue #445).

    They stay in the ledger, with pinned baselines, but are not pooled:
    the headline count and the model-choice guidance leave them out.
    """
    return {label for label, prefix in _LEDGER_SERIES.items()
            if "quarantine" in _ledger_dataset(prefix)}


def _render(labels, title: str, out: Path) -> tuple[list, list]:
    """Draw one parity figure for *labels*; return pooled and quarantined
    relative errors."""
    fig, ax = plt.subplots(figsize=(12.5, 8.0))

    # +/-20 % corridor around the parity diagonal.
    xs = np.linspace(0.0, 1.15, 50)
    ax.plot(xs, xs, "k-", lw=1.0, zorder=1, label="parity (y = x)")
    ax.fill_between(xs, 0.8 * xs, 1.2 * xs, color="0.85", alpha=0.6,
                    zorder=0, label="+/-20 % corridor")

    print(f"{'Dataset':<24} {'N':>3} {'MAE':>7} {'PASS':>7}")
    print("-" * 46)
    held_out = quarantined()
    all_err, q_err = [], []
    for label in labels:
        fn, colour, marker, method = DATASETS[label]
        pairs = fn()
        exp = np.array([p[0] for p in pairs])
        pred = np.array([p[1] for p in pairs])
        err = np.abs(pred - exp) / exp
        n_pass = int((err <= 0.20).sum())
        tag = " [Q]" if label in held_out else ""
        print(f"{label + tag:<24} {len(pairs):>3} {err.mean()*100:>6.1f}% "
              f"{n_pass:>3}/{len(pairs)}")
        if label in held_out:
            q_err.extend(err.tolist())
            ax.scatter(exp, pred, facecolors="none", edgecolors=colour,
                       marker=marker, s=90, linewidth=1.0, zorder=2,
                       label=f"{label}  [{method}]")
        else:
            all_err.extend(err.tolist())
            ax.scatter(exp, pred, c=colour, marker=marker, s=90,
                       edgecolor="k", linewidth=0.5, zorder=3,
                       label=f"{label}  [{method}]")
    print("-" * 46)
    print(f"{'OVERALL':<24} {len(all_err):>3} "
          f"{np.mean(all_err)*100:>6.1f}% "
          f"{int(np.sum(np.array(all_err) <= 0.20)):>3}/{len(all_err)}")
    if q_err:
        print(f"{'QUARANTINED [Q]':<24} {len(q_err):>3} "
              f"{np.mean(q_err)*100:>6.1f}% "
              f"{int(np.sum(np.array(q_err) <= 0.20)):>3}/{len(q_err)}"
              "  (not in OVERALL; issue #445)")

    ax.set_xlim(0.0, 1.15)
    ax.set_ylim(0.0, 1.15)
    ax.set_aspect("equal")
    ax.set_xlabel("Experimental knockdown  $KD_{exp}$")
    ax.set_ylabel("Predicted knockdown  $KD_{pred}$")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    # The legend sits outside the axes so it hides no points.
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.02, 1.0),
              framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"\nSaved {out}\n")
    return all_err, q_err


def main():
    headline = [label for label in DATASETS if is_headline(label)]
    secondary = [label for label in DATASETS if not is_headline(label)]
    print("Headline: the analytical prediction against the ultimate strength")
    _render(
        headline,
        "WrinkleFE validation -- analytical prediction vs ultimate strength "
        "(Datasets A-F, H-M)\nmarker = method, colour = dataset, "
        "band = +/-20 %, "
        "hollow = quarantined",
        REPO / "validation" / "fig_all_validation_parity.png",
    )
    print("Second figure: first-ply FE retention and damage-onset estimates")
    _render(
        secondary,
        "First-ply FE retention and damage-onset estimates "
        "(not in the headline count)\nmarker = method, colour = dataset, "
        "band = +/-20 %, hollow = quarantined",
        REPO / "validation" / "fig_fe_onset_parity.png",
    )


if __name__ == "__main__":
    main()
