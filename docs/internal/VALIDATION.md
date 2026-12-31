# WrinkleFE Validation Ledger

This file tracks every external paper assessed for inclusion in the
WrinkleFE knockdown validation database, with the decision and rationale.
The **Validation** section of
[README.md](https://github.com/elhajjar1/wrinkleFE/blob/main/README.md#validation)
summarises the active datasets. This file records their evaluation history. A
passage that records an earlier result says so ("at the time", "before
issue #N").

**Current state.**

- The ledger holds Datasets A–D and F–M: 16 ledger datasets, 85 cases.
  Dataset E is scored by the validation scripts only.
- Headline parity figure (the analytical prediction against the ultimate
  strength): 59 of 74 cases within ±20%, none more than 20% unsafe, and
  all 15 outside the band conservative (61 and 13 before issue #567).
  Second figure (first-ply FE and
  onset estimates): 19 of 31 inside. With Mukhopadhyay's three
  analytical onset estimates added to the headline cases, 60 of 77
  analytical cases are inside. The quarantined Dataset L is in none of
  these counts. See "Consolidated parity chart".
- Validation margins are fitted for three regimes: UD kink-band
  compression, not bending-dominated (1.00, n = 14); multidirectional
  kink-band compression, not bending-dominated (1.00, n = 17); and
  multidirectional two-mechanism tension (0.908, n = 20). The other
  regimes have too few cases. See "Regime-conditional validation
  margins".

## Inclusion methodology

A paper qualifies as a knockdown validation point when it reports, for a
**flat coupon containing fiber waviness**:

- a material with tensile/compressive strength allowables (Xt / Xc),
- the stacking sequence and ply thickness,
- the wrinkle geometry (amplitude A, wavelength λ, or peak misalignment θ),
- the loading mode (tension or compression),
- the measured strength (or knockdown) of the wrinkled vs pristine coupon.

Each case is run through `WrinkleAnalysis`; predicted vs measured knockdown
gives the per-point error, aggregated in the parity chart (see
"Consolidated parity chart").

## Reproducible harness

The machine-readable ledger lives at `tests/test_validation/ledger.json`
(per-case analysis recipe, measured knockdown, and a pinned analytical
baseline computed by the current code). One command recomputes every
case and fails on drift from the pinned baselines:

```bash
python scripts/validate.py            # compare; exit 1 on drift
python scripts/validate.py --update   # re-pin after a deliberate model change
```

`tests/test_validation/test_ledger.py` runs the same comparisons in CI.
The pinned values are regression baselines, not claims of experimental
agreement — the measured-vs-predicted error per dataset is printed
alongside. This is the harness whose absence forced the revert of the
graded-decay fix (issue #254, commit `00584b4`). The ledger holds
Datasets A–D and F–M: 16 ledger datasets, 85 cases (55 before issue
#462). Datasets A–D (Elhajjar 2025 compression and tension, Mukhopadhyay
2015 compression and tension ultimate, Wang 2021) joined in issue #462,
on the recipes `validation/plot_all_validation.py` scores them with, so
each pin is the value the parity chart plots;
`tests/test_validation/test_ledger.py` keeps the two in step.
Mukhopadhyay's onset points stay out, because the analytical onset
estimate is unvalidated (issue #463). Dataset E (Li
2024) is a (θ, D/T) grid scored by the gate scripts and is not in the
ledger. Li (2026) case data are not in the repository.

### Regime-conditional validation margins (issue #455)

The NCR summary and the results JSON report a validation margin with
every analytical knockdown. That is the factor that would have kept 95%
of the knockdown's regime conservative, and "insufficient evidence"
below 10 cases. The definition, method and current table are in
[Interpreting results](../interpreting_results.md), "`validation_margin`".

The margins are fitted from this ledger's non-quarantined residuals
(measured over the pinned prediction). The ledger is not installed with
the package, so they ship as package data,
`src/wrinklefe/core/validation_margins.json`:

```bash
python scripts/fit_margins.py           # check: exit 1 if the shipped table is stale
python scripts/fit_margins.py --write   # regenerate it from the ledger
```

`python scripts/validate.py --update` re-pins the baselines and then
regenerates the table, so a deliberate model change is still one
command. `python scripts/validate.py` fails while the table is stale,
as does `tests/test_validation/test_margins_ledger.py`. Commit the regenerated
table with the re-pinned ledger.

Issue #462 added Datasets A–D to the ledger so that multidirectional
compression, the commonest case in practice, could have a margin. No
prediction moved; only the table changed:

- Multidirectional compression, not bending-dominated: 2 → 17 cases
  (Elhajjar 8, Mukhopadhyay 3, Wang 4, with Shi and Thor). It now has a
  margin, 1.00. The kink-band is conservative on all 17 (measured /
  predicted 1.017 to 1.73), and the mixture's 5% quantile is 1.001, so
  the cap at 1 binds; a normal fit would give 0.917.
- Multidirectional compression, bending-dominated: 3 → 8 cases
  (Elhajjar's five largest whole-thickness waves). Still insufficient
  evidence; 7 of the 8 are unsafe (ratio 0.869 to 0.990).
- Multidirectional tension: 10 → 20 cases (Elhajjar 7, Mukhopadhyay's
  ultimate 3). The margin moves from 0.881 to 0.896; M-MD-2 (0.876) is
  still the one case below it. (Since issue #567 lowered the `graded`
  tension predictions: margin 0.908, M-MD-2 at 0.902.)

Most of the new cases rest on assumed wavelengths (Elhajjar's and
Mukhopadhyay's amplitude-scaled rules, Wang's fixed 24 mm), and
Elhajjar's knockdowns are read from a scatter plot; the ledger entries
record this.

The bending regime of a validation case is measured on the specimen's
own wrinkle geometry, which is the case's knockdown recipe. Dataset H's
one-sided trough used to need an `eccentricity_recipe` of config
overrides for this measurement (`tool_flat` with a 10-ply ramp), because
its knockdown recipe was an embedded `graded` profile. Issue #461 made
that geometry the knockdown recipe itself (see Dataset H below), so the
overrides were removed; the classification is unchanged.

A user who models such a trough as `graded`, as the ledger did before
issue #461, gets no bending warning. `graded` with decay floor 0 keeps
both outer surfaces flat. On Shi's troughs it measures e/t = 0 on the UD
half (the centroid of a section with flat surfaces is midway between
them) and 0.012 to 0.030 on the multidirectional half. `tool_flat`
gives 0.05 to 0.18 and flags the 20% and 30% troughs. No detector was
added, because nothing in a `graded` trough's inputs separates it from
an embedded wrinkle. Among the 25 embedded `graded` compression cases
(the ledger, including Dataset C, plus Dataset E), Krishnappa's L-WM-4-3
has a higher amplitude-to-thickness ratio (0.207) than Shi's 20% troughs
(0.200). Li's
embedded S-M-3 has a higher amplitude-to-wavelength ratio (0.093 against
0.069) and peak angle (30° against 23.5°). Every single-metric threshold
that warns on Shi's 20% troughs therefore also warns on an embedded
wrinkle. The product of the two ratios does split them, at 0.0138
against 0.0113 for the nearest embedded case. That boundary is fitted
to Shi's two trough geometries (the UD and multidirectional halves
share them) and has no mechanism behind it, so it was not adopted.
Users are steered to `tool_flat` instead:
`docs/interpreting_results.md` ("One-sided surface troughs"), the app's
**Morphology** help and the CLI's `--morphology` help
(`wrinklefe.core.eccentricity.ONE_SIDED_TROUGH_ADVICE`).
`tests/test_trough_morphology.py` pins these numbers and checks that
no embedded case is flagged.

## Included datasets

Current sources:

- **Datasets A/B — Elhajjar (2025)**, *Scientific Reports* 15:25977 —
  compression (13 cases) + tension (7). In the ledger since issue #462
  (`elhajjar_2025_md_cfrp_compression` / `_tension`), on the recipe
  `validation/plot_all_validation.py` uses: knockdowns read from the
  paper's Fig. 5b scatter plot, A = (D/T) × 2.43 mm, and an assumed
  wavelength max(19.9 A, 8.2 mm).
  Its `uniform` recipe makes the five largest compression wrinkles
  bending-dominated whole-thickness waves (e/t 0.10–0.31), so the
  eccentric-column bending bound (issue #452) applies to them. It
  governs on the two most severe, moving A = 0.61 mm from +18.5% to
  +13.1% and A = 0.73 mm from +29.6% to +10.4%; the kink-band stays
  lower on the other three.
- **Dataset C — Mukhopadhyay, Jones & Hallett (2015)**, *Compos. A*
  73:132–142 (compression) and 77:219–228 (tension, DOI
  10.1016/j.compositesa.2015.07.007). In the ledger since
  issue #462: compression (3 cases) and tension ultimate (3), on the
  `graded` recipe of `validation/plot_all_validation.py` with an assumed
  wavelength max(22 A, 10 mm). The three delamination-onset points are
  not in the ledger: the analytical onset estimate is unvalidated (issue
  #463). The tension ultimates read −7.3%, −16.3% and −14.4% (pins
  0.8714, 0.6946, 0.6589). Issue #567 moved them from −7.1%, −15.8% and
  −13.8% (0.8734, 0.6992, 0.6635). No 0° ply is at a surface there
  (the nearest are plies 7 and 8 of 48), so the only effect is the
  slightly wider taper: each 0° ply gains up to 0.016 of the peak angle.
- **Dataset D — Wang, Zhu, Li, Zhou & Yi (2021)**, *Polymers*
  13(19):3204, DOI 10.3390/polym13193204 — concave and convex dual
  wrinkles in compression, two amplitudes each (4 cases), λ = 24 mm, on
  the `T800S_M21` card (the closest to Wang's T800/epoxy, fibre volume
  ratio 56.6%, autoclave cure, ASTM D6641). In the ledger since issue
  #462.
- Li, Y., Li, X., Zhou, Z., Xu, P., Ge, J. & Liang, J. (2026), "The
  mechanism of wrinkle defects affecting the curing process and their
  coupling with residual stresses on the compressive mechanical properties
  of UD thick-section composites", *Composites Part A* 205:109719, DOI
  10.1016/j.compositesa.2026.109719 — S-glass/epoxy, compression (material
  `AC318_S6C10`). Its case data are not in the repository, so it is not
  scored here. A different paper from Li, X. et al. (2027), *Acta Mech.
  Sin.* 43:760364, DOI 10.1007/s10409-026-60364-x (short-beam shear on the
  same prepreg, also not scored).
- **Dataset E — Li, X. et al. (2024)**, *Composites Science and
  Technology* 256:110762 — UD glass/epoxy single-wrinkle compression,
  9 cases, **moulded** material realization (material card
  `AC318_S6C10`). The paper gives strengths, not knockdowns. The
  knockdowns here are those strengths (Table 4, 420 to 753 MPa) over
  **1216 MPa**, the compressive strength in the material table the paper
  takes its data from (Li et al. 2023, *Materials & Design* 231:112079,
  Table 3). That is the prepreg supplier's value, measured on 2 mm
  coupons. No pristine laminate of the tested thicknesses (4.2, 6.3 and
  8.4 mm) was tested, and the paper's own results show a thickness
  effect, so the knockdowns carry the difference between a 2 mm coupon
  and the tested laminates. Until December 2026 this record divided by
  830 MPa, a value that is in neither paper; every knockdown was 1.465
  times higher (0.907 to 0.506, now 0.619 to 0.345). The material card
  `AC318_S6C10` still carries Xc = 830 MPa and was not changed with the
  dataset. Scored by the validation scripts, not in the
  ledger. *Geometry convention*: E uses the measured crest height A1, with
  half-amplitude A = A1/2, and its angle is the slope of the cosine,
  atan(2πA/λ). Li, X. et al. (2027) tested the same wrinkle designs in
  short-beam shear but gives the *designed* insert height Aw (E's A1 is
  about 59 to 71 % of it), and its "maximum wrinkle angle" is the chord
  angle atan(2 Aw/Lw), which is smaller than the slope of the same cosine,
  atan(π Aw/Lw). Convert both before comparing the two.
- **Dataset F — Li, Li, Ge & Liang (2025)**, *Polymer Composites*
  46:15176–15187 — UD glass/epoxy single-wrinkle compression, 6 cases
  (incl. the near-surface position case S-A-2), **vacuum-bag**
  realization with a measured pristine of 335.5 MPa (material card
  `AC318_S6C10_vacbag`, measured Xc = 335.5, E1 = 50.8 GPa).
- **Dataset G — Hsiao & Daniel (1996)**, *Composites Science and
  Technology* 56(5):581–593 — UD **carbon**/epoxy (IM6G/3501-6, material
  card `IM6G_3501_6`) periodic waviness under compression, with measured
  defect-free baselines. Two specimens: a *uniform*-waviness coupon
  (θ ≈ 15°, modulus knockdown 0.571) and a *graded*-waviness coupon
  (θ ≈ 7.2°, modulus knockdown 0.941, strength knockdown 0.660). The
  first carbon system and the first dataset carrying a measured
  **stiffness** knockdown — see *Stiffness / modulus validation* below.
  The uniform coupon has no measured strength, so its analytical
  strength baseline is a pure regression pin: 0.109 → 0.142 when the UD
  strain budget moved to the card's S12/Xc = 0.043 (issue #451). The
  graded coupon (0.513, −22.3%) is unchanged.
- **Dataset H — Shi, Yang, Sun, Zheng, Qian, Wang & Song (2025)**,
  *Materials* 18:4503, DOI 10.3390/ma18194503 (CC BY, so the measured
  values are transcribed directly from the paper's text — no digitised
  figures). Two 20-ply CFRP laminates (T700-class vendor card
  `T700_SHI2025`), 140 × 12 × 3.8 mm, ASTM D6641 compression, each with
  a **single one-sided wrinkle**: a trough of depth t at the top
  surface over a 5.5 mm span, decaying to a flat bottom (t/T = 10/20/
  30% → peak angles 12.2/23.5/33.1°, D/T = t/T).
  - **H-UD** `[0]_20`: measured KD 0.638/0.494/0.400 (pristine 39.5 kN
    = 866 MPa; vendor Xc is 1450 — clamped-end D6641, so knockdowns are
    ratios to the measured pristine). Third UD strength set, first
    carbon one with an amplitude sweep at fixed span. Analytical
    (peak-angle Budiansky–Fleck on the one-sided `tool_flat` trough,
    with the UD budget S12/Xc of issue #451): −58.9/−68.4/−71.0%,
    strongly conservative; the 20% and 30% troughs are flagged
    bending-dominated (e/t 0.10 and 0.15). No gate preset is
    calibrated for this material yet (3 points would overfit the
    gate — wait for more carbon data).
    First-ply FE (tool_flat recipe, nx = 48): −39.7/−41.2/−39.2%
    (−16.6/−28.7/−33.9% with the version 1.5 criterion), conservative — the FE sees the full local concentration
    of this short-span wrinkle while the specimens carry on past
    first-ply failure.
  - **H-MD** `[45/0/−45/90/45/0/−45/0/45/0]s`: measured KD
    0.760/0.475/0.326 (pristine 33.7 kN = 739 MPa). **The first
    measured multidirectional strength set in the ledger**, and the
    severities are *worse* than the UD half at the same t/T — the
    paper attributes the 30% failures to buckling participation from
    the one-sided stiffness asymmetry, which no first-ply path models.
    The analytical path (`tool_flat`) gives −42.1/−22.4/+5.0%:
    conservative except on the 30% trough, which is flagged
    bending-dominated (e/t 0.17, like the 20% one at 0.11) with the
    advice to run FE. On the `graded` recipe it used before issue #461
    it over-predicted badly (+5.8/+55.6/+115.2%). The docs steer
    multidirectional users to the FE in this regime.
    **First-ply FE retention: −15.7/+0.3/+15.2%** (−5.3/−12.9/−7.6%
    with the version 1.5 criterion): within 16%, unsafe on the deepest
    trough (`FE_STRENGTH_CAVEAT` carries this; the slow
    test in `tests/test_fe_strength_caveat.py` keeps it true). The card's GIc/GIIc are literature-typical
    T700/epoxy values, not from the paper; they set LaRC05's in-situ
    strengths, so the FE figures rest on that choice (documented on
    the card).
  - Geometry representation: since issue #461 the analytical and FE
    recipes are the same geometry, `morphology='tool_flat'`, flat face
    on the bottom, 10-ply ramp. For these symmetric layups the
    flat-bottom *crest* it builds is the z-mirror of the paper's
    flat-bottom *dip*, and the mirror is a symmetry of the specimen,
    so the response is equivalent. The FE adds the surface resin
    pockets, which are FE-only, so the ledger recipe sets
    `analytical_only` (otherwise `tool_flat` switches them on). The
    real assumption is the decay shape itself (the paper sketches it;
    Figs. 3 and 8).
  - **Recipe correction (issue #461), made after the results were
    known.** Until issue #461 the analytical recipe was the plain
    `graded` profile at the default mid interfaces, on the reasoning
    that the analytical path reads only the peak angle. `graded` is an
    embedded wrinkle with both outer surfaces flat, not the specimens'
    one-sided trough. It also takes a different branch (the
    profile-averaged kink-band with the layup strain budget, where
    `tool_flat` takes the peak-angle cross-section and, on UD, the card
    budget S12/Xc), and it measures e/t ≈ 0, so the troughs got no
    bending warning. The recipe was changed after its errors against
    these measurements were known. The reason is the geometry, not the
    errors: the specimens are one-sided, `tool_flat` with only the tool
    face pinned is the documented morphology for that
    ([Interpreting results](../interpreting_results.md), "One-sided
    surface troughs"), and the FE recipe already used it. Errors are
    against the measured knockdown; positive is unsafe:

    | Case | t/T | Measured | `graded` (before): KD, error, e/t | `tool_flat` (now): KD, error, e/t |
    |---|---|---|---|---|
    | H-UD-10 | 10% | 0.638 | 0.6395, +0.2%, 0.000 | 0.2620, −58.9%, 0.050 |
    | H-UD-20 | 20% | 0.494 | 0.5521, +11.8%, 0.000 | 0.1563, −68.4%, **0.100 (flagged)** |
    | H-UD-30 | 30% | 0.400 | 0.5035, +25.9%, 0.000 | 0.1162, −71.0%, **0.150 (flagged)** |
    | H-MD-10 | 10% | 0.760 | 0.8039, +5.8%, 0.013 | 0.4397, −42.1%, 0.056 |
    | H-MD-20 | 20% | 0.475 | 0.7390, +55.6%, 0.026 | 0.3687, −22.4%, **0.113 (flagged)** |
    | H-MD-30 | 30% | 0.326 | 0.7015, +115.2%, 0.040 | 0.3423, +5.0%, **0.170 (flagged)** |

    - Re-pinned: these six strength baselines and the six modulus
      baselines (no measured modulus; they fall by 0.3% to 1.8%).
      Nothing else in the ledger moved.
    - None of the troughs is a whole-thickness wave, so the bending
      bound of issue #452 does not apply; the flagged ones carry the
      warning and the advice to run FE.
    - Both halves move to the conservative side because the
      peak-angle kink-band applies the full 12–33° peak angle at the
      critical cross-section, where the `graded` branch averages it
      over the decaying profile. On the UD half that holds although
      the budget rises (S12/Xc = 0.076 against the layup model's
      0.032); the multidirectional budget (0.066) is the same on both.
    - Analytical cases within ±20%: 64 → 62 of 77; parity chart
      79 → 77 of 105, before the chart was split (61 of 74 on the
      headline figure then, 59 since issue #567; see "Consolidated
      parity chart"). H-UD-10,
      H-UD-20 and H-MD-10 leave the band on
      the conservative side, and H-MD-30 enters it. Dataset H's three
      unsafe misses outside the band (+25.9%, +55.6%, +115.2%) are
      gone.
    - Validation margins: the kink-band UD margin stays 1.00 (its one
      level case, H-UD-10 at measured / predicted 0.998, is now 2.44).
      The three other regimes Shi feeds still held fewer than 10 cases
      each at the time (issue #462 later gave multidirectional
      non-bending compression 17 cases and a margin); their smallest
      ratios rose to 0.869 (multidirectional,
      bending-dominated: Thor's wave 1, where H-MD-30 was 0.465), 1.086
      and 1.111.
  - Context reference: Luong, Trevarthen, Butler, Srisuriyachot & Lunt
    (2025), *Composites Part B* 307:112818 — a CC BY review compiling
    wrinkle knockdown ranges (compressive 30–75%); no case-level data,
    cited for context only.
  - **Scope (issue #461).** No closed-form knockdown is offered for a
    one-sided surface trough in compression. The kink-band on the
    `tool_flat` geometry is a screen only: −22% to −71% on five
    troughs, +5% on the deepest multidirectional one. The bending bound
    covers whole-thickness waves only. A model or bound needs a second
    laboratory's one-sided-trough strengths, and none is known: Pilato
    et al. (2022), Dataset K, are whole-thickness waves, and
    Krishnappa & Gururaja's one-sided humps (L-WL) are quarantined
    (wet lay-up, issue #445). The guidance table in
    `docs/interpreting_results.md` lists the regime as outside the
    closed-form scope and recommends FE on the measured profile.
- **Dataset I — Calvo, Quiñonero-Moya, Feito, Miguélez et al. (2023)**,
  *Composite Structures* 323:117498 (© Elsevier; values transcribed
  with citation). The first **tension** strength set since B/C, the
  first **distributed multi-wave** case, and the first experimental
  exercise of WrinkleFE's multi-wrinkle composition. 22-ply M21E/IMA
  `[45/0/−45/90/0/90/0/90/−45/0/45]s`, 200 × 15 × 4.1 mm, quasi-static
  tension; material card `M21E_IMA` from the paper's MEASURED ply table
  (E1 167, E2 9.5, G12 5.8 GPa, ν12 0.21, Xt 2938, Yt 53, S12 145 MPa;
  the rest inherited from `T800S_M21`).
  - **Geometry:** seven transverse-strip waves at 17.5…77.5% of the
    length (20 mm pitch), centre wave 2 plies below the top, the others
    7/13/18 plies below it moving outward — encoded with the ledger's
    new `wrinkle_placements` recipe field (a station + interface per
    wave). The paper's three wave numbers are mutually inconsistent for
    a sinusoidal bump (λ 9.6 mm & δ 0.5 mm imply a 9.3° tangent, but the
    measured θ is 6.8°); the recipe keeps the measured height and
    matches the measured angle (bump length 13.2 mm), since the peak
    angle is what the models consume. Matching via δ instead gives the
    same analytical KD within 0.4%; the literal 9.3° reading gives
    0.613 (documented sensitivity).
  - **Measured (batch means, B5 vs B4):** strength KD **0.841**
    (930 / 1106 MPa); initial modulus 0.992; end-of-test modulus 0.906
    (after off-axis ply cracking).
  - **Analytical (two-mechanism tension): 0.770, −8.4%** —
    conservative, inside ±20%, matrix-mechanism governed. Calvo's own
    CLT-with-waviness model predicts 0.643 on the same basis, so the
    shipped analytical path lands closer to their test than their model
    does. Closed-form modulus KD 0.936 vs 0.992 initial (−5.6%; 0.945 until
    issue #571 took the loading-dependent factor out of the modulus).
  - **First-ply FE retention: 0.595, −29.2%** (nx = 200; 0.590 at nx = 300) — conservative against the ultimate by construction:
    first-ply in tension is off-axis matrix cracking, while the measured
    ultimate is fibre-governed after those plies crack. Against a
    measured damage *onset* it is not conservative: on Dataset M it was
    unsafe on 10 of 12 coupons (−32% to +224%, issues #436 and #469). Sensitive to the unmeasured
    decay floor: 0.55 at a floor of 0.75, and 0.51 and 0.46 at floors of
    0.5 and 0.75 with the literal geometry. At 0.25 the outer waves turn
    elements of the plies above them inside out. (It was 0.622, −26.1%,
    while the FE mesh put all seven waves at the middle of the laminate,
    issue #593.)
  - **Caveats:** effectively one strength point (a batch mean of
    interacting waves); waves made by inserted strips (local thickening
    travels with the waviness); decay toward the tool face unmeasured.
  - Found while integrating it: `AnalysisConfig(loading="tension")`
    kept the default compressive `applied_strain = -0.01`, so the FE
    solved in compression while the analytical path reported tension.
    The app was unaffected because it signs the strain from the loading.
    This is now fixed: an unset strain follows `loading`, and a
    contradicting one raises. The Dataset I recipe still sets
    `applied_strain` explicitly.
- **Dataset J — Thor, Mandel, Nagler, Maier, Tauchner, Sause &
  Hinterhölzl (2021)**, *Int. J. Material Forming* 14:19–37,
  DOI 10.1007/s12289-020-01540-5 (CC BY 4.0). The **second lab** with
  severe multidirectional compression (issue #434). IM7/8552 (existing
  card `IM7_8552`), 0.131 mm plies, quasi-isotropic `[0/45/−45/90]5s`
  and UD `[0]40`. Sinusoidal waves were moulded on a one-sided female
  tool, so the whole laminate is wavy (a globally curved coupon):
  recipe `morphology='uniform'`. Five specimens per configuration,
  ASTM D6641; Table 3 means.
  - **Geometry:** wave 1 A = 1.19 mm, L = 27.9 mm (θ = 15.0°,
    A/t = 0.23); wave 2 A = 0.29 mm, L = 14.5 mm (θ = 7.2°, A/t = 0.06).
    The methods text gives A₂ = 0.58 mm, but four figure legends and
    captions and the measured profile (2A = 0.58 mm) give 0.29 mm; with
    0.58 mm the quasi-isotropic wave 2 analytical error would be −21%
    instead of −8%.
  - **Measured strength KD:** quasi-isotropic **0.347** / 0.678; UD
    0.252 / 0.496. Moduli are in the ledger too (quasi-isotropic
    0.537 / 1.067, UD 0.490 / 0.846).
  - **Analytical:** quasi-isotropic wave 1 **+15.1% (unsafe)** with the
    eccentric-column bending bound (+52.1% with the kink-band alone),
    wave 2 −7.9%; UD −10.0% / −23.2% with the material-anchored UD
    budget (S12/Xc = 0.077, issue #451; −56.8% / −58.9% with the layup
    model's 0.032). Before the bound, the severe quasi-isotropic miss
    matched Shi's (+56% / +115%, on the `graded` recipe Shi was scored
    on before issue #461) from an independent lab.
  - **Re-pinned (issue #452):** J-QI-1 `expected_analytical_kd`
    0.5271 → 0.3990. Wave 1 is a whole-thickness wave (both surfaces
    follow the load path) at e/t = 0.251, so the bound
    (t_c/t_0) / (1 + 6 e/t_c) = 1 / (1 + 6 × 0.251) applies and is
    below the kink-band value. It is the only ledger case the bound
    moved. J-UD-1 has the same geometry and the same bound (0.399), but
    its kink-band value (0.227 with the UD budget of issue #451) is
    lower and stays; wave 2 (e/t = 0.061) is below the threshold.
  - **First-ply FE (ledger recipe, nx = 48):** quasi-isotropic +15.7% /
    +2.1%; UD −15.5% / −20.9% (−11.9% / −1.0% and −12.1% / +3.6% with the
    version 1.5 criterion). The mesh carries the coupon's own
    waviness, so the FE sees the bending the angle model cannot.
  - **Blind gate (UD):** moulded preset 0.195 / 0.497 against 0.252 /
    0.496 measured (−23% / +0.3%); the vacuum-bag preset is +179% /
    +101%, unsafe. (The moulded preset as fitted before December 2026,
    to Dataset E's ÷830 values, gave 0.496 / 0.761: +97% / +53%.)
  - **Mechanism (the paper):** wave 1 fails by bending from the wave
    geometry, delamination first and then fibre breakage; wave 2 by
    fibre kinking then delamination. Issue #439 studied this regime,
    and issue #452 added the bending bound above.
  - **Caveats:** the pristine reference is a thinner planar coupon
    (16 plies, 2.1 mm, 10 mm wide; 3 specimens for quasi-isotropic)
    than the 40-ply wavy coupons, so the knockdowns may carry a
    thickness effect (the quasi-isotropic wave 2 modulus ratio of 1.07
    points that way); globally curved coupons, not embedded wrinkles.
- **Dataset K — Pilato, Butler, Trevarthen & Lunt (2022)**,
  *Materials & Design* 222:111055, DOI 10.1016/j.matdes.2022.111055
  (CC BY 4.0). The first **naturally occurring** wrinkles: coupons cut
  from an industrial part. Near-UD carbon `[0₄/0ʷ/0₂/0ʷ/0]` (UD plies
  0.355 mm, woven 0/90 plies 0.31 mm, 3.1 mm), ASTM D3410. New card
  `UD_CFRP_PILATO2022` from the paper's Tables 1–3 (E1 115 GPa,
  Xc 754 MPa). The recipe represents each UD ply as two 0° sub-plies
  and each woven ply as a 0/90 pair: 18 sub-plies at 3.1/18 mm, 11% at
  90° against about 10% in the real laminate.
  - **Geometry:** Side-1 peak-to-peak amplitudes and mean wavelengths
    (Table 13), which reproduce the paper's Table 14 severities
    (A/L 0.0147–0.0184, θ 5.3–6.6°). Side 2 is about half as steep
    (about 3°): the wrinkle varies across the coupon width. The
    effective wrinkle height (10.8–16.9 mm) exceeds the thickness, so
    the wrinkle spans it: `morphology='uniform'`.
  - **Measured strength KD:** 0.586–0.684 (5 coupons), against a
    pristine mean of 689.9 MPa (4 coupons, CV 2.5%).
  - **Analytical (kink-band): −17% to −23%** with the material-anchored
    UD budget (S12/Xc = 0.102, issue #451). The layup model gave −77% to
    −79%: its block penalty drove this near-UD laminate to the 0.016
    floor.
  - **First-ply FE (ledger recipe, nx = 48): −18.0% to −11.1%**
    (−4.4% to +4.5% with the version 1.5 criterion).
  - **Blind gate:** moulded preset −17% to −9%, conservative on all
    five; vacuum-bag +46% to +70%, unsafe. (The moulded preset as fitted
    before December 2026, to Dataset E's ÷830 values, was +22% to +36%.)
    The gate reads D/T as amplitude over thickness,
    about 0.04 here, although the wrinkle penetrates the whole
    thickness: amplitude ratio and penetration depth are different
    quantities, and papers rarely report the second.
  - **Caveats:** one severity cluster; each coupon has its own natural
    geometry; the material is unnamed; two woven plies approximated.
- **Dataset L — Krishnappa & Gururaja (2024)**, *Composites Part B*
  284:111688, DOI 10.1016/j.compositesb.2024.111688 (© Elsevier; values
  transcribed with citation). The **≥5-severity UD carbon set** issue
  #435 asked for. **Quarantined (issue #445).**
  - **Why quarantined.** It is a low-quality wet lay-up laminate and does
    not compare like-for-like with the other datasets:
    - stitched UD carbon fabric, wet lay-up, room-temperature cure under a
      vacuum bag;
    - Vf 0.46 and 4.2% porosity, with stitching micro-wrinkles in every
      ply;
    - the pristine coupons bent 15% in test, over ASTM D6641's 10% limit,
      and fail at 0.44% strain, against 0.60–0.77% on the other UD carbon
      sets (H, J, K);
    - the wrinkles are inserted 90° strips up to 37% of the thickness.
  - **What quarantine means.** The ledger's `quarantine` entry keeps the
    dataset and its pinned baselines (still a regression guard). It is
    reported on its own: left out of the parity headline count, pooled
    statistics, and the evidence behind the model-choice guidance. An
    analysis that states `manufacturing_process="wet_layup"` now carries
    an out-of-scope warning citing this dataset (see "Manufacturing-process
    scope" below). A search for more wet lay-up data found none (issue
    #445; see "Decision: wet lay-up, infusion and RTM stay out of
    scope").
  - **Material and test.** Wet-laid YC300 carbon / LY5052 epoxy, `[0]8`,
    2.8 mm, Vf 0.46, 4.2% porosity, ASTM D6641; 78 specimens. New card
    `YC300_LY5052` with the paper's measured E1 98 GPa, Xc 432.7 MPa,
    G12 3.94 GPa, S12 40.8 MPa and shear yield strain 1.08% (γ_Y); the
    other entries are typical values, marked as approximate.
  - **Wrinkles.** A 90° laminate strip (1–3 plies, 2 or 4 mm wide) was
    inserted at three positions: under the first (tool-side) ply (WR),
    between the middle plies (WM) and under the last ply (WL). That gives
    18 configurations at 7.7°–30.2° (Table 1).
  - **Recipe.**
    - WM: `graded` (embedded, flat surfaces).
    - WR: `uniform` (every ply lifted).
    - WL: `uniform` on the analytical path, which reads only the profile.
      Its `fe_recipe` is `tool_flat`, with the flat face at the bottom and
      a 7-ply ramp. Issue #461 rejected this reasoning for Shi's
      one-sided troughs, and it only half holds here: the WL knockdowns
      are the same on `tool_flat`, but the eccentricity is measured on the
      recipe's geometry, and `uniform` makes four WL cases
      bending-dominated whole-thickness waves where `tool_flat` flags
      one. Not revisited, since the dataset is quarantined.
    - Wavelength = 2πA/tan θ, so the recipe reproduces the measured angle
      (as for Dataset I).
    - The 90° strip and its resin pocket are not modelled.
  - **Data provenance.** Strengths and amplitudes appear only in figures,
    so they were read from the article's **vector** graphics, giving exact
    plotted coordinates rather than readings by eye.
    - The Fig. 7 pristine bar reproduces the text's 432.7 MPa.
    - Every wrinkled knockdown agrees with Fig. 8b within 0.22 points.
    - Every Fig. 8b angle agrees with Table 1 within 0.11°.
    - Fig. 8a (amplitudes) has four colour errors in its 2 mm series. Each
      point is attached to its configuration by its knockdown value, which
      Figs. 8a and 8b share exactly.
  - **Measured strength KD:** 0.27–0.79.
  - **Analytical (kink-band):** conservative on all 18 cases, mean
    −31.7%. WM (`graded`) −7% to −34%. WL and WR (`uniform`) −23% to
    −48%, with the UD budget S12/Xc = 0.094 from the card's measured
    S12 and Xc (issue #451; −68% to −79% with the layup model's 0.032).
  - **First-ply FE** (nx = 48) depends on position:
    - WM: −22% to +11% (+22% to +100% with the version 1.5 criterion).
    - WL: −27% to −5%.
    - WR: −48% to −20%.
  - **Load-path eccentricity (#439).** All six WR cases and four WL
    cases (WL-2-2, WL-2-3, WL-4-2, WL-4-3) sit at e/t ≥ 0.10. On these
    UD cases the kink-band stays conservative, unlike on the
    multidirectional cases. They are whole-thickness waves (`uniform`
    recipe), so the eccentric-column bending bound of issue #452 is
    applied (0.25 to 0.57), but the kink-band (0.06 to 0.18) is lower on
    every one, so no pin moved.
  - **Caveats:**
    - Low-quality laminate: wet layup, 46% Vf, porosity, and micro-wrinkles
      from the glass stitching yarn.
    - The wrinkle is an inserted 90° strip with a resin pocket.
    - Scatter is up to ±38 MPa.
- **Dataset M — Elhajjar & Shams (2016)**, *Composites Science and
  Technology* 122:140, DOI 10.1016/j.compscitech.2015.11.026, with the
  control strengths of El-Hajjar & Petersen (2011), *Composite
  Structures* 93:2400. The first tension set with a **measured damage
  onset and ultimate for every wrinkled coupon** (issue #436). The same
  specimens are in Shams (2016), PhD thesis, UW-Milwaukee (Tables
  5.1–5.2).
  - **Material and test.** Toray T700GC-12K-31E / #2510 prepreg,
    press-claved; 16 plies, about 2.4 mm. Nine multidirectional
    `[0/45/90/-45/0/45/-45/0]s` and four UD `[0]16` coupons, ASTM D3039,
    the wrinkled ones untabbed. New card `T700GC_2510_AGATE` from the
    AGATE allowables (Tomblin et al. 2002) as both papers tabulate them;
    the generic `T700_2510` card, which Datasets A/B use, is unchanged.
  - **Wrinkles.** Close-tolerance steel rods under a Teflon sheet, removed
    after cure. The fibre waviness is sharpest in the plies next to the
    rod and gets gentler through the thickness. The rod-side face is
    flat, with resin filling where the rod sat. The rod locally thickens
    the laminate, so the opposite face carries a gentle bump that slopes
    down on each side of the wrinkle centreline (the author, October
    2026; until then this record said both faces were flat). The DIC
    filmed the bumped back face on seven coupons and the flat,
    resin-pocket front face on six (MD-3, MD-4, MD-7, MD-9, UD-10,
    UD-13), as the 2016 paper's per-specimen notes record; each case
    note in the ledger names its face. Heights A = 0.3–0.8 mm
    (multidirectional, four sizes) and 0.28–0.35 mm (UD, two sizes),
    lengths L = 1.3–4.6 mm.
  - **Recipe.**
    - Peak angle: measured for specimens 1–5 (30° and 23°, Fig. 2) and
      matched. For the rest, wavelength = 2L (Dataset H's convention),
      which gives 22–36°, in line with the 34° slope of El-Hajjar &
      Petersen's Gaussian fit for the same rod method.
    - Analytical: `graded` at the mid interfaces. Its waviness decays
      through the thickness, as the coupons' does, although theirs is
      sharpest at the rod face rather than mid-thickness. Analytical
      `tool_flat` is not the better choice: on the analytical path it
      puts every ply at the peak angle (it equals `uniform` there),
      which these coupons do not have, and it is 32% to 78% conservative
      on them, against −33% to +11% for `graded`.
    - FE (issue #469; each case's `fe_recipe` in the ledger):
      `tool_flat` with the bottom face, the rod side, pinned flat and its
      surface resin pocket; the shortest ramp that keeps the squeezed
      elements within the package's inversion bound (4 plies for
      A = 0.8 mm, 2 for 0.3–0.6 mm and 0.35 mm, 1 for 0.28 mm); and a
      core that decays from full height at the end of the ramp to a
      quarter of it at the far face (`tool_flat_free_face_fraction =
      0.25`). The waviness is then sharpest next to the flat, rod-side
      face and leaves a gentle bump on the other, as on the coupons.
      - The far-face bump was not measured. The 0.25 was chosen from the
        geometry before any case was scored: it gives a far-face slope of
        5–9° against 20–33° next to the rod. 0 and 0.5 bracket it
        (sensitivity below).
      - With only the bottom pinned, the ramp squeezes the elements over
        the trough lobe (0.29–0.47 of the wrinkle height for these
        profiles), not the crest, so the bound is set by the trough depth.
        Before #469 the package applied the crest bound to every side,
        which would have forced ramps of 3–7 plies.
      - Until #469 the FE recipe was `tool_flat` with a ramp over 15 of the
        16 plies from the bottom. That put the waviness at zero next to
        the flat face and at full height at the other: the reverse of the
        coupons. It gave first-ply onset errors of −21.7% to +154.0%
        (median +28.6%, unsafe on 9 of 12) and retention errors of −27%
        to −58%. Eleven candidate recipes were scored, including ones built
        from the existing options only; the recipe above was chosen by a
        rule written down before scoring (the most faithful geometry
        whose 13 meshes are all valid), not by its score.
  - **Baselines.** Control ultimates 765 MPa (multidirectional) and
    1785 MPa (UD): the values the 2016 paper normalised by. Its ratio
    column (limit point / control ultimate, two decimals) bounds them to
    763–768 and 1783–1786 MPa. El-Hajjar & Petersen (2011) plot the
    multidirectional controls at 731–765 MPa with CoV < 1%.
  - **Onset.** The DIC limit point is the first jump in the surface's
    out-of-plane displacement; microscopy ties it to interlaminar damage,
    with no load drop. No pristine onset is reported, so the onset
    knockdown is the limit point over the pristine ultimate (the paper's
    own normalisation), and first-ply FE is compared in absolute stress:
    the wrinkled coupon's nominal stress at first ply failure. Specimen
    12 was preloaded to 600 MPa before its DIC test and is left out of
    the onset score.
  - **Analytical (two-mechanism) against the ultimate (after issues
    #454 and #567):** multidirectional signed mean −10.4%, −31.4% to
    +10.9%, unsafe on 2 of 9, 6 of 9 within 20%; UD −15.1%, −32.7% to
    +3.1%, unsafe on 2 of 4, 2 of 4 within 20%. After #454 alone:
    multidirectional −4.9%, −21.9% to +14.2%, unsafe on 3 of 9; UD
    −2.8%, −22.7% to +17.6%, unsafe on 2 of 4.
    These wrinkles are steep (22–36°), steeper than any other tension
    dataset here.
  - **Re-pin for issue #454 (all 13 cases drift; nothing else in the
    ledger moves).**

    | Cases | Pinned before | Pinned after | Error before → after |
    |---|---|---|---|
    | M-MD-1, -2 (30°) | 0.7021 | 0.6185 | +24.0 / +29.6% → +9.2 / +14.2% |
    | M-MD-3 to -5 (23°) | 0.7908 | 0.6559 | +1.4 / +14.4 / +20.0% → −15.9 / −5.2 / −0.4% |
    | M-MD-6, -7 (~36°) | 0.7082 | 0.5986 | +2.1 / −7.6% → −13.7 / −21.9% |
    | M-MD-8, -9 (~34°) | 0.7044 | 0.6033 | +0.7 / +20.5% → −13.7 / +3.2% |
    | M-UD-10, -11 (~27°) | 0.5388 | 0.4205 | −1.0 / −0.5% → −22.7 / −22.3% |
    | M-UD-12, -13 (~22°) | 0.5617 | 0.4747 | +37.4 / +39.2% → +16.1 / +17.6% |

    - *Why every value moved.* Before #454 each of the 13 was the
      compression (kink-band, graded profile-proportional) knockdown
      that floored the tension result. The two-mechanism value under
      it had collapsed: 0.32–0.44 multidirectional and 0.010–0.020 UD.
    - *Three causes of the collapse.*
      - The graded per-ply average charged every 0° ply the crest
        curvature, so a ply the grading leaves flat still carried
        `KD_oop` 0.04–0.24 (UD 0.010).
      - The interlaminar tractions had no bound, so delamination was
        treated as the end of the ply's load path. These coupons
        delaminated at 11–30% of the pristine ultimate and failed at
        40–78%.
      - On the `[0]16` block the thin-ply in-situ shear formula gave
        66.5 MPa, below the lamina's own 154.4 MPa.
    - *The fix* attenuates each ply's curvature with its angle, bounds
      each traction by its interface strength, bounds the in-situ shear
      by `S12`, and drops the floor. None of the four adds a fitted
      constant. They were diagnosed on these coupons, though, so the
      agreement above is in-sample.
    - *Contributions.* The per-ply curvature alone takes the
      multidirectional half to −7.1% without the floor. The traction
      bound takes it to −4.9%. The UD half needs all three: −65% with
      the curvature fix alone, −35% with the bound added.
    - *Elsewhere.* Elhajjar B (uniform, below the interface strength
      where `KD_oop` governs), Calvo I and the Mukhopadhyay onset are
      bit-for-bit unchanged. Mukhopadhyay tension rises from −19.9% to
      −12.2%: its outer plies were also charged the crest curvature, and
      the floor had held two of its three cases. Every compression case
      is bit-for-bit unchanged.
    - *Issue #451.* That issue changes the kink-band strain budget, but
      only on the non-graded UD path, so it never moved Dataset M's
      floor. Tension no longer reads the kink-band value at all, so no
      compression recalibration can move a tension result.
  - **Re-pin for issue #567 (all 13 cases drift, with Mukhopadhyay's
    three tension ultimates; nothing else in the ledger moves).**

    | Cases | Pinned before | Pinned after | Error before → after |
    |---|---|---|---|
    | M-MD-1, -2 (30°) | 0.6185 | 0.6008 | +9.2 / +14.2% → +6.1 / +10.9% |
    | M-MD-3 to -5 (23°) | 0.6559 | 0.6431 | −15.9 / −5.2 / −0.4% → −17.6 / −7.0 / −2.4% |
    | M-MD-6, -7 (~36°) | 0.5986 | 0.5254 | −13.7 / −21.9% → −24.2 / −31.4% |
    | M-MD-8, -9 (~34°) | 0.6033 | 0.5487 | −13.7 / +3.2% → −21.5 / −6.2% |
    | M-UD-10, -11 (~27°) | 0.4205 | 0.3660 | −22.7 / −22.3% → −32.7 / −32.4% |
    | M-UD-12, -13 (~22°) | 0.4747 | 0.4162 | +16.1 / +17.6% → +1.8 / +3.1% |

    - *Why every value moved.* Both layups have 0° plies at the
      surfaces. The `graded` tension taper was zero at the centres of
      the outer plies, so those plies were scored as flat
      (`KD_0` = 1). The taper now reaches zero at the laminate
      surfaces and an outer ply keeps 1/16 of the angle and amplitude.
    - *What the surface plies do with it.* The out-of-plane mechanism
      governs them. On M-MD-6, -7 and all four UD coupons 1/16 of the
      amplitude already exceeds the interface strength
      (σ₃₃ / Yt = 1.5, 6.4 and 3.2), so the surface ply goes straight
      to the bounded value 0.707; on M-MD-8, -9 it reaches 0.786
      (σ₃₃ / Yt = 0.79), and on M-MD-1 to -5, with wavelengths near
      9 mm, 0.944 to 0.970. The surface plies carry 56% to 95% of each
      move; the rest is the inner plies, whose taper factor rises by
      0.004 to 0.05. `docs/theory.md`, section 3, has the table.
    - *Issue #454 is not undone.* Its four corrections are unchanged
      and no ply falls below the bounded value through the
      out-of-plane term. But the agreement they produced on these
      coupons was in-sample, and this change was not fitted to them.
      Every prediction is lower: the unsafe errors shrink (worst
      +17.6% → +10.9%) and the conservative ones grow. Two more
      coupons are more than 20% conservative (M-MD-6 and M-MD-8; five
      of the 13 in all) and M-MD-7 goes from −21.9% to −31.4%. The
      mean absolute error rises from 10.8% to 14.1% on the
      multidirectional half and falls from 19.7% to 17.5% on the UD
      half.
    - *Elsewhere.* Mukhopadhyay's three tension ultimates move by
      0.2% to 0.7% (−12.2% to −12.7% mean). Elhajjar B (`uniform`),
      Calvo I (multi-wrinkle, scored at the peak angle) and every
      compression case are bit-for-bit unchanged. The tension
      multidirectional margin goes from 0.896 to 0.908.
  - **First-ply FE against the onset:** unsafe on 10 of 12 scored
    coupons, from −31.7% to +223.9%, median +42.5% (mean +52.1%). With the
    version 1.5 criterion it was also unsafe on 10 of 12, from −10.2% to
    +155.7%.
    - +140% and +224% on the 30° multidirectional pair (A = 0.8 mm), +5%
      to +63% on the other multidirectional coupons, and +71% on the
      larger UD wrinkle; −29% and −32% on the smaller UD one.
    - Version 1.6.0 read −45% to +74%, unsafe on
      3. That was an artefact: elements of the 90° plies with a share of
      pocket resin (7% to 18% in the two geometries examined) were given
      the strength of an unconstrained ply and failed at half the load of
      their resin-free neighbours. The in-situ strength now fades with the
      resin share.
    - The limit point marks interlaminar damage, which an intralaminar
      first-ply criterion does not represent.
  - **First-ply FE retention against the ultimate:** conservative on all
    13 (−41% to −75%), as on Dataset I.
  - **Sensitivity** (measured with the version 1.5 criterion and mesh).
    - The unmeasured far-face bump: with none (`f = 0`) every coupon is
      unsafe (mean +71.9%, worst +202%); with half the wrinkle height
      (`f = 0.5`) 10 of 12 are (mean +27.6%, −21.9% to +121%). Every
      recipe tried, including those built from the existing options
      only, had a worst case of at least +98%, so the conclusion does not
      depend on the bump: first-ply FE does not predict this interlaminar
      onset.
    - Mesh (M-MD-1, M-MD-6, M-UD-13): nx = 96 instead of 48 lowers the
      onset by 2.4–3.1% (M-MD-1 becomes +149%); ny = 8 instead of 4 by
      0–3.9%. Refining through the thickness is not a convergence check
      for this geometry: the decay is set per ply, so two elements per
      ply squeeze each ply's step into one thinner element, and the
      inversion bound then rejects M-MD-1's recipe.
    - M-UD-13 is +108% to +202% under every recipe tried, which points to
      its estimated 22° angle, the weakest input, rather than to the
      geometry.
  - **Caveats:**
    - Peak angles are estimated for 8 of the 13 coupons, including both
      UD groups. The larger UD wrinkles knock down more (0.40 against
      0.54) at a lower estimated angle (22° against 27°), so that
      estimate is the weakest input. The estimates are permanent: the
      dataset's author confirmed (October 2026) that the specimens and
      their records for specimens 6–13 no longer exist.
    - No independent tension dataset with steep wrinkles and a measured
      onset is known, so the tension corrections of issue #454, worked
      out on these coupons, stay in-sample and the guidance keeps
      **Low** confidence above 20°.
    - The analytical onset estimate (`analytical_onset_knockdown`) is
      above the measured onset on all nine multidirectional coupons
      (+8% to +244%) and 94–98% below it on the UD ones (0.0043–0.0087
      against 0.13–0.24). Until the interlaminar shear term was dropped
      from the tension model these were +1% to +244% and 95–99%
      (0.0024–0.0066); eight of the thirteen estimates moved, the ones
      with the shortest wavelengths. The UD collapse comes from its notional
      interface flaw, which spans the whole block of adjacent 0° plies:
      2.43 mm, the full 16-ply thickness, against 0.30 mm on the
      multidirectional coupons. It is flagged as unvalidated in the
      results JSON and the critical-value search (issue #463,
      `tests/test_onset_caveat.py`).
    - The cohesive-zone onset of issue #453 is the closest comparison:
      conservative on average (−22%) but up to +62% unsafe on the
      deepest wrinkle (−23% and +52% on the inverted pre-#469
      geometry). Developing it into an onset model needs an
      independent onset dataset (issue #465).

### Stiffness / modulus validation

Everything above scores **strength** knockdown. WrinkleFE also predicts a
**stiffness** (axial Young's-modulus) knockdown, exercised by
`validation/validate_modulus.py` against the UD datasets E, F and G:

- **FE** — the linear static solve's `modulus_retention` (mean
  fibre-direction stress / applied strain, wrinkled vs pristine).
- **Analytical (driver-local)** — `validate_modulus.py`'s own
  `analytical_modulus_kd()`: a closed-form CLT series-average of the
  off-axis lamina modulus over the wrinkle profile, the same
  off-axis-compliance integration as Hsiao & Daniel (1996), at zero FE
  cost.

**Read the "analytical" column carefully: it is the driver's own
function, not the package's.** `validate_modulus.py` never calls
`AnalysisResults.analytical_modulus_knockdown`; it computes its own
estimate. The two are *not* interchangeable — on Dataset F they differ
by up to 12 percentage points per case, and the shipped predictor scores
roughly twice as poorly:

| Dataset F predictor | mean abs error |
|---|---|
| `validate_modulus.py :: analytical_modulus_kd()` (the table below) | 3.9 % |
| shipped `analytical_modulus_knockdown` (#324, pinned in the ledger) | 7.5 % |

A user calling `WrinkleAnalysis` gets the second one. This section
previously described the table's analytical column as being the shipped
`analytical_modulus_knockdown`, which flattered the package by about a
factor of two; corrected 2026-09-29.

| Dataset | Material | analytical MAE (driver-local) | FE MAE |
|---|---|---|---|
| F — Li (2025) | S-glass/epoxy | 3.9 % | 7.1 % |
| G — Hsiao & Daniel (1996) | carbon/epoxy | 1.2 % | 5.7 % |
| E — Li (2024), indicative | S-glass/epoxy | 7.7 % | 10.4 % |

The FE column read 6.9 %, 5.1 % and 10.3 % until December 2026: the
table and `fig_modulus_validation.png` had not been regenerated since
August, while the README already quoted 7.2 % and 5.7 %. The mesh
correction of version 1.6 moved Dataset F from 7.2 % to 7.1 %, and the
full crest amplitude in laminates with an odd number of plies (issue #594)
Dataset E from 10.5 % to 10.4 %.
`tests/test_validation/test_modulus_figure.py` now keeps this table and
the README equal to what the driver produces.

Both predictors confirm the datasets' headline: stiffness is far more
wrinkle-tolerant than strength — modulus knockdown stays 0.81–0.98 for
the Li S-glass cases and drops only to ≈0.51–0.57 for the carbon
uniform-waviness case at θ = 15° (whose *strength* would fall far
further). The analytical CLT tracks the angle, amplitude/penetration and
through-thickness-position axes; the homogenised-continuum FE is flatter
on the amplitude/position axes, consistent with the strength findings.
The modulus validation is **UD-only**. Datasets I and J, added later,
also report measured moduli (J on both its UD and quasi-isotropic
coupons); the ledger stores them as `measured_kd_modulus`, but
`validate_modulus.py` does not score them.

`validation/plot_modulus_validation.py` renders the consolidated
predicted-vs-experimental view (`validation/fig_modulus_validation.png`):
modulus knockdown vs misalignment angle, and a parity plot, for all three
datasets — the stiffness counterpart of `plot_all_validation.py`.

### UD predictor: the two-parameter (θ, D/T, z) penetration gate

The adopted predictor for the UD single-wrinkle datasets (E, F) is the
penetration gate, `wrinklefe.core.penetration_gate`
(`AnalysisConfig.penetration_gate`), documented in the
[wrinkle-modelling findings](../wrinkle_modeling_findings.md) (items D.3 /
D.5). It exists because angle-only Budiansky–Fleck knockdown is
**scale-invariant**: at a *fixed* peak misalignment angle, the Li grids
show knockdown still varying strongly with through-thickness penetration
(Li 2025 S-M-2/4/5: identical θ ≈ 20°, KD 0.63 → 1.00 as `D/T` falls).
The gate adds that second axis, and a third for wrinkle position:

```
KD = 1 − (1 − KD_angle(θ))·S(D/T)·P(z)
KD_angle(θ) = 1 / (1 + θ_rad / γ_Y)        # Budiansky–Fleck angle floor
S(D/T)      = min(1, (D/T / dt0)^p)         # penetration gate
P(z)        = (2·min(z, 1−z))^position_q    # through-thickness position
```

Two calibrated presets ship, one per material realization:
`GATE_LI2024_MOULDED` (Dataset E, moulded) and `GATE_LI2025_VACBAG`
(Dataset F, vacuum-bag; carries the position exponent for the
near-surface S-A-2 case). The gate is UD-scoped, has zero FE cost, and is
the package's best UD knockdown predictor on the material and process it
was fitted to; it does not transfer blind (see "Gate transfer to new
materials").

### UD kink-band strain budget (issue #451)

**Change.** The kink-band's strain budget `gamma_Y_eff` came from the
layup confinement model alone: 0.032 for pure UD, down to a 0.016 floor
for blocked near-UD layups, whatever the material. That model was
calibrated on multidirectional laminates, and on the peak-angle path it
left UD carbon 58–78% conservative. Now a **UD-dominated** laminate on
the peak-angle path takes the budget from its material card:

```
g = S12 / Xc,   KD_BF = g / (g + theta_eff)   (default c_AF = 0)
```

This is Budiansky–Fleck with an intrinsic misalignment φ0. Kinking at
`σc = τY / (γY + φ0 + θ)` must give the pristine `Xc` at `θ = 0`, so
`γY + φ0 = τY / Xc ≈ S12 / Xc`, the same anchoring LaRC05 uses for its
intrinsic misalignment. The peak-angle path is every morphology except
`graded`, plus multi-wrinkle configs. Code: `_is_ud_dominated`,
`_ud_kink_strain_budget` and `WrinkleAnalysis._compute_analytical` in
`src/wrinklefe/analysis/`; tests in `tests/test_ud_kink_budget.py`.

**UD-dominated means at least 75% 0° plies** (±5°, 0° ≡ 180°).
- Every multidirectional validation layup has at most 40% (A/B and
  M-MD 37.5%, C and J-QI 25%, D and H-MD 40%, I 36%).
- Pilato's near-UD laminate (K) has 89% (16 of 18 sub-plies). Its two
  90° sub-plies had put it on the 0.016 floor through the block penalty.
- Any cut in (0.40, 0.89] gives the same results. At 0.75 most 0° plies
  sit next to another 0° ply, where the confinement model's
  off-axis-neighbour argument no longer applies.
- *Since issue #569 there is no cut.* The switch at 75% tripled the
  retention between 14 and 15 of 20 plies at 0° (0.121 to 0.361), and
  the block penalty, skipped for pure UD only, cut `[0_7/90]` to 0.444
  where `[0]_8` kept 0.562 on the `graded` path. The budget is now
  blended linearly from 40% to 87.5% 0° plies (`_ud_blend_weight`): into
  g on the peak-angle path, and with the block penalty fading out on the
  `graded` path. Both ends lie in the same gap, so the weight is exactly
  0 or 1 on every validation layup and no result on this page moves.
  The gap is also why the two ends are not fitted, and why nothing here
  tests a laminate between them.

**Choosing the form.** Each variant was prototyped (by monkeypatching)
on every ledger dataset and on A–E before committing. Signed mean error,
unsafe count and worst case:

| Variant | J Thor UD | K Pilato | L [Q] | H Shi UD | M UD tension | G graded | E / F (BF column) |
|---|---|---|---|---|---|---|---|
| Layup model (before) | −57.9%, 0 | −77.5%, 0 | −55.8%, 0 | +12.6%, 2, +25.9% | +18.8%, 2, +39.2% | −22.3% | −37.4% / −58.2% † |
| **g on the peak-angle path (adopted)** | **−16.6%, 0** | **−20.3%, 0** | **−31.7%, 0** | unchanged | unchanged | unchanged | unchanged |
| g on every path, `graded` too | −16.6%, 0 | −20.3%, 0 | −18.3%, 5, +44.6% | +34.8%, 3, +52.7% | +52.1%, 4, +77.6% | −13.1% | −12.3% / −38.6% † |
| g / (g + θ_max) at the peak angle everywhere | −16.6%, 0 | −20.3%, 0 | −36.9%, 0 | −66.1%, 0 | −56.4%, 0 | −61.0% | −63.0% / −77.1% † |

† E's three figures in the last column are against its knockdowns over
830 MPa, the basis in use when the variants were tried. On the source
papers' 1216 MPa (December 2026) the adopted variant's E figure is
−8.2%; the two rejected variants were not re-run.

- **The bias is on the peak-angle path only.** The `graded` profile
  average is not biased conservative on UD carbon: its ten measured
  cases (G, H-UD, L-WM) average −10.5%. Its 0.032 was calibrated together
  with the averaging. *(Since issue #461 H-UD is scored as `tool_flat`,
  on the peak-angle path. The seven `graded` UD carbon cases left, G and
  the quarantined L-WM, average −20.4%, all conservative.)*
- **g on the `graded` path too fails the acceptance bar:**
  - H-UD-10 goes from +0.2% to +17.6% unsafe;
  - L-WM-2-3 goes from −6.9% to +44.6%;
  - Dataset M's UD tension floor went from −1.0% / −0.5% to +27% / +28%
    (issue #454 has since removed that floor, so tension no longer reads
    the budget at all).
- **Peak-angle-only everywhere over-corrects the other way** on the
  graded data (Shi −66%, M UD −56%).
- **The Argon–Fleck quadratic stays.** g replaces `gamma_Y_eff` inside
  the existing law, so the default `c_AF = 0` is exactly `g / (g + θ)`,
  and a user-set `kink_band_quadratic_coeff` still applies (the API is
  unchanged). The data do not support a non-zero default: `c_AF` = 0.1 /
  0.25 / 0.5 takes Thor UD to −29.5 / −42.1 / −55.0% and Pilato to
  −24.1 / −29.2 / −36.2%, all further on the conservative side.
- `AnalysisResults.gamma_Y_eff` reports the budget the path used.

**Re-pinned baselines: 20 ledger cases, all from this change.** Every
moved case is UD-dominated and on the peak-angle path.

| Cases | Budget before → after | Signed mean error before → after | Unsafe | Range after |
|---|---|---|---|---|
| J-UD-1, J-UD-2 (Thor, IM7/8552) | 0.032 → 0.0769 | −57.9% → −16.6% | 0 → 0 | −23.2% … −10.0% |
| K-6 … K-10 (Pilato) | 0.016 (floor) → 0.1021 | −77.5% → −20.3% | 0 → 0 | −22.9% … −16.7% |
| L-WL-*, L-WR-* (Krishnappa, 12 of 18, quarantined) | 0.032 → 0.0944 | −73.6% → −37.5% (dataset −55.8% → −31.7%) | 0 → 0 | −48.0% … −23.4% |
| HD-uniform (Hsiao & Daniel; no measured strength) | 0.032 → 0.0433 | KD 0.109 → 0.142 | — | — |

**Unchanged, bit for bit.** The analytical knockdown and `gamma_Y_eff`
are the same floats as before, checked under both loadings, for:
- A, B, C (compression, tension, onset), D;
- E and F (the kink-band column and the gate);
- G graded, H-UD, H-MD, I, J-QI;
- the six L-WM cases;
- M-MD and M-UD.

**Shi (Dataset H) does not get worse.** It is UD-dominated, but its
recipe is `graded`, so it keeps +0.2 / +11.8 / +25.9%. The alternative
of g on every path would have taken it to +17.6 / +34.1 / +52.7%. On the
peak-angle path (a `uniform` analytical recipe) it is strongly
conservative either way: −80% to −87% before, −59% to −71% now. Its
remaining unsafe miss is the one-sided-trough regime (issue #439), which
the two-sided-wave bending bound of issue #452 does not cover.
*Update (issue #461): Shi's recipe is now the one-sided `tool_flat`
trough the specimens have, which is on the peak-angle path, so it takes
g: −58.9 / −68.4 / −71.0%, the "now" figures above (see Dataset H).*

**Tension.** *Superseded by issue #454, which removed the compression
floor: tension no longer reads the kink-band budget, and Dataset M's
numbers are in its re-pin table (Dataset M above). As written for issue
#451:* tension took the larger of its two-mechanism value and the
compression knockdown.
- Dataset M's four UD coupons all sit on that floor, but their recipe is
  `graded`, so they are unchanged: +18.8%, 2 of 4 unsafe, worst +39.2%.
- On the peak-angle path the floor now uses g for a UD-dominated
  laminate, so UD tension rises there with compression. No tension
  dataset takes that path. As a sensitivity, M UD run as `uniform` moves
  from −88% … −81% to −66% … −46%, still conservative.
- Every multidirectional tension set (B, C, I, M-MD) is unchanged.
- The tension recalibration in issue #454 should re-check this floor
  for UD-dominated peak-angle cases.

**Penetration gate.** The gate path returns before the kink-band block,
and its fitted `gamma_Y` is separate, so it is untouched: no gate pin
moves, and `validation/gate_transfer_study.py` is unchanged.
Re-fitting the gate's `gamma_Y` to one test at a time gave 0.057–0.088
on Thor (card S12/Xc 0.077) and 0.064–0.087 on Pilato (0.102), the same
order as the card values. *(With the moulded preset as refitted in
December 2026: 0.040–0.064 on Thor and 0.060–0.089 on Pilato.)*

**Downstream numbers** (at the time; issues #452, #454 and #461 moved
them again, and the chart was then split: see "Consolidated parity
chart").
- Analytical cases within ±20%: 55 → 58 of 77.
- Parity chart: 70 → 73 of 105.
- Bending-mode study (issue #439), from `bending_mode_cases.csv` with
  the new J-UD and K values: deployed MAE 20.9% → 13.5%, regime-selector
  MAE 16.8% → 10.4%. The unsafe counts are unchanged.
- Wet lay-up caveat (Dataset L): "about 56%" → "about 32%" conservative.

### Gate transfer to new materials (issue #435)

**The presets do not transfer blind. Whether one wrinkled test
calibrates them is unresolved.** `validation/gate_transfer_study.py`
scores both presets on the UD carbon datasets neither was fitted to:
Shi (H), Thor (J) and Pilato (K), 10 cases, plus the quarantined
Krishnappa & Gururaja set (L, 18 cases), reported on its own.

| Preset | Blind, as shipped | `gamma_Y` re-fitted to one case of a material, predicting its other cases |
|---|---|---|
| Moulded (dt0 = 0.307, p = 0.237) | unsafe on 0 of 10; conservative on 9, by up to 82%: Shi −44% to −82%, Thor −23% and +0.3%, Pilato −9% to −17% (L: 0 of 18, −11% to −73%) | Pilato MAE 5%, −9% to +10% (5 cases); Shi MAE 13%, −26% to +14% (3 cases); Thor −23% / +13% (2 cases). *L (quarantined): 306 predictions, MAE 17%, −63% to +78%, 71 more than 15% unsafe* |
| Vacuum-bag (dt0 = 0.122, p = 4.31) | unsafe on 10 of 10, worst +179% (L: 18 of 18) | 6 of 10 anchors cannot be reached; on L, MAE 29% |

The moulded row is for the preset as refitted in December 2026, when
Dataset E's knockdowns were put on the source papers' pristine strength
of 1216 MPa (see Dataset E above). The preset fitted to the ÷830 values
(dt0 = 0.094, p = 0.59) was unsafe on 7 of the 10, by up to +97% (L: 14
of 18, up to +45%), and with one test re-fitted it gave Shi MAE 2%,
Pilato 4% and Thor −29% / +15%. The vacuum-bag preset and its row are
unchanged.

- **Blind, the two presets miss in opposite directions.** On the same
  10 carbon cases the vacuum-bag preset is above the measurement on
  every one and the moulded preset on none. Neither result is a reason
  to use a preset on a material it was not fitted to. The moulded
  preset's 44–82% under-prediction on Shi is no better than the
  kink-band's there (−59% to −71%). Which side of the carbon data it
  lands on follows from the pristine strength taken for Dataset E: fitted
  to the ÷830 values it was unsafe on 7 of the 10.

Every case serves as the anchor in turn.
- **Where one test worked.** On Pilato the re-fitted `gamma_Y` was
  stable (0.060–0.089) and predicted the other cases within 10% (MAE
  5%).
- **Where it was mixed.** Shi's re-fitted value spans 0.238–0.380 and
  its other cases were missed by −26% to +14% (MAE 13%). Thor's two
  cases missed by −23% and +13%. No prediction on the three sets was
  more than 15% unsafe.
- **Where it failed.** On the quarantined Dataset L the re-fitted value
  spans 0.059–0.302 within one material, more than fivefold. The gate
  takes only the angle and the amplitude-to-thickness ratio, so it
  cannot see the wrinkle's through-thickness position or extent, which
  dominate L. Even within one position (section 3 of the study) the
  error is 11–24% MAE, against 5% on Pilato. L's low quality
  may explain part of this, so it does not settle the question.
- **The vacuum-bag shape is too steep to transfer at all.** Its
  penetration term is about zero at Pilato's amplitude-to-thickness
  ratio (≈ 0.04), although those wrinkles span the whole thickness:
  amplitude ratio and penetration depth are different quantities.
- **Conclusion:** the gate is scoped to the material, process and
  wrinkle family it was fitted to. Using it elsewhere needs tests of the
  target material. Whether one test is enough needs a good-quality
  dataset that varies wrinkle position (issue #445, item 5).

`tests/test_validation/test_gate_transfer_study.py` pins these claims.

### Manufacturing-process scope (issue #445)

`AnalysisConfig.manufacturing_process` warns when a laminate's route is
outside the validated scope. The scope is the set of routes a
non-quarantined validation dataset documents, taken from
`wrinklefe.core.process.VALIDATION_EVIDENCE`; the ledger's `process`
entries must agree with it (`tests/test_process.py`).

| Dataset | Route | Where it is stated |
|---|---|---|
| A/B Elhajjar (2025) | prepreg, autoclave or hot press | the author (2026): T700/2510, high consolidation and fibre volume fraction |
| E Li (2024) | prepreg, press / closed mould | moulded at 2.9 MPa |
| M Elhajjar & Shams (2016) | prepreg, press ("press-claved") | El-Hajjar & Petersen (2011), Sec. 3.1 |
| F Li (2025) | prepreg, vacuum-bag oven cure | same prepreg, ~1 bar vacuum bag |
| D Wang et al. (2021) | prepreg, autoclave | "cured together in an autoclave" |
| J Thor (2021) | prepreg, autoclave | "fabricated in an autoclave" |
| L Krishnappa & Gururaja (2024) | wet lay-up (quarantined) | room-temperature cure under a vacuum bag |
| C, G, H, I, K | not recorded | prepreg systems (C, G, I) or not stated; they add nothing to the scope |

So the scope is the three prepreg routes: autoclave (A/B, D, J), press
(A/B, E, M) and vacuum bag (F). RTM, infusion, wet lay-up and "other"
get the warning. Recording the route of C, G, H, I and K would sharpen
it.

**Laminate quality.** Each ledger dataset also carries a `quality` entry:
fibre volume fraction, porosity, test standard, whether the pristine
baseline met it, and the pristine failure strain where both strength and
modulus were measured. A field is `null` when the source does not report
it, so the gaps are recorded as well. Few sources report quality:

| Dataset | Vf | Porosity | Test standard | Baseline valid | Pristine failure strain |
|---|---|---|---|---|---|
| F Li (2025) | — | — | — | — | 0.66% (measured Xc and E1) |
| H Shi (2025) | 0.52 (nominal model input) | — | ASTM D6641 | — | — |
| D Wang et al. (2021) | 0.566 | — | ASTM D6641 | — | — |
| I Calvo (2023) | — | — | ASTM D3039 | — | — |
| K Pilato (2022) | — | — | ASTM D3410 | — | — |
| L Krishnappa & Gururaja (2024) | 0.46 | 4.2% | ASTM D6641 | **no** (15% bending, limit 10%) | 0.44% |
| M Elhajjar & Shams (2016) | — | — | ASTM D3039 (wrinkled coupons untabbed) | — | — |
| A/B, C, G, J | — | — | — | — | — |

Only the quarantined dataset reports porosity or a failed validity check.
The others are not known to be better, only less documented: quarantine
rests on what a source reports, so a dataset that reports nothing about
its quality cannot be quarantined on quality grounds.
Penetration-gate presets also record their fit (the `AC318_S6C10` cards,
press or vacuum-bag cure) and warn when used outside it.

#### Decision: wet lay-up, infusion and RTM stay out of scope

A literature search (October 2026) for wrinkle strength data on
non-prepreg laminates found too little to validate any of them:

| Process | Usable datasets found | Leads that are not yet usable |
|---|---|---|
| Infusion / VARTM | 1, tension only: Nelson, Riddle & Cairns (2017), *Wind Energ. Sci.* 2:641, CC BY (MSU; E-glass/epoxy, 2 usable severities, in-standard D3039 baseline). Its compression data are not usable (the authors report bending and buckling) | Chen et al. (2012), DOE report DE-EE0001374 (UMass Lowell/TPI, compression; coupon data in an appendix that is not online); Barros et al. (2010), SAMPE (unverified, paywalled) |
| Wet / hand lay-up | none besides the quarantined Dataset L | — |
| RTM | none with more than one severity (Khan, Potter & Wisnom 2006, FPCM8: a single fold) | — |

So these processes stay outside the validated scope, and an analysis that
states one carries the out-of-scope warning. **A process enters the scope
when at least two wrinkle datasets from at least two labs, each with a
stated route and an in-standard pristine baseline, are in the ledger**
(issue #445). Adding Nelson (2017) as a flagged out-of-scope tension case
would be a first step for infusion.

### E vs F: two material realizations, no shared normalization

E and F are the **same prepreg system** (AC318 epoxy resin on S6C10-800
glass fibre; Li, X. et al. 2027, Sect. 2.1) cured
two different ways: E **moulded** at 2.9 MPa, F **vacuum-bag** at ~1 bar.
F's pristine strength was measured on the tested laminate: Xc =
335.5 MPa. E's was not: its knockdowns are over the prepreg supplier's
1216 MPa on 2 mm coupons (see Dataset E above), 3.6 times F's value.
How much of that factor is consolidation and how much is the thin
supplier coupon is not known, because no pristine moulded laminate was
tested. Every E wrinkled strength (420 to 753 MPa) exceeds F's pristine,
so the two **cannot share an absolute KD
normalization**: pooling them is meaningless. This is why there are two
material cards (`AC318_S6C10` vs `AC318_S6C10_vacbag`) and two gate
presets, and why the cross-dataset comparison below uses a parity plot
of `(KD_exp, KD_pred)` pairs rather than an absolute-strength axis. The
moulded card's own Xc is 830 MPa, a third value, which the December 2026
change to E's knockdowns left alone.

### Head-to-head model matrix (issue #433)

`validation/strength_error_summary.py` section 4 scores every applicable
model on every strength dataset on the same cases, and writes the
per-case values with wrinkle angle to
`validation/head_to_head_cases.csv`. New series beyond the parity chart:
- FE LaRC05 first-ply retention on A–E. The FE gets the analytical
  recipe's own inputs; E uses Dataset F's ledger recipe with the
  moulded card.
- The kink-band model on E and F.
- The shipped gate presets, unchanged, on Shi UD carbon, as a blind
  transfer probe.

Headline: on multidirectional compression the analytical model is
conservative below 10° peak angle (12 cases, 4 labs), where the FE is
closer on average (+4% against −9%) but unsafe on 8 of 12, by up to 25%. Above 10° the analytical model is unsafe at high
amplitude-to-thickness (Thor +15% with the bending bound below, +52%
without it; Shi up to +115% while its troughs were scored as `graded`,
+5% on `tool_flat` since issue #461). The FE is
within 16% there on 12 of 13 cases, and +54% unsafe on Wang's deeper
concave pair. Datasets J and K add the UD-carbon blind gate test: on the
10 UD carbon cases the vacuum-bag preset is unsafe on all and the moulded
preset on none (conservative by up to 82%). On Dataset E, with its
knockdowns over the supplier's 1216 MPa, the kink-band is −8.2% on
average (−17.5% to +7.1%, 9 of 9 within 20%) and the first-ply FE −1.6%
(−28.6% to +11.7%, above the measurement on 5 of 9); over 830 MPa they
read −37.4% and −32.8%. Dataset F, with its measured pristine, is
unchanged at −58.2% and −54.9%. In the high
amplitude-to-thickness regime (issue #439) whole-thickness waves now
carry an eccentric-column bending bound (issue #452): Thor's wave 1 goes
from +52.1% to +15.1% and Elhajjar's two most severe compression cases
from +18.5% / +29.6% to +13.1% / +10.4%. Shi's one-sided troughs are not
covered by the bound; on their corrected `tool_flat` recipe (issue #461)
the analytical model is −71% to +5% on them, and the 20% and 30%
troughs are flagged bending-dominated. The guidance
table, with confidence levels, is in `docs/interpreting_results.md`
("Head-to-head: which model, when"). The follow-up data requests,
issues #434 (severe multidirectional compression), #435 (UD carbon,
blind gate test) and #436 (tension onset plus ultimate), brought in
Dataset J, Datasets K and L, and Dataset M respectively.

### Size-aware FE study: embedded flat-surface wrinkles (issue #453)

`validation/size_aware_fe_study.py` scores two candidate FE strength
measures that respond to a wrinkle's size against the first-ply FE on
the datasets with embedded wrinkles
under flat surfaces, where the first-ply path was unsafe when the study
was made: C and D (multidirectional compression), E (UD
glass), L-WM (quarantined wet lay-up, the embedded wrinkle-middle
cases) and M (tension damage onset, in MPa). Same configs and FE meshes
as the head-to-head; results cached per case (`_parked/`, git-ignored)
and pinned as the `size_aware_fe` section of `ledger.json`
(`--ledger` prints it). `tests/test_validation/test_size_aware_fe.py`
keeps the caveat's numbers equal to the pins (fast) and re-solves one
CZM-onset case per dataset plus one progressive UD coupon (slow).

- **(a) progressive peak**: the ply-discount
  `ProgressiveDamageSolver` as `enable_progressive_damage` runs it
  (ramp to 1.8 × the fibre failure strain in the direction of loading:
  `Xc / E1` in compression and, since issue #531, `Xt / E1` in tension,
  which is Dataset M alone; 15 increments, residual 0.1, no crack
  band), over the same solver's flat coupon. The study sizes the ramp
  with the pipeline's own function
  (`wrinklefe.analysis._progressive_ramp_strain`).
- **(b) CZM delamination onset**: `czm_damage_history.initiation()`
  with cohesive layers at every interface, from one elastic increment
  (exact, increment-independent); over the pristine progressive peak,
  capped at 1. The bilinear law's own initiation condition is the
  threshold: no free parameter, `d` exactly zero below it. A later
  threshold (first fully separated point, `separation()`) was tried on
  L-WM-2-3, L-WM-4-3, E-3 and E-7: the Newton ramp stops converging
  one to three increments past initiation (max damage 0–0.36, nothing
  separated), so it is unreachable at these meshes and not scored.

| Dataset | n | First-ply FE | (a) progressive peak | (b) CZM onset |
|---|---|---|---|---|
| C | 3 | −3.9% mean, −2.8% worst, 0 unsafe | +28.1%, +32.6%, 3 | +39.4%, +49.3%, 3 |
| D | 4 | +20.9%, +54.4%, 3 | +35.8%, +73.9%, 4 | +70.3%, +138.7%, 4 |
| E | 9 | −1.6%, +11.7%, 5 | −6.7%, +10.3%, 2 | +47.2%, +72.7%, 9 |
| L-WM [Q] | 6 | −4.0%, +11.3%, 3 | −3.6%, +23.1%, 2 | +41.4%, +74.0%, 6 |
| M onset | 12 | +52.1%, +223.9%, 10 | +174.5%, +535.8%, 12 | −12.3%, +83.2%, 4 |

These are the figures since version 1.6 corrected the ply strengths, the
mesh and the stress area. The ones they replace, with the version 1.5
criterion: first-ply +37.2 / +50.5 / +33.8 / +61.1 / +47.2% mean, (a)
+38.8 / +57.9 / −12.9 / +42.0 / +129.0%, (b) +39.4 / +70.3 / +4.9 /
+53.6 / −21.8%. Dataset M's first two columns moved again when the
in-situ strength was made to fade with the share of pocket resin (version
1.6.0: −7.4% and +193.7% mean). The decision is unchanged.

Dataset E's row moved in December 2026 with its measurements, not its
predictions: the knockdowns are now strengths over the source papers'
1216 MPa (see Dataset E above). Over 830 MPa the row read −32.8%,
−23.9%, 0 / −36.3%, −24.8%, 0 / +0.5%, +17.7%, 6. Every FE value in the
row is the one pinned before. The decision is unchanged: (b) is now
unsafe on all nine E coupons, and (a), although inside the bar on E
(worst +10.3%), fails it on C, D, L-WM and M.

Findings:
- Neither measure meets the issue's bar (worst case ≤ +15% on every
  set). Decision: **scope exclusion**. `FE_STRENGTH_CAVEAT`,
  `docs/interpreting_results.md` and the README say that no FE strength
  path is offered for an embedded wrinkle under flat surfaces.
- Size tracking: none at a fixed angle. Spearman rank correlation of each
  prediction with size (D/T on E, amplitude elsewhere) against the
  measurement's: (a) E −0.24 (measured −0.98), C −1.00 (−1.00), D −0.89
  (−0.45), L-WM −0.94 (−0.71), M −0.21 (−0.77); (b) undefined on C and D
  (all 1.0), E −0.28, L-WM −0.94, M +0.58. On C, D and L-WM the angle
  grows with the amplitude, so those correlations do not separate the
  two. On E's six fixed-angle cases (15.8–16.7°, D/T 0.026–0.083;
  measured 0.517 → 0.357) no measure falls with depth: rho +0.03, +0.37
  and +0.09 for first-ply, (a) and (b), and each ends within 0.01 of
  where it starts. (a) stays between 0.368 and 0.381 across the six, so
  its error runs from −29% on the shallowest (E-3: 0.368 against 0.517)
  to +6% on E-5 (0.377 against 0.357): the small mean error on E is a
  flat prediction crossing a falling measurement, not agreement.
- Why (b) fails on multidirectional coupons: every onset lies above the
  pristine progressive peak (323 / 672 MPa), so every knockdown caps at
  1 and the measure predicts no knockdown at all.
  - A near-flat coupon (A = 1 µm) first initiates at a loaded end of the
    model, where the uniform end displacement meets the free edge: 459 MPa
    (C) and 1486 MPa (D). Away from the ends it holds out to 2572 and
    3501 MPa (issue #465). This record said "a free edge or the clamped
    ends" until the initiation point was located.
  - The wrinkled coupons initiate at 410–931 (C) and 755–1452 MPa (D) in
    the gauge section. C's two shallower wrinkles (A = 0.168 and
    0.372 mm) initiated at a loaded end, at 454 and 446 MPa, until (b)
    was confined to the gauge section; every other wrinkled case in C,
    D, E, L-WM and M initiates at the wrinkle.
  - Since issue #465, (b) and the near-flat diagnostic are the
    gauge-section onset (`CzmDamageHistory.gauge_initiation`). That
    re-pinned five values in the ledger: C's two shallow wrinkles (454 →
    931 and 446 → 484 MPa) and the near-flat C, D and M coupons (459 →
    2572, 1486 → 3501 and 313 → 1009 MPa). No knockdown, score or
    conclusion moved: on C and D every value was and is above the
    pristine peak, and every M value was already at the wrinkle.
  - On the UD sets the flat coupon never initiates (236 GPa on E, 88 GPa
    on L-WM). On M (one-sided `tool_flat` dip) it initiates at 1009 MPa
    in the gauge section (313 MPa at a loaded end), above every wrinkled
    value (122–182, all at the wrinkle), so the wrinkle governs: (b) is
    the first measure conservative on average against the DIC limit
    point (−22%), but +62% on the deepest 30° dip (M-MD-1, 133 vs
    82 MPa).
- Dataset M's (a) is not a peak load on 9 of its 12 rows (4 of its 6
  geometries; `progressive_reached_peak` in the ledger). In tension
  the wrinkled coupons were still taking load at the end of the ramp,
  so the value scored is the stress there.
  - Issue #531 sized the tension ramp from `Xt / E1`. For
    T700GC/2510 that moved its end from 2.08% to 3.13% strain, and the
    six values from 267.7, 325.1, 306.7, 257.0, 646.3 and 710.3 MPa to
    339.9, 430.0, 310.8, 306.3, 829.6 and 935.5.
  - The row moved from +84.0% mean, +226.8% worst to +129.0%, +315.0%,
    and its rank correlation with size from −0.44 to −0.21. All 12 were
    unsafe before and are now.
  - At 2.08% the load was still rising on 4 of the 6 geometries. The old
    ramp passed `Xt / E1` (1.74%) for this material, so the pristine
    baseline is not what moved here; a longer ramp found a higher end
    stress, not a peak.
  - A failed element keeps 10% of its stiffness
    (`progressive_residual_factor`), so the stress it carries grows
    with strain. Under plain ply discount these coupons have no
    ultimate load in tension to compare with anything (issue #533).
- Dataset M's row is on the rod-wrinkle FE geometry of issue #469 (a
  flat rod face, waviness decaying to a gentle far-face bump). On the
  earlier recipe, which had the waviness the wrong way round, it was
  first-ply +41.0% (worst +154.0%, 9 unsafe), (a) +79.1% (+201.6%, 12)
  and (b) −23.3% (+52.2%, 2): the faithful geometry moved every measure
  slightly toward unsafe and changed no conclusion. Those (a) figures,
  and the +84.0% it became, are with the 2.08% ramp.
- The stresses in the bullets above and below that are not in the table
  (onsets of single coupons, the ramp and mesh checks) were measured
  before version 1.6 and have not been repeated. The mesh correction moved
  the wrinkled onsets by up to 17%; the ledger has the current ones.
- Mesh: (b) is the gauge-section onset (more than one laminate
  thickness from both loaded ends; issue #465), and it converges:
  - M-MD-6, the shortest wrinkle (λ = 2.6 mm): 127, 124 and 123 MPa at
    `nx` = 48, 96 and 192; M-MD-1 133 and 130 MPa at 48 and 96.
  - C (A = 0.492 mm): 411, 402 and 400 MPa at `nx` = 48, 96 and 144.
  - D and L-WM move by at most 4% when `nx` or `nz_per_ply` is doubled.
  - Counting the end zones as well, the first point fell with
    refinement (M-MD-6 to 58 MPa, C to 323 MPa at `nx = 144`): the
    loaded-end artefact taking over. An earlier version of this record,
    and of issue #465, read that as (b) not being mesh-objective.
  - A length-averaged criterion was tried and rejected (issue #465):
    - The method: average the initiation index along each interface over
      the cohesive-zone length `E3·GIc/σmax²` (0.76 mm on M, 0.40 mm on
      C; no fitted constant), then take the maximum.
    - It is mesh-objective (M-MD-6: 153, 154 and 151 MPa at `nx` = 48,
      96 and 192), but it changes little: on M it raises the onset by 2%
      to 21% (mean −16% against the DIC limit point, against −22% for the
      point onset), and M-MD-1 goes from +62% to +66% unsafe.
    - On Mukhopadhyay's tension onsets it moves the load by under 1% and
      still gives the two 15.9° coupons the same load (388 and 384 MPa)
      where the measured knockdown falls from 0.67 to 0.51.
    - An earlier version of this bullet reported +35% to +60% (M-MD-1
      +135%): that spike grouped interface points by a cohesive-element
      id that the CZM path renumbers across interfaces, so its
      "average" mixed interfaces.
  - E's head-to-head `nx = 16` is not converged for it (E-7:
    656/549/526/521/517 MPa at `nx` 16/32/48/64/96; E-3:
    591/484/478/475 at 16/48/64/96), so E is scored at `nx = 48`
    (`INIT_MESH_OVERRIDE`).
- Runtime (one core): (b) 2–25 s per case; (a) 20–40 s on the
  768-element UD coupons, 2.5–3.5 min on E (1,792 elements), 8–15 min
  on the 1,920–2,880-element multidirectional coupons. The progressive
  result reports `converged = False` on C, D, E, M, L-WM-2-3 and the C
  and D pristine coupons (the equilibrium loop hit its 10-iteration cap
  on post-peak increments); E, L-WM pristine and the other L-WM cases
  converged.
- What the study did not do: no recalibration of either measure (no
  crack band, no fitted `Gf`, the default ply-discount ramp), no
  resin pocket on the progressive runs, and no multidirectional
  pristine measurement to normalise by (both measures use the
  solver's own pristine peak, as `enable_progressive_damage` does).

### Consolidated parity chart

`validation/plot_all_validation.py` renders two predicted-vs-experimental
parity figures with a ±20 % corridor. The **headline**,
`validation/fig_all_validation_parity.png`, plots the analytical
prediction the package reports by default against each case's ultimate
strength, one point per single-wrinkle case (Datasets A–F plus H to M).
Each dataset is predicted by the model that physically applies to it:
multidirectional A–D via the analytical Budiansky–Fleck /
two-mechanism models run through `WrinkleAnalysis` (on the script's
own recipes, which the ledger has carried since issue #462 and
`tests/test_validation/test_ledger.py` keeps in step), UD E/F via the
penetration gate, and H to M via the ledger recipes. The **second
figure**, `validation/fig_fe_onset_parity.png`, holds the first-ply FE
LaRC05 retention of Datasets H to L, Dataset M's first-ply FE onset
against its measured damage onset, and Mukhopadhyay's analytical onset
estimate. They were on one chart until October 2026; they are split
because the FE strength is indicative rather than the default
prediction, and onset is a different measured quantity, so mixing them
counted some cases twice and two quantities as one.

Running the script prints both scorecards; headline entries are **E:
2.8 % MAE, 9/9**, **F: 5.0 % MAE, 6/6** and **I (analytical): 8.4 %,
1/1** (within ±20 %), and in the second figure **H-MD (FE): 10.4 % MAE,
3/3**, **J (FE): 8.9 % / 18.2 % MAE, 3/4** and **K (FE): 15.1 % MAE,
5/5**. Overall, **59 of the 74** headline cases sit inside the corridor
and none is more than 20 % unsafe; the 15 outside are all conservative
(61 and 13 before issue #567).
The second figure has **14 of 31** inside (19 with the version 1.5
criterion); its 8 points more than 20 %
unsafe are all Dataset M's first-ply FE onset estimates, and
the other 9 outside are conservative. On the combined
chart the count was 77 of 105 (70 before the UD strain budget of issue
#451, the bending bound of issue #452 and the tension corrections of
issue #454; 79 until issue #461 corrected Dataset H's analytical recipe
to its one-sided `tool_flat` trough). Neither count includes the
quarantined
Dataset L (hollow markers; issue #445). On its own, L lands 3 of 18
analytical and 10 of 18 FE points inside: the kink-band is conservative
on all 18 (mean −32%), and the FE on 15 (mean −19%, worst +11%). Dataset M lands 8 of 13 analytical points inside (the other
five conservative, −22% to −33%; 10 of 13 before issue #567, the other
three at −22% to −23%; 7 of 13 before issue #454, the rest
unsafe at +20% to +39%) and 2 of 12 FE onset points (3 of the other 10
unsafe).

## Interlaminar (CZM) validation evidence

The cohesive-zone model is validated separately from the wrinkle-knockdown
datasets above, against the pure mode-I and mode-II benchmarks of
NASA/TM-2020-220498 (IM7/8552): DCB, ENF and four-point bend. The
mixed-mode bending (MMB) tests were attempted and did not reproduce the
test; they are described under "Mixed-mode bending: attempted, not
matched" below and are not evidence. Every figure below is
**regenerated by the test named with it**, so the evidence and the
assertion guarding it cannot drift apart.

| Test | Mode | Test peak, N | FE peak, N | Error |
|---|---|---|---|---|
| DCB | I | 76 | 85 | +12% |
| ENF | II | 712 | 749 | +5% |
| 4PB | II | 1,645 | 1,552 | −6% |

These tests write to an untracked directory by default (issue #278); to
refresh the committed evidence deliberately, run

```
WRINKLEFE_FIGURE_DIR=figures pytest tests/integration -m integration
```

### DCB — mode I

Produced by `tests/integration/test_dcb_experimental_validation.py`.

![DCB — mode I — predicted vs experimental](../../figures/phase7_dcb_validation.png)

### ENF — mode II

Produced by `tests/integration/test_enf_experimental_validation.py`.

![ENF — mode II — predicted vs experimental](../../figures/phase7_enf_validation.png)

### 4PB — mode II

Produced by `tests/integration/test_4pb_experimental_validation.py`.

![4PB — mode II — predicted vs experimental](../../figures/phase7_4pb_validation.png)

### Mixed-mode bending: attempted, not matched

Three MMB tests (mode-II share 25, 50 and 75 %) were modelled
(`tests/integration/test_mmb_25_experimental_validation.py`, `_50_`,
`_75_`). They do not reproduce the NASA test, and they were taken out of
the evidence above in December 2026:

- **The loading is not the test's.** The ASTM D6671 lever fixture is not
  published in the TM (support span, lever length, hinge position), so
  the model drives the specimen with a hand-calibrated ratio of opening
  to midspan displacement chosen to hit the target crack-tip mode
  mixity, not with the lever.
- **The displacement is not the test's.** The TM's displacement axis is
  a laser reading near the lever pivot, roughly 4 to 5 times the
  specimen's midspan deflection, so the load-displacement curves cannot
  be compared; the FE looked about five times stiffer.
- **The peak loads are off.** Test against FE: 222 against 389 N at 25 %
  (+75%) and 1,224 against 603 N at 75 % (−51%).
- **The 50 % peak load is not reproducible.** Against 543 N in the test,
  the same code gives 530 N (−2%) on some processors and 404 N (−26%) on
  others. Their math libraries round differently, and near the first
  failure the Newton iteration settles on one of two paths. The −2% was
  quoted here as a match until 1.5.1.

What the tests do check is that the crack-tip mode mixity lands on its
target (0.25, 0.50, 0.72 against 0.75) and that damage propagates. They
stay in the suite as regression checks on the cohesive-zone solver, with
the 25 % and 75 % peak loads pinned at the values above, and no longer
draw comparison figures. The 50 % peak load is not checked. (Until 1.5.1 they were marked as expected
failures, so that nothing they did could fail.)

The synthesis figure below, produced by
`tests/integration/test_mmb_mixity_synthesis.py`, puts the six tests
side by side. Read its panel (a) as the Benzeggagh-Kenane toughness
envelope against the measured toughness at each mixity, which misses
the 75 % point by about half, and panel (d) as the mode-mixity check.
Its MMB peak loads in panels (b) and (c) carry the problems listed
above; the 50 % point is drawn at 530 N.

![Mixity synthesis — predicted vs experimental](../../figures/phase7_mmb_mixity_synthesis.png)

## Evaluated — not included

### Varkonyi, Belnoue, Kratz & Hallett (2020)

*Predicting consolidation-induced wrinkles and their effects on composites
structural performance.* Int. J. Material Forming 13:907–921.
DOI 10.1007/s12289-019-01514-2.

- **Evaluated**: 2026-05-17
- **Decision**: Not added to the knockdown validation database.
- **Rationale**:
  1. *Failure-mechanism mismatch* — strength is governed by skin–stringer
     interface delamination at a stepped ply run-out under tension-induced
     bending, not the fiber kink-band (compression) or fiber/matrix/OOP
     (tension) mechanisms WrinkleFE's analytical knockdown represents.
     Matrix cracking and fiber failure were explicitly not modelled.
  2. *Geometry mismatch* — the specimen is a stepped stringer-foot run-out
     (skin `[−45/0/45/90]₆S`, upper block `[−45/0/45/90]₃S`), not a flat
     coupon with a single embedded wrinkle representable by `AnalysisConfig`.
  3. *No strength allowables* — only elastic constants (Table 3) and
     cohesive/delamination properties (Table 4: σᴵ=60, σᴵᴵ=90 MPa,
     GᵢC=0.26, GᵢᵢC=1.002 N/mm) are reported; no Xt/Xc. Material is
     IM7/8552, already present in the library as `IM7_8552`.
  4. *Figure 3* is experimental Load–Strain curves for the α=90° co-cured
     and co-bonded tensile tests (delamination load-drop and progressive
     stiffness degradation) — not a digitisable (A, λ, KD) data point.
- **Usable cross-reference only**: Table 2 wrinkle geometry (co-cured 90°
  h≈0.42 mm, λ≈5.91 mm, θ₊≈12.7°; co-bonded 90° h≈0.46 mm, λ≈4.07 mm,
  θ₊≈20°) and an apparent joint knockdown 27.3–27.6 / 34 ≈ 0.80. These are
  delamination-controlled and must not enter the kink-band/tension MAE.
- **Follow-up**: the proper flat-coupon embedded-wrinkle data are this
  paper's refs [3]/[4] — Mukhopadhyay, Jones & Hallett (2015) — already an
  active dataset above.

### Sun, Zhou, Zheng & Wang (2025)

*Inversion analysis of constitutive relations of blade spar laminates with
wrinkle defects.* AIP Advances 15, 065118. DOI 10.1063/5.0276297.

- **Evaluated**: 2026-05-17
- **Decision**: Not added to the knockdown validation database.
- **Rationale**:
  1. *No measured strength or knockdown* — the paper is an inverse
     parameter-identification study (BRBP neural network + PSO) that
     back-fits elastic constants (E₁, E₂, G₁₂, ν₂₁) from tensile
     load–displacement curves. Outputs are load–displacement curves and
     inverted moduli focused on *initial-damage onset* (stress relaxation),
     not ultimate failure. No failure-stress vs A/λ data is reported.
  2. *No pristine baseline* — all four groups (A–D) are wrinkled, so no
     defect-free reference exists to normalise a knockdown against.
  3. *Strengths are reference values, not measurements* — Table III
     (XT=2100, XC=−1346, YT=44.46, SL=60.28 MPa, etc.) are taken from
     GB/T 3961-2005, the manufacturer, and wind-farm literature as FE
     inputs; explicitly not measured here, so they cannot anchor a
     "measured" material entry.
  4. Paper validates an ML inversion method (errors <5%, FE-vs-test <8%),
     not a wrinkle knockdown model.
- **Usable cross-reference only**: flat UD `[0]₆` glass/epoxy coupons
  (A12/HRC1, single-ply 0.734 mm, 150×25×5 mm, ASTM D3039) in tension with
  clean wrinkle geometry (A/λ = 0.01 / 0.1 / 0.18 / 0.25; amplitudes from
  0.1 / 1.1 / 1.8 / 2.5 mm copper-wire molds, λ ≈ 10 mm). Geometrically in
  our model's domain, but the strength response is absent. Digitising the
  Fig. 4 / Fig. 14 load–displacement curves against the near-flat Group A
  would yield only a figure-derived, non-pristine apparent KD biased to the
  initial-damage region — below the database data-quality bar.

### Short-beam shear: attempted with the FE, not matched

*Li et al. (2027), Acta Mech. Sin. 43, 760364, DOI
10.1007/s10409-026-60364-x.* Evaluated 2026-12-30; in no pooled count.
Regenerate with `python validation/short_beam_fe_study.py --meshes coarse
fine finer`.

A linear elastic three-point-bend model, read clear of the contacts, gives
97 % of the beam-theory shear stress in the flat specimen on every mesh.
Change of strength from the ply-frame shear index, with the graded resin
lens and half of the designed insert height as amplitude (LaRC05 in
brackets):

| Specimen | 96 × 20 | 192 × 40 | 288 × 60 | Measured |
|---|---|---|---|---|
| 4-3 | −2.2 % (+1.1) | −2.3 % (+0.7) | −2.3 % (+0.6) | −0.1 % |
| 4-4 | −3.5 % (−5.6) | −4.0 % (−2.5) | −3.3 % (−0.8) | −29.4 % |
| 4-5 | −4.5 % (−12.5) | −5.1 % (−8.3) | −5.3 % (−8.1) | −45.3 % |

The measured changes are against the source's borrowed pristine strengths
(see [Short-beam shear](../short_beam_shear.md)).

**Why it misses.** Probably because the model has no weak phase: the lens
resin has the plies' shear strength (60 MPa), and no insert surface can
separate. Lowering the lens strength until 4-4 matches is a fit, not a
prediction. It takes 6.8, 12.1 and 13.2 MPa on the three meshes, about a
fifth of the card, and gives −38 % for 4-5 on the finest. 4-3 does not test
it: its lens lies under the nose, where the shear passes through zero.

**The ENF test does not cover this.** It supports the growth of an existing
mode II crack, not a shear strength. In an earlier trial, not kept as a
script, a cohesive mid-plane reached 87 to 91 MPa with or without the
wrinkle: the `tau_max` entered (90 MPa).

**A supported capability would need** the measured insert geometry with its
own interface, that interface's strength and toughness, pristine specimens
from the same plate, and a solve past the peak load (arc-length).

## Evaluated — initially deferred, since included (issue #161 closed)

### Li, Li, Ge & Liang (2025)

*Experimental Investigation on the Effect of Multi-Wrinkle Fiber Defects
on the Compressive Testing of Unidirectional Composites.* Polymer
Composites 46(16):15176–15187. DOI 10.1002/pc.30121. **Distinct** from
Li et al. (2026), *Compos. A* 205:109719, listed above (different
journal, year, and specimens; same material system).

- **Evaluated**: 2026-05-18
- **Decision**: *Qualifies* methodologically (meets every inclusion
  criterion: material with Xc `AC318_S6C10`, UD `[0]₁₄` ply 0.44 mm,
  wrinkle geometry, compression, measured strength with a pristine
  baseline). **Inclusion deferred** pending a model capability tracked by
  [issue #161](https://github.com/elhajjar1/wrinkleFE/issues/161).
  > **Update**: the single-wrinkle cases (S-M-1…5 and the near-surface
  > S-A-2) are now an **included** dataset — Dataset F above — predicted by
  > the two-parameter (θ, D/T, z) penetration gate (`AC318_S6C10_vacbag`),
  > MAE 5.0 %, 6/6. The gate is a *separate fitted predictor*, not the
  > analytical/FE pipeline; the analysis below explains why that BF /
  > FE-strength pipeline could not capture the amplitude-at-constant-angle
  > effect.
  >
  > **Update (issue #161 closed)**: the gate path is now wired into the
  > reproducible harness — `scripts/validate.py` scores it per case
  > against `expected_gate_kd` baselines pinned in
  > `tests/test_validation/ledger.json` (the S-A-2 through-thickness
  > position rides the new per-case `z_frac` field through the gate's
  > `P(z)` factor), and the #161 acceptance criteria are permanent
  > regression tests in `tests/test_validation/test_ledger.py`: the
  > S-M-2/4/5 trio lands at **+2.2 % / −0.6 % / −0.3 %** (band ±15 %),
  > the amplitude and angle orderings are asserted monotonic, and all
  > six cases sit inside the ±20 % parity band. The gate is the issue's
  > candidate direction 3 (a zone-based knockdown layered on the BF
  > core). The multi-wrinkle D-/T- cases remain out of the ledger: the
  > gate is calibrated on single wrinkles. Since issue #342 a
  > multi-wrinkle config applies it per wrinkle (weakest link), but
  > that has not been scored against these cases.
- **Dataset** (pristine plate 335.52 MPa; A = peak-to-peak amplitude;
  θ_max = arctan(2π·(A/2)/λ)):

  | Case | A (mm) | λ (mm) | α_max | σ (MPa) | KD meas | KD analytical | FE max FI |
  |------|--------|--------|-------|---------|---------|---------------|-----------|
  | S-M-1 | 1.5 | 26.0 | 10° | 298.81 | 0.891 | 0.839 | 0.396 |
  | S-M-2 | 1.5 | 12.9 | 20° | 211.10 | 0.629 | 0.782 | 0.767 |
  | S-M-3 | 1.5 |  8.1 | 30° | 158.41 | 0.472 | 0.744 | 1.058 |
  | S-M-4 | 1.0 |  8.6 | 20° | 316.34 | 0.943 | 0.855 | 0.765 |
  | S-M-5 | 0.5 |  4.3 | 20° | 335.63 | 1.000 | 0.923 | 0.777 |
  | S-A-2 | 1.5 | 12.9 | 20° | 329.29 | 0.981 | 0.782 | 0.767 |

  (S-A-2 is S-M-2 geometry at a near-surface interface. The KD
  analytical and FE max FI columns are as evaluated on 2026-05-18; the
  analytical column came from a script that was never committed and
  cannot be reproduced, so the ledger's pinned values supersede it.)
- **Finding (model-wide structural limitation)**: the diagnostic trio
  S-M-2 / S-M-4 / S-M-5 has an *identical* peak angle (20°) with amplitude
  1.5 / 1.0 / 0.5 mm and a measured strength span of 0.63 → 1.00 (~60%).
  On a proper **strength** basis — LaRC05 max-FI scales ~linearly with
  load (k ≈ 0.82–0.91), load scaled to FI = 1, σ_f = E_eff·ε_f, referenced
  to the near-pristine wrinkle S-M-5 — the FE strength knockdown for the
  trio was, at the time, 1.000 / 1.000 / 1.000 (the FE did not reach
  first-ply failure for ≤20° wrinkles at all, regardless of amplitude,
  until the LaRC05 kinking fix below). The
  amplitude-at-constant-angle effect is captured by **neither** the
  analytical Budiansky–Fleck path **nor** the FE LaRC05 strength path —
  both reduce the wrinkle to its peak misalignment angle, and the FE
  strength response was in fact flatter than the analytical one (S-M-2 FE
  strength error ≈ 59%). (Underlying FE LaRC05 max-FI at ε = −0.01:
  0.767 / 0.765 / 0.777, ≤1.5% spread; modulus retention 0.945 for all
  three — both confirm the same flat behaviour.) In the *analytical*
  family the effect is now captured by the penetration gate (see the
  closure note above). On the *FE* side, the crack-band
  progressive-damage solver (`ProgressiveDamageSolver`,
  `crack_band=True`) does develop a genuine amplitude trend at constant
  angle — at Gf = 3.0, nx = 16 the trio predicted, before the
  fibre-angle sign fix below, 0.781 / 0.878 / 0.965 (measured 0.629 /
  0.943 / 1.000), MAE 11.5 %, monotonic in amplitude like the
  measurement (see `validation/validate_li_progressive.py`, whose runs
  are pinned in the ledger).

  **Caveat — not mesh-objective (re-measured 2026-09-29).** The crack
  band does *not* make the predicted strength mesh-independent here.
  Refining to a wavelength-proportional 12 elements per wavelength
  (nx = 36) at the same Gf = 3.0 gave 0.891 / 0.800 / 0.812 and more
  than doubled the error, MAE 11.5 % → 25.2 %. Worse, the **amplitude
  ordering inverted**: at nx = 36 the *largest* wrinkle (S-M-2, 1.5 mm)
  predicted the *highest* retained strength, so the one property the
  crack band is credited with above did not survive refinement. It
  still does not after the fibre-angle sign fix below: a re-run at
  nx = 36 (October 2026) gave S-M-2 0.882, S-M-4 0.889 and S-M-5 0.836,
  so the smallest wrinkle now predicts the lowest strength. Only S-M-2
  is pinned at that mesh, so the tests do not re-check the ordering. The Gf
  calibration is therefore only valid at the mesh density it was fitted
  at (nx = 16, nz_per_ply = 2) — do not "improve" the mesh without
  recalibrating.

  > The 2026-07-04 measurement of this caveat reported nx = 36
  > collapsing to 0.32–0.57 with errors −33 % to −62 % (MAE 46 %) and
  > attributed it to earlier FI-driven initiation on the steeper
  > resolved misalignment. That no longer reproduces: the magnitudes are
  > about half and the signs are mixed — on 2026-09-29 the refined mesh
  > over-predicted the most severe wrinkle (S-M-2 +42 %) and
  > under-predicted the milder two (S-M-4 −15 %, S-M-5 −19 %), rather than
  > being uniformly over-conservative. The
  > conclusion (mesh-locked calibration) is unchanged and, with the
  > ordering inversion, better supported. The nx = 16 figures also
  > drifted slightly over the same period (S-M-4 0.912 → 0.878) while
  > the MAE held near 11.5 %; nothing pinned them at the time, which is
  > why they are in the ledger now.

  Before the fibre-angle sign fix the direction was the same on both
  meshes: the crack band **over-predicted the most severe wrinkle**
  (S-M-2: +24 % at nx = 16, +42 % at nx = 36) and under-predicted the
  milder two (S-M-4 −7 % / −15 %, S-M-5 −3.5 % / −19 %). (Corrected
  2026-10-07: this note previously said every error was positive; the
  "+15 %" quoted for the refined mesh was S-M-4's −15 % with its sign
  dropped.) The FE LaRC05 path, after the LaRC05 kinking fix (a pristine
  ply now kinks at exactly Xc, so the FE is measured against a true
  pristine baseline instead of being normalised to S-M-5), over-predicted
  the two most severe wrinkles, S-M-2 +16 % and S-M-3 +32 %, and
  under-predicted the rest: S-M-1 −5 %, S-M-4 −22 %, S-M-5 −26 %,
  S-A-2 −26 %. Its four 20° cases all predicted about 0.73 whatever the
  amplitude: first-ply FE sees the wrinkle's angle, not its size.
  (Before the kinking fix it over-predicted all five non-reference
  cases, by up to +58 %.)

  **Figures from the fibre-angle sign fix (2026-10-07) to version 1.5.**
  The unsigned angle field had mirror-handed the material
  frame on the positive-slope flank of every wrinkle, inflating
  wrinkle-zone FI.
  - FE LaRC05: S-M-1 −2.9 %, S-M-2 +23.5 %, S-M-3 +39.9 %, S-M-4
    −16.3 %, S-M-5 −21.9 %, S-A-2 −20.8 %; the four 20° cases sit near
    0.78. (Since issue #503, which defined the retention from load
    factors; with the index ratio they were −4.9 %, +20.1 %, +38.7 %,
    −18.7 %, −24.1 % and −23.0 %, near 0.76.) The masking FI inflation was an artefact, so removing it makes
    the unsafe over-prediction larger; the caveat quotes "about 40%".
  - Progressive damage: the kinking fix had not moved these figures (on
    those meshes first failure is interlaminar shear, MaxStress τ13,
    index 0.989 at the pinned peak on S-M-2 nx = 16, which the corrected
    kinking index, 0.948 up from 0.257, does not overtake). The sign fix
    did, because it changes the stress field itself: re-pinned to S-M-2
    0.822 (+30.7 %), S-M-4 0.924 (−2.0 %), S-M-5 1.003 (+0.3 %) at
    nx = 16, and S-M-2 0.882 (+40.2 %) at nx = 36. The milder wrinkles
    now land within a few per cent, but Gf was calibrated against the
    pre-fix stress field, so that agreement is not yet earned; the
    severe-wrinkle over-prediction grows, as on the linear path.

  **Current figures, since version 1.6 (2026-12-22).** LaRC05 had given
  every ply the in-situ strengths of a thin ply held on both sides. A
  unidirectional laminate has no such constraint: its plies fail at the
  measured Yt and S12.
  - FE LaRC05: S-M-1 −51.6 %, S-M-2 −46.6 %, S-M-3 −35.9 %, S-M-4
    −63.4 %, S-M-5 −66.1 %, S-A-2 −65.8 %; the four 20° cases sit near
    0.34. Conservative on all six, and still blind to amplitude.
  - Progressive damage with the crack band, since its softening follows
    the documented law (after version 1.6; before, damage was driven by the
    stress of the softened element, and a bar in compression never failed).
    Knockdowns, and error against 0.629 / 0.943 / 1.000:

    | Gf (N/mm) | nx | S-M-2 | S-M-4 | S-M-5 | Mean abs. error |
    |---|---|---|---|---|---|
    | 3 | 16 | 0.588 (−6.5 %) | 0.598 (−36.6 %) | 0.667 (−33.3 %) | 25.5 % |
    | 3 | 36 | 0.576 (−8.4 %) | 0.619 (−34.4 %) | 0.700 (−30.0 %) | 24.3 % |
    | 10 | 16 | 0.667 (+6.0 %) | 0.709 (−24.8 %) | 0.758 (−24.2 %) | 18.3 % |
    | 10 | 36 | 0.688 (+9.4 %) | 0.728 (−22.8 %) | 0.791 (−20.9 %) | 17.7 % |
    | **20** | 16 | 0.715 (+13.7 %) | 0.749 (−20.6 %) | 0.801 (−19.9 %) | 18.1 % |
    | **20** | 36 | 0.741 (+17.8 %) | 0.782 (−17.1 %) | 0.838 (−16.2 %) | 17.0 % |
    | 30 | 16 | 0.735 (+16.9 %) | 0.769 (−18.5 %) | 0.844 (−15.6 %) | 17.0 % |
    | 30 | 36 | 0.772 (+22.7 %) | 0.813 (−13.8 %) | 0.862 (−13.8 %) | 16.8 % |
    | 100 | 16 | 0.845 (+34.3 %) | 0.880 (−6.7 %) | 0.905 (−9.5 %) | 16.8 % |
    | 100 | 36 | 0.857 (+36.2 %) | 0.881 (−6.6 %) | 0.893 (−10.7 %) | 17.8 % |

    The mesh changes a strength by at most 6 %, and the order of the
    wrinkles is right in every row, so the "not mesh-objective" caveat
    above was the implementation's, not the method's. Gf = 20 is pinned
    because its errors are the most even (within 21 % on both meshes); the
    data hardly constrain it, and it was fitted to the same three coupons.
    The model understates how much the size of a wrinkle matters.

  Treat FE
  strength numbers as indicative, not as allowables; the app and the NCR
  summary carry this warning (`wrinklefe.io.export.FE_STRENGTH_CAVEAT`),
  and `validation/strength_error_summary.py` regenerates every figure.
  The FE remains an open research direction, no longer tracked by a
  blocking issue. S-A-2's
  through-thickness position is no longer out of scope: the
  `wrinkle_z_position` parameter and the gate's `P(z)` factor reproduce
  it (pinned via `z_frac` in the ledger).
- **Related (resolved)**: the `graded` compression through-thickness
  decay had a separate real bug, tracked and closed by issue #254:
  `decay_floor` was inert in compression (honored in tension), and the
  decay scale was originally hard-wired to the amplitude A. An early
  "mirror the tension path" fix was **reverted** (commit `00584b4`)
  pending a reproducible harness. Both halves are now fixed: the decay
  scale became the explicit `through_thickness_decay_scale` parameter
  (auto default `max(λ/2, A)`), and `decay_floor` is applied with the
  same floor semantics on both loading paths
  (`Φ = floor + (1 − floor)·gaussian`), with defaults preserving prior
  results bit-for-bit — confirmed by zero drift across this dataset's
  pinned baselines in `tests/test_validation/ledger.json`. Neither
  change addresses the amplitude-at-constant-angle gap above, which
  was closed separately by the penetration-gate path (issue #161).

## Identified — pending evaluation

- _None currently._
