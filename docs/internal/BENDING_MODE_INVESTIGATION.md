# Bending-dominated failure at high amplitude-to-thickness (issue #439)

**Finding.** The angle-based kink-band model's worst unsafe misses are
not a kinking problem. They occur when the wrinkle moves the laminate's
**load path**, i.e. when the stiffness-weighted centroid of the section
at the wrinkle is offset from the far-field load line. Split by that
offset (the eccentricity e, over the far-field thickness t), the
deployed model is never more than 15% unsafe below e/t = 0.10 (39
cases). Above e/t = 0.15 it is unsafe on 7 of 8 cases (6 of 8 since
issue #461; see the update below). There, first-ply FE run on the
specimen's own geometry is never unsafe (−34% to −5%).

Regenerate everything here with `python validation/bending_mode_study.py`
(per-case table: `validation/bending_mode_cases.csv`).

The finding above and the sections below are as first recorded. The
updates that follow are not all in date order: **the one of 31 December
2026 holds the current numbers**, and the one of 30 December, which stands
last, was made before it. Neither half of the finding stands on the current
data: first-ply FE is no longer "never unsafe" above e/t = 0.15, and the
deployed model is more than 15% unsafe on 11 cases below e/t = 0.10.

**Update (issue #461).** The figures below scored Shi's knockdowns
(Dataset H) on an embedded `graded` recipe, which is not the specimens'
shape; their eccentricity was already measured on the one-sided
`tool_flat` trough. Since issue #461 the knockdowns are scored on
`tool_flat` too. Only Shi's six cases move, to −71% … +5%, and a re-run
gives, with the kink-band alone as in the tables below:

| e/t | Cases | Kink-band: unsafe (> +15%) | FE LaRC05: unsafe (> +15%) |
|---|---|---|---|
| < 0.05 | 31 | 6 (0) | 24 (17) |
| 0.05–0.10 | 8 | 0 (0) | 5 (2) |
| 0.10–0.15 | 3 | 1 (0) | 1 (1) |
| ≥ 0.15 | 8 | 6 (3) | 0 (0) |

- More than 15% unsafe: 3 of 50 with the kink-band alone (Elhajjar
  A = 0.61 and 0.73 mm, Thor's wave 1), all whole-thickness waves above
  e/t = 0.25. With the bending bound of issue #452, the model as
  deployed, it is 1 of 50 (Thor's wave 1, +15.1%; MAE 13.4%).
- None of Shi's troughs is more than 15% unsafe; the 30%
  multidirectional one is +5.0%, the 20% and 30% UD ones −68% and −71%.
- The regime selector below (deployed model under e/t = 0.10, FE
  above) no longer improves on the deployed model: it is also more than
  15% unsafe on one case (Elhajjar A = 0.24 mm, FE +20.2% at
  e/t = 0.102), its worst miss is +20% against +15%, and its MAE is
  12.3% against 13.4%. Above e/t = 0.15 FE is still never unsafe (−40%
  to −1%), while the deployed model is unsafe on 6 of 8, by up to +15%.
- With one case left more than 15% unsafe, the transition-metric
  splits the script prints have little to separate.

**Update (issue #503).** FE strength retention is now the ratio of the
two laminates' first-ply load factors, where it was the ratio of their
maximum failure indices at the applied strain. Every FE figure moves by
a few points:

- The FE column of the table above becomes 23 (17), 4 (2), 1 (1) and
  0 (0).
- The borderline Elhajjar case (A = 0.24 mm, e/t = 0.102) is FE +26.1%,
  so the regime selector's worst miss is +26% against the deployed
  model's +15%, and its MAE is 12.7% against 13.4%. The conclusion of
  the previous update stands: the selector no longer improves on the
  deployed model.
- Above e/t = 0.15 FE is still never unsafe: −34% to −5%.

The FE figures in the #461 update above and in the sections below were
measured with the earlier definition and are left as recorded.

**Update (31 December 2026: replaced data and one-sided shapes).** The
13 compression strengths of Elhajjar (Dataset A) this study used did not match
the figure they came from and are withdrawn, with every statement below that
rests on them. The 30 coupon strengths of that figure replace them, on a
shape for a wrinkle over a rod. Shi's troughs (H) and Wang's wrinkles (D) are
now surface dents and humps, Mukhopadhyay's sizes (C) are the measured ones,
and the bending bound is compared for a rod wrinkle, a dent and a hump as
well as for a wave through the whole thickness.
`validation/bending_mode_cases.csv` holds the new values (67 cases, with a
column for the kink band alone; 37 have an FE value):

| Model | Mean error | Mean abs. error | More than 15% unsafe | Worst |
|---|---|---|---|---|
| Kink band alone (the gate not used) | +12.0% | 29.7% | 23 of 67 | +119% |
| As deployed: bending bound, gate on Li's glass | +3.8% | 12.3% | 13 of 67 | +53% |
| First-ply FE | −12.8% | 21.0% | 3 of 37 | +54% |

- The question of the study, whether bending explains the worst misses, has
  a clearer answer on the new data: with the bound the number of misses above
  15% falls from 23 to 13 and the worst from +119% to +53%.
- It does so below e/t = 0.10 too: 26 of the 36 cases it sets are there. The
  threshold is a flag and not a switch.
- No single measure of the geometry separates the kink band's unsafe misses
  any more (14 to 16 of 67 misclassified by the best split of each), because
  the shallow rod-made wrinkles of one depth fail at two levels of strength.
- "It does not explain Shi's one-sided trough", below, no longer stands.
  The prototype failed on it because the section was measured on the
  `tool_flat` mesh, whose wrinkle is a crest and makes the section thicker.
  The specimens have a dent, which makes it thinner. With the section of a
  dent (the thickness less the depth, offset by half the depth) the bound
  gives −11%, −4% and −6% on the three multidirectional dents.

**Update (30 December 2026: the version 1.6 FE, and Dataset E's
baseline).** `validation/bending_mode_cases.csv` was regenerated; until
then it still held FE values from before the version 1.6 corrections.
Two things moved since the updates above. Every first-ply FE figure
changed with version 1.6 (the loaded-face area, the symmetric mesh, the
LaRC05 ply thickness and shear law). And Dataset E is now scored against
the pristine strength its source papers give, 1216 MPa in place of
830 MPa; its nine cases all sit at e/t = 0.

| e/t | Cases | Deployed model: unsafe (> +15%) | FE LaRC05: unsafe (> +15%) | FE range |
|---|---|---|---|---|
| < 0.05 | 31 | 6 (0) | 11 (2) | −66% … +54% |
| 0.05–0.10 | 8 | 0 (0) | 3 (0) | −40% … +6% |
| 0.10–0.15 | 3 | 1 (0) | 2 (0) | −41% … +5% |
| ≥ 0.15 | 8 | 6 (1) | 5 (2) | −39% … +16% |

"Unsafe" counts every case above the measurement.

- **FE is not "never unsafe" above e/t = 0.15 any more.** It runs from
  −39% to +16% there, is above the measurement on 5 of 8 and more than
  15% above on 2: Shi's 30% multidirectional trough (+15.2%) and Thor's
  wave 1 (+15.7%). The deployed model is above on 6 of 8 and more than
  15% above on 1 (Thor's wave 1, +15.1%).
- Over all 50 cases the deployed model has a mean absolute error of
  13.4%, 1 case more than 15% unsafe and a worst miss of +15.1%. First-ply
  FE has 16.5%, 4 cases and +54% (Wang's concave pair, +25% and +54%).
- The regime selector (deployed model under e/t = 0.10, FE above) has a
  mean absolute error of 11.5% but 2 cases more than 15% unsafe, worst
  +15.7%. It still does not improve on the deployed model's worst case.
- Recommendation 2 below, "prefer FE above the threshold", no longer
  follows. The guidance in `docs/interpreting_results.md` already says
  to take the lower of the analytical knockdown and FE there, with
  margin.
- Dataset E's measured knockdowns are now 0.345 to 0.619. The deployed
  model on it is the refitted moulded preset (−3.9% to +7.7%); first-ply
  FE runs from −29% to +12%.

`validation/bending_mode_cases.csv` carries the current values.

## Method

Every compression strength case in the validation set (50 cases,
Datasets A, C, D, E, F, H, J, K) was scored with the model a user would
deploy (kink-band, or the fitted gate on E/F) and with first-ply FE
LaRC05, as in the head-to-head (#433). For each case the FE mesh of its
recipe was generated, not solved, and measured:

- **e**: the largest offset, along the length, of the section's
  axial-stiffness-weighted centroid from its far-field value (each ply
  weighted by its CLT axial modulus);
- **t_c**: the section thickness at that point.

Shi (Dataset H) uses its FE recipe (one-sided `tool_flat` trough), which
is also its ledger recipe since issue #461; the others use their ledger
or head-to-head recipes.

Eccentricity separates geometries that amplitude alone does not:

| Profile | Examples | e |
|---|---|---|
| Whole-thickness wave (both surfaces wavy) | Thor (J), Pilato (K), Elhajjar under its `uniform` recipe (A) | ≈ A |
| One-sided surface trough, flat tool face | Shi (H) | ≈ half the trough depth |
| Embedded wrinkle, flat outer surfaces | Li (E, F), Mukhopadhyay (C), Wang (D) | ≈ 0 (UD) to a few % of t |

An embedded wrinkle misaligns fibres but leaves the load path where it
was; a wave that moves the surfaces bends the section.

## Transition metrics

Six of the 50 cases were more than 15% unsafe under the deployed model
(the kink-band alone, with Shi on `graded`): Elhajjar A = 0.61 and
0.73 mm, Shi UD t/T = 30%, Shi multidirectional t/T = 20% and 30%, and
Thor quasi-isotropic wave 1. The best single threshold on each metric:

| Metric | Best split | Misclassified (of 50) |
|---|---|---|
| Amplitude / thickness | ≥ 0.227 | 2 |
| Eccentricity / thickness | ≥ 0.117 | 3 |
| Peak angle | ≥ 33.1° | 4 |
| Amplitude / wavelength | ≥ 0.104 | 4 |

Peak angle, the variable the kink-band model uses, is the weakest
separator. Amplitude/thickness splits the six best, but it flags
Wang's wrinkles (A/t = 0.20), where the deployed model is fine and FE is
unsafe; eccentricity does not. The model-choice table therefore uses
eccentricity:

| e/t | Cases | Deployed: unsafe (> +15%) | FE LaRC05: unsafe (> +15%) | FE range |
|---|---|---|---|---|
| < 0.05 | 31 | 6 (0) | 24 (17) | −24% … +92% |
| 0.05–0.10 | 8 | 1 (0) | 5 (2) | −26% … +24% |
| 0.10–0.15 | 3 | 3 (1) | 1 (1) | −37% … +20% |
| ≥ 0.15 | 8 | **7 (5)** | **0 (0)** | −40% … −1% |

**Regime selector.** Using the deployed model below e/t = 0.10 and FE
above:
- cases more than 15% unsafe drop from 6 to 1, the borderline Elhajjar
  A = 0.24 mm at e/t = 0.102, with FE at +20%;
- the worst miss drops from +115% to +20%;
- the MAE drops from 13.5% to 10.4% (20.9% to 16.8% before the UD
  kink-band budget moved to the material card, issue #451, which cut
  the deployed model's error on J UD and K).

These figures treat "deployed" as the kink-band alone, before issue #452
shipped the bending bound. With the bound, the deployed model itself is
more than 15% unsafe on 4 of the 50 cases (MAE 12.3%): Thor's wave 1 at
+15.1% and Shi's three one-sided troughs (scored as `graded`; on
`tool_flat` since issue #461 it is 1 of 50, see the update above).

## Reported failure modes

| Dataset | What the paper reports | e/t of its unsafe cases |
|---|---|---|
| J Thor (2021) | wave 1 (A/t 0.23): bending from the wave geometry, delamination, then fibre breakage; wave 2: fibre kinking | 0.25 |
| H Shi (2025) | kinking, with buckling participation at t/T = 30% | 0.12–0.18 on the `graded` recipe; none on `tool_flat` since issue #461 (worst H-MD-30, +5% at 0.18) |
| A Elhajjar (2025) | early kink-band failure at the severe end (about 0.4 normalised strength) | 0.25–0.31 |
| C Mukhopadhyay (2015) | fibre compression below 8–9°, delamination above | 0.01 (deployed model conservative) |
| K Pilato (2022) | delamination in the paper's FE; delamination and fibre breakage post-test | 0.05 (deployed model conservative) |

A delamination-mode label alone does not predict an unsafe miss:
Mukhopadhyay's delamination cases (13–16°) are predicted conservatively.
What the unsafe cases share is the load-path offset.

## A closed-form bending knockdown: partial

Treating the wrinkled section as an eccentric column, the outer fibres
reach the pristine strength at

    KD_bend = (t_c / t_0) / (1 + 6 e / t_c)

and the prototype predicts min(deployed, KD_bend). Results (before
issue #452 shipped the bound, so "deployed" is the kink-band alone):

| Case | e/t | Measured | Deployed | Prototype |
|---|---|---|---|---|
| Thor quasi-isotropic, wave 1 | 0.25 | 0.347 | +52.1% | **+15.1%** |
| Elhajjar A = 0.73 mm | 0.31 | 0.320 | +29.6% | **+10.4%** |
| Elhajjar A = 0.61 mm | 0.25 | 0.350 | +18.5% | **+13.1%** |
| Shi multidirectional, t/T = 30% | 0.18 | 0.326 | +115.2% | +115.2% (KD_bend 0.72) |
| Shi multidirectional, t/T = 20% | 0.12 | 0.475 | +55.6% | +55.6% (KD_bend 0.76) |

It fixes the whole-thickness waves, where the eccentricity acts over the
whole coupon. It does not explain Shi's one-sided trough, where the
measured knockdown is far below what global eccentricity alone gives.
That points to a local effect, a thinned, curved ligament under the
trough, which the FE mesh captures and a beam formula does not. Over
all 50 cases the prototype cuts the >15% misses from 6 to 4.

## Recommendation

**Adopt, in stages:**

1. **Report the regime.** *Implemented:* every analysis now reports
   `load_path_eccentricity_ratio` (e/t) and flags `bending_dominated`
   for compression at e/t ≥ 0.10 (`wrinklefe.core.eccentricity`). The
   flag reaches the text summary, the results JSON (since schema 1.3),
   the NCR summary and the app. On its own it changes no number (stage 3
   below does). This study now uses the same measurement.
2. **Prefer FE above the threshold in the guidance** in
   `docs/interpreting_results.md`, for the specimen's own geometry.
   *Implemented* in its "Head-to-head: which model, when" table. Do
   not prefer it below the threshold, where FE is unsafe on 29 of 39
   cases.
3. **Ship KD_bend for whole-thickness waves only.** *Implemented
   (issue #452):* a compression analysis that is bending-dominated AND
   whose two outer surfaces both follow the load path
   (`whole_thickness_wave`: each moves, the same way, by at least half
   of e at the section of largest offset) predicts
   min(kink-band, KD_bend), and reports which governed
   (`governing_bound`, results JSON since schema 1.5). It moves exactly
   the three cases in the table above (Thor wave 1, Elhajjar A = 0.61
   and 0.73 mm) and nothing below e/t = 0.10. The one-sided trough is not
   covered: it keeps the warning and the advice to run FE. Tension is
   untouched.

**Needs data:**
- **Threshold.** The 0.10–0.15 transition holds 3 cases from 2 studies.
- **Regime size.** The ≥ 0.15 regime holds 8 cases from 3 studies.
- **Elhajjar profile.** Its `uniform` recipe assumes a whole-thickness
  wave; confirming the measured profile would settle where A sits.

## Caveats

- Eccentricity is only as good as the recipe's geometry.
  - **J and K** have measured whole-thickness waves.
  - **H** uses the one-sided `tool_flat` recipe (its knockdown recipe
    too since issue #461).
  - **A** assumes `uniform`.
  - **C and D** use the head-to-head recipes, which are not
    specimen-tuned.
- The deployed model on UD carbon (K, J UD) was badly conservative
  (−57% to −79%) for a different reason: the layup strain budget, which
  ignored the material. With the UD budget read from the card (S12/Xc,
  issue #451) it is −10% to −23%, still conservative, so no unsafe
  count above changes.
- Tension is excluded. The bending argument is about compression.
