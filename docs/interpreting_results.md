# Interpreting results

A WrinkleFE run reports several numbers that all look like "the
knockdown". They are not interchangeable: they come from different
models, answer different questions, and carry different caveats. This
page says what each one means, what it does **not** mean, and which one
governs when they disagree.

For the units and sign conventions behind every value below, see
[Units & conventions](units_conventions.md).

## The headline numbers

### `analytical_knockdown` — closed-form residual strength fraction

`AnalysisResults.analytical_knockdown` is the **combined analytical
strength knockdown**: the predicted failure stress of the wrinkled
laminate as a fraction of the pristine one, so `1.0` means no strength
loss. In compression it is the CLT-weighted Budiansky–Fleck kink-band
knockdown (with the layup-dependent confinement `gamma_Y_eff` and the
optional Argon–Fleck quadratic coefficient). A unidirectional or
near-unidirectional laminate (at least 87.5% 0° plies) modelled as a wave
(`uniform`, `tool_flat`, the dual wrinkles or a list) takes its strain
budget from the material card instead,
`gamma_Y_eff = S12 / Xc`, and between 40% and 87.5% the two are blended
(issues #451 and #569; see "UD laminates: which kink-band budget"
below). For a wrinkle that moves the load path (a whole-thickness wave, a
wrinkle over a rod, a surface dent or hump) it is the lower of that and
the eccentric-column bending bound (issues #452 and #565; see
"`governing_bound`" below). In tension it is the *ultimate* knockdown taken
as the minimum of the two-mechanism model.

`analytical_strength_MPa` is the knockdown times the material's `Xc`
(compression) or `Xt` (tension). Those are the strengths of a **0° ply**,
so the value is the laminate's failure stress for a unidirectional
laminate only; `analytical_strength_basis` says which it is. For any
other layup, multiply the laminate's own pristine strength (a test value
or an allowable) by the knockdown. The strength of a pristine
quasi-isotropic laminate is far below `Xc`.

**A layup without a 0° ply is outside the closed-form models** (a ±45 shear
web, for example). They weigh only what a wrinkle costs the 0° plies, so
such a layup reads 1.000 for any wrinkle, or the bending bound where one is
compared and is lower. Either way the misalignment of its
plies is left out, so the number is not a prediction:
`layup_out_of_scope` is set, `layup_scope_caveat` carries the warning, and
`analytical_strength_basis` is `"no 0-degree ply"` because the MPa value
then describes no ply of the laminate (issue #573). Run the finite elements,
or test the laminate.

It does **not** mean:

- a margin of safety — it is a ratio against the pristine laminate, not
  against a design allowable;
- the delamination-onset load in tension — that is
  `analytical_onset_knockdown`, which is always strictly below
  `analytical_knockdown` and is `None` for compression or when the
  material card lacks both `GIc` and `GIIc`. It is **unvalidated**
  (issue #463): against Dataset M's measured onset it was above the
  measurement on all nine multidirectional coupons, by up to about
  260%, and 94% to 98% below it on the UD ones. The structured results
  JSON (`wrinklefe.io.results`, or `--json-schema structured` on the
  CLI; currently schema 2.2) flags it
  (`analytical_onset_validated: false` and `analytical_onset_caveat`,
  since schema 1.7);
- a UD compression prediction that is scale-aware. The angle-based
  models are scale-invariant: at a fixed misalignment angle they cannot
  reproduce the dependence on through-thickness penetration. For
  unidirectional laminates set `AnalysisConfig.penetration_gate` (or
  `wrinklefe analyze --gate …`) so the knockdown comes from the
  (θ, D/T, z) penetration-gate model instead. (On a `uniform` wave in
  compression the bending bound still applies, and the lower of the two is
  reported.) The gate is **UD-scoped** —
  do not apply it to multidirectional or blocked laminates. It is also
  **material-scoped**: the shipped presets were fitted to one S-glass
  prepreg and do not transfer to new UD carbon. On the same 10 carbon
  cases the vacuum-bag preset is unsafe on all 10 (up to +179%) and the
  moulded preset on none: it is 9% to 82% conservative on nine and
  matches the tenth (−0.4%).
  Whether re-fitting its `gamma_Y` to one wrinkled test of a new
  material is enough is **unresolved**: it predicted one carbon set's
  other cases within 10%, missed two others by up to −26% and −24%, and
  failed on a quarantined wet lay-up set (up to +78%). See [Validation](validation.md)
  ("Gate transfer to new materials").

### UD laminates: which kink-band budget

Without a gate, the compression knockdown of a unidirectional or
near-unidirectional laminate (at least 87.5% 0° plies) depends on which
kink-band strain budget its morphology selects (issue #451):

| Morphology | Budget (`gamma_Y_eff`) | On validation data |
|---|---|---|
| `uniform`, `tool_flat`, the dual wrinkles, lists (peak-angle cross-section) | `S12 / Xc` from the material card | Thor and Pilato whole-thickness waves: −10% to −23%, never unsafe |
| `graded`, `rod`, `dent`, `hump` (averaged over the wrinkle profile) | the layup model's 0.032 for UD | Shi's 10% dent +1% (the bending bound sets the 20% and 30% ones, −7% and −23%); Krishnappa embedded −7% to −34% (quarantined) |

- **The card's `S12` and `Xc` set the UD answer** on the peak-angle
  path. Use measured values for the material: a card whose `Xc` is a
  vendor value well above the coupon's pristine strength gives too small
  a budget, which errs conservative.
- **Pick the morphology that matches the wrinkle** (see "Which shape"
  below). The averaged shapes use a different budget and a different angle
  measure (profile-averaged against peak), so on UD they can differ
  substantially from a wave.
- `AnalysisResults.gamma_Y_eff` reports the budget the run used.
  Multidirectional laminates (at most 40% 0° plies in the validation
  set) keep the layup confinement model on every path.
- **Between 40% and 87.5% 0° plies the budget is interpolated, and no
  test checks it** (issue #569). On the peak-angle path it passes
  linearly from the layup model to `S12 / Xc`; on the averaged path the
  layup model's block penalty fades out, up to 0.032. The two ends are
  set by the gap in the validation layups (none lies between 40% and
  88.9%), not fitted. The blend replaced two switches, at 75% 0° plies
  and at pure UD, where one ply changed the knockdown by 0.24 and 0.12.
  Treat a knockdown in this range as an interpolation between two
  validated ends, and check it against FE or test.

### `damage_index` — a reporting-only severity scalar

`AnalysisResults.damage_index` (the interlaminar damage index *D*, 0 =
pristine, 1 = full loss of load-carrying capacity) is computed from the
half height, the peak misalignment angle and the morphology factor; a
multi-wrinkle run takes the worst of its wrinkles. The half height is the
amplitude of a wave and half the amplitude of a `rod`, a `dent` and a
`hump`, so wrinkles of the same height and slope get the same index. It is
**for reporting only and is not used in the knockdown computation** — no
strength number is derived from it. It matters downstream because the
severity banding below reads it as a second, independent metric.

### `load_path_eccentricity_ratio` and `bending_dominated` — is the knockdown in its regime?

`AnalysisResults.load_path_eccentricity_ratio` is e/t: how far the wrinkle
moves the laminate's load path, as a fraction of the laminate thickness.
- **e** is how far the centroid of the load-carrying section at the
  wrinkle sits from the load line, which is that of the flat laminate. For
  a wrinkle over a rod, a dent and a hump it follows from the height
  ([theory](theory.md) §2.5). For the other shapes it is the largest offset
  of the axial-stiffness-weighted centroid, measured on the ply boundaries
  the FE mesh is built on, in about a millisecond and without a solve, so
  analytical-only runs report it too. It does not depend on where the model
  is cut.
- `load_path_eccentricity_mm` is the same offset in millimetres.
- For a `strip` both are `None`, and so is `whole_thickness_wave`: the
  offset is not computed. A strip has a tension knockdown only, which does
  not use it.

Typical values:

| Wrinkle | e |
|---|---|
| Whole-thickness wave (`uniform`) | its amplitude, half the height |
| Wrinkle over a rod, surface dent, surface hump (`rod`, `dent`, `hump`) | half its height |
| One-sided trough as `tool_flat` | about half the trough depth |
| Embedded wrinkle with flat outer surfaces (`graded`) | close to zero (exactly zero on UD) |

The offset is that of the modelled geometry, so a one-sided wrinkle shows
up only if it is modelled as one, not as `graded` (see "Which shape"
below).

`bending_dominated` is `True` for a **compression** analysis with
e/t ≥ 0.10. It is a flag for reporting: the bending bound below is compared
on either side of it. Of the 12 measured cases above it, the kink band
alone is more than 20% unsafe on 9, by up to +119%.

### `governing_bound` — the bending bound

A wrinkle that moves an outer surface, or leaves a resin pocket under the
plies, makes the section bend as well as kink. The section is treated as an
eccentric column (issue #452): the far-field load runs a distance e from the
centroid of the section at the wrinkle, whose thickness is t_c, so the
outer fibres reach the pristine strength at

```text
bending_knockdown = (t_c / t_0) / (1 + 6 e / t_c)
```

and `analytical_knockdown` is the lower of `kink_band_knockdown` (the
angle-based value, or the penetration gate's when one is configured) and
`bending_knockdown`. `governing_bound` says which one it was: `"kink_band"`
or `"bending"`. `bending_bound_applied` says whether the bound was compared
at all:

| Morphology | Bound compared? |
|---|---|
| `rod`, `dent`, `hump` | yes, with the section and offset of the shape |
| `uniform`, or any other geometry whose outer surfaces both follow the load path (`whole_thickness_wave`) | yes |
| `graded` (floor 0), `stack`, `convex`, `concave`: both surfaces flat | no, the load path stays |
| `tool_flat`: one surface pinned flat | no; model the wrinkle as `dent`, `hump` or `rod` |

`whole_thickness_wave` is `True` when, at the section where e is largest,
each outer surface has moved the same way by at least half of e. It is
measured on the generated ply boundaries, so it works for every meshed
morphology, decay setting and multi-wrinkle layout alike.

**On the measured cases** (52 in compression; errors against the measured
knockdown, positive is unsafe):

| Cases | Kink band alone | With the bound |
|---|---|---|
| All 52 | 22 more than 20% unsafe, worst +119% | 10 more than 20% unsafe, worst +53% |
| Wrinkles over a rod (Elhajjar, 30) | −5% to +104% | −13% to +53%, mean +13%, 21 within 20% |
| Surface dents (Shi and Wang, 8) | +1% to +119% | −23% to +9%, mean −4%, 7 within 20% |
| Surface humps (Wang, 2) | +11% to +12% | unchanged (kink band governs) |
| Whole-thickness waves (Thor and Pilato, 9) | −23% to +56% | −23% to +20% (the bound sets Thor's quasi-isotropic wave 1) |
| Embedded (Mukhopadhyay, 3) | −9% to +2% | not compared |

The bound sets 36 of the 52. Where it does and the result is flagged (10
cases) the prediction ran from −23% to +20%; where it does below the flag
(26 cases, 24 of them small wrinkles over a rod) from −13% to +53%, with 9
more than 20% unsafe. Eight of those nine are shallow wrinkles, 5% to 9% of
the thickness deep, that kept 0.50 to 0.62 of the pristine strength where
other coupons of the same depth kept 0.71 to 0.85. The source describes that
split, and no model that reads the geometry alone can follow it.

The bound is a screening bound, not a validated allowable: homogeneous-
section beam theory with no column-stability (P-delta) amplification. It is
compared at every eccentricity, so the knockdown is continuous in the
amplitude (issue #565). In tension `governing_bound`,
`kink_band_knockdown` and `bending_knockdown` are `None` and nothing
changes: an axial pull straightens the wrinkle rather than bending it
further. Tension analyses still report e/t and `whole_thickness_wave`.

The text summary (a `Governing bound:` line and the bending warning),
the results JSON (`analytical` block, since schema 1.5), the NCR summary and
the app carry the same information. The warning text differs by case
(`wrinklefe.core.eccentricity`): `BENDING_BOUND_CAVEAT` when the result is
flagged and the bound was compared, `BENDING_BOUND_BELOW_FLAG_CAVEAT` when
the bound set the result below the flag, and `BENDING_REGIME_CAVEAT` when a
flagged geometry gets no bound.

### Which shape: choose the morphology by what the outer surfaces do

The closed form knows the wrinkle only through its shape, its height and
its length, so the shape is as important an input as the size:

| Wrinkle | Outer surfaces | `morphology` | `amplitude` |
|---|---|---|---|
| A wave through the whole thickness | both wavy | `uniform` | half the trough-to-crest height |
| Embedded | both flat | `graded` (decay floor 0) | half the height |
| Made over a rod or a similar insert at the tool | flat, with a resin pocket under the plies | `rod` | the full height |
| A dent in one face | one pushed in, the other flat | `dent` | the full depth |
| A hump on one face | one pushed out, the other flat | `hump` | the full height |
| Over a strip or dropped plies inside the laminate, in tension | flat below, bulging above | `strip` | half the height |

For `rod`, `dent` and `hump` the `wavelength` is **twice** the length of the
bump, and `width` is not used. `wrinkled_face` says which face the wrinkle
is at (the other morphologies refuse `"bottom"`; the flat face of
`tool_flat` is `surface_pocket_side`). For `strip` give
`strip_plies_above`, the plies between the strip and that face, and
`decay_floor`, the bulge of the face over the height of the strip; run once
per strip and take the lowest result. A `strip` in compression is refused:
there is no rule and no test.

**Do not carry the sizes of a bump over to a wave.** The amplitude 0.6 mm
of a rod wrinkle is its full height; for `uniform` or `stack` the same
number describes a wrinkle 1.2 mm high. A comparison of morphologies
(`compare_morphologies`, `wrinklefe compare`, the app) therefore refuses a
configuration of one kind with morphologies of the other, and changing
`morphology` through `replace_config` or a command-line flag without giving
new sizes logs a warning.

**Do not model a one-sided wrinkle as `graded`** (issue #461). `graded`
with `decay_floor=0` keeps both outer surfaces flat, which is what an
embedded wrinkle is, so the section does not bend and nothing warns you.
Shi's six dents (Dataset H) show what the choice costs:

| Shi case (depth / thickness) | `graded` | `tool_flat` (flat bottom, 10-ply ramp) | `dent` (the ledger recipe) |
|---|---|---|---|
| H-UD-10 (0.10) | e/t 0.000, not flagged, +0.1% | e/t 0.050, not flagged, −58.9% | e/t 0.05, not flagged, **+1.3%** |
| H-UD-20 (0.20) | e/t 0.000, not flagged, +11.7% | e/t 0.100, flagged, −68.3% | e/t 0.10, flagged, **−7.4%** |
| H-UD-30 (0.30) | e/t 0.000, not flagged, +25.7% | e/t 0.150, flagged, −71.0% | e/t 0.15, flagged, **−23.4%** |
| H-MD-10 (0.10) | e/t 0.013, not flagged, +6.4% | e/t 0.056, not flagged, −40.4% | e/t 0.05, not flagged, **−11.1%** |
| H-MD-20 (0.20) | e/t 0.026, not flagged, +56.8% | e/t 0.113, flagged, −19.3% | e/t 0.10, flagged, **−3.7%** |
| H-MD-30 (0.30) | e/t 0.040, not flagged, +116.9% | e/t 0.170, flagged, +9.5% | e/t 0.15, flagged, **−6.2%** |

- `graded` misses the bending, which costs the two deep multidirectional
  dents most of their strength.
- `tool_flat` on the analytical path applies the peak misalignment angle to
  the whole cross-section, although the misalignment fades to nothing
  toward the flat face, and it gets no bound. It is the geometry to use for
  the **finite elements**, which have no mesh of a dent, a hump or a rod:
  first-ply FE on it ran from −16% to +15% on the multidirectional dents
  and −39% to −41% on the UD ones.
- `dent` averages the angle over the bump and takes the lower of that and
  the bending bound.

**What supports this, and what does not.**
- Dents rest on two studies that share a layup, a coupon size and the
  nominal depths, and that differ from each other by 13% to 20% on nominally
  equal dents. The one 20% dent shown in a micrograph is about 28% deep.
- Humps rest on two coupons, 10% and 20% of the thickness high. The one
  direct comparison of the two (Wang 2021) has the dents weaker than the
  humps, as the bound says. The formula of the bound is lowest, 0.75, for a
  hump of half the thickness and would rise for a higher one, so it is held
  at 0.75 from there on, and a search for an acceptable height in
  compression stops there.
- Wrinkles over a rod rest on 73 coupons of one laboratory. Whether a small
  bulge was left at the far face was not measured. In tension it matters: if
  that face kept a tenth of the height (`decay_floor=0.1`), 23 instead of 38
  of the 43 tension coupons would be within 20%, and the mean error would be
  −18% instead of −8%.
- The strip rests on one coupon.
- The shapes were assigned with the measured strengths known.

**Why a one-sided wrinkle is not detected on `graded`.** Its inputs are
those of an embedded wrinkle, and measured embedded wrinkles cover the same
ranges: Krishnappa's mid-plane L-WM-4-3 has a larger amplitude over
thickness (0.207) than Shi's 20% dent (0.200), and Li's S-M-3 a larger
amplitude over wavelength (0.093 against 0.069) and peak angle (30° against
23.5°). Only the outer surfaces separate the two, and the morphology is
where you state them. The app's **Morphology** help and the CLI's
`--morphology` help say so
(`wrinklefe.core.eccentricity.ONE_SIDED_TROUGH_ADVICE`).

**Setting up `tool_flat` for the finite elements:**
- `amplitude` is the depth of the trough and `wavelength` twice its length.
- `surface_pocket_side` is the face that stays flat on the tool (not
  `"both"`, which pins both and reads like `graded`).
- `surface_transition_plies` is about the number of plies the trough
  fades out over (10 of 20 for Shi). It also bounds the amplitude:
  `amplitude ≤ 0.8 · surface_transition_plies · ply_thickness / nz_per_ply`.
  The default of 2 rejects a trough deeper than 1.6 plies, and the error
  message names the ply count needed. With only the bottom face pinned
  the ramp squeezes the shallower trough lobe instead of the crest, and
  the bound is divided by its depth fraction τ (issue #469).

The other settings that touch a surface do not replace the shapes above.
`graded` with `wrinkle_z_position` at exactly 1.0 (or 0.0) leaves one
surface wavy and flags the 20% and 30% dents, but it gets no bound;
anything strictly between keeps both surfaces flat. `uniform` flags all six
dents, as whole-thickness waves, which they are not.

### `manufacturing_process` — is the laminate in the validated scope?

Set `AnalysisConfig.manufacturing_process` (CLI `--process`, app
**Manufacturing process**) to how the laminate was made:
`prepreg_autoclave`, `prepreg_press`, `prepreg_vacuum_bag`, `rtm`,
`infusion`, `wet_layup`, `other`, or `unspecified` (the default).

The knockdown models have been validated only on laminates made by the
routes a validation dataset documents: prepreg cured in an autoclave
(Wang and Thor), in a hot press or closed mould (Elhajjar, Elhajjar & Shams,
Li 2024) and under a vacuum bag (Li 2025). The other datasets do not state
their route, so they add nothing to the scope.
Laminate quality — fibre volume fraction, porosity, how straight the
fibres are in the undamaged laminate — differs between routes, and no
model represents it.

- **Out of scope** (`rtm`, `infusion`, `wet_layup`, `other`):
  `process_out_of_scope` is set and `process_scope_caveat` carries the
  warning. For wet lay-up it adds what happened on the one wet lay-up
  dataset (Dataset L, quarantined): the kink-band was about 32%
  conservative on average, and first-ply FE ranged from 48%
  conservative to 11% unsafe.
- **A penetration-gate preset outside its fit:** the presets record the
  material system (`AC318_S6C10` cards) and the route they were fitted
  to. Applied to another material, or to a laminate whose stated route
  differs, `gate_out_of_scope` is set and `gate_scope_caveat` says so. A
  gate you calibrated yourself is not checked.

Wet lay-up, infusion and RTM stay out of scope by decision: a literature
search found one usable infusion dataset (tension only) and none for the
other two. A process comes into scope once two wrinkle datasets from two
labs, each with an in-standard pristine baseline, are in the validation
ledger (see [Validation](validation.md), "Manufacturing-process scope").

The text summary, the results JSON (`scope` block, since schema 1.4), the NCR
summary and the app carry the same warnings. **Nothing changes a
number**: the scope is derived from
`wrinklefe.core.process.VALIDATION_EVIDENCE`, so a wrinkle dataset made
by a new route brings that route into scope when it is added (issue
#445).

### `validation_margin` — how far the predictions missed, by regime

The results JSON (`validation_margin` block, since schema 1.6) and the NCR
summary (all three formats) report, next to `analytical_knockdown`, the
**validation margin** that applies to it, the regime it comes from and
the number of validation cases behind it (issue #455). Reporting only:
no knockdown changes, and the severity banding still reads the
unmargined value.

**It is a record of past misses, not a correction.** The margin describes
how one sample of tests, from a few laboratories, was missed, and it changes
with the datasets in that sample. Do not use it to correct a prediction or
to set a design margin. Confirm a critical wrinkle by a test or a detailed
analysis.

**Definition.** The margin *m* is the factor that would have made 95% of
the validation cases in the same regime conservative:

> measured knockdown ≥ *m* × predicted knockdown, for 95% of the regime's cases.

So *m* is the 5% quantile of measured / predicted, capped at 1 (a
margin never raises a knockdown). The report also prints
*m* × `analytical_knockdown`, for reference only.

**Regimes.** Four things decide how far a prediction can be trusted, so
each cell of their product is a regime:

- **Model path.** Kink-band (analytical, compression), two-mechanism
  (analytical, tension) or the penetration gate, whichever produced
  `analytical_knockdown`. The table also scores the FE strength paths.
- **Load.** Compression or tension.
- **Laminate type.** UD-dominated when at least 75% of the plies are
  within 5° of the load axis, otherwise multidirectional. The validation
  layups sit well either side: 89–100% for the UD sets, 25–40% for the
  multidirectional ones. A laminate in between is sorted by the 75% cut
  into a regime that holds no laminate like it, and its strain budget is
  an interpolation (issue #569; "UD laminates: which kink-band budget"
  above).
- **Bending regime** (compression only): the result is flagged
  `bending_dominated`, or the bending bound set it below the flag. For each
  validation case it is read from the case's own recipe, by the rule a
  report uses to look its margin up.

**Fitting method, and why not a normal.** The residuals are fat-tailed
and often multi-modal. On the kink-band UD cases measured / predicted
runs from 0.99 to 3.2. The rod-made coupons in compression split into a
strong and a weak group at the same wrinkle depth. A normal fitted to
such a sample puts the 5% quantile in the wrong place. It is too high
when a minority of cases sits far on the unsafe side, because it
averages them into a symmetric bell. It is too low when two tight
clusters are read as one wide one.

The margin therefore comes from a **two-component Gaussian mixture**,
the model Elhajjar (2025) fitted to the fat-tailed, multi-modal strength
distributions that wrinkles produce. It follows either shape, and it
reduces to a normal when the residuals are unimodal. The details:

- It is fitted by expectation-maximisation to ln(measured / predicted),
  because the errors are multiplicative and the ratio stays positive.
- Every split of the sorted sample is tried as a start, so the fit is
  deterministic.
- Each component's standard deviation is floored at 0.05, about the test
  scatter of one measured knockdown. For scale, Dataset M's replicate
  coupons, with identical geometry and so identical predictions, differ
  in measured knockdown by up to about 20% (M-MD-8 0.699, M-MD-9 0.585).
  The floor also stops a component collapsing onto a single case.

**Minimum sample: 10 cases.** That is two per free parameter of the
mixture (two means, two standard deviations, one weight). A regime with
fewer cases reports **insufficient evidence** and its *n*, not a margin.

**The current table** (`python scripts/fit_margins.py` prints it;
non-quarantined ledger cases only):

| Regime | n | Margin | Mixture 5% quantile | Normal 5% quantile (comparison) | Smallest ratio |
|---|---|---|---|---|---|
| kink-band · compression · UD-dominated · not bending | 13 | **1.00** | 1.153 | 0.879 | 0.987 |
| kink-band · compression · multidirectional · bending | 35 | **0.718** | 0.718 | 0.714 | 0.652 |
| two-mechanism · tension · multidirectional | 43 | **0.915** | 0.915 | 0.919 | 0.858 |
| kink-band · compression · multidirectional · not bending | 7 | insufficient evidence | — | — | 0.872 |
| kink-band · compression · UD-dominated · bending | 3 | insufficient evidence | — | — | 1.080 |
| penetration gate · compression · UD-dominated | 6 | insufficient evidence | — | — | 0.866 |
| two-mechanism · tension · UD-dominated | 5 | insufficient evidence | — | — | 0.967 |
| progressive damage (crack band) · compression · UD-dominated | 3 | insufficient evidence | — | — | 0.880 |
| FE first-ply retention (LaRC05), any regime | 0 | insufficient evidence | — | — | — |

Reading it:

- **Multidirectional compression in the bending regime has a margin of
  0.718**: in this sample 5% of the measured knockdowns were below about
  0.72 of the prediction. Its 35 cases are 28 of
  the 30 rod-made coupons, the dents of Shi and Wang, Wang's deeper hump
  and Thor's long wave. 25 of them are predicted above the measurement.
  The low tail is the weak group of shallow rod-made wrinkles described
  above; the dents, the hump and the wave alone run from 0.83 to 1.13.
- **Multidirectional compression that does not bend no longer has a
  margin.** It had 17 cases and 1.00 while Dataset A held values that did
  not match its source's figure and was modelled as a whole-thickness
  wave. Seven cases are left, two short wrinkles over a rod,
  Mukhopadhyay's three embedded ones, Wang's shallow hump and Thor's short
  wave, and measured / predicted runs from 0.87 to 1.10 on them.
- **The kink-band UD margin is 1.00** because the kink band stays
  conservative on the UD sets: measured / predicted is 1.2 to 1.3 on
  Thor and Pilato and 1.9 to 3.2 on Li (2025). The one case below 1 is
  Shi's 10% dent, at 0.99.
- **The tension multidirectional margin is 0.915.** Nine of the 43 cases
  are predicted above the measurement, by at most 16.5%, and two stay below
  the margin.
- **The gate's six cases are in-sample:** the preset was fitted to them.
  Even with more cases its margin would measure fit quality, not
  prediction error.
- **FE first-ply retention has no pinned predictions in the ledger.** Its
  scores live in the head-to-head matrix (below), which is not pinned.
  It keeps the caveat it carries everywhere.

**Not a basis value.** The margin is a point estimate from a few
published studies. It is not a CMH-17 A- or B-basis value, which would
need a statistical tolerance bound on test data at a stated confidence.
Read it as how far this regime's predictions have missed on the unsafe
side so far, not as an allowable.

**Keeping it current.** The ledger is not installed with the package,
so the table ships as package data
(`src/wrinklefe/core/validation_margins.json`), generated by
`scripts/fit_margins.py`. After a model change,
`python scripts/validate.py --update` re-pins the ledger and regenerates
the table in one step. `python scripts/validate.py` and
`tests/test_validation/test_margins_ledger.py` fail while the table is stale.

### Stiffness: `analytical_modulus_knockdown`, `modulus_retention`, `modulus_retention_global`

Three different stiffness numbers, in increasing order of fidelity to a
measured coupon modulus:

| Attribute | Source | What it is |
|-----------|--------|------------|
| `analytical_modulus_knockdown` | closed form | CLT membrane series-average of the off-axis lamina modulus over the wrinkle profile, `E_x / E_x0`. Loading-independent. Averaged over the model length `domain_length`, which is its gauge length: around one wrinkle it tends to 1 as the model grows. Available on the analytical path (no mesh needed). For `rod`, `dent`, `hump` and `strip` it counts the angle of the plies and not the thinner or thicker section, so a dent and a hump of the same height get the same value, and no test has measured it for these shapes. |
| `modulus_retention` | FE, local proxy | `E_eff = <σ₁₁> / ε_applied` from the mean *element-frame* fibre-direction stress, wrinkled vs pristine. |
| `modulus_retention_global` | FE, global reaction | `E_eff = σ_nominal / ε_applied` with `σ_nominal = R / A` — the total axial reaction on the loaded face over the cross-section — wrinkled vs pristine. |

**Prefer `modulus_retention_global`** for a coupon-level stiffness
knockdown: it is the load the coupon carries, and equals the mean axial
stress over its volume, as equilibrium requires. `modulus_retention`
averages the *local* fibre stress, which misses the part of the load
carried across the fibres where they are inclined. The two agree within
1% on most wrinkles; the local one read up to 9% lower on a steep wave
through a unidirectional laminate. It is kept for backward compatibility.
(Up to version 1.5 the global value came out lower than the local one
when a wrinkle moved an outer surface, because the load was divided by
too large an area.)

A retention of exactly `1.0` is ambiguous on its own — it can be a
genuine no-knockdown result or a failed computation that fell back.
Check the companion flags `modulus_retention_failed` and
`modulus_retention_global_failed` (both also log a WARNING when they
fire) before quoting a `1.0`.

**How well it is tested.** The measured moduli the validation figure scores
are of two unidirectional S-glass sets from one group. No carbon laminate is
among them. On the measured one (Li 2025) `analytical_modulus_knockdown`
misses by 7.5% on average and by −12% at worst, and `modulus_retention` by
7.1% and +16.5%. On Thor's carbon waves, which the figure does not score,
`analytical_modulus_knockdown` is 42% too high on the long wave in the
unidirectional laminate and 45% in the quasi-isotropic one (0.70 and 0.78
against 0.49 and 0.54), and +8% and −13% off on the short wave: do not rely
on it for a severe wave through the whole thickness. See
[Validation](validation.md) ("Stiffness / modulus validation").

Stiffness knockdown is not strength knockdown. A wrinkle can retain most
of its axial modulus while losing far more of its compressive strength;
do not substitute one for the other in a disposition.

### `retention_factors` — FE first-ply-failure strength retention

`AnalysisResults.retention_factors` is a dict keyed by failure criterion
(the FE path evaluates LaRC05, so its one key is `larc05`). Each entry is
the wrinkled laminate's first-ply load factor over the flat baseline's,
clipped at `1.0`: the load at which the wrinkled laminate's first ply
fails, as a fraction of the load at which the flat laminate's does.

- A *load factor* is the factor on the applied load at which the first
  ply fails. The two are in `fe_failure_report` and
  `fe_failure_report_pristine` (`fpf[criterion]["load_factor"]`).
- The ratio does not depend on the applied strain. Earlier versions
  reported `pristine_max_FI / wrinkled_max_FI` at the applied strain,
  which is the same number only for an index that is linear in the load.
  With LaRC05 fibre kinking it moved by about 3% between 0.2% and 2%
  applied strain (issue #503).
- The FE solve is displacement-controlled, so this is a ratio of
  first-ply failure *strains*. The ratio of failure stresses is this
  times the modulus retention (`modulus_retention_global`); the
  validation tables below use that product.
- `baseline_fi` carries the flat baseline's maximum failure index at the
  applied load.

- Both load factors are read in the **gauge section**: the elements more
  than one laminate thickness from the loaded ends. Where a loaded end
  meets a free edge, the stress in a multidirectional laminate grows
  without limit as the mesh is refined. The flat reference used to fail
  there, at a load that fell with every refinement, so the ratio never
  settled.

It does **not** mean ultimate strength. It comes from a single linear
solve, so it reports the onset of the first ply failure, not the load the
coupon finally carries — which is why the progressive-damage path exists.
Even as an onset it is unreliable in tension: from −32% to +224% on the
12 Dataset M coupons, unsafe on 10.
`retention_degenerate` flags a criterion whose pristine baseline cannot
fail, where the ratio is undefined rather than small.

**The mesh.** The default is 36 elements along the length and 4 across,
which puts the retention within 2% of a mesh twice as fine along the
length on the laminates checked. Elements longer than the laminate is
thick are too stiff in bending: a long wave in a thin part then keeps too
much stiffness and too little strength, and the analysis logs a warning
with the `nx` to use.

**Treat FE strength as indicative, never as an allowable.** How good it
is depends on the laminate and the loading:

- **Multidirectional, compression:** within 16% of the measurement on
  three studies (8 coupons, Datasets C, H and J; worst +15%). On a
  fourth, Wang et al. (Dataset D), it is up to 54% unsafe: the surface
  dents and humps of that study have no mesh of their own and were run as
  pairs of embedded wrinkles, which give a dent and a hump the same
  retention. No mesh of a wrinkle over a rod has been set up for the 60
  coupons of Datasets A and B.
- **Unidirectional, compression:** conservative on all 16 coupons of four
  studies, by 11% to 66%. On a fifth, Li et al. 2024 (Dataset E, nine
  glass/epoxy coupons scored against a supplier's pristine strength), it
  runs from −29% to +12% and is above the measurement on 5. It sees a
  wrinkle's angle, not its size.
- **Tension:** a first-ply quantity, well below the ultimate.

See [How far to trust each number](#how-far-to-trust-each-number) and
[the head-to-head](#head-to-head-which-model-when-provisional). For an
embedded wrinkle under flat surfaces no FE strength path is offered
(issue #453). The app and the NCR summary print this warning next to the
number.

### `failure_report` — first-ply failure of the pristine laminate

`AnalysisResults.failure_report` is a classical-lamination-theory check
of the **flat (pristine) laminate** at the applied load. It feeds the
structured JSON's `first_ply_failure` block and `per_ply` rows,
the per-ply CSV, and the app's "Per-ply failure index, pristine laminate"
chart.

- The load is the uniaxial resultant that strains the laminate's
  mid-plane by `applied_strain`, or the `load_state` when one is set.
- `first_ply_failure.load_factor` is the factor on that load at which
  the first ply fails. A value of 0.70 at the default 1% compression
  means the pristine laminate's first ply fails at 0.70% strain.
- `min_RF` in each per-ply row is that ply's own load factor. It is not
  `1 / max_FI` when the governing index is not linear in the load, as for
  LaRC05 fibre kinking.
- With a thermal load (`delta_T`), the cure stress is there before the
  load, so it is added to the ply stresses and held fixed while the load
  is scaled. The FE reports and `load_state_factor` do the same. (Up to
  version 1.5 the reports scaled the cure stress with the load.)

It does **not** include the wrinkle: the same laminate gives the same
report for any wrinkle. For the wrinkled laminate, read
`fe_failure_report`, below. The report is absent (`None`, and
`first_ply_failure` is `null`) on an analytical-only run without a
thermal load.

Until schema 2.0 the JSON also had a top-level `load_factor`. It held
this first-ply load factor when there was a report and the analytical
knockdown when there was not: two quantities of order one under one key.
It is removed (issue #512). Read `first_ply_failure.load_factor` and
`analytical.analytical_knockdown`.

In the report object, `fpf[criterion]` is the first ply to fail as the
load is scaled, and `max_index[criterion]` is the ply with the highest
index at the applied load. They are the same ply unless the index is not
linear in the load. `max_index` was called `lpf` ("last-ply failure"),
which it never was: a last-ply failure needs a progressive analysis.

### `fe_failure_report` — first-ply failure of the wrinkled laminate

`AnalysisResults.fe_failure_report` is the per-ply result for the part as
modelled, from the FE stress field at the applied load.
`fe_failure_report_pristine` is the same for the flat FE baseline. They
feed the structured JSON's `fe_first_ply_failure` block (`wrinkled` and
`pristine`), the `fe_` keys of each `per_ply` row, the `fe_` columns of
the per-ply CSV, and the app's "Per-ply failure index, wrinkled laminate
(FE)" chart.

- The per-ply failure index is the largest element value in the ply,
  where an element's value is the mean over its Gauss points.
- The per-ply load factor (`fe_min_RF`) is the factor on the applied load
  at which that ply's first element fails. It is found by scaling the
  stress field, not as `1 / FI`.
- `fe_first_ply_failure.wrinkled.load_factor` is the smallest of those:
  the factor on the applied strain at which the wrinkled laminate's first
  ply fails. Compare it with `pristine.load_factor`, not with the
  lamination-theory `load_factor`: the two FE values share the same mesh,
  free edges and loaded ends.

The caveats on FE strength above apply to these numbers too. They are
first-ply quantities from a linear solve, and a first failure at a loaded
end of the model reflects the boundary condition, not the wrinkle.

### The acceptance limit — a safe-side inverse answer

`find_critical_value` (CLI: `wrinklefe critical`) inverts the forward
model: *given this allowable, what is the largest wrinkle we can
accept?* The acceptable set is always `{x : objective(x) >= target}`, so
a larger objective is safer. For a decreasing objective the answer is
the **largest** acceptable value.

The semantics that matter for a disposition:

- `critical_value` is **verified by a real forward evaluation**, not by
  the root tolerance. The engine backs the raw root off to the safe
  side and re-evaluates, so the returned value satisfies the criterion
  when you re-run it.
- `critical_value_root` is the raw `brentq` root. It is diagnostic only —
  never quote it as the limit.
- A refusal is a returned outcome, not an exception. Check
  `result.status` (`"converged"` or otherwise) and read `result.message`,
  which names the measurement behind the refusal and the knob that has
  to move. A non-monotonic or flat objective means there is no single
  crossing to report.
- Where the objective steps over the target, the limit is the last value
  before the step. The status is `"converged"`, the achieved value is above
  the target, and `result.message` gives the objective on both sides.
- The limit is for the analysed load only. A wrinkle inside a compression
  limit can still be severe in interlaminar shear: see
  [Load cases that are not assessed](#load-cases-that-are-not-assessed).

The NCR summary states this basis verbatim: *"Largest value still
satisfying the target under a real forward evaluation: the root-find is
backed off to the safe side and re-verified, so this is not an
interpolation of the scan curve."*

## Research outputs

The two results below are for studying how a wrinkle fails, not for setting
a design value or a disposition. Both were scored against published tests
and neither did better than the simple first-ply FE in compression
([the scores](#size-aware-fe-candidates-embedded-flat-surface-wrinkles-issue-453)).
The app, the text summary and the NCR summary show them last, under this
heading.

### `progressive_knockdown` — ultimate strength from load-stepping FE

With `AnalysisConfig.enable_progressive_damage = True` (or
`wrinklefe analyze --progressive`) the FE path load-steps a ply-discount
solve on both the wrinkled coupon and a pristine baseline and reports:

- `progressive_strength_MPa` — peak carried nominal stress over the
  wrinkled load history (the ultimate strength);
- `progressive_pristine_strength_MPa` — the same for the flat baseline;
- `progressive_knockdown` — their ratio;
- `progressive_history` — the `(applied_strain, nominal_stress)` samples;
- `progressive_status` — how each of the two runs ended (below).

**Check that the two numbers are strengths before using their ratio.**
`progressive_warnings()` returns what is wrong, in words, and the text
summary prints it under the numbers; an empty list means both runs are
fine. Two things can go wrong:

- **The damage iteration did not settle.** At each load increment the
  solver degrades the elements that fail and solves again, up to ten
  times. If elements are still failing after the tenth pass, the stress
  recorded for that increment is not an equilibrium value.
  `progressive_converged` is `False` when that happens at or before the
  increment that carried the most. After the peak it is common and does
  not change the strength, so it is recorded
  (`progressive_status[run]["unsettled_increments"]`) but not warned
  about. Use more increments.
- **The ramp ended before the load peaked.** The "strength" is then the
  stress at the end of the ramp, not a failure load.
  `progressive_reached_peak` is `False`.

  Left unset, the ramp runs to 1.8 × the fibre failure strain in the
  direction of loading: `Xt / E1` in tension, `Xc / E1` in compression.
  A `progressive_max_strain` set below the failure strain ends it early;
  raise it.

  Until issue #531 the automatic ramp used `Xc / E1` whatever the
  loading. For IM7/8552 that ended a tension ramp at 1.26% strain, where
  the fibres fail at 1.36%: a unidirectional pristine baseline never
  failed, its "strength" was 2,160 MPa where `Xt` is 2,326, and the
  knockdown on a small coupon read 0.488 where it is 0.453. Tension
  results from before that fix, run without `progressive_max_strain`,
  are affected.

  **A wrinkled coupon in tension can still end the ramp with the load
  rising**, however long the ramp. A failed element keeps a residual
  stiffness (`progressive_residual_factor`, 0.1 by default), so the
  stress it carries grows with strain, and a wrinkle that fails by
  matrix and shear modes goes on taking load through its fibres. On
  the twelve tension coupons of the validation study (Dataset M) the
  load was still rising at the end of the ramp on nine. Lengthening the
  ramp from 2.08% to 3.13% strain did not find a peak; it raised the
  reported number, by up to 32% when that was tried (issue #531). Such a number is the stress where the
  ramp stopped. It is flagged, and it is not a strength (issue #533).

This is the only FE route that carries UD compression *past* first-ply
failure. Read `progressive_knockdown` against
`retention_factors`: FPF is the onset, `progressive_knockdown` the
ultimate. They are different loads and the gap between them is real.

`enable_progressive_damage` runs plain ply discount, with no
fracture-energy regularization. Against measured compressive strength it
over-predicted all seven multidirectional coupons of two studies, by 7%
to 74%; on the nine UD glass coupons of a third it ran from 29% below the
measurement to 10% above it (the size-aware study below). A second variant, for library users,
adds the crack band (`ProgressiveDamageSolver(crack_band=True)`), which
makes the result independent of the mesh; its scores are below too.
Either way it is a research output, not an allowable.

The peak is only as trustworthy as the ramp that brackets it: if
`progressive_max_strain` is too small the history never reaches the peak
and the "ultimate" is just the last increment. Increase
`progressive_n_increments` (default 15) if the history looks coarse
around the maximum.

**In tension on a multidirectional laminate, repeat the run with more
increments before relying on it.** The plies fail one after another and
the peak is read from the increments, so it depends on where they fall.
On a small quasi-isotropic IM7/8552 coupon, with the criterion of version
1.5, the knockdown ranged from 0.86 to 0.98 between 8 and 96 increments,
with no trend; in compression the same coupon gave 0.925 to 0.929. A unidirectional coupon does not
show it: its first failure is its peak, and that load is interpolated.
This is a known limitation of the load-stepping method. It is described
here and is not reported in the results (issue #533).

### CZM outcomes — delamination, not a strength knockdown

A cohesive-zone run (`enable_czm=True`) does not produce a knockdown
factor. It produces a delamination picture:

- `czm_damage` — the cohesive damage variable per interface element and
  Gauss point (0 = intact, 1 = fully separated);
- `czm_crack_length_per_interface` — crack length in mm per ply
  interface, computed as the in-plane area of elements with
  `damage > 0.99` divided by the mesh width;
- `czm_energy_dissipated` / `czm_energy_per_interface` — dissipated
  cohesive energy (N·mm);
- `czm_load_displacement` — the `(λ, ‖u‖)` increment samples;
- `czm_damage_history` — one record per converged load increment
  (issue #453): the carried nominal stress (reaction over the loaded
  face's section, the progressive-damage solver's measure), maximum and
  mean damage, the damaged (`d > 0`) and fully separated (`d = 1`)
  interface area, and the *initiation index* (largest
  `delta_eff / delta_0` over the interface, ≥ 1 once a point has reached
  its mixed-mode interlaminar strength). Two onset readings:
  `czm_damage_history.initiation()` is the load at which the first
  interface point reaches that strength — exact and independent of the
  increment size without a thermal load, because the model is linear
  until then (one elastic increment is enough; a ramp that never reaches
  it is extrapolated and flagged `extrapolated`);
  `czm_damage_history.separation()` is the first increment with a
  traction-free point, a crack, resolved to one increment and dependent
  on how finely the mesh resolves the cohesive zone.

**Check where the onset is.** The initiation reading carries the
position of the first point (`location`, printed in the summary as
`x/L`), and `at_loaded_end` is `True` when that point lies within one
laminate thickness of a loaded end of the model coupon (issue #465). The
ends carry a uniform end displacement. Where an end meets the free edge,
a multidirectional laminate concentrates interlaminar stress there, so
with cohesive layers near the outer plies (for example
`czm_interfaces="all"`) a mild wrinkle can first initiate at the end, at
a load the boundary condition sets rather than the wrinkle. The analysis
then logs a warning and the summary adds a note, both with
`czm_damage_history.gauge_initiation()`: the onset over the gauge
section between the two end zones, which is the wrinkle's own. Example:
- **Near-flat coupon.** On Mukhopadhyay's blocked quasi-isotropic coupon
  a near-flat interface initiates at 536 MPa at a loaded end, but not
  until 2563 MPa in the gauge section.
- **Default setup.** With the default single interface near the crest,
  none of the cases checked initiated at an end.

The CZM path rebuilds the mesh with duplicated interface nodes. It
carries over the resin-zone tags the linear path computed (the crest
resin lens, a `tool_flat` laminate's surface pockets), so those zones
are in the cohesive solve and `tool_flat` combines with `enable_czm`.

The delamination-onset load is **not a strength prediction** for an
embedded wrinkle: see the scope note under
[How far to trust each number](#how-far-to-trust-each-number).

**Always check `czm_converged` first.** When it is `False`, the damage
and energy fields are the state of a solve that did not complete and
must not be quoted. `czm_failure_diagnostics` records the first
non-converged increment and `czm_failure_hint` names the knob to reach
for (`czm_n_load_increments`, `czm_newton_tol`, the applied strain).

## Which number governs

- **Multidirectional laminates** — the angle-based analytical models are
  the intended path. Use `analytical_knockdown` for screening and the FE
  numbers to check the mechanism and the load redistribution.
- **A compression result the bending bound sets** (`governing_bound` is
  `"bending"`) — a screening number: on the measured cases it ran from −23%
  to +53%. Check it against a test, or against FE on the measured wrinkle
  profile. A one-sided wrinkle gets the bound only
  when it is modelled as `rod`, `dent` or `hump`; as `graded` it reads
  e/t ≈ 0, and as `tool_flat` it is flagged but not bounded (see "Which
  shape" above).
- **Unidirectional laminates in compression** — the angle-only knockdown
  is scale-invariant and misses the penetration effect. On the UD glass
  the presets were fitted to, use the penetration gate. On other UD
  material the presets as shipped do not transfer (on UD carbon one is
  unsafe on every case and the other up to 82% conservative); follow the
  UD carbon row
  of the [provisional guidance](#head-to-head-which-model-when-provisional)
  instead. `progressive_knockdown` is the only FE number that reaches
  past first-ply failure, but it is not validated as a strength
  prediction (see its section above), so use it to study the mechanism,
  not to set a knockdown.
- **Embedded wrinkles under flat surfaces** — no FE strength number
  governs, in either loading: the first-ply FE was up to 224% unsafe on
  tension onset. The size-aware
  candidates (progressive peak, CZM delamination onset) are not safe
  either: both did worse in compression, and in tension the better one
  was up to 83% unsafe
  (issue #453). Carry the analytical knockdown.
- **Tension with a delamination concern** — `analytical_knockdown` is
  the ultimate. No model predicts the first load drop reliably, so a
  requirement written against onset has no validated number to carry.
  Do not use `analytical_onset_knockdown` (or the critical-value
  search's `onset_knockdown` objective) to set it: it is unvalidated,
  and unsafe or wildly low on Dataset M (issue #463). The closest
  estimate is the FE cohesive-zone onset of issue #453, conservative
  on average on Dataset M (−12%) but up to +83% unsafe on the
  deepest wrinkle; a real onset model is issue #465.
- **Stiffness-critical checks** — `modulus_retention_global`, not
  `modulus_retention`.
- **When the analytical and FE numbers disagree** — they are answering
  different questions before they are disagreeing. Confirm you are
  comparing like with like (FPF vs ultimate, local vs global stiffness,
  angle-only vs gated) before treating the difference as model error.
  Where they genuinely bracket the answer, the lower (more conservative)
  number is the one to carry into a disposition.
- **Never let an FE strength number raise a knockdown.** The FE strength
  paths have erred on the unsafe side in validation, by up to +54% on a
  multidirectional laminate, so an FE result *above* the analytical
  knockdown is not evidence that the part is stronger.

## How far to trust each number

Signed errors against measured strength, `(predicted − measured) /
measured`. A positive error means the prediction says the wrinkled part
keeps *more* strength than it did: the unsafe direction. Every figure here
is regenerated by `python validation/strength_error_summary.py`.

**Analytical paths** — each dataset predicted by the model that applies to
it; 94 of the 115 analytical strength cases fall within ±20%, the
headline parity figure (`validation/fig_all_validation_parity.png`). Without
the 15 glass cases the gate presets were fitted to, it is 79 of 100, or 89
within ±25%.
Mukhopadhyay's two analytical onset estimates are listed below but
scored with the first-ply FE series in the second figure
(`validation/fig_fe_onset_parity.png`), because onset is a different
measured quantity. Dataset L is **quarantined** (issue #445): a low-quality wet
lay-up laminate, listed for reference and left out of every count here.

| Dataset | Model | n | Mean abs. error | Range | Non-conservative |
|---|---|---|---|---|---|
| A Elhajjar (2025), compression, wrinkles over a rod | kink band, bending bound | 30 | 16.7% | −13.0% … +53.3% | 23 / 30 |
| B Elhajjar (2025), tension, the same wrinkles | two-mechanism | 30 | 13.5% | −28.4% … +16.5% | 5 / 30 |
| C Mukhopadhyay (2015), compression, embedded | kink band | 3 | 4.2% | −9.4% … +2.4% | 1 / 3 |
| C Mukhopadhyay (2015), tension, embedded | two-mechanism | 3 | 4.2% | −5.2% … −3.4% | 0 / 3 |
| C Mukhopadhyay (2015), delam. onset | two-mechanism onset | 2 | 11.1% | −5.2% … +17.1% | 1 / 2 |
| D Wang (2021), two surface humps and two dents | kink band, bending bound | 4 | 9.5% | +6.3% … +11.6% | 4 / 4 |
| E Li (2024), UD | penetration gate | 9 | 2.8% | −3.9% … +7.7% | 4 / 9 |
| F Li (2025), UD | penetration gate + position | 6 | 5.0% | −12.9% … +14.6% | 2 / 6 |
| H Shi (2025), UD CFRP, surface dents | kink band, bending bound (no gate preset) | 3 | 10.7% | −23.4% … +1.3% | 1 / 3 |
| H Shi (2025), multidirectional CFRP, surface dents | kink band, bending bound | 3 | 7.0% | −11.1% … −3.7% | 0 / 3 |
| I Calvo (2023), multidirectional CFRP, tension, wrinkles over strips | two-mechanism | 1 | 4.0% | −4.0% | 0 / 1 |
| M Elhajjar & Shams (2016), multidirectional T700GC/2510, tension, wrinkles over a rod (23–36°) | two-mechanism | 9 | 7.7% | −17.3% … +11.5% | 4 / 9 |
| M Elhajjar & Shams (2016), UD T700GC/2510, tension (22–27°) | two-mechanism | 4 | 2.8% | +2.1% … +3.4% | 4 / 4 |
| J Thor (2021), quasi-isotropic IM7/8552, whole-thickness waves | kink band, bending bound | 2 | 13.2% | −6.2% … +20.2% | 1 / 2 |
| J Thor (2021), UD IM7/8552 | kink band, UD budget S12/Xc (no gate preset) | 2 | 16.6% | −23.2% … −10.0% | 0 / 2 |
| J Thor (2021), UD IM7/8552, tension, the long wave | two-mechanism | 1 | 44.8% | −44.8% | 0 / 1 |
| K Pilato (2022), near-UD industrial wrinkles | kink band, UD budget S12/Xc (no gate preset) | 5 | 20.3% | −22.9% … −16.7% | 0 / 5 |
| *L Krishnappa & Gururaja (2024), wet lay-up UD carbon, 18 strip-induced wrinkles (quarantined)* | Budiansky–Fleck (no gate preset; UD budget S12/Xc on the 12 WL/WR cases) | 18 | 31.7% | −48.0% … −7.1% | 0 / 18 |

**One dataset was left out after its results were known.** Hsiao & Daniel
(1996) tested unidirectional carbon laminates 9 and 19 mm thick, and
compression tests of laminates that thick are not common practice. The closed
form was 46% too low on their one strength and close on their two moduli.
That strength was never in the 115. It was one of 14 cases behind the
margin of unidirectional compression, which is 1.00 without it too. The
record is in [Validation](validation.md) ("Hsiao & Daniel (1996), formerly
Dataset G").

**Ten of the 115 are more than 20% unsafe:** nine compression coupons of
Dataset A, by up to 53%, and Thor's severe quasi-isotropic wave, by 20.2%.
The other eleven outside ±20% are conservative: five of Dataset B, Thor's
UD wave in tension, four of the kink band on UD carbon waves (Thor and
Pilato, −22% to −23%) and Shi's deepest UD dent. The two directions do not
cancel: the compression predictions of the 100 are 4.8% too high on average
and the tension predictions 8.6% too low. The quarantined Dataset L adds
fifteen more conservative ones.

**This is agreement in hindsight.** The shapes, the use of the bending
bound for bumps at one face, the distance the waviness fades over in
tension and the estimate of the lengths of Datasets A and B were all chosen
with these strengths known, and 73 of the 100 coupons come from one
laboratory. Without the bending bound the count is 68 of 100. No constant
was changed for them, but three constants of the kink band had been chosen
earlier by comparison with compression strengths of Datasets A and C
([Model parameters](model_parameters.md)). What changed in December 2026, and what every case read
before, is in [Validation](validation.md) ("Shapes, stiffness share and
replaced data").

**FE strength (LaRC05)** — Li (2025) UD glass/epoxy, the FE path's
first measured-strength check (Dataset H below was the second; the
head-to-head further down scores the others). Wrinkled over pristine
strength at first failure:

| Case | Wrinkle | FE | Measured | Error |
|---|---|---|---|---|
| S-M-1 | 1.5 mm, 10° | 0.432 | 0.891 | −51.6% |
| S-M-2 | 1.5 mm, 20° | 0.336 | 0.629 | −46.6% |
| S-M-3 | 1.5 mm, 30° | 0.302 | 0.472 | −35.9% |
| S-M-4 | 1.0 mm, 20° | 0.345 | 0.943 | −63.4% |
| S-M-5 | 0.5 mm, 20° | 0.339 | 1.000 | −66.1% |
| S-A-2 | 1.5 mm, 20°, near-surface | 0.336 | 0.981 | −65.8% |

The four 20° cases all predict about 0.34 whatever the amplitude: the FE
first-ply path sees the wrinkle's angle, not its size. It is conservative
on all six, and most on the mildest. Up to version 1.5 the FE gave every
ply the strength of a thin ply held between stiff neighbours, whatever
the laminate. That put these cases between −22% and +40%, unsafe on the
two most severe. In a unidirectional laminate no neighbour constrains a
ply, so its shear and transverse strengths are the measured ones.

**Dataset H — Shi et al. (2025) CFRP** (first-ply FE on `tool_flat`,
the nearest geometry to a dent that has a mesh, nx = 48; `validation/strength_error_summary.py` section 2b). The
multidirectional half is the first measured-strength check of the FE
retention path outside UD:

| Case | Layup | t/T | FE retention | Measured | Error |
|---|---|---|---|---|---|
| H-MD-10 | [45/0/−45/90/45/0/−45/0/45/0]s | 10% | 0.640 | 0.760 | −15.7% |
| H-MD-20 | 〃 | 20% | 0.477 | 0.475 | +0.4% |
| H-MD-30 | 〃 | 30% | 0.375 | 0.326 | **+15.0%** |
| H-UD-10 | [0]₂₀ | 10% | 0.385 | 0.638 | −39.7% |
| H-UD-20 | 〃 | 20% | 0.291 | 0.494 | −41.1% |
| H-UD-30 | 〃 | 30% | 0.243 | 0.400 | −39.2% |

Within ±16% on the multidirectional laminate, unsafe on the deepest
trough, and strongly conservative on the UD half, where the FE sees
the full local stress concentration of this short (5.5 mm span)
one-sided wrinkle while the specimens carry on past first-ply failure.
One dataset, three cases per layup, with buckling participation in the
30% failures — a first check, not a validation.

**FE onset in tension (LaRC05 first ply)** — Dataset M, Elhajjar & Shams
(2016): T700GC/2510 tension coupons with a measured damage onset, the
DIC limit point (interlaminar damage, no load drop). No pristine onset is
reported, so the FE is compared in absolute stress: the wrinkled coupon's
nominal stress at first ply failure. The FE geometry follows the coupons as
their author described them in October 2026 (issue #469): flat on the rod
side, with the waviness sharpest next to it and decaying to a gentle bump, a
quarter of the wrinkle height, on the far face (`tool_flat` pinned at the
bottom with `tool_flat_free_face_fraction=0.25`).

| Case | Layup, wrinkle | FE onset (MPa) | Measured (MPa) | Error |
|---|---|---|---|---|
| M-MD-1, -2 | multidirectional, A = 0.8 mm, 30° | 265 | 82, 111 | **+224%, +140%** |
| M-MD-3 to -5 | multidirectional, A = 0.6 mm, 23° | 309 | 190–214 | **+45% to +63%** |
| M-MD-6, -7 | multidirectional, A = 0.3 mm, ~36° | 253 | 181, 230 | **+40%, +10%** |
| M-MD-8, -9 | multidirectional, A = 0.5 mm, ~34° | 232 | 222, 170 | **+5%, +37%** |
| M-UD-10, -11 | UD, A = 0.28 mm, ~27° | 297 | 435, 419 | −32%, −29% |
| M-UD-13 | UD, A = 0.35 mm, ~22° | 429 | 252 | **+71%** |

Unsafe on 10 of 12 (median +42%), worst on the deepest wrinkle.
The limit point marks interlaminar damage, which an intralaminar
first-ply criterion does not represent, so agreement either way is not
evidence of a working onset model. Specimen M-UD-12 is left out
(preloaded before its DIC test). Against the *ultimate* the same
retention is conservative on all 13 (−41% to −75%), as on Dataset I.
Angles marked ~ are estimated, not measured, and the far-face bump was
not measured either.

**Progressive damage (crack band)** — the predictions pinned in the
validation ledger:

| Mesh | Case | Predicted | Measured | Error |
|---|---|---|---|---|
| nx = 16 | S-M-2 | 0.715 | 0.629 | **+13.7%** |
| nx = 16 | S-M-4 | 0.749 | 0.943 | −20.6% |
| nx = 16 | S-M-5 | 0.801 | 1.000 | −19.9% |
| nx = 36 | S-M-2 | 0.741 | 0.629 | **+17.8%** |

The fracture energy, 20 N/mm, was fitted to these three coupons, so this
is a fit and not a check. It is also a loose one: anywhere from 10 to
100 N/mm the mean error is 17% to 18%, and a higher value only trades a
milder underestimate of the small wrinkles for a larger overestimate of the
big one. The model puts the wrinkles in the measured order but understates
how much their size matters. On the finer mesh the strengths differ by at
most 6%.

Up to version 1.5 the crack band did not follow its own law. Damage was
driven by the stress of the softened element, which stops growing, so a
bar in compression carried its full strength for ever, and the fracture
energy fitted then (3 N/mm) described something else.
The analytical knockdown is the recommended strength path; carry the usual
design margin on it, and more for severe wrinkles.

### Size-aware FE candidates, embedded flat-surface wrinkles (issue #453)

The first-ply FE reads a wrinkle's angle but not its size, and ignores
the delamination that starts at the wrinkle. Two
candidates that do see size were scored on the same cases and meshes as
the head-to-head (`validation/size_aware_fe_study.py`; the numbers are
pinned as `size_aware_fe` in the validation ledger):

- **(a) progressive peak** — the peak carried stress of the ply-discount
  progressive-damage solve exactly as `enable_progressive_damage` runs it
  (ramp to 1.8 × the fibre failure strain in the direction of loading,
  15 increments, residual stiffness 0.1), over the same solver's
  pristine coupon;
- **(b) CZM delamination onset** — the load at which the first point of
  any ply interface reaches its mixed-mode interlaminar strength
  (`czm_damage_history.initiation()`, cohesive layers at every
  interface), over the pristine progressive peak and capped at 1.
  Threshold: the bilinear law's own initiation condition, which adds no
  free parameter and is exact and increment-independent because the
  model is linear until then. A later threshold (a fully separated
  point) could not be reached: the Newton solve stops converging one to
  three increments past initiation on these meshes.

Signed error against the measurement; "unsafe" = above +0.5%:

| Dataset (n) | First-ply FE | (a) progressive peak | (b) CZM onset |
|---|---|---|---|
| C Mukhopadhyay, MD compression (3) | +1.0% mean, worst +5.3%, 2 unsafe | +28.0%, worst **+33.8%**, 3 unsafe | +40.4%, worst **+50.2%**, 3 unsafe |
| D Wang, MD compression, run as pairs of embedded wrinkles (4) | +20.9%, worst **+54.4%**, 3 unsafe | +35.8%, worst **+73.9%**, 4 unsafe | +70.3%, worst **+138.7%**, 4 unsafe |
| E Li 2024, UD glass (9) | −1.6%, worst +11.7%, 5 unsafe | −6.7%, worst +10.3%, 2 unsafe | +47.2%, worst **+72.7%**, 9 unsafe |
| *L-WM Krishnappa, wet lay-up UD, embedded (6), quarantined* | −4.0%, worst +11.3%, 3 unsafe | −3.6%, worst **+23.1%**, 2 unsafe | +41.4%, worst **+74.0%**, 6 unsafe |
| M Elhajjar & Shams, tension damage onset, MPa (12) | +52.1%, worst **+223.9%**, 10 unsafe | +174.5%, worst **+535.8%**, 12 unsafe (no peak on 9: see below) | −12.3%, worst **+83.2%**, 4 unsafe |

Dataset M's progressive figure is not a peak load on nine of its twelve
coupons: in tension they were still taking load when the ramp ended, at
3.13% strain, so what is scored is the stress there, and it would move
with another ramp (issue #531). A peak load is not an onset either way:
all twelve coupons are unsafe, the closest by +27%.

Neither measure reaches a worst case of +15% on every set, and on the
multidirectional compression sets both have a worse worst case than the
first-ply FE. In tension (M) the CZM onset has a better one (+83% against
+224%), but is still unsafe on 4 of 12. On Dataset E the progressive
peak stays inside the bar (worst +10%) and the CZM onset is unsafe on all
nine (up to +73%). Dataset E is scored against a supplier's pristine
strength, not a tested pristine laminate, and its signed errors carry
that uncertainty (see the note under the
[head-to-head table](#head-to-head-which-model-when-provisional)). None
of the three tracks wrinkle size: on Dataset E's six fixed-angle
cases (15.8–16.7°, depth ratio 0.026–0.083) the measured knockdown falls
from 0.52 to 0.36, while every FE measure ends within 0.01 of where it
starts. On the multidirectional coupons (C, D) the CZM onset predicts
no knockdown at all: every interface onset, at the wrinkle or elsewhere,
lies above the pristine coupon's own peak, so every knockdown caps at 1.
A near-flat coupon first initiates at a loaded end of the model, where
the uniform end displacement meets the free edge (536 MPa on C, 1486 MPa
on D): a boundary-condition artefact. Away from the ends it holds out to
2563 and 3501 MPa. Since issue #465 the analysis records where the onset
is, warns when it sits within one laminate thickness of a loaded end,
and reports the gauge-section onset (`CzmDamageHistory.gauge_initiation`),
which is what this study scores. Mesh: over the gauge section the CZM
onset converges (within 4% on doubling `nx`, checked with the mesh of
version 1.5); E is scored at `nx = 48` because its head-to-head mesh is
too coarse for it. The multidirectional progressive runs (C, D, M and
their pristine coupons) report `converged = False`: the equilibrium loop
hit its iteration cap on post-peak increments.

**Scope exclusion.** For an embedded wrinkle under flat surfaces
WrinkleFE offers no FE strength path: the analytical knockdown is the
only strength number to carry, with margin. `FE_STRENGTH_CAVEAT` says
so. The per-increment CZM damage record (`czm_damage_history`) stays
available as a delamination diagnostic, not as a strength prediction.

### Head-to-head: which model, when (provisional)

The tables above mostly score each dataset with the one model that
applies to it. Section 4 of `validation/strength_error_summary.py`
(issue #433) instead runs **every applicable model on every strength
dataset**, on the same cases. The FE on Datasets C and E is given exactly
the inputs the analytical model gets: same amplitude, wavelength,
envelope, layup and material, at the default interfaces and
through-thickness decay. The shapes without a mesh (D, H, I and M) run on
the ledger's `fe_recipe`, the nearest geometry that has one, and Datasets A
and B have no FE recipe. Per-case values, with the wrinkle angle, are
in `validation/head_to_head_cases.csv`.

| Dataset | Analytical | Gate | FE LaRC05 (first ply) |
|---|---|---|---|
| A Elhajjar, MD compression (30) | +13.1% mean, 23 unsafe, worst +53.3% | — | not run |
| B Elhajjar, MD tension (30) | −11.4%, 5 unsafe, worst +16.5% | — | not run |
| C Mukhopadhyay, MD compression (3) | −2.6%, 1 unsafe, worst +2.4% | — | **+1.0%**, 2 unsafe, worst +5.3% |
| C Mukhopadhyay, MD tension (3) | **−4.2%**, 0 unsafe | — | −15.7%, 0 unsafe |
| C Mukhopadhyay, onset (2) | +5.9%, 1 unsafe, worst +17.1% | — | +13.2%, 2 unsafe, worst +22.5% |
| D Wang, MD compression (4) | **+9.5%**, 4 unsafe, worst +11.6% | — | +20.9%, 3 unsafe, worst +54.4% (not the coupons' geometry) |
| E Li 2024, UD glass (9) | −8.4%, 1 unsafe, worst +6.9% | +0.2% *(fitted)* | −1.6%, 5 unsafe, worst +11.7% |
| F Li 2025, UD glass (6) | −58.2%, 0 unsafe | +0.4% *(fitted)* | −54.9%, 0 unsafe |
| H Shi, UD carbon (3) | **−9.8%**, 1 unsafe, worst +1.3% | −63.4% *(blind, moulded preset)*, 0 unsafe | −40.0%, 0 unsafe |
| H Shi, MD compression (3) | −7.0%, 0 unsafe | — | **−0.1%**, 1 unsafe, worst +15.0% |
| I Calvo, MD tension (1) | **−4.0%** | — | −29.2% |
| M Elhajjar & Shams, MD tension (9) | **−2.2%**, 4 unsafe, worst +11.5% | — | −50.4% (vs the ultimate); onset: +68.3%, 9 unsafe, worst +224% |
| M Elhajjar & Shams, UD tension (4) | **+2.8%**, 4 unsafe, worst +3.4% | — | −63.0% (vs the ultimate); onset (3): +3.2%, 1 unsafe, worst +71% |
| J Thor, quasi-isotropic compression (2) | +7.0%, 1 unsafe, worst +20.2% | — | +8.1%, 2 unsafe, worst +14.5% |
| J Thor, UD carbon (2) | −16.6%, 0 unsafe | −12.6% *(blind)*, 0 unsafe, worst −0.4% | −18.6%, 0 unsafe |
| J Thor, UD carbon, tension (1) | −44.8% | — | −56.4% (vs the ultimate) |
| K Pilato, near-UD carbon (5) | −20.3%, 0 unsafe | −13.0% *(blind)*, 0 unsafe, worst −9.2% | **−15.1%**, 0 unsafe |
| *L Krishnappa, wet lay-up UD carbon (18), quarantined* | −31.7%, 0 unsafe, −48% … −7% | −42.8% *(blind)*, 0 unsafe, worst −10.8% | −18.6%, 3 unsafe, worst +11.3% (embedded mid-plane wrinkles) |

Mean signed error; "unsafe" counts cases predicted above the
measurement. "—" means the gate is UD-scoped and has no
multidirectional form. Dataset L is quarantined (issue #445) and does
not feed the guidance below.

Two things to know about the UD rows:

- **Dataset E's measured knockdowns are strengths over 1216 MPa**, the
  compressive strength in the source papers' material table. It is the
  prepreg supplier's value on 2 mm coupons. No pristine laminate of the
  tested thicknesses (4.2, 6.3 and 8.4 mm) was tested, and the paper
  itself shows a thickness effect, so E's signed errors are less
  certain than those of a dataset with a tested pristine laminate, such
  as F (335.5 MPa, measured). Until December 2026 E was divided by
  830 MPa, a value in neither paper; on that basis the kink-band and the
  FE read −37.4% and −32.8% here.
- **The blind gate column is the moulded preset, refitted to those
  knockdowns.** It is unsafe on none of the 10 pooled carbon cases (−82%
  to −0.4%); fitted to the ÷830 values it was unsafe on 7 of them, by up
  to +97%. The vacuum-bag preset on the same cases is unsafe on all 10
  (+22% to +179%).

Split by severity, multidirectional compression (A, C, D, H, J) reads:

| Peak angle | Analytical | FE LaRC05 (C, D, H, J) |
|---|---|---|
| < 10° | 3 cases, −4.4% mean, 1 unsafe, worst +2% | 3 cases, +1.1%, 2 unsafe, worst +5% |
| 10–20° | 24 cases, +14.4%, 19 unsafe (8 by more than 20%), worst +53% | 5 cases, +6.8%, 4 unsafe, worst +25% |
| ≥ 20° | 15 cases, +5.5%, 9 unsafe (1 by more than 20%, 1 at +20.2%), worst +38% | 4 cases, +16.3%, 2 unsafe, worst +54% |

The angle no longer sorts the misses. The bending bound, which reads the
height and not the angle, sets 34 of these 42 predictions, and most of the
large ones are the weak group of shallow rod-made wrinkles.

**Provisional guidance.** Confidence reflects the number of independent
sources behind each row, not the size of the errors.

Every row rests on prepreg laminates. No row covers wet lay-up, infusion or RTM: an analysis that states one of those processes carries the out-of-scope warning (issue #445; see "`manufacturing_process`" above).

| Case | Use | Evidence | Process route (as stated) | Confidence |
|---|---|---|---|---|
| Multidirectional compression, embedded wrinkle (`graded`) or a mild wave the kink band sets | Analytical. −9% to +2% on Mukhopadhyay, −6% on Thor's short wave; FE within −4% to +5%. | 4 cases, 2 labs | Prepreg: autoclave (J); C not stated | **Moderate**: few cases, no margin fitted |
| Multidirectional compression, wrinkle over a rod (`rod`) | Analytical with the bending bound, **with the regime's margin (0.718)**. 21 of 30 within 20%, 9 more than 20% unsafe, by up to +53%. The deepest four are within −8% to +18%; the misses are shallow wrinkles whose strengths split into two groups. | 30 cases, 1 lab, lengths estimated | Prepreg: hot press (A) | **Low–moderate** |
| Multidirectional compression, surface dent or hump (`dent`, `hump`) | Analytical with the bending bound: −11% to +9% on five dents, +11% to +12% on two humps. Do not enter one as `graded` (up to +117% unsafe on the same dents). FE on `tool_flat` ran from −16% to +15% on Shi's three. | 7 cases, 2 studies sharing layup, coupon size and nominal depths (D, H) | Prepreg: autoclave (D); H not stated | **Low–moderate**: nominal depths, shapes assigned with the strengths known |
| Multidirectional compression, severe whole-thickness wave (`uniform`, e/t ≥ 0.15) | The lower of the analytical knockdown and FE on the measured profile, with margin: +20% and +14% on Thor's long wave (+56% without the bending bound). See [the bending-mode investigation](bending_mode_investigation.md). | 1 case | Prepreg: autoclave (J) | **Low** |
| Multidirectional tension, ultimate | Analytical two-mechanism: 38 of 43 within 20%, none more than 20% unsafe, mean −9%. Give a strip or a rod wrinkle its own shape. The fading through the thickness was not measured on the 39 rod-made coupons and the predictions are sensitive to it, so above 20° the agreement is in-sample: keep the margin (0.915). | 43 cases, 3 labs; 34 above 20°, all from one lab | Prepreg: hot press (B, M); C, I not stated | **Moderate** below 20°, **Low** above |
| UD tension, ultimate | Analytical two-mechanism, with margin: +2% to +3% (unsafe) on four rod-made wrinkles, −45% on one whole-thickness wave. | 5 cases, 2 labs, in-sample | Prepreg: hot press (M), autoclave (J) | **Low** |
| Tension, damage onset | No reliable predictor. First-ply FE is an onset estimate only: −32% to +224% on the 12 Dataset M coupons, unsafe on 10, and +4% and +23% on Mukhopadhyay's 2. The analytical onset estimate is unvalidated and flagged in the output: on Dataset M it is above the measurement on all nine multidirectional coupons (up to about +260%) and 94–98% below it on the UD ones (issue #463). | 14 cases, 2 labs | Prepreg: hot press (M); C not stated | **Low** |
| UD glass compression | Penetration gate, on the material and cure it was fitted to. On the vacuum-bag laminate (F) the kink-band and FE are both far too conservative (means −58% and −55%). On the moulded one (E), scored against a supplier's pristine strength rather than a tested laminate, the kink-band is within 20% on all nine (mean −8%, one unsafe at +7%) and FE runs from −29% to +12%, unsafe on 5. FE ignores wrinkle depth on both. | 15 cases, 1 group, in-sample | Prepreg: hot press (E), vacuum bag (F) | **Fit only**  |
| UD carbon compression (not wet lay-up) | The lower of the analytical knockdown and FE on the specimen's measured geometry. FE is conservative on all 10: −11% to −21% on Thor and Pilato and −39% to −41% on Shi. The kink band with its UD strain budget read from the material card (S12/Xc, issue #451) is a conservative screen on Thor's and Pilato's whole-thickness waves (−10% to −23%, never unsafe). On Shi's surface dents the averaged kink band and the bending bound give +1% to −23%. None of the 10 is an embedded wave that repeats along the specimen, on which the averaged kink band reads lower. Not the gate presets as shipped: on these 10 cases the vacuum-bag preset is unsafe on all (up to +179%) and the moulded preset on none (−82% to −0.4%), so the answer depends on which glass laminate a preset was fitted to. Re-fitting the moulded preset's `gamma_Y` to one wrinkled test is unproven: within 10% on Pilato (mean 5%), −26% to +14% on Shi, −24% / +13% on Thor's two cases. For an embedded wrinkle with flat surfaces FE does not see the wrinkle's size on the UD glass sets: it is conservative on F and runs from −29% to +12% on E. The two size-aware FE candidates of issue #453 did not change that (see [above](#size-aware-fe-candidates-embedded-flat-surface-wrinkles-issue-453)). Wet lay-up is outside this row (issue #445): on the quarantined Dataset L, FE ran from −48% to +11% and the one-test gate was up to +78% unsafe. | 10 cases, 3 labs | Prepreg: autoclave (J); H, K not stated | **Low**: issues #435, #445  |

Caveats on the FE column:
- Datasets A and B have no FE column. Until December 2026 it read −3% to
  +9% on A and −15% on average on B, against strengths that did not match
  the source's figure and on a whole-thickness wave, which the coupons do
  not have. That agreement is withdrawn.
- On Dataset D the FE runs the pairs of embedded wrinkles ("convex",
  "concave") the coupons were first read as. They are surface humps and
  dents. The two meshes give the same retention, so the FE does not
  reproduce the difference Wang measured (0.677 against 0.419 at 20% of the
  thickness), which the bending bound explains.
- The cases of Datasets E and F are run at 16 elements along the length, all
  others at 48 or more. On four laminates checked at 48, 72 elements moved
  the retention by at most 1 point. Sixteen is too coarse for Dataset E: at
  48 elements its nine retentions are 4 to 15 points lower, and all nine are
  then below the measurement, by 2% to 36%.
- In tension the FE is a first-ply quantity. Against a measured ultimate
  (C tension, I, J tension, M) its conservatism is partly by construction;
  against a measured damage onset (Dataset M) it was unsafe on 10 of 12
  coupons, −32% to +224%.

## Severity bands

The values below are transcribed from `_SEVERITY_BANDS` in
{mod}`wrinklefe.io.export`, which remains the authoritative source — the
NCR summary produced by `build_analysis_summary` / `recommend_disposition`
is generated from that table, not from this page.

A wrinkle is scored on two metrics: the residual-strength fraction (the
analytical knockdown) and the damage index *D*. **The worst (lowest) tier
from either metric governs.** `recommend_disposition` reports which one
did, in `governed_by`.

| Severity | Residual strength (knockdown) ≥ | Damage index D < | Recommended path | Required approvals |
|----------|--------------------------------|------------------|------------------|--------------------|
| Negligible | 0.97 | 0.05 | Candidate for USE-AS-IS, contingent on confirming residual strength ≥ design allowable for the affected location. | Originating/Design Engineering |
| Minor | 0.90 | 0.20 | USE-AS-IS with documented stress justification, or a cosmetic blend/local rework if the wrinkle is surface-accessible. | Design Engineering; Quality |
| Moderate | 0.75 | 0.40 | Engineering disposition required: REPAIR per an approved scheme, or USE-AS-IS only if a positive margin of safety is demonstrated by substantiating analysis or test. | Design Engineering; Stress; Quality |
| Major | 0.50 | 0.65 | REPAIR or REWORK per a qualified procedure with full MRB substantiation. Customer/DER concurrence is likely required. | Design Engineering; Stress; Quality; Customer/DER |
| Severe | 0.0 | 1.01 | REJECT — SCRAP, or major REPAIR only under an engineering-approved, fully substantiated scheme. Mandatory customer/DER review. | Design Engineering; Stress; Quality; Customer/DER; Program Management |

`recommend_disposition(knockdown, damage_index, loading=…)` returns the
band label, the recommended path, the required approvals, a rationale
naming the governing metric, and `is_final: False`. Passing `loading`
annotates the rationale only — compression is called out as the more
severe of the two in-plane loads covered, tension as the more tolerant
one — it does not move the band.

### Load cases that are not assessed

Every strength number and severity band here is for fibre waviness under
**in-plane compression or tension**. Interlaminar (short-beam) shear,
bending loads and porosity are not assessed. The NCR summary says so above
its recommended disposition.

A result that is mild in compression can be severe in interlaminar shear.
Li et al. (2027) measured short-beam strength losses of up to 69% in
unidirectional glass/epoxy with an embedded wrinkle. Among wrinkles of the
same height the longest and shallowest lost the most, the reverse of the
order the compression models here give.

The other direction matters as much: **a passing short-beam shear test does
not clear a wrinkle.** One wrinkle design that lost about 3% in that
short-beam test lost about 55% in compression in Dataset E. (Six
configurations are shared by the two studies. Dataset E's compression
baseline is the prepreg supplier's strength on 2 mm coupons, not a test
of the 8.4 mm laminate, so part of that 55% may be a thickness effect.)

The data are on the [short-beam shear](short_beam_shear.md) page.

These are trends from one study, with designed rather than measured wrinkle
geometry and a pristine strength taken from earlier work. They show that the
order of severity depends on the load. They are not a knockdown to apply.

Source: Li, X., Zhang, L., Li, Y., Guo, X., Ge, J., Liang, J. & Zhang, Y.
(2027). The coupling effects of wrinkle size and material thickness on
interlaminar shear strength of unidirectional glass fiber-reinforced
composites. *Acta Mechanica Sinica* 43:760364.
<https://doi.org/10.1007/s10409-026-60364-x>

## Scope and authority

The severity bands are generic engineering guidance, not a disposition.
The scope note carried in `wrinklefe.io.export` states it directly:

> Scope/authority note: the recommendation produced here is *decision
> support only*. It does not constitute a final disposition. Severity
> thresholds below are generic engineering guidance and MUST be
> superseded by the program-specific allowables, drawing requirements,
> and process specifications that the Material Review Board (MRB)
> applies. The qualified MRB reviews, may modify, and approves the final
> disposition.

Every NCR validation summary produced by `build_analysis_summary` carries
the same language on its face:

> This validation summary was prepared with WrinkleFE decision-support
> tooling and is intended as an attachment to a Nonconformance Report.
> The analysis and recommendation are advisory and do not constitute a
> final material disposition. A qualified Material Review Board must
> review, may modify, and formally approve the disposition.

and on the disposition block itself:

> Decision support only. The Material Review Board reviews, may modify,
> and approves the final disposition against the controlling drawing and
> program allowables.

An acceptance limit attached to a summary carries its own note:

> Decision support only. This limit is advisory and is superseded by the
> program-specific allowables, drawing requirements, and process
> specifications applied by the MRB. This limit is for the analysed load
> only: it says nothing about interlaminar shear, bending loads or
> porosity.

## Where these numbers end up

- **The NCR attachment.** `wrinklefe.io.build_analysis_summary` assembles
  the wrinkle geometry, the laminate, the engineering results, the cited
  criteria and the recommended (non-binding) disposition into a
  structured summary; `export_summary` writes it as Markdown, JSON or
  PDF. Pass it the configuration (`config=`) and the result's warnings
  (`warnings=result.validity_warnings()`): it then lists every setting
  that sets the numbers and prints the warnings above them. It
  deliberately carries no QMS/admin fields (NCR number,
  part/serial, work order, MRB sign-off) — that paperwork lives on the
  NCR itself.
- **The acceptance limit.** `wrinklefe critical` (or `find_critical_value`)
  produces the limit; it is attached to a summary through the
  `critical_limit` argument, and only when it was derived for the *same*
  configuration the results came from.
- **A worked end-to-end run** — measure, configure, run, read, invert,
  export — is on the [tutorial](tutorial.md) page.
