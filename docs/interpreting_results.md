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
near-unidirectional laminate (at least 87.5% 0° plies) on any morphology
except `graded` takes its strain budget from the material card instead,
`gamma_Y_eff = S12 / Xc`, and between 40% and 87.5% the two are blended
(issues #451 and #569; see "UD laminates: which kink-band budget"
below). On a
whole-thickness wave it is the lower of that and the
eccentric-column bending bound (issues #452 and #565; see
"`governing_bound`" below). In tension it is the *ultimate* fibre-failure knockdown taken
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
such a layup reads 1.000 for any wrinkle, or the bending bound of a
whole-thickness wave if that is lower. Either way the misalignment of its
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
  240%, and 94% to 98% below it on the UD ones. The structured results
  JSON (`wrinklefe.io.results`, or `--json-schema structured` on the
  CLI; currently schema 1.9) flags it
  (`analytical_onset_validated: false` and `analytical_onset_caveat`,
  since schema 1.7);
- a UD compression prediction that is scale-aware. The angle-based
  models are scale-invariant: at a fixed misalignment angle they cannot
  reproduce the dependence on through-thickness penetration. For
  unidirectional laminates set `AnalysisConfig.penetration_gate` (or
  `wrinklefe analyze --gate …`) so the knockdown comes from the
  (θ, D/T, z) penetration-gate model instead. The gate is **UD-scoped** —
  do not apply it to multidirectional or blocked laminates. It is also
  **material-scoped**: the shipped presets were fitted to one S-glass
  prepreg and do not transfer to new UD carbon. On the same 10 carbon
  cases the vacuum-bag preset is unsafe on all 10 (up to +179%) and the
  moulded preset on none: it is 9% to 82% conservative on nine and
  matches the tenth (+0.3%).
  Whether re-fitting its `gamma_Y` to one wrinkled test of a new
  material is enough is **unresolved**: it predicted one carbon set's
  other cases within 10%, missed two others by up to −26% and −23%, and
  failed on a quarantined wet lay-up set (up to +78%). See [Validation](validation.md)
  ("Gate transfer to new materials").

### UD laminates: which kink-band budget

Without a gate, the compression knockdown of a unidirectional or
near-unidirectional laminate (at least 87.5% 0° plies) depends on which
kink-band strain budget its morphology selects (issue #451):

| Morphology | Budget (`gamma_Y_eff`) | On validation data |
|---|---|---|
| any except `graded` (peak-angle cross-section) | `S12 / Xc` from the material card | Thor and Pilato whole-thickness waves: −10% to −23%, never unsafe; Shi's one-sided troughs as `tool_flat`: −59% to −71% |
| `graded` (averaged over the wrinkle profile) | the layup model's 0.032 for UD | Hsiao & Daniel −22%; Krishnappa embedded −7% to −34% (quarantined); Shi's one-sided troughs entered as `graded` (the wrong shape, the ledger recipe before issue #461): +0.2% to +26% |

- **The card's `S12` and `Xc` now set the UD answer** on the peak-angle
  path. Use measured values for the material: a card whose `Xc` is a
  vendor value well above the coupon's pristine strength gives too small
  a budget, which errs conservative.
- **Pick the morphology that matches the wrinkle.** `uniform` for a wave
  through the whole thickness; `graded` for an embedded wrinkle with
  flat surfaces; `tool_flat` for a one-sided surface trough (see
  "One-sided surface troughs" below). `graded` uses a different budget
  and a different angle measure (profile-averaged against peak), so on
  UD it can differ substantially from the other two.
- `AnalysisResults.gamma_Y_eff` reports the budget the run used.
  Multidirectional laminates (at most 40% 0° plies in the validation
  set) keep the layup confinement model on every path.
- **Between 40% and 87.5% 0° plies the budget is interpolated, and no
  test checks it** (issue #569). On the peak-angle path it passes
  linearly from the layup model to `S12 / Xc`; on the `graded` path the
  layup model's block penalty fades out, up to 0.032. The two ends are
  set by the gap in the validation layups (none lies between 40% and
  88.9%), not fitted. The blend replaced two switches, at 75% 0° plies
  and at pure UD, where one ply changed the knockdown by 0.24 and 0.12.
  Treat a knockdown in this range as an interpolation between two
  validated ends, and check it against FE or test.

### `damage_index` — a reporting-only severity scalar

`AnalysisResults.damage_index` (the interlaminar damage index *D*, 0 =
pristine, 1 = full loss of load-carrying capacity) is computed from the
amplitude, the peak misalignment angle and the morphology factor; a
multi-wrinkle run takes the worst of its wrinkles. It is
**for reporting only and is not used in the knockdown computation** — no
strength number is derived from it. It matters downstream because the
severity banding below reads it as a second, independent metric.

### `load_path_eccentricity_ratio` and `bending_dominated` — is the knockdown in its regime?

`AnalysisResults.load_path_eccentricity_ratio` is e/t: how far the wrinkle
moves the laminate's load path, as a fraction of the laminate thickness.
- **e** is the largest offset of the section's axial-stiffness-weighted
  centroid from the straight line joining its values at two end
  sections. For a single wrinkle the two sections are 1.5 wavelengths
  either side of its centre, so the value does not depend on the model
  length `domain_length` (issue #564; a wave with no envelope used to
  read 0.08 to 0.17 depending on where the model was cut). For a
  multi-wrinkle layout (`wrinkles`) they are the ends of the model, and
  the value still changes with a `domain_length` that cuts through the
  waves.
- It is measured on the ply boundaries the FE mesh is built on, in about
  a millisecond and without a solve, so analytical-only runs report it too.
- `load_path_eccentricity_mm` is the same offset in millimetres.

Typical values:

| Wrinkle | e |
|---|---|
| Whole-thickness wave (both surfaces wavy) | about its amplitude |
| One-sided surface trough over a flat tool face (`tool_flat`) | about half the trough depth |
| Embedded wrinkle with flat outer surfaces | close to zero (exactly zero on UD) |

The offset is measured on the modelled geometry, so a one-sided trough
shows up only if it is modelled with one surface free: as `tool_flat`,
not `graded` (see "One-sided surface troughs" below).

`bending_dominated` is `True` for a **compression** analysis with
e/t ≥ 0.10. At that point the section bends as well as kinks, and the
angle-based kink-band knockdown does not represent that.

On measured cases (issue #439):
- **Below 0.10** (39 cases), the deployed analytical model was never more
  than 15% unsafe.
- **Above 0.15** (8 cases, Shi's one-sided troughs on their `tool_flat`
  geometry, issue #461), the kink-band is unsafe on 6, by up to +52%
  (Thor's wave 1; +15% with the bending bound below). First-ply FE on
  the specimen's own wrinkle geometry ran from −39% to +16% there,
  unsafe on 4.

### `governing_bound` — the bending bound on whole-thickness waves

What happens next depends on whether the wave runs through the whole
thickness. `whole_thickness_wave` is `True` when **both** outer surfaces
follow the load path: at the section where the offset e is largest, each
surface has moved, the same way, by at least half of e. It is measured
on the same generated ply boundaries as e, so it works for every
morphology, decay setting and multi-wrinkle layout:

| Wrinkle | Surfaces at the offset | `whole_thickness_wave` |
|---|---|---|
| `uniform`, or `graded` with a `decay_floor` that keeps the surfaces wavy | both move by about e | `True` |
| `tool_flat` (a face pinned flat by the tool: a one-sided trough) | one moves about 2e, the pinned one 0 | `False` |
| `graded` (floor 0), `stack`, `convex`, `concave`, `tool_flat` pinned on both faces, multi-wrinkle specs | both flat | `False` |

**A whole-thickness wave** (`bending_bound_applied`) is treated as an
eccentric column (issue #452), whether or not it is flagged
bending-dominated (issue #565). The far-field load runs
a distance e from the centroid of the section at the wrinkle, whose
thickness is t_c, so the outer fibres reach the pristine strength at

```text
bending_knockdown = (t_c / t_0) / (1 + 6 e / t_c)
```

and `analytical_knockdown` becomes the lower of `kink_band_knockdown`
(the angle-based value, or the penetration gate's when one is
configured) and `bending_knockdown`. `governing_bound` says which one
won: `"kink_band"` or `"bending"`. On the measured whole-thickness waves
in this regime:

| Case | e/t | Measured | Kink-band | With the bound |
|---|---|---|---|---|
| Thor quasi-isotropic, wave 1 (J-QI-1) | 0.25 | 0.347 | +52.1% | **+15.1%** (bending governs) |
| Elhajjar A = 0.73 mm | 0.31 | 0.320 | +29.6% | **+10.4%** (bending governs) |
| Elhajjar A = 0.61 mm | 0.25 | 0.350 | +18.5% | **+13.1%** (bending governs) |
| Elhajjar A = 0.24–0.49 mm (3 cases) | 0.10–0.20 | 0.37–0.47 | +1.0% … +12.1% | unchanged (kink-band governs) |
| Thor UD, wave 1 (J-UD-1) | 0.25 | 0.252 | −10.0% (UD budget, issue #451) | unchanged (kink-band governs) |

The bound is a screening bound, not a validated allowable. It is
homogeneous-section beam theory with no column-stability (P-delta)
amplification, and it still leaves Thor's wave 1 15% unsafe. Check it
against FE on the measured wrinkle profile.

**A bending-dominated wrinkle that is not a whole-thickness wave** (a
one-sided trough, like Shi's Dataset H, modelled as `tool_flat`) gets no bound:
the eccentric-column formula did not explain its measured knockdown,
which points to a local effect under the trough. The kink-band knockdown
stands, `governing_bound` is `"kink_band"`, and the advice is to prefer
FE on the measured profile. The trough has to be modelled with its free
surface for any of this to happen: see the next section.

The bound is compared at every eccentricity, so the knockdown is
continuous in the amplitude (issue #565; until then it switched on at
e/t = 0.10, and a long wave with a small peak angle stepped down by up
to 16 points as it crossed that value). The threshold now only sets the
`bending_dominated` flag. Below it the bound governs only where the
kink-band knockdown is mild for the eccentricity: long waves with a
small peak angle. None of the 18 whole-thickness
validation cases below 0.10 is of that kind: the kink-band value is the
lower of the two on every one, so no validated prediction changed. A
result the bound sets below the threshold says so ("Bending bound
governs"), is marked as an unvalidated screening value, and takes the
bending regime's validation margin. In tension `governing_bound`,
`kink_band_knockdown` and `bending_knockdown` are `None` and nothing
changes: an axial pull straightens the wave rather than bending it
further, and the evidence is compression only. Tension analyses still
report e/t and `whole_thickness_wave`.

The text summary (a `Governing bound:` line and the bending warning),
the results JSON (`analytical` block, since schema 1.5), the NCR summary and
the app carry the same information. The warning text differs by case:
`BENDING_BOUND_CAVEAT` when the bound was applied,
`BENDING_REGIME_CAVEAT` (prefer FE) when it was not
(`wrinklefe.core.eccentricity`).

### One-sided surface troughs: model them as `tool_flat`

`bending_dominated` is measured on the geometry you modelled, not on the
part (issue #461). Choose the morphology by what the outer surfaces do:

| Wrinkle | Outer surfaces | Morphology |
|---|---|---|
| Embedded | both flat | `graded` (decay floor 0), or `stack` / `convex` / `concave` |
| A wave through the whole thickness | both wavy | `uniform` |
| A one-sided surface trough (or hump) over a flat tool face | one follows the wrinkle, the tool face stays flat | `tool_flat`, `surface_pocket_side` set to the tool face |

**Do not model a one-sided trough as `graded`.** `graded` with
`decay_floor=0` keeps both outer surfaces flat, which is what an
embedded wrinkle is. On a UD laminate the centroid of a section with
flat surfaces sits exactly midway between them, so e/t is 0 at any
amplitude. On a multidirectional laminate only the shift of stiff plies
against compliant ones moves it. Shi's troughs (Dataset H) show the gap.
The validation ledger itself scored them as `graded` until issue #461
corrected its recipe to `tool_flat`, after these errors were known,
because the specimens are one-sided (see
[Validation](validation.md), "Dataset H"). Errors are against the
measured knockdown; positive is unsafe:

| Shi case (depth / thickness) | `graded` (the ledger recipe before issue #461) | `tool_flat` (flat bottom, 10-ply ramp; the ledger recipe now) |
|---|---|---|
| H-UD-10 (0.10) | e/t 0.000, not flagged, +0.2% | e/t 0.050, not flagged, −58.9% |
| H-UD-20 (0.20) | e/t 0.000, not flagged, +11.8% | e/t 0.100, **flagged**, −68.4% |
| H-UD-30 (0.30) | e/t 0.000, not flagged, +25.9% | e/t 0.150, **flagged**, −71.0% |
| H-MD-10 (0.10) | e/t 0.013, not flagged, +5.8% | e/t 0.056, not flagged, −42.1% |
| H-MD-20 (0.20) | e/t 0.026, not flagged, +55.6% | e/t 0.113, **flagged**, −22.4% |
| H-MD-30 (0.30) | e/t 0.040, not flagged, +115.2% | e/t 0.170, **flagged**, +5.0% |

The 10% troughs are not flagged on either morphology. On `graded` the
analytical model was within +6% on them; on `tool_flat` it is 42% to
59% conservative.

**Why the kink-band errs so far on the conservative side here.** On
one-sided troughs it is usually excessively conservative, for two
reasons:
- It applies the trough's peak misalignment angle to the whole cross-section
  (on the 20% UD trough the effective angle equals the 23.5° peak),
  although the misalignment fades to nothing toward the flat tool face.
- It does not credit the straighter plies near that face with the load
  the wavy plies shed: on a UD section every ply is knocked down alike.

First-ply FE on the measured profile resolves both effects and is
closer: −16% to +15% on the multidirectional half, −39% to −41% on the UD
half. The kink-band is not always conservative here: the deepest
multidirectional trough is 5% unsafe. The warning a flagged trough
gets says all of this, and still advises FE on the measured profile.

**Scope: no closed-form strength prediction for one-sided troughs**
(issue #461). WrinkleFE offers no validated closed-form knockdown for a
one-sided surface trough in compression:
- The kink-band reads only the peak angle. On Shi's six troughs,
  modelled as `tool_flat`, it is 22% to 71% conservative on five and 5%
  unsafe on the deepest multidirectional one.
- The eccentric-column bending bound covers waves through the whole
  thickness only, not troughs.
- The evidence is one laboratory's six cases (Dataset H). A model or
  bound for the trough needs a second laboratory's one-sided-trough
  strengths, and none is known yet.

Until then, model the trough as `tool_flat` with the tool face pinned,
read the bending flag, and use FE on the measured profile. Treat the
analytical knockdown as a screen only: usually far too conservative,
and not always conservative.

Other choices for the same troughs:
- `uniform` flags all six (e/t 0.10 to 0.30), but as whole-thickness
  waves, so it applies the eccentric-column bound, which was not
  validated on troughs. The kink-band governs there, with the same
  errors as `tool_flat`.
- `graded` with `wrinkle_z_position` at exactly 1.0 (or 0.0) centres the
  decay on a surface and leaves that surface wavy. That flags the 20% and
  30% troughs (e/t 0.10 to 0.16), but the knockdown stays the `graded`
  one (+13% to +117%). Any position strictly between 0 and 1 keeps both
  surfaces flat and flags nothing.
- `tool_flat` with `surface_pocket_side="both"` pins both faces flat, so
  it reads like `graded`. So do `stack`, `convex` and `concave`.

**Why the trough is not detected on `graded`.** A trough entered as
`graded` has the inputs of an embedded wrinkle, and measured embedded
wrinkles cover the same ranges:
- amplitude / thickness: Krishnappa's mid-plane L-WM-4-3, 0.207; Shi's
  20% trough, 0.200;
- amplitude / wavelength and peak angle: Li's S-M-3, 0.093 and 30°;
  Shi's 20% trough, 0.069 and 23.5°.

Any threshold that warned on Shi's 20% troughs would also warn on
embedded wrinkles, which are not bending-dominated. The one thing that
separates the two is whether an outer surface follows the wrinkle, and
the morphology is where you state that. The app's **Morphology** help
and the CLI's `--morphology` help say so
(`wrinklefe.core.eccentricity.ONE_SIDED_TROUGH_ADVICE`).

**Setting up `tool_flat` for a trough:**
- `amplitude` is the trough depth.
- `surface_pocket_side` is the face that stays flat on the tool.
- `surface_transition_plies` is about the number of plies the trough
  fades out over (10 of 20 for Shi). It also bounds the amplitude:
  `amplitude ≤ 0.8 · surface_transition_plies · ply_thickness / nz_per_ply`.
  The default of 2 rejects a trough deeper than 1.6 plies, and the error
  message names the ply count needed. With only the bottom face pinned
  the ramp squeezes the shallower trough lobe instead of the crest, and
  the bound is divided by its depth fraction τ (issue #469).
- On a UD laminate e/t is depth / (2 · thickness), so the flag comes on
  at a depth of 20% of the thickness. Shi's 20% UD trough sits on that
  line (e/t 0.10001), so a slightly shallower one is not flagged. On
  Shi's multidirectional layup the flag comes on a little earlier.

What you then get is the `BENDING_REGIME_CAVEAT` warning (no bound,
prefer FE) and the peak-angle kink-band knockdown, which `tool_flat`
shares with `uniform`; on Shi's troughs, the `tool_flat` column of the
table above, which is what the validation scores. Follow the warning
and run FE on the measured profile.

### `manufacturing_process` — is the laminate in the validated scope?

Set `AnalysisConfig.manufacturing_process` (CLI `--process`, app
**Manufacturing process**) to how the laminate was made:
`prepreg_autoclave`, `prepreg_press`, `prepreg_vacuum_bag`, `rtm`,
`infusion`, `wet_layup`, `other`, or `unspecified` (the default).

The knockdown models have been validated only on laminates made by the
routes a validation dataset documents: prepreg cured in an autoclave
(Elhajjar, Wang, Thor), in a hot press or closed mould (Elhajjar,
Elhajjar & Shams, Li 2024) and under a vacuum bag (Li 2025). The other
datasets do not state their route, so they add nothing to the scope.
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

### `validation_margin` — how far to discount the knockdown, by regime

The results JSON (`validation_margin` block, since schema 1.6) and the NCR
summary (all three formats) report, next to `analytical_knockdown`, the
**validation margin** that applies to it, the regime it comes from and
the number of validation cases behind it (issue #455). Reporting only:
no knockdown changes, and the severity banding still reads the
unmargined value.

**Definition.** The margin *m* is the factor to multiply the predicted
knockdown by so that 95% of the validation cases in the same regime
would have been conservative:

> measured knockdown ≥ *m* × predicted knockdown, for 95% of the regime's cases.

So *m* is the 5% quantile of measured / predicted, capped at 1 (a
margin never raises a knockdown). The report gives the margined
knockdown *m* × `analytical_knockdown` alongside.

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
- **Bending regime.** `bending_dominated` (compression only; see above).
  For each validation case it is measured on the specimen's own wrinkle
  geometry, which is the case's knockdown recipe. For Dataset H's
  one-sided troughs that is `tool_flat` since issue #461 (before it, a
  separate `eccentricity_recipe` supplied that geometry, because the
  knockdown recipe was an embedded profile).

**Fitting method, and why not a normal.** The residuals are fat-tailed
and often multi-modal. On the kink-band UD cases measured / predicted
runs from 1.1 to 3.4. On the multidirectional tension cases it falls in
two clusters. A normal fitted to such a sample puts the 5%
quantile in the wrong place. It is too high when a minority of cases
sits far on the unsafe side, because it averages them into a symmetric
bell. It is too low when two tight clusters are read as one wide one.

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
| kink-band · compression · UD-dominated · not bending-dominated | 14 | **1.00** | 1.188 | 0.961 | 1.200 |
| kink-band · compression · multidirectional · not bending-dominated | 17 | **1.00** | 1.001 | 0.917 | 1.017 |
| two-mechanism · tension · multidirectional | 20 | **0.908** | 0.908 | 0.878 | 0.902 |
| kink-band · compression · UD-dominated · bending-dominated | 3 | insufficient evidence | — | — | 1.111 |
| kink-band · compression · multidirectional · bending-dominated | 8 | insufficient evidence | — | — | 0.869 |
| penetration gate · compression · UD-dominated | 6 | insufficient evidence | — | — | 0.866 |
| two-mechanism · tension · UD-dominated | 4 | insufficient evidence | — | — | 0.970 |
| progressive damage (crack band) · compression · UD-dominated | 3 | insufficient evidence | — | — | 0.880 |
| FE first-ply retention (LaRC05), any regime | 0 | insufficient evidence | — | — | — |

Reading it:

- **Multidirectional compression that is not bending-dominated, the
  most common case in practice, has a margin of 1.00** (issue #462
  brought Datasets A, C and D into the ledger: 17 cases from five labs,
  2 before). The kink-band was conservative on every one: measured /
  predicted runs from 1.017 (Wang's deeper concave wrinkle) to 1.73
  (Shi's 10% trough), and 13 of the 17 sit between 1.017 and 1.12. The
  mixture's 5% quantile is 1.001, just above 1, so the cap binds. A
  normal fit would put it at 0.917, because the few far-safe cases
  (Wang's other three and Shi's trough, 1.20 to 1.73) widen one bell.
  A margin of 1.00 says no case in this regime has been unsafe yet, not
  that the prediction is exact; the cases sit close to parity, so one
  unsafe case could pull it below 1. Most of them rest on assumed
  wavelengths (Elhajjar's and Mukhopadhyay's amplitude-scaled rules,
  Wang's fixed 24 mm).
- **Bending-dominated multidirectional compression still has no
  margin, and is unsafe on 7 of its 8 cases.** Elhajjar's five largest
  whole-thickness waves joined Thor's wave 1 and Shi's two deeper
  troughs. Measured / predicted is 0.869 to 0.990 on all but H-MD-20
  (1.29). That is what the bending warning says: run FE on the measured
  profile and carry a margin of your own.
- **The kink-band UD margin is 1.00** because the kink-band stays
  conservative on the UD sets: measured / predicted is 1.2 to 1.3 on
  Thor and Pilato with the UD strain budget of issue #451 (1.9 to 4.7
  before it), 1.9 to 3.2 on Li (2025) and 2.4 on Shi's 10% trough
  (H-UD-10, level at 0.998 on the `graded` recipe it had before issue
  #461). No case is below 1.2, yet a normal fit would put the 5%
  quantile below 1 (0.961), because the wide spread of ratios reads as
  one wide bell. The mixture puts it at 1.188, so the margin is capped
  at 1.
- **The tension multidirectional margin is 0.908** (0.881 before issue
  #462 added Elhajjar's tension cases and Mukhopadhyay's ultimates: 20
  cases from three labs, 10 before; 0.896 until issue #567 lowered the
  `graded` tension predictions of Datasets M and C, and lower
  predictions need a smaller reduction). Five of the 20 are unsafe
  (ratio 0.902 to 0.955), and M-MD-2 (0.902) is the one still below
  the margin. It sits above the normal's 0.878 because the residuals
  form two clusters, near parity and about 17% on the safe side, not
  one wide bell.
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
| `analytical_modulus_knockdown` | closed form | CLT membrane series-average of the off-axis lamina modulus over the wrinkle profile, `E_x / E_x0`. Loading-independent. Averaged over the model length `domain_length`, which is its gauge length: around one wrinkle it tends to 1 as the model grows. Available on the analytical path (no mesh needed). |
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
  four studies (21 coupons, Datasets A, C, H and J; worst +16%). On a
  fifth, Wang et al. (Dataset D), it is up to 54% unsafe, because it does
  not tell a concave pair of wrinkles from a convex one.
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
  version 1.6 the reports scaled the cure stress with the load.)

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
  a near-flat interface initiates at 459 MPa at a loaded end, but not
  until 2572 MPa in the gauge section.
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
- **Any compression result with `bending_dominated` set** (e/t ≥ 0.10) —
  the kink-band knockdown is outside its validated regime. On a
  whole-thickness wave `analytical_knockdown` already carries the
  eccentric-column bending bound (`governing_bound`), which brought the
  measured cases to within about +15%; treat it as a screening number.
  On a one-sided trough there is no bound. Either way, run FE on the
  measured wrinkle profile and carry the lower number, with margin. A
  one-sided trough is flagged only when it is modelled as `tool_flat`;
  as `graded` it reads e/t ≈ 0 (see "One-sided surface troughs" above).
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
  governs, in either loading: the first-ply FE was up to 54% unsafe on
  one compression study and 224% on tension onset. The size-aware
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
it; 59 of the 74 analytical strength cases fall within ±20%, the
headline parity figure (`validation/fig_all_validation_parity.png`).
Mukhopadhyay's three analytical onset estimates are listed below but
scored with the first-ply FE series in the second figure
(`validation/fig_fe_onset_parity.png`), because onset is a different
measured quantity. Dataset L is **quarantined** (issue #445): a low-quality wet
lay-up laminate, listed for reference and left out of every count here.

| Dataset | Model | n | Mean abs. error | Range | Non-conservative |
|---|---|---|---|---|---|
| A Elhajjar (2025), compression | Budiansky–Fleck, bending bound | 13 | 7.6% | −9.1% … +13.1% | 5 / 13 |
| B Elhajjar (2025), tension | two-mechanism | 7 | 6.2% | −15.7% … +9.7% | 3 / 7 |
| C Mukhopadhyay (2015), compression | Budiansky–Fleck | 3 | 7.7% | −10.8% … −5.2% | 0 / 3 |
| C Mukhopadhyay (2015), tension | two-mechanism | 3 | 12.7% | −16.3% … −7.3% | 0 / 3 |
| C Mukhopadhyay (2015), delam. onset | two-mechanism onset | 3 | 15.2% | −22.5% … +1.9% | 1 / 3 |
| D Wang (2021), concave/convex | Budiansky–Fleck + morphology | 4 | 16.3% | −27.4% … −1.6% | 0 / 4 |
| E Li (2024), UD | penetration gate | 9 | 2.8% | −3.9% … +7.7% | 4 / 9 |
| F Li (2025), UD | penetration gate + position | 6 | 5.0% | −12.9% … +14.6% | 2 / 6 |
| H Shi (2025), UD CFRP, one-sided troughs (`tool_flat`) | Budiansky–Fleck, UD budget S12/Xc (no gate preset) | 3 | 66.1% | −71.0% … −58.9% | 0 / 3 |
| H Shi (2025), multidirectional CFRP, one-sided troughs (`tool_flat`) | Budiansky–Fleck | 3 | 23.2% | −42.1% … +5.0% | 1 / 3 |
| I Calvo (2023), multidirectional CFRP, tension, 7 distributed waves | two-mechanism | 1 | 8.4% | −8.4% | 0 / 1 |
| M Elhajjar & Shams (2016), multidirectional T700GC/2510, tension, steep rod-made wrinkles (23–36°) | two-mechanism | 9 | 14.1% | −31.4% … +10.9% | 2 / 9 |
| M Elhajjar & Shams (2016), UD T700GC/2510, tension (22–27°) | two-mechanism | 4 | 17.5% | −32.7% … +3.1% | 2 / 4 |
| J Thor (2021), quasi-isotropic IM7/8552, whole-thickness waves | Budiansky–Fleck, bending bound | 2 | 11.5% | −7.9% … +15.1% | 1 / 2 |
| J Thor (2021), UD IM7/8552 | Budiansky–Fleck, UD budget S12/Xc (no gate preset) | 2 | 16.6% | −23.2% … −10.0% | 0 / 2 |
| K Pilato (2022), near-UD industrial wrinkles | Budiansky–Fleck, UD budget S12/Xc (no gate preset) | 5 | 20.3% | −22.9% … −16.7% | 0 / 5 |
| *L Krishnappa & Gururaja (2024), wet lay-up UD carbon, 18 strip-induced wrinkles (quarantined)* | Budiansky–Fleck (no gate preset; UD budget S12/Xc on the 12 WL/WR cases) | 18 | 31.7% | −48.0% … −6.9% | 0 / 18 |

All 15 analytical strength cases outside ±20% are conservative. Four
are the kink-band on UD carbon (J, K), just outside the band (−22% to
−23%), five are Dataset M tension coupons (−22% to −33%; three, at
−22% to −23%, before issue #567), five are Shi's one-sided troughs (H,
−22% to −71%) and one is Wang's (D, −27%).
Two of Mukhopadhyay's onset estimates are also outside, at −22% and
−21%. The quarantined Dataset L adds fifteen more conservative ones.

None is more than 20% unsafe. Dataset H is scored on its one-sided
`tool_flat` geometry (issue #461; see "One-sided surface troughs"
above): the analytical path is conservative on it except H-MD-30
(+5.0%), and the 20% and 30% troughs are flagged bending-dominated,
with the advice to run FE; the bending bound does not cover a one-sided
trough. The bending-dominated whole-thickness waves carry the
eccentric-column bending bound (issue #452; see "`governing_bound`"
above): +10.4% on the most severe Dataset A wrinkle (A = 0.73 mm,
measured knockdown 0.32, predicted 0.35) and +15.1% on Thor's severe
quasi-isotropic wave, which fails by bending of the wavy coupon (+29.6%
and +52.1% without the bound). These sit at high amplitude-to-thickness
ratios, where the failure mode is not the kinking the kink-band model
represents (issue #439). The CHANGELOG records how issues #451, #452,
#454 and #461 moved these errors. On Thor's waves and Shi's
multidirectional troughs the FE
retention, run on the specimen's own geometry, is within ±16%
(tables below). On the other multidirectional compression
datasets, with generic recipes, it is within 9% on two and up to 54%
unsafe on the third: see
[the head-to-head](#head-to-head-which-model-when-provisional).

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

**Dataset H — Shi et al. (2025) CFRP** (first-ply FE, `tool_flat`
recipe, nx = 48; `validation/strength_error_summary.py` section 2b). The
multidirectional half is the first measured-strength check of the FE
retention path outside UD:

| Case | Layup | t/T | FE retention | Measured | Error |
|---|---|---|---|---|---|
| H-MD-10 | [45/0/−45/90/45/0/−45/0/45/0]s | 10% | 0.641 | 0.760 | −15.7% |
| H-MD-20 | 〃 | 20% | 0.477 | 0.475 | +0.3% |
| H-MD-30 | 〃 | 30% | 0.375 | 0.326 | **+15.2%** |
| H-UD-10 | [0]₂₀ | 10% | 0.385 | 0.638 | −39.7% |
| H-UD-20 | 〃 | 20% | 0.291 | 0.494 | −41.2% |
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
nominal stress at first ply failure. The FE geometry follows the coupons
(issue #469): flat on the rod side, with the waviness sharpest next to it
and decaying to a gentle bump, a quarter of the wrinkle height, on the
far face (`tool_flat` pinned at the bottom with
`tool_flat_free_face_fraction=0.25`).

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

Up to version 1.6 the crack band did not follow its own law. Damage was
driven by the stress of the softened element, which stops growing, so a
bar in compression carried its full strength for ever, and the fracture
energy fitted then (3 N/mm) described something else.
The analytical knockdown (the penetration gate for UD) is the validated
strength path; carry the usual design margin on it, and more for severe
wrinkles.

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
| C Mukhopadhyay, MD compression (3) | −3.9% mean, worst −2.8%, 0 unsafe | +28.1%, worst **+32.6%**, 3 unsafe | +39.4%, worst **+49.3%**, 3 unsafe |
| D Wang, MD compression (4) | +20.9%, worst **+54.4%**, 3 unsafe | +35.8%, worst **+73.9%**, 4 unsafe | +70.3%, worst **+138.7%**, 4 unsafe |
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
the uniform end displacement meets the free edge (459 MPa on C, 1486 MPa
on D): a boundary-condition artefact. Away from the ends it holds out to
2573 and 3501 MPa. Since issue #465 the analysis records where the onset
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
dataset**, on the same cases. The FE on Datasets A–E is given exactly
the inputs the analytical model gets: same amplitude, wavelength,
envelope, layup and material, at the default interfaces and
through-thickness decay. Per-case values, with the wrinkle angle, are
in `validation/head_to_head_cases.csv`.

| Dataset | Analytical | Gate | FE LaRC05 (first ply) |
|---|---|---|---|
| A Elhajjar, MD compression (13) | **−1.0%** mean, 5 unsafe, worst +13.1% | — | **+2.6%**, 8 unsafe, worst +8.6% |
| B Elhajjar, MD tension (7) | **−0.7%**, 3 unsafe, worst +9.7% | — | −15.2%, 2 unsafe, worst +7.2% |
| C Mukhopadhyay, MD compression (3) | −7.7%, 0 unsafe | — | **−3.9%**, 0 unsafe |
| C Mukhopadhyay, MD tension (3) | **−12.7%**, 0 unsafe | — | −25.0%, 0 unsafe |
| C Mukhopadhyay, onset (3) | −13.9%, 1 unsafe | — | −12.3%, 1 unsafe, worst +1.0% |
| D Wang, MD compression (4) | **−16.3%**, 0 unsafe | — | +20.9%, 3 unsafe, worst +54.4% |
| E Li 2024, UD glass (9) | −8.2%, 1 unsafe, worst +7.1% | +0.2% *(fitted)* | −1.6%, 5 unsafe, worst +11.7% |
| F Li 2025, UD glass (6) | −58.2%, 0 unsafe | +0.4% *(fitted)* | −54.9%, 0 unsafe |
| H Shi, UD carbon (3) | −66.1%, 0 unsafe | −63.4% *(blind, moulded preset)*, 0 unsafe | −40.0%, 0 unsafe |
| H Shi, MD compression (3) | −19.8%, 1 unsafe, worst +5.0% | — | **−0.1%**, 1 unsafe, worst +15.2% |
| I Calvo, MD tension (1) | **−8.4%** | — | −29.2% |
| M Elhajjar & Shams, MD tension (9) | **−10.4%**, 2 unsafe, worst +10.9% | — | −50.4% (vs the ultimate); onset: +68.3%, 9 unsafe, worst +224% |
| M Elhajjar & Shams, UD tension (4) | **−15.1%**, 2 unsafe, worst +3.1% | — | −63.0% (vs the ultimate); onset (3): +3.2%, 1 unsafe, worst +71% |
| J Thor, quasi-isotropic compression (2) | +3.6%, 1 unsafe, worst +15.1% | — | +8.9%, 2 unsafe, worst +15.7% |
| J Thor, UD carbon (2) | −16.6%, 0 unsafe | −11.3% *(blind)*, 0 unsafe, worst +0.3% | −18.2%, 0 unsafe |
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
  to +0.3%); fitted to the ÷830 values it was unsafe on 7 of them, by up
  to +97%. The vacuum-bag preset on the same cases is unsafe on all 10
  (+22% to +179%).

Split by severity, multidirectional compression (A, C, D, H, J) reads:

| Peak angle | n | Analytical | FE LaRC05 |
|---|---|---|---|
| < 5° | 6 | −7.8% mean, 0 unsafe | +1.5%, 3 unsafe, worst +7% |
| 5–10° | 6 | −10.7%, 0 unsafe | +7.1%, 5 unsafe, worst +25% |
| ≥ 10° | 13 | −3.3%, **7 unsafe**, worst +15% | +5.5%, **6 unsafe**, worst +54% |

**Provisional guidance.** Confidence reflects the number of independent
sources behind each row, not the size of the errors.

Every row rests on prepreg laminates. No row covers wet lay-up, infusion or RTM: an analysis that states one of those processes carries the out-of-scope warning (issue #445; see "`manufacturing_process`" above).

| Case | Use | Evidence | Process route (as stated) | Confidence |
|---|---|---|---|---|
| Multidirectional compression, peak angle < 10° | Analytical kink-band, never unsafe here. FE is closer on average (+4% against −9%) but above the measurement on 8 of 12, by up to 25%. | 12 cases, 4 labs | Prepreg: autoclave or hot press (A, D, J); C not stated | **Moderate**  |
| One-sided surface trough over a flat tool face, compression | **Outside the closed-form scope** (issue #461): no validated analytical knockdown. Model the trough as `tool_flat` with the tool face pinned, so the bending flag can see it, and use FE on the measured profile, with margin (Shi: −16% to +15% multidirectional, −39% to −41% UD). The kink-band is a screen only: 22% to 71% conservative on five of Shi's six troughs, 5% unsafe on the deepest multidirectional one. | 6 cases, 1 lab (H) | H not stated | **Low**: one lab; outside scope  |
| Multidirectional compression, peak angle ≥ 10° | The analytical model is unsafe at high amplitude-to-thickness: on whole-thickness waves the bending bound (issue #452) holds Thor to +15% and Elhajjar to +13% (+52% and +30% without it). On Shi's one-sided troughs, modelled as `tool_flat` (issue #461), it is −42% to +5% and flags the 20% and 30% troughs as bending-dominated; modelled as `graded` (an embedded wrinkle, the wrong shape) it was up to +115% unsafe with no warning. FE is within ±16% on 12 of the 13 cases there and unsafe on Wang's concave pair (+54%). Take the lower of the two and add margin. | 13 cases, 5 labs | Prepreg: autoclave or hot press (A, D, J); C, H not stated | **Low**: issues #434, #439  |
| Any compression wrinkle that moves the load path (eccentricity e/t ≥ 0.15: whole-thickness waves, one-sided surface troughs) | The lower of the analytical knockdown and FE on the measured profile, with margin. FE runs from −39% to +16% there and is unsafe on 4 of 8; the deployed analytical model on 6 of 8. With the eccentric-column bending bound on the whole-thickness waves (issue #452), 1 of the 8 stays more than 15% unsafe (3 without it): Thor's wave 1 at +15.1%. Shi's two one-sided troughs here, which the bound does not cover, are −71% and +5% on their `tool_flat` geometry. Below e/t = 0.10 the analytical model is the better choice. e/t is measured on the modelled geometry: enter a one-sided trough as `tool_flat`, with the tool face pinned. As `graded` it reads e/t ≈ 0 and gets no warning (see "One-sided surface troughs" above). See [the bending-mode investigation](bending_mode_investigation.md). | 8 cases, 3 studies above 0.15; 39 below 0.10 | Prepreg: autoclave or hot press (A, J); H not stated | **Low–moderate**: issues #439, #452, #461  |
| Multidirectional tension, ultimate | Analytical two-mechanism. On steep wrinkles (23–36°, Dataset M) it is −31% to +11% (mean −10.4%, 6 of 9 within 20%, unsafe on 2 of 9). Before issue #567 gave the outer 0° plies their share of the wrinkle it was −22% to +14% (mean −4.9%, unsafe on 3); before issue #454 the compression floor set those predictions and was unsafe on 8 of 9, by up to +30%. The #454 corrections carry no fitted constant but were diagnosed on these coupons, so above 20° the agreement is in-sample: keep a margin there. | 20 cases, 3 labs; 9 above 20°, from one lab | Prepreg: autoclave or hot press (B, M); C, I not stated | **Moderate** below 20°, **Low** above |
| UD tension, ultimate | Analytical two-mechanism, with margin: −32% to −33% (conservative) on the smaller wrinkles, +2% to +3% unsafe on the larger (−23% and +16% to +18% before issue #567). The angles are estimated, and the larger wrinkles knock down more at the lower estimated angle, which no angle-driven model follows. | 4 cases, 1 lab, in-sample (issue #454) | Prepreg: hot press (M) | **Low** |
| Tension, damage onset | No reliable predictor. First-ply FE is an onset estimate only: −32% to +224% on the 12 Dataset M coupons, unsafe on 10, and −23% to +1% on Mukhopadhyay's 3. The analytical onset estimate is unvalidated and flagged in the output: on Dataset M it is above the measurement on all nine multidirectional coupons (up to about +240%) and 94–98% below it on the UD ones (issue #463). | 15 cases, 2 labs | Prepreg: hot press (M); C not stated | **Low** |
| UD glass compression | Penetration gate, on the material and cure it was fitted to. On the vacuum-bag laminate (F) the kink-band and FE are both far too conservative (means −58% and −55%). On the moulded one (E), scored against a supplier's pristine strength rather than a tested laminate, the kink-band is within 20% on all nine (mean −8%, one unsafe at +7%) and FE runs from −29% to +12%, unsafe on 5. FE ignores wrinkle depth on both. | 15 cases, 1 group, in-sample | Prepreg: hot press (E), vacuum bag (F) | **Fit only**  |
| UD carbon compression (not wet lay-up) | FE on the specimen's measured geometry: conservative on all 10, −11% to −21% on Thor and Pilato and −39% to −41% on Shi. The kink-band, with its UD strain budget read from the material card (S12/Xc, issue #451), is a conservative screen on Thor's and Pilato's whole-thickness waves (−10% to −23%, never unsafe). On Shi's one-sided troughs, modelled as `tool_flat` (issue #461), it is strongly conservative (−59% to −71%) and flags the 20% and 30% troughs as bending-dominated; entered as `graded`, which keeps the layup budget, it over-predicted by +0.2% to +26% with no warning. Not the gate presets as shipped: on these 10 cases the vacuum-bag preset is unsafe on all (up to +179%) and the moulded preset on none (−82% to +0.3%), so the answer depends on which glass laminate a preset was fitted to. Re-fitting the moulded preset's `gamma_Y` to one wrinkled test is unproven: within 10% on Pilato (mean 5%), −26% to +14% on Shi, −23% / +13% on Thor's two cases. For an embedded wrinkle with flat surfaces FE does not see the wrinkle's size on the UD glass sets: it is conservative on F and runs from −29% to +12% on E. The two size-aware FE candidates of issue #453 did not change that (see [above](#size-aware-fe-candidates-embedded-flat-surface-wrinkles-issue-453)). Wet lay-up is outside this row (issue #445): on the quarantined Dataset L, FE ran from −48% to +11% and the one-test gate was up to +78% unsafe. | 10 cases, 3 labs | Prepreg: autoclave (J); H, K not stated | **Low**: issues #435, #445  |

Caveats on the FE column:
- The A–E FE recipe uses the analytical inputs at the default interfaces
  and decay. It is not tuned per specimen the way Dataset H's one-sided
  `tool_flat` recipe or Dataset J's whole-thickness wave is.
- On Dataset D the FE gives the same retention for the convex and
  concave pairs, so it does not reproduce the morphology difference that
  Wang measured (0.677 vs 0.419 at A = 0.76 mm).
- These cases are run at 48 elements along the length, or more. On four
  laminates checked, 72 elements moved the retention by at most 1 point
  from there.
- In tension the FE is a first-ply quantity. Against a measured ultimate
  (B, C tension, I, M) its conservatism is partly by construction;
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
