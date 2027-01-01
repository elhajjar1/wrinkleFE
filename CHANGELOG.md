# Changelog

All notable changes to WrinkleFE are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

In addition to the standard categories, a **Numerical results** category
calls out any change that shifts predictions (failure-criterion fixes,
CZM-law changes, default-parameter changes, field-composition changes).
Those are the entries to scan when upgrading an engineering analysis
tool — and a results JSON's `provenance` block lets you detect which
version produced a given file.

## [Unreleased]

### Fixed
- The warning for a wet lay-up laminate quotes the FE error of the current
  model: first-ply FE ranged from about 48 % conservative to 11 % unsafe on
  those coupons. It still said that FE over-predicted by up to about 100 %,
  which was version 1.5.
- App: after an analytical run with Expert mode off, the page told the user to
  untick *Analytical only*, which is not shown then. It now says to switch on
  Expert mode. The help of four results is corrected: when a damage index
  counts as severe, what the effective angle is, which shapes use `S12 / Xc`,
  and that the envelope width does not limit the wrinkle across the width.
- The message for a ply angle the closed form does not support states the
  limits as the code applies them: 5°, 40°, 50° and 85° themselves are
  refused.
- Documentation, examples and help texts: about 60 statements that no longer
  matched the code are corrected. Most are numbers from before the
  corrections of 1.6.0. The README's gate example used `uniform` and a carbon
  card, so it returned the bending bound and not the gate; it now uses
  `graded` and the glass card. The list of results that can fall when coming
  from 1.5.0 (below) now names `graded` wrinkles with a high `decay_floor`.

No prediction changes.

## [1.6.0] - 2026-12-31

The first release since 1.5.0. Between 22 and 31 December 2026 the `main`
branch carried the version numbers 1.5.1, 1.6.0 and 1.7.0. None of them was
published. Their changes are part of this release and stand at the end of this
entry, under "Earlier steps". A copy installed from `main` in that time may
report one of these numbers, 1.7.0 included, and is older than this release.

**Coming from 1.5.0, recalculate every strength, closed form and finite
element.** Two formulas of the closed form were wrong (the stiffness of a
±45° ply, and the in-situ shear strength in tension), and several rules were
corrected. Most knockdowns of multidirectional laminates rise. These can
fall, so the earlier value may have been unsafe:
- `graded` wrinkles in tension;
- glass, Kevlar and `UD_CFRP_PILATO2022` laminates in tension;
- whole-thickness waves with a small angle, in compression;
- `uniform` wrinkles entered as a `wrinkles` list;
- `graded` wrinkles in compression, from a model longer than three wavelengths;
- `graded` wrinkles with a high `decay_floor`, in compression: from about 0.5
  at the default sizes, and from 0.4 down to about 0.2 for a deeper wrinkle or
  a thinner laminate;
- laminates with 75 % to 87.5 % 0° plies, in compression;
- anything run with the gate preset `li2024-moulded`.

Of the 100 pooled carbon-fibre cases, 79 are within ±20 % and ten are more
than 20 % unsafe. The strengths of Datasets A and B in earlier versions were
wrong and have been replaced.

### Added
- **Four wrinkle shapes with a closed-form knockdown: `rod`, `dent`, `hump`
  and `strip`.** A wrinkle made over a rod on the tool, with its resin
  pocket; a surface dent; a surface hump; and a wrinkle over a strip of
  material inside the laminate (tension only). For `rod`, `dent` and `hump`
  `amplitude` is the **full** height and `wavelength` twice the length. In
  compression they take the lower of the kink band, averaged over the bump,
  and the eccentric bending bound. New `AnalysisConfig` fields
  `wrinkled_face` and `strip_plies_above`; `decay_floor` says what the far
  face of a `rod` keeps and how far the face above a `strip` bulges. The
  command line and the app offer them. The finite-element path refuses them,
  because it has no mesh of these shapes: use `tool_flat` there. Until now a
  one-sided wrinkle had no closed-form prediction worth the name: on six
  measured dents `tool_flat` was up to 71 % conservative and `graded` up to
  117 % unsafe, where `dent` is within −23 % to +1 %.
  - The sizes of a bump are not those of a wave, so `compare_morphologies`,
    `wrinklefe compare` and the app refuse to compare the two kinds at one
    amplitude and wavelength, and `replace_config` logs a warning when a new
    morphology reads the sizes it keeps in another way.
  - The bending bound of a `hump` is lowest, 0.75, at half the laminate
    thickness; a higher one keeps that value, and a goal-seek on the height
    in compression stops there.
  - The damage index *D* takes half the height of a bump, so that it is the
    same for a wave of the same height and slope.
  - Their modulus knockdown follows from the ply angles alone. It does not
    count the thinner or thicker section and has not been compared with a
    test; the summary and the app say so.
  - The legacy results JSON, still the default of the command line, carries
    their `wrinkled_face`, `strip_plies_above`, `decay_floor` and
    `governing_bound`. Its layout does not change for the others.
  - No load-path eccentricity is computed for a `strip`: it is `None`
    (`null` in the results JSON) and not 0.
  - A setting that the morphology would ignore is refused:
    `wrinkled_face="bottom"` on any other morphology (`tool_flat` has
    `surface_pocket_side`), `strip_plies_above` on any but `strip`, and on
    the command line `--decay-floor` on one without a floor.
- Material card `T800_WANG2021`, the T800/epoxy ply of Wang et al. (2021).
- `tests/test_validation/closed_form_cases.json`: 100 measured coupons typed
  in as a user would enter them, with their pinned predictions.
- The validation ledger holds 124 cases in 16 datasets (85 in 16), and says
  for each measured value from which table, figure or text it was read and
  how.
- Three-point bending for library users:
  `BoundaryHandler.three_point_bend_bcs` (two line supports and a load of exact
  total spread over a patch) and `MeshData.bending_gauge_elements` (the shear
  spans, clear of the supports and the loading nose).
- `validation/short_beam_fe_study.py` records a negative result: the linear FE
  does not predict the short-beam strength a wrinkle costs. It gives 3 to 5 %
  where Li et al. (2027) measured 29 and 45 %. The record is in
  `docs/internal/VALIDATION.md` and in no validation count.
- A dataset of short-beam-shear tests on wrinkled laminates,
  `validation/short_beam_shear.json`, with Li et al. (2027) as its first
  study: twelve configurations. It is unscored and in no validation count.
  `validation/short_beam_vs_compression.py` compares six of the wrinkles with
  the same ones in compression: one that cost 3 % in short-beam shear cost
  about 55 % in compression (against the supplier's pristine strength; see
  "Changed" below).
- **Experimental:** `wrinklefe.core.short_beam.screen_short_beam` estimates
  whether a short-beam coupon test would notice a wrinkle. It is fitted to
  that one study and not validated, and it feeds no knockdown, severity,
  disposition or acceptance limit. See `docs/short_beam_shear.md`.
- The NCR summary (Markdown, PDF and the JSON key `load_case_scope`) says which
  load cases it covers: fibre waviness under in-plane compression or tension.
  Interlaminar (short-beam) shear, bending loads and porosity are not
  assessed, and a passing short-beam test does not clear a wrinkle. The
  acceptance-limit note, the app, the README and the docs say the same, with
  the evidence in the results guide.

### Changed
- The validation margin is described as what it is, a record of how far the
  predictions missed on the validation cases. The guide, the NCR summary and the
  results JSON no longer present it as a factor to apply: it is not a correction
  and not a design margin. Its values, the JSON keys and every prediction are
  unchanged.
- **The validation data of eight datasets were read again from their sources
  and replaced (A to D, H, I, J and M).** Two of them, A and B (Elhajjar
  2025), were wrong: their 13 compression and 7 tension strengths did not
  match the figure they were said to come from. The 60 coupon markers of that
  figure take their place. **Agreement quoted on Datasets A and B in earlier
  versions, for the closed form and for the finite elements, is withdrawn.**
  Mukhopadhyay's compression coupons (C) have their measured sizes and the
  tension coupons sizes and strengths of their own (next entry), Thor's
  laminates (J) are 5.1 mm thick and not 5.24 mm, and Wang's, Shi's, Calvo's
  and Elhajjar & Shams' coupons (D, H, I, M) are modelled as the dents, humps,
  strips and rod wrinkles they have. Thor's unidirectional tension test joins.
  The new scores are under "Numerical results".
- **Dataset C in tension (Mukhopadhyay, Jones & Hallett 2015, *Composites
  Part A* 77:219–228) is read from the paper's own table.**
  - *Strengths.* Final failure at 717.6, 648.6 and 580.2 MPa over the pristine
    750.0 MPa, knockdowns 0.957, 0.865 and 0.774. The record had 0.94, 0.83
    and 0.77, of which no table or figure was recorded.
  - *Sizes.* The tension coupons were given the wrinkles of the compression
    coupons. They have their own: peak angles 4.9, 8.8 and 12.1°. The paper
    prints no wavelength; 11.7 mm is that of a cosine fitted to the wavy ply
    in its Fig. 3 and is assumed for all three. The heights that follow are
    0.319, 0.577 and 0.798 mm from trough to crest.
  - *Delamination onset.* The paper has two onsets, 529.6 and 379.6 MPa (0.706
    and 0.506); the mildest coupons showed none before they failed. The
    record plotted three points, 0.70, 0.67 and 0.51, on other sizes. The
    middle one is in no table of the paper and is dropped.
  - The compression cases of the dataset do not change with this.
- `scripts/validate.py` has an `fe_recipe` for a dataset or a case, where the
  finite elements need another geometry than the closed form, and `stations`
  for a coupon with strips at several depths. `validation/plot_all_validation.py`
  and `strength_error_summary.py` read recipes and measured values from the
  ledger instead of repeating them. Datasets A and B have no finite-element
  column any more.
- The validation margins are fitted in the regime a report looks them up in.
  A result the bending bound set below e/t = 0.10 was looked up with the
  bending cases and counted with the others; no case was of that kind until
  now, and 26 are.
- The model-parameters page says of each constant what it was set on, and no
  longer calls the strain-budget constants (0.032, 0.05, 0.01) and the
  morphology-factor constants fitted: no fit of them is documented.
- `BENDING_BOUND_CAVEAT`, `BENDING_BOUND_BELOW_FLAG_CAVEAT`,
  `BENDING_REGIME_CAVEAT` and `FE_STRENGTH_CAVEAT` quote the new evidence.
- The recorded manufacturing route of Datasets A and B is a hot press, as
  their paper states, and not "autoclave or hot press".
- **Dataset E (Li et al. 2024) is now scored against the pristine strength
  its source papers give, 1216 MPa.** The paper reports strengths, not
  knockdowns, and takes its material data from Li et al. (2023, *Mater.
  Des.* 231:112079, Table 3). The validation record had divided by 830 MPa,
  a value that is in neither paper. The nine measured knockdowns fall from
  0.907–0.506 to 0.619–0.345. The caveat: 1216 MPa is the prepreg supplier's
  value on 2 mm coupons, no pristine laminate of the tested thicknesses (4.2,
  6.3 and 8.4 mm) was tested, and the paper itself shows a thickness effect.
  What it does to Dataset E's scores:
  - Default kink-band model: mean error −37.4% → −8.4%, range −17.6% to
    +6.9%, 9 of 9 within 20%, 1 above the measurement.
  - First-ply FE: −32.8% → −1.6%, range −28.6% to +11.7%, 5 of 9 above the
    measurement (none before). The progressive-damage peak: −36.3% → −6.7%,
    2 above (worst +10.3%). The cohesive-zone onset load: +0.5% → +47.2%,
    above on all 9 (worst +72.7%). `FE_STRENGTH_CAVEAT` and
    `PROGRESSIVE_DAMAGE_CAVEAT` say so. The FE still does not respond to
    wrinkle depth: measured 0.517 to 0.357 at one angle, FE within 0.01.
  - **`GATE_LI2024_MOULDED` (`--gate li2024-moulded`) was refitted and now
    returns different, lower knockdowns: anyone who used this preset must
    recalculate.** Its constants are `gamma_Y` 0.0408, `dt0` 0.3072, `p`
    0.237 (were 0.2577, 0.0938, 0.59). For a 12° wrinkle at D/T = 0.114 it
    gives 0.34 where it gave 0.56. Its fit to Dataset E is as before: mean
    absolute error 2.8%, 9 of 9 within 20% (range −3.9% to +7.7%, was −6.6%
    to +8.5%). Its `dt0` is now above the deepest wrinkle it was fitted to
    (D/T 0.105), so deeper wrinkles are extrapolated.
  - The moulded preset used unchanged on unidirectional carbon was unsafe on
    7 of 10 cases (up to +97%). It is now unsafe on none: Shi −44% to
    −82%, Thor −25% and −0.4%, Pilato −9% to −17%. The vacuum-bag preset is
    still unsafe on all 10 (up to +179%), so the presets still do not
    transfer, and the gate scope warning now says which way each one missed.
    With `gamma_Y` refitted to one test, Pilato stays within 10%, Shi goes
    from within 3% to −26%…+14%, and Thor from −29%/+15% to −24%/+13%.
  - The same six wrinkles in short-beam shear and compression: the
    compression losses read 55% to 66% (were 34% to 49%).

  This change alone moved no prediction of the default model or of the FE, on
  this dataset or any other (for those that did move see "Numerical results"
  below), and Dataset F (measured pristine, 335.5 MPa) is untouched. The
  material card `AC318_S6C10` is unchanged (Xc = 830 MPa, E1 = 58 GPa), as is
  Dataset E's stiffness comparison. `validation/d3_two_parameter.py` now
  allows the gate exponent down to 0.2, as `calibrate_gate` does, so that it
  reproduces the refitted preset.
- The disposition rationale no longer says that wrinkles are "least tolerant
  under compression", only that compression is the most severe of the in-plane
  loads covered. The severity bands are unchanged.
- Progressive-damage strength and the cohesive-zone results are presented
  as **research outputs**: last in the app, the text summary and the NCR
  summary, under a heading that says they are not design values, and in a
  section of their own in the guidance. The app shows the validation errors
  of the delamination-onset load beside it. No number, option or field name
  changes.
- The NCR summary cited the progressive-damage strength as "crack-band". An
  analysis uses ply discount.
- App — **an FE model above 30,000 degrees of freedom is refused**, with the
  size and what to reduce, before it is meshed. The default mesh of a 24-ply
  laminate has 13,875. The Python package and the command line have no
  limit, and `WRINKLEFE_APP_MAX_DOF` raises it for your own copy of the app.
- App — config files are read up to 64 KB, and the preview is not drawn for
  more than 200 plies.

### Fixed
- The critical-value search refuses a knockdown target with the MPa objective
  (`critical --target-knockdown 0.7 --objective strength_MPa`). On a
  unidirectional layup it read 0.7 as 0.7 MPa and reported that every defect
  size meets the criterion. Use `--target-strength` for a target in MPa.
  (#584)
- `find_critical_value` and `wrinklefe critical` now return a limit where the
  objective steps over the target: the last value before the step, with a note
  that gives the objective on both sides. Every target inside a step was
  refused before, with a message that quoted a passing value as a failing one
  (#566).
- A `sweep`, `compare` or `stochastic` run with `--no-analytical-only` reports
  what the FE found: the strength and modulus retention of each row, in the
  table (for `stochastic`, the spread over the samples, and the values in its
  JSON) and in the new CSV columns `fe_strength_retention` and
  `fe_modulus_retention`. It solved the FE for every row and showed only the
  closed-form numbers. The columns come last in every `--output-csv` file,
  those of `analyze` and `critical` included, and are empty without an FE
  solve. A cohesive-zone run has no strength retention. (#579)
- An output path that cannot be written is reported before the solve, on every
  subcommand, with exit status 2. A directory given as `--output-json` ended
  in a traceback after the run and lost the other exports. If a file still
  cannot be written afterwards, the others are, and the exit status is 1 (a
  failed `--save-czm-figure` stays a warning). `--save-plot` and
  `--save-czm-figure` create a missing folder, and `converge` reports an
  invalid configuration as a message instead of a traceback. (#582)
- `analyze --config` honours `--analytical-only`, `--no-fe` and the file's own
  `analytical_only` on a saved `tool_flat` case. It ran the FE anyway, because
  of the surface resin pockets that `tool_flat` switches on itself. (#585)
- `analyze --help` states the default of `--czm-load-increments` that a run
  uses, 100. It said 20. (#587)
- App: the page says that a `gaussian` or `linear` amplitude profile shapes
  the finite-element mesh, and that the analytical model uses the full
  amplitude, so the analytical knockdown, and with it the strength loss, the
  severity, the acceptable limit and the morphology comparison, does not show
  the taper. The page drew the tapered wrinkle and said
  none of this. The text summary, the NCR summary, the README parameter table,
  `wrinklefe analyze --help` and the `AnalysisConfig` documentation say it
  too. No number changes (#602).
- App: switching Expert mode off no longer puts the defaults in place of what
  was set there. The ply thickness, envelope width, morphology, temperature
  change, a custom material and the advanced limit-search settings stay in
  use, and the page lists those that are not at their default. **A run made
  with Expert mode switched off after such a change now gives the result of
  those settings (0.579 in the reported case), not that of the defaults
  (0.618).** FE-only settings wait for Expert mode, and all of them are back
  when it is switched on. *Reset to defaults* clears them (#603).
- App: the morphology comparison no longer depends on the sidebar's
  Morphology. The `graded` and `tool_flat` rows used the decay floor and the
  pinned surface only while that morphology was selected; with the sidebar on
  `tool_flat`, `stack`, `convex` and `concave` ran FE solves although
  *Analytical only* was ticked; and changing the selector marked the
  comparison as out of date. The settings that not every row has, the
  surface-pocket option included, are named before the run, in the table and
  in the exports (new CSV column and JSON key `morphology_settings`; the
  shared `configuration` of the JSON no longer holds `decay_floor`,
  `enable_surface_resin_pockets`, `surface_pocket_side` and
  `surface_transition_plies`). The cost note counts the FE solves the
  comparison will make (#605).
- App: results on the page are marked as out of date while the Layup box
  cannot be read, and the reason is shown under the box. The old results
  stayed up with no banner. The one-click demo is no longer marked as out of
  date at once, and an acceptable limit found after it reaches the NCR summary
  (#606).
- App: opening a saved case no longer says "This is not the case you opened"
  over a difference that changes no result: characters the app removes from a
  custom material's name, the mesh of an analytical-only case, the decay
  length of a constant amplitude profile, or the decay floor of a morphology
  that has none (#607).
- App: an acceptable limit outside what the sidebar accepts is no longer
  applied as the sidebar's maximum (a wavelength of 1713.5 mm became 200 mm
  without a word); the page names the accepted range. A stiffness that rises
  is not called a cost, and the page names LaRC05 as the one failure criterion
  an FE run evaluates, where it promised four (#608).
- A wrinkle in a layup without a 0° ply (a ±45 shear web, for example) is
  flagged as outside the closed-form models. They weigh only what a wrinkle
  costs the 0° plies, so such a layup reads 1.000 for any wrinkle, or the
  bending bound of a whole-thickness wave in compression, and it did so with
  no message beside a "0-degree ply strength" of 1200 MPa.
  `layup_out_of_scope` and `layup_scope_caveat` are set, and the log, the
  summary, the results JSON (schema 2.2), the NCR summary, the tables of
  `compare` and `sweep`, and the app carry the warning.
  `analytical_strength_basis` is `"no 0-degree ply"`. The summary, the NCR
  summary, the Monte-Carlo summary and the app print no strength for such a
  layup. The knockdown itself is not changed (#573).
- `wrinklefe.sweep.run_sweep` refuses `width`: nothing it returns depends on
  it, so every row of such a sweep was the same. Sweep the width with
  `WrinkleAnalysis.parametric_sweep`, whose modulus knockdown does depend on
  it. Each row also has a `strength_basis`, because `failure_stress_MPa` is a
  0° ply's strength and not the laminate's (#575).
- An empty layup and a repeat count of zero are refused by name.
  `AnalysisConfig(angles=[])` failed with a message about `interface_1`, and
  `parse_layup` read `[0/90]_0` as an empty layup and dropped the ply in
  `45_0`. The documentation no longer says that `graded` with `decay_floor =
  1` is the same as `uniform`: it has the shape, not the compression knockdown
  (#577).
- `plot_dual_wrinkle_profiles` labelled the lower wrinkle "Upper" and the
  upper one "Lower", and left out any wrinkle after the second. It now draws
  all of them and labels each with its ply interface. `plot_wrinkle_profile`
  accepts the profile of a through-width wrinkle, and
  `plot_failure_mode_breakdown` can be imported from `wrinklefe.viz` (#588).
- The advice for an inverted mesh is now right for the laminate at hand. It
  was judged by `nz_per_ply * amplitude / ply_thickness` whatever the ply
  count, so a thin `graded` laminate was told limits it already met, and the
  app refused to run a thick laminate at 3 or 4 elements per ply that meshes
  without trouble. The error, the app's check before a run and the
  finite-element goal seek now read the limit off the deformed mesh.
  `MeshData.validate` checks the Gauss points, so a mesh that passed no longer
  fails later with a bare Jacobian error.
  `wrinklefe.core.mesh.mesh_shear_diagnostics` and the `MESH_DECAY_*`
  constants, which were not in the API documentation, are replaced by
  `WrinkleAnalysis.mesh_shear_diagnostics()` and
  `WrinkleMesh.shear_diagnostics()` (#598).
- Example 08 (crest-to-crest link-up) promised a converged solve, stopped at
  87.5 % of the load and printed its conclusion all the same. It now applies
  2.5 % strain, where the solve converges at the default tolerance, and draws
  no conclusion when a solve stops early. The damage it prints is lower than
  before (0.11 at the crests, was 0.16). Its docstring says that the size of
  the damage, unlike the pattern, depends on the number of load increments and
  on the Newton tolerance (#589).
- The documentation of `Hex8IElement` gave the ply angle in radians. The
  element takes degrees, so a 45° ply entered as π/4 came out three times too
  stiff along x. The theory page and the API reference now also say that it is
  a standalone class no solver uses (#597).
- The stiffness of the cohesive element is documented as what it is, the
  damaged secant, and not a consistent tangent. The theory page says that the
  Newton solve therefore converges linearly while an interface softens: a step
  can be accepted while the damage is still growing, and a solve may stop
  before the full load. No result changes (#599).
- The source distribution can be tested from the tarball, as `MANIFEST.in`
  said it could. It now ships `app.py`, `streamlit_viz.py`,
  `usage_tracking.py`, `scripts/` and the app's `config.toml`, without which
  `pytest` stopped at collection. CI runs the fast tests from the unpacked
  tarball. The wheel is unchanged (#611).
- Tests now check the floor on the kink-band strain budget through the
  knockdown it protects, the laminate shear modulus `Gxy`, and the sign of the
  ply shear stress. A planted error in the last two went unnoticed. No result
  changes (#610).
- Comments that described removed `xfail` markers and an old ruff ruleset are
  corrected (#612).
- The published documentation now links to the repository's README,
  contributing guide and changelog. Broken Markdown page and heading
  links now fail the documentation build.
- **The closed-form strength of a single wrinkle no longer depends on
  `domain_length` (#564).** The `graded` compression knockdown was averaged
  over the model length, so the same wrinkle in `[0]_16` read 0.444 in a
  32 mm model, 0.563 at the default 48 mm and 0.928 at 300 mm. The load line
  of the load-path eccentricity was drawn between the two ends of the model,
  so a `uniform` wave with no envelope read e/t = 0.08, 0.14, 0.17 and 0.08
  when cut at 40, 44, 48 and 56 mm, and the governing bound flipped between
  kink-band and bending. The average is now taken over a window of three
  wavelengths centred on the wrinkle
  (`wrinklefe.core.wrinkle.CLOSED_FORM_WINDOW_WAVELENGTHS`), also when the
  model is shorter than that, and the eccentricity is measured from the flat
  laminate, so no length enters it. **A single-wrinkle analysis run with a
  `domain_length` other than the default three wavelengths now returns the
  value the default gave: expect lower `graded` compression knockdowns from
  long models (0.563 where a 300 mm model gave 0.928), higher ones from
  models shorter than three wavelengths, and a different e/t and possibly a
  different governing bound for waves that reach the ends of the model.**
  The window by itself changes no analysis at the default length and no
  validation case: every recipe on these paths runs at three wavelengths. Three
  wavelengths is that default and not a fitted value; windows of 2 and 5
  wavelengths give 80 and 78 of the 100 pooled cases within 20 %, against 79.
  `analytical_modulus_knockdown` still follows `domain_length`, which is its
  gauge length.
- **The kink-band strain budget no longer steps with the layup (#569).**
  Two switches are replaced by one linear blend on the share of 0° plies,
  from 40% to 87.5%. The block penalty was skipped for pure UD only, so on
  the `graded` path `[0_7/90]` kept 0.444 of its strength where `[0]_8` kept
  0.562. The material-anchored budget `S12 / Xc` started at 75% 0° plies, so
  on the other morphologies a 20-ply laminate kept 0.121 with 14 plies at 0°
  and 0.361 with 15. **Compression knockdowns of laminates with more than
  40% 0° plies, short of pure UD, change, in both directions.** Examples at
  the default wrinkle:
  - `graded`, where the block penalty held the budget under 0.032: up.
    `[0_7/90]` 0.444 to 0.566; 14 of 20 plies at 0° 0.453 to 0.537.
  - Peak-angle path (`stack`, `uniform`, `convex`, `concave`, `tool_flat`),
    over 40% and under 75%: up where the 0° plies are blocked (14 of 20
    plies 0.121 to 0.292), and by little either way where they are
    dispersed (`[0/90]_4s` 0.397 to 0.394).
  - Peak-angle path, 75% to under 87.5%: down, 15 of 20 plies 0.361 to
    0.311.

  From 8 to 20 of 20 plies at 0° one ply now moves the knockdown by at most
  0.022 (0.241 before). Tension knockdowns do not change; a tension run
  reports the new `gamma_Y_eff`. No validation case moves: the weight is
  exactly 0 or 1 on every validation layup. **The two ends of the blend are
  set by that gap in the validation layups (none has between 40% and 88.9%
  0° plies) and are not fitted, and no test checks a knockdown between
  them.** Up to 40% the layup model is unchanged, including its steep block
  penalty (up to 0.12 of knockdown for one more blocked 0° ply).
- **The bending bound no longer switches on as a step (#565).** On a
  whole-thickness wave in compression the analytical knockdown is now the
  lower of the kink-band value and the eccentric-column bound at every
  eccentricity; the 0.10 threshold only sets the `bending_dominated` flag.
  Before, 5 microns of amplitude across the threshold took 16 points of
  strength off a long wave (0.780 to 0.623). **Long waves with a small peak
  angle below e/t = 0.10 now return lower knockdowns** (for example 0.706
  where the kink-band alone gave more, at e/t = 0.07 on a 60 mm wave). No
  whole-thickness validation case moves: on every one below the
  threshold the kink-band value is the lower of the two. A result the bound
  sets below the threshold carries its own warning ("Bending bound governs")
  and takes the bending regime's validation margin.
  `bending_bound_applied` is now true on every whole-thickness compression
  wave; `governing_bound` says which value was taken.
- `analytical_modulus_knockdown` differed between tension and compression for
  convex and concave wrinkles (0.851 against 0.932 for a concave pair),
  although a linear-elastic modulus does not depend on the sign of the load
  (#571). The loading-dependent morphology factor, a strength factor, is no
  longer applied to it. Five pinned stiffness values move: Dataset D's four
  cases (0.974, 0.908, 0.925, 0.775 become 0.956, 0.853, 0.956, 0.853; the
  source reports no stiffness) and Calvo's (0.945 to 0.936, against a measured
  0.992). No strength prediction depends on it.
- **`graded` wrinkles in tension: the outer plies are no longer left flat
  (#567).** The closed-form tension model tapers the wrinkle linearly through
  the thickness. The taper reached zero at the centres of the outer plies, so
  a laminate with its 0° plies at the surfaces reported no strength loss at
  any amplitude: `[0/90]s`, `[0/±45/90]s` and `[0]_2` all returned 1.000 under
  a 0.8 mm wrinkle. It now reaches zero at the laminate surfaces and an outer
  ply keeps 1/n of the angle and amplitude; those three return 0.980, 0.997
  and 0.493 (0.527 with the corrected in-situ strength below). **This lowers
  every `graded` tension knockdown or leaves it equal: re-run
  any analysis that used `morphology="graded"` with `loading="tension"`**,
  above all for laminates with 0° plies at or near the surfaces. The change
  is largest on steep, short wrinkles in such laminates (9% to 13% lower on
  eight of Dataset M's coupons) and small where the 0° plies are well inside
  (0.2% to 0.7% on Mukhopadhyay's).
  - Validation, on the data and recipes the ledger held then (Dataset M is
    modelled as `rod` now), all moves towards the conservative side: 16 ledger pins
    (Dataset M's 13 tension ultimates and Mukhopadhyay's 3). Dataset M
    multidirectional mean error −4.9% → −10.4%, within 20% on 6 of 9 (was
    8); UD −2.8% → −15.1%; worst unsafe error on M +17.6% → +10.9%.
    Headline parity count 61 → 59 of 74, the 15 outside all conservative.
    Tension multidirectional validation margin 0.896 → 0.908. Elhajjar's
    tension cases (`uniform`), Calvo's and every compression result are
    unchanged. On the 24 pooled tension cases 19 are within 20% (was 21)
    and 7 unsafe (was 8).
  - Not validated: the 1/n is geometric, and no dataset isolates a surface
    ply. On the one dataset with outer 0° plies (M) the mean absolute error
    rose from 10.8% to 14.1% on the multidirectional coupons and fell from
    19.7% to 17.5% on the UD ones, and the surface plies of its
    short-wavelength coupons go straight to the bounded delamination value
    0.707 (`docs/theory.md`, section 3).
  - Still true: tension and compression use different through-thickness
    laws for the same `graded` input (linear against Gaussian). And where
    the decay scale `max(λ/2, A)` is shorter than half the laminate
    thickness, surface plies beyond it are still flat, so a thick laminate
    with 0° plies only at its surfaces and a short wavelength still returns
    1.000 in tension.
- `validation/bending_mode_cases.csv` still held first-ply FE values from
  before the version 1.6 corrections, while its write-up called them current.
  The table is regenerated and the write-up has a dated update: above an
  eccentricity ratio of 0.15 the FE is no longer "never unsafe" (−39% to
  +16%, above the measurement on 5 of 8 cases). The guidance table already
  said to take the lower of the analytical knockdown and FE there.
- The validation record's count for the second parity figure was out of
  date: 14 of 31 points are inside the ±20% band (not 13), and 8 are more
  than 20% unsafe (not 3), all of them Dataset M's first-ply FE onset
  estimates.
- `FieldResults.interlaminar_stresses()` returned the stresses in the fixed
  global axes, which on a wrinkled mesh are not the stresses between the plies:
  the shear could read up to three times too low and the normal stress could
  have the wrong sign. **The default now follows the ply surface, so its
  numbers change on wrinkled meshes.** Pass `frame="global"` for the earlier
  values. Flat laminates and every published figure are unchanged (#596).
- Records, with no value changed: the full reference of Li, Y. et al. (2026);
  AC318 is the epoxy and S6C10-800 the glass fibre; the laminates and the
  geometry convention of Dataset E.
- The NCR summary states every setting that sets its numbers. It gave the
  geometry and the laminate only, so two analyses with knockdowns of 0.88 and
  0.55 carried the same "as-analyzed" block. A new **Analysis settings** list
  has the load, the mesh and each setting in use that is not at its default,
  and the properties of a material that is not a library one. The JSON form
  carries the whole configuration. `build_analysis_summary` takes it as
  `config=` (#600).
- The NCR summary prints the warnings the page shows (a mesh too coarse for
  the wrinkle, and the two below) above its numbers. They come from
  `AnalysisResults.validity_warnings()`, and the text summary has them too
  (#600).
- App: a `graded` wrinkle with a decay floor of 0.9 or more is reported on
  the page, in the comparison, in the acceptable-limit search and in the NCR
  summary. It is a wave through the whole thickness, and its kink-band
  knockdown reads too high: version 1.5.0 gave 0.829 where `uniform` gave
  0.606. In this release the kink band gives 0.834 against 0.618, and the
  bending bound lowers the first to 0.667. The help of the slider called the two equivalent (#601).
- An undefined FE strength retention is shown as "undefined" with its reason,
  on the page, in the text summary and in the NCR summary. It read 0.000. The
  app refuses an FE run at 0 % strain, which read 1.000 (#604).
- The PDF of the NCR summary keeps typed text as it was typed. Two dollar
  signs in a note were taken for mathematics, and `**` was deleted, so `2**3`
  read `23` (#586).
- The command-line CSV labels the strength and knockdown with
  `strength_basis` and `knockdown_basis`. The per-run CSV now takes
  `max_failure_index` and `governing_criterion` from the wrinkled
  laminate's first-ply FE report and adds its `fe_load_factor`. Previously
  it paired the whole-mesh peak with the flat laminate's criterion.
  Predictions are unchanged (#580).
- `morphology="uniform"` with a `wrinkles` list was analysed as wrinkles that
  fade to flat surfaces, a milder defect: on an 8-ply laminate the closed form
  gave 0.70 and the FE 0.87, where the same wave entered with `amplitude`,
  `wavelength` and `width` gives 0.55 and 0.73. Each wave of the list now
  runs through the whole thickness. No published case uses the combination
  (#592).
- The wrinkles of a `graded` `wrinkles` list sit at their own `ply_interface`
  in the FE mesh. They were all centred on the middle of the laminate (or on
  `wrinkle_z_position`), so the interface changed nothing but the cohesive
  surface. Lists centred on the middle interface are unchanged, and so is
  every closed-form strength. **Published figure:** the FE retention of
  Dataset I (Calvo, seven waves at different depths) goes from 0.622 to 0.595
  against a measured 0.841, −26 % to −29 %. `wrinkle_z_position` together
  with a list is refused (#593).
- `load_state` loads each ply of an edge with its own lamination-theory
  stress. One average stress for all of them made the flat baseline fail at
  the edges, 7 % early under `Nx` and up to 17 % under `Ny`, which made
  `load_state_factor_knockdown` and the retention factors too high: 0.88 for
  a case that gives 0.835 by strain, and now 0.83. The baseline now matches
  lamination theory on any mesh, and the loaded side edges are left out of
  the gauge section. Runs with `applied_strain` are unchanged (#591).
- A `graded` wrinkle whose centre lies inside a ply (an odd number of plies,
  or `wrinkle_z_position` off a ply boundary) reached only part of its
  amplitude in the FE mesh with one element per ply: 75 % in 5 plies, 83 % in
  7. The ply that holds the centre now has all of it, whatever the elements
  per ply. Even ply counts with the wrinkle at the middle are unchanged.
  **Published figure:** the mean FE stiffness error of Dataset E (Li 2024)
  goes from 10.5 % to 10.4 % (#594).
- Loading a configuration with a wrong value for a material or a gate quotes
  a short form of the value, not all of it.
- The README said that Elhajjar (2025) compares the predictions with tests,
  and the API reference cited equations of that paper for the morphology
  factor. The paper reports coupon tests and has neither. No number changes.

### Numerical results
- **Closed-form knockdowns change: those of multidirectional laminates rise,
  in compression by 0.002 to 0.02 and in tension by up to 0.05 on the
  validation laminates, and those of glass, Kevlar and one carbon card fall
  in tension, by up to 0.16.** Two corrections:
  - *The share of the load the 0° plies carry.* A ±45° ply counts with its
    transformed stiffness, (Q11 + Q22)/4 + Q12/2 + G12. It counted with
    (E1 + E2)/4 + G12/2, which is 8 to 12 % too low for a carbon ply, 19 %
    for AC318 glass and 25 % for S-2 glass, so the 0° plies seemed to carry
    more and a wrinkle in them cost more. It does not move laminates
    without ±45° plies.
  - *The in-situ shear strength in tension* is
    √(8 G12 G_ref / (π t)), at least S12. The formula had the compliance of
    another crack problem in the place of G12. By card, where it is above
    S12: IM6G/3501-6 +20 %, M21E/IMA and YC300 +10 %, AS4 +9 %, IM7/8552 and
    IM10 +8 %, T700/2510 +5 %, T700 (Shi) +3 %, the other T700, T800 and T300
    cards within 1 %, AC318 glass −5 %, `UD_CFRP_PILATO2022` −8 %, Kevlar −9 %,
    S-2 glass −17 %. Tension knockdowns set by matrix cracking follow it, on
    unidirectional laminates too, by at most the same percentage. **They fall
    by up to 0.16 for S-2 glass, 0.08 for `UD_CFRP_PILATO2022`, 0.06 for Kevlar
    and 0.05 for AC318 glass**, most on long waves (S-2 glass, 8 plies at 0°,
    A = 0.8 mm, wavelength 60 mm: 0.913 → 0.758). A laminate without a 0° ply
    keeps its knockdown of 1; only the reported `kd_matrix` and `kd_0` move,
    because its in-situ strength is now S12 and was √2 S12.

  The default laminate and material (24 plies, IM7/8552, wavelength 16 mm,
  A = 0.366 mm):

  | Morphology | Compression | Tension |
  |---|---|---|
  | `stack`, `uniform` | 0.6056 → 0.6176 | 0.8276 → 0.8618 |
  | `convex` | 0.6484 → 0.6591 | 0.8276 → 0.8618 |
  | `concave` | 0.5659 → 0.5792 | 0.8276 → 0.8618 |
  | `graded` | 0.8304 → 0.8353 | 0.9905 → 0.9908 |

- **Whole-thickness waves the bending bound sets: knockdowns rise, by 0.004
  to 0.024 on the validation cases.** The load-path eccentricity is measured
  from the flat laminate, so a wave of amplitude A gives e = A. It was
  measured from the line through the ends of the three-wavelength window,
  which gave 1.1 A for an envelope as long as the wavelength. The default
  laminate with A = 0.8 mm: 0.4733 → 0.4778. **A `uniform` wave with an
  envelope longer than its wavelength rises by much more**, because the old
  offset grew with the envelope, up to 2 A: for the default laminate with
  A = 0.6 mm, 0.525 → 0.550 at `width` 16 mm, 0.418 → 0.550 at 40 mm and
  0.386 → 0.550 at 100 mm. Some of these waves also lose the bending-dominated
  flag (A = 0.366 mm, `width` 40 mm: e/t 0.141 → 0.083). Reported e/t values
  change with it, and lists of whole-thickness waves can move as well.
- **`graded` in compression: down by up to about 0.0012** (by 0.0005 to 0.0007
  on the validation cases), on unidirectional laminates too. The average over
  the profile uses 6001 points and the trapezoid rule; the mean of 500 points
  was that far off.
- The unvalidated delamination-onset estimate moves with both corrections, up
  or down: on Dataset M's multidirectional coupons it is now 14 to 260 %
  above the measured onset (8 to 244 %), on the unidirectional ones it does
  not move, and on the cards whose in-situ strength fell it is lower wherever
  the ultimate knockdown, which caps it, is lower.
- An `amplitude_profile` no longer moves the analytical knockdown of a single
  wrinkle. In a `wrinkles` list it still lowers the crests that sit off the
  centre, which can raise the bending bound.
- The closed-form corrections above do not change the moduli, the values of the
  penetration gates or the finite-element, cohesive-zone and
  progressive-damage models. Other entries of this release do change results:
  the refitted moulded gate preset ("Changed"); issues #564, #565, #567, #569,
  #571 and #592 for the closed form and #591 to #594 for the finite elements
  ("Fixed"); and issue #595 (below). A `uniform` wave
  run with a gate is compared with the bending bound all the same, so where
  the bound governs it rises as above.
- **Validation.** 94 of 115 analytical strength cases are within ±20 % (59 of
  74), and **10 are more than 20 % unsafe, where none was**: nine of the 30
  compression coupons of Dataset A, by up to +53 %, and Thor's severe
  quasi-isotropic wave, +20.2 %. Without the 15 cases the gate presets were
  fitted to: 79 of 100 within ±20 %, 89 within ±25 %, mean error −1.6 %. The
  shapes, the bending bound for wrinkles at one face, the fading in tension
  and the lengths of 60 of the wrinkles were chosen with the strengths known.
  No constant was fitted. The table lists every ledger case that moved. Its
  values before already include the change of issue #567 ("Fixed" above).
  Version 1.5.0 gave 0.873, 0.699 and 0.664 on C in tension and
  0.619, 0.656, 0.599, 0.603, 0.421 and 0.475 on the six groups of M, in the
  order of the rows; the default `graded` wrinkle in tension gave 0.9911.
  Corrections and data together, as predicted knockdown and error against the
  measurement:

  | Cases | Knockdown | Error |
  |---|---|---|
  | A, 30 rod-made coupons in compression | (13 withdrawn) → 0.348 to 0.865 | −13 % to +53 %, mean +13.1 % |
  | B, 30 rod-made coupons in tension | (7 withdrawn) → 0.617 to 0.830 | −28 % to +16 %, mean −11.4 % |
  | C compression 1, 2, 3 | 0.731, 0.644, 0.623 → 0.744, 0.681, 0.666 | −10.8, −5.2, −7.1 % → −9.4, +2.4, −0.8 % |
  | C tension 1, 2, 3 | 0.871, 0.695, 0.659 → 0.924, 0.820, 0.742 | −7.3, −16.3, −14.4 % → −3.4, −5.2, −4.1 % |
  | D humps 10, 20 % (were convex) | 0.610, 0.492 → 0.814, 0.750 | −16.4, −27.4 % → +11.6, +10.8 % |
  | D dents 10, 20 % (were concave) | 0.509, 0.412 → 0.675, 0.457 | −19.9, −1.6 % → +6.3, +9.1 % |
  | H-UD dents 10, 20, 30 % (were `tool_flat`) | 0.262, 0.156, 0.116 → 0.647, 0.457, 0.306 | −58.9, −68.4, −71.0 % → +1.3, −7.4, −23.4 % |
  | H-MD dents 10, 20, 30 % | 0.440, 0.369, 0.342 → 0.675, 0.457, 0.306 | −42.1, −22.4, +5.0 % → −11.1, −3.7, −6.2 % |
  | I-B5 (strip) | 0.770 → 0.807 | −8.4 % → −4.0 % |
  | J-QI-1, J-QI-2 | 0.399, 0.625 → 0.417, 0.636 | +15.1, −7.9 % → +20.2, −6.2 % |
  | J-UD-T1 (tension, new) | 0.154 | −44.8 % |
  | M-MD-1, -2 (were `graded`, now `rod`) | 0.601 → 0.587 | +6.1, +10.9 % → +3.7, +8.4 % |
  | M-MD-3 to -5 | 0.643 → 0.645 | −17.6, −7.0, −2.4 % → −17.3, −6.8, −2.1 % |
  | M-MD-6, -7 | 0.525 → 0.773 | −24.2, −31.4 % → +11.5, +1.0 % |
  | M-MD-8, -9 | 0.549 → 0.580 | −21.5, −6.2 % → −17.1, −0.9 % |
  | M-UD-10, -11 | 0.366 → 0.559 | −32.7, −32.4 % → +2.7, +3.2 % |
  | M-UD-12, -13 | 0.416 → 0.417 | +1.8, +3.1 % → +2.1, +3.4 % |
  | F (S-M-1 to -5, S-A-2), L-WM (6), kink band | down by 0.0005 to 0.0007 | within 0.2 points |

  Unchanged: J-UD-1 and -2, K, L-WL, L-WR, and every gate value.
  The modulus knockdowns of C, D, H and M follow their new sizes and shapes.
  Those of J, the only one of these datasets with a measured modulus, do not
  move.

  The second figure (first-ply FE and the onset estimates) has 15 of 30 points
  within ±20 % (14 of 31), with two onset points of Dataset C in place of
  three. The analytical onset estimate is −5.2 and +17.1 % on them (−22.5 to
  +1.9 % on the three). Its cap just below the ultimate sets both, so they do
  not test the energy criterion behind it. The first-ply FE, which is not in
  the figure for them, is at +3.9 and +22.5 % (−23 to +1 %).
- **Validation margins.** Multidirectional compression in the bending regime
  now has one, **0.718** (n = 35; it had 8 cases and none), and
  multidirectional compression that does not bend **no longer has one** (7
  cases; it was 1.00 on 17, eight of them withdrawn values). An NCR summary of
  such a wrinkle therefore reads "insufficient evidence" where it read "1.00".
  Tension, multidirectional: 0.908 → 0.915 (n = 43). Unidirectional
  compression stays at 1.00 (n = 13, one fewer: see "Removed").
- **Finite-element validation.** Datasets C and J were solved again on their
  corrected sizes: first-ply retention −3.6, +5.3 and +1.3 % on C in
  compression (−4.5 to −2.8 %), −11.9 to −19.8 % on C in tension (−25 % on
  average), +14.5 and +1.6 % on J quasi-isotropic (+15.7 and +2.1 %), −16.0
  and −21.2 % on J unidirectional (−15.5 and −20.9 %). The progressive-damage
  peak on C reads +21.7 to +33.8 % (worst +32.6 % before) and the load at
  cohesive-zone onset +21.9 to +50.2 % (worst +49.3 %). The models are the
  same; the sizes are not.
- **Finite-element results with `amplitude_profile` along x change.** The
  fibre angles left out the slope of the profile itself, so they were smaller
  than the slope of the plies in the mesh: 3.3° against 8° for a linear
  profile over 4 mm. In an 8-ply `uniform` example the first-ply strength
  retention goes from 0.503 to 0.582 with that profile, and by less with
  longer ones (0.544 to 0.583 and 0.582 to 0.591 at the default length). The
  default constant profile, a profile along y, the closed-form results and
  every validation case are unchanged (#595).

### Removed
- **Dataset G (Hsiao & Daniel 1996) is no longer validation data, for strength
  or for stiffness.** Its laminates are very thick, 9 and 19 mm (72 and 150
  plies), in a study of 1996, and compression tests of laminates that thick
  are not common practice.
  - **This was decided after its results were known.** The closed form was
    46 % too low on its one strength (0.356 against 0.660) and close on its
    two moduli: 0.560 against 0.571 and, with the linear fade through the
    thickness that its authors describe, 0.946 against 0.941. With the fade
    the package uses the second reads 0.862.
  - The −22 % that earlier versions gave for the strength came from the
    envelope of a single wrinkle, where the specimen's wave repeats along its
    length.
  - No prediction and no parity count changes: the strength was in none. With
    it they would be 94 of 116 and 79 of 101.
  - `validation/validate_modulus.py` and its figure score Datasets E and F
    only, so **no carbon laminate is left among their measured moduli**. On
    the S-glass ones that remain the script's closed form misses by 3.9 %
    (F) and 7.7 % (E) on average and the FE by 7.1 % and 10.4 %. The record
    now also gives the error of `analytical_modulus_knockdown` on Thor's
    carbon coupons (Dataset J): 42 % and 45 % too high on the long wave.
  - The material card `IM6G_3501_6` stays, and the letter G is not given to
    another dataset. The record is in `docs/internal/VALIDATION.md`.
- The draft JOSS paper under `paper/` (text, references and figure). A new
  draft will replace it. The workflow that builds its PDF stays and skips
  while there is no paper.

### Privacy
- **The app no longer asks for an email and no longer stores one.** The
  "Email (optional)" box is gone from the entry screen, with the code that
  wrote an address to the usage spreadsheet, and the notice on that screen
  says so. The anonymous usage log and the acknowledgment checkbox are
  unchanged. A spreadsheet used with version 1.5.0 or earlier, or with a copy of
  `main` from 30 December 2026 or earlier, may still hold
  addresses; the deployment guide says where they are and how to remove them.
- The entry screen says that an anonymous usage log is kept only when a
  Google Sheet is connected for logging. With none connected the app records
  nothing, and the notice used to say that it did.
- The `signup` row of the usage log no longer carries the session id.

### Earlier steps

These changes were made first. Where a step quotes a validation score, the
sections above replace it.

#### Third step: load factors, cohesive energy and crack band (1.7.0 on `main`)

**Coming from 1.5.0, recalculate every finite-element strength.** Most
fall, some by half. This step left the closed-form knockdowns of the
validation set unchanged; the sections above change them. Some inputs that
used to give a wrong number now stop with a message (see the first step).

Against measured strength, FE retention is within 20 % on 23 of the 25
multidirectional compression coupons of five studies and up to 54 % unsafe
on the other two, and conservative on all 25 unidirectional ones, by 11 %
to 66 %. In tension it does not predict damage onset: -32 % to +224 % on 12
coupons, unsafe on 10.

**Fixed**

- Load factors — **one definition everywhere.** A run with a `load_state`
  reported two different first-failure factors, up to a third apart:
  `load_state_factor` was taken from the most loaded integration point, the
  FE report's from element means. `load_state_factor` is now the report's
  first-ply factor.
- Load factors with a cure stress (`delta_T`) — **the cure stress is held
  fixed** while the load is scaled, in the laminate report and both FE
  reports. They scaled it with the load, although it is there before the
  load is applied. A ply that the cure alone has failed has a factor of 0,
  and if that is the flat laminate, the strength retention is flagged as
  undefined.
- Resin pockets and `enable_vf_gradient` — **an element keeps the strength
  its ply has in the laminate, less its share of pocket resin.** Since
  the second step any element with a trace of resin, or with a material adjusted for
  its fibre volume, was treated as a ply that nothing constrains.
- Cohesive zones — **the reported dissipated energy is the area under the
  traction law.** It was `GIc x area x damage`, up to hundreds of times too
  high at first damage, and used the mode-I toughness in shear.
- `ProgressiveDamageSolver(crack_band=True)` — **the softening follows its
  documented law.** Damage was driven by the stress of the already softened
  element and applied on top of earlier damage, so a bar in compression
  carried its full strength for ever. It now fails and dissipates
  `Gc_fiber`, on any mesh; elements too long for that are reported. It also
  runs about five times faster. Analyses do not use this option.
- The progressive-damage warning in the app and the NCR summary quoted the
  accuracy of the crack-band variant. It now quotes the model an analysis
  runs: +7 % to +74 % on multidirectional compression, -25 % to -51 % on
  unidirectional glass.
- Fitting a measured wrinkle — **a fitted bump keeps its own angle.**
  `to_config_kwargs` passed the length of the scan as the wavelength of a
  `gaussian_bump`, so one bump read as 6.0, 3.0 or 1.5 degrees on scans of
  30, 60 and 120 mm (it is 4.1). A `pure_sinusoidal` fit no longer gets an
  envelope that fades with the scan.
- Fitting a measured wrinkle — **a wrinkle that dips can be fitted.** It is
  fitted mirrored and marked `downward`; the fit was poor and gave half the
  amplitude. Handing such a fit to an analysis warns that the ply order has
  to be reversed.
- App — the warning that the elements are too long for the bending of a thin
  part is shown with the FE results.
- Solver classes — **`LoadState.Mx` and `My` apply that moment.** They were
  a displacement prescribed on one face: `Mx = 20` gave 22.8 N mm/mm and a
  stray axial force in one laminate, `My = 20` gave 5.3. They can now be
  combined with membrane loads. `Mxy`, `Qx` and `Qy`, which were ignored,
  are refused. Analyses take membrane loads only, as before.
- `FieldResults.equivalent_resultants` and `strain_energy` — **right on
  wrinkled meshes.** They used the box around each element, and read up to
  68 % and 52 % too high in one case. The energy no longer counts free
  thermal strain, the moment is taken about the middle of the section, and
  `reaction_forces` takes the applied (thermal) force.
- Penetration gate — **a gate used in tension or on a laminate that is not
  unidirectional is flagged** (`gate_out_of_scope`), whether it is a preset
  or your own calibration. It is a model of unidirectional compression, and
  gave no warning.
- `graded` with `decay_floor` near 1 warns in compression. It is the
  geometry of `uniform` but not its knockdown (0.82 against 0.59 in one
  case), although the theory page said the two were the same.
- `probabilistic_analysis` and `wrinklefe stochastic` labelled statistics of the
  analytical knockdown "full FE" when the FE had also run.
- `plot_dual_wrinkle_profiles` drew the convex and concave morphologies as
  stack: it left out the phase offset.
- `amplitude_profile_axis="y"` — **the taper is centred in the width.** Its
  peak was at one edge of the laminate, so the wrinkle faded across the
  whole part (1.46 degrees at one edge, 0.09 at the other).
- `modulus_retention` is a stiffness ratio for every run. With a
  `load_state` or a `delta_T` it was a ratio of mean fibre stresses (0.9995
  in one case, where the coupon keeps 0.967).
- `tool_flat` can be run, swept and sampled with `analytical_only=True`. It
  was refused because of the surface resin pockets it switches on itself.
- Ply discount of the thickness and transverse modes named by the maximum
  strain and Tsai-Hill criteria reduces the stiffness that failed. It
  reduced `E2` for a failure through the thickness.
- `MaterialLibrary.from_json` reads JSON text of any length; text of 256 to
  1023 characters raised "File name too long".
- `find_critical_value` accepts `wavelength=16` and NumPy numbers for fields
  that take any number.

**Numerical results**

- `load_state_factor`, its pristine value and its knockdown change for
  every run with a `load_state`.
- First-ply load factors and FE strength retention change for runs with a
  `delta_T`. Runs without one are unchanged.
- FE strengths change for runs with a resin pocket or `enable_vf_gradient`
  on laminates that are not unidirectional, `tool_flat` ones included. Two
  validation sets move: Shi's multidirectional troughs to -16 % to +15 % of
  the measurement (-22 % to +12 %), and the tension damage onset of Elhajjar
  and Shams to -32 % to +224 %, unsafe on 10 of 12 coupons (-45 % to +74 %,
  unsafe on 3). The earlier agreement on the second came from the fault. The
  FE warning in the app and the NCR summary quotes the new figures.
- FE results change for `amplitude_profile_axis="y"` with
  `transverse_mode="uniform"`, and `modulus_retention` for runs with a
  `load_state` or a `delta_T`.
- Crack-band strengths change (library users only). The fracture energy
  fitted to the Li (2025) coupons is 20 N/mm (3 before, fitted to the old
  behaviour); the fit is loose.
- `czm_energy_dissipated` and `czm_energy_per_interface` fall wherever an
  interface has not failed completely. Damage, stresses and loads do not
  change.

#### Second step: the finite-element strength path (1.6.0 on `main`)

The finite-element strength path, corrected. **FE strength numbers from
earlier versions should be recalculated**; most fall, some by half. This step
left the closed-form knockdowns of the validation set unchanged.

Against measured strength, on the 25 multidirectional compression coupons
of five studies, FE retention is now within 20 % on 22 (11 with the
earlier ply strengths on the corrected mesh) and more than 20 % unsafe on
2 (14). On
unidirectional compression it is conservative on all 25 coupons, by 11 %
to 66 %, where it had been unsafe on the most severe wrinkles.

**Fixed**

- LaRC05 — **each ply gets the strength its place in the laminate gives
  it.** Every ply was treated as thin, embedded between stiff plies, and
  0.183 mm thick, which raises its transverse and shear strength (for
  IM7/8552, from 62 and 92 MPa to 133 and 115). The laminate now supplies each ply block's real
  thickness and whether it is embedded, on a face, or in a unidirectional
  laminate, where nothing constrains it and the measured strengths apply
  (Camanho et al. 2006).
- LaRC05 — fibre tension is the fibre stress over `Xt`, as published; a
  shear term had been added to it.
- FE mesh — **a wrinkle is centred in the laminate.** The through-thickness
  decay was evaluated half a ply off, so a part and the same part turned
  over gave different answers (a failure index of 2.03 against 1.76), and
  the crest fell short of the amplitude. The app's cross-section preview
  and the surface resin pockets use the same ply boundaries.
- FE strength retention — **read in the gauge section**, more than one
  laminate thickness from the loaded ends. The flat multidirectional
  reference failed at a corner of the model, at a load that fell with
  every mesh refinement, so the retention never settled.
- FE stiffness and stress — **the reaction is divided by the area of the
  loaded face, not by the bounding box of the mesh.** A wrinkle that moves
  an outer surface makes the box taller than the laminate. A long, gentle
  wave (0.5 mm over 60 mm, 8 plies) reported a modulus retention of 0.61;
  it is 0.855, as beam theory gives. The same area is used for
  progressive-damage strengths and cohesive-zone nominal stresses.
- Progressive damage — **the first-failure load is located exactly.** It
  was interpolated between load increments as if the failure index were
  linear in the load, which misses by several per cent when it curves.

**Changed**

- **The default FE mesh is 36 elements along the length and 4 across**
  (12 and 6 before), in `AnalysisConfig`, the command line and the app.
  With 12, the strength retention of a graded wrinkle in a unidirectional
  laminate read 0.67 where it converges to 0.52. Runs take about 1.2 to 2
  times as long.
- `LaRC05Criterion(t_ref=...)` has no effect any more and will be removed
  in 2.0. Pass `ply_position` (`"embedded"`, `"outer"` or
  `"unidirectional"`) instead; the laminate analyses set it themselves.

**Added**

- A warning when the elements are longer than the laminate is thick, which
  makes a wrinkled part too stiff in bending. It names the `nx` to use.
- `Laminate.in_situ_contexts()`, `MeshData.gauge_elements()` and
  `MeshData.loaded_face_area()`.

**Numerical results**

- FE strength retention, first-ply load factors, failure indices and
  progressive-damage strengths change for nearly every laminate.
- First-ply failure of the flat laminate by lamination theory
  (`failure_report`) uses the corrected ply strengths, so its load factors
  change where a matrix or shear mode governs.
- FE modulus retention and cohesive-zone nominal stress change for
  wrinkles that move an outer surface, and slightly elsewhere through the
  mesh correction.
- The reported load-path eccentricity shifts slightly (Shi's 20 % trough
  0.117 to 0.113).
- The crack-band fracture energy (`Gf = 3.0`) was fitted with the earlier
  criterion and **has not been refitted**: it now reads 25 % to 28 % low on
  the two milder Li (2025) wrinkles.
- FE guidance, the app and NCR warnings, and the validation tables and
  figures are rewritten to the new figures.

#### First step: wrong or misleading numbers without a message (1.5.1 on `main`)

Fixes from an audit of the code. This step left the closed-form
knockdowns of the validation set unchanged. Some inputs that used to return a wrong or
misleading number now **stop with a message**, listed under Changed:
wrinkled layups with plies away from 0, ±45 and 90 degrees, strength
targets in MPa for layups that are not unidirectional, and custom
materials with misspelt or missing properties. If you used
`solver="iterative"`, multiple wrinkles in tension, or a load factor from
a cohesive-zone run that stopped early, repeat those runs.

**Changed**

- Closed-form models — **a layup with plies away from 0, ±45 and 90
  degrees is refused.** Such plies were left out of the load-share factor
  `f_0` without a message, so `[5/90/90/5]` reported no strength loss
  where `[4.9/90/90/4.9]` lost 18 %, and `[±30]` was treated as
  unidirectional. The message names the angles. Laminate theory, meshing
  and the FE classes still take any angle, but `WrinkleAnalysis.run()`
  computes the closed-form knockdown on every path and so refuses the
  layup too. A flat laminate (no wrinkle) is accepted whatever its layup.
- Multi-wrinkle runs — **fields that `wrinkles` replaces can no longer be
  varied.** A sweep, Monte Carlo run or `--config` override of
  `amplitude`, `wavelength`, `width` or `phase` changed nothing: the sweep
  gave identical rows and the Monte Carlo run reported zero scatter. All
  of them now raise, as goal seek already did for two of the fields.
  `compare_morphologies` and `enable_resin_pocket` are refused with
  `wrinkles` for the same reason.
- Custom materials — **a configuration's `custom` material must spell its
  properties correctly and state its elastic constants and strengths.**
  Unknown keys were dropped and missing ones took the IM7/8552 value:
  `"XC": 700` ran at 1200 MPa.
- MPa strength — **labelled as the 0-degree ply's unless the laminate is
  unidirectional.** `analytical_strength_MPa` is the knockdown times `Xc`
  or `Xt`, so a flat quasi-isotropic laminate was reported at 1200 MPa.
  `summary()`, the command line, the JSON exports and the analysis summary
  now say so (`AnalysisResults.analytical_strength_basis`), `compare` ranks
  by knockdown, and the goal-seek tables show the column only for an MPa
  search. **An MPa target (`target_strength_MPa`, `--target-strength`,
  `objective="strength_MPa"`) is refused for any other layup**: it set an
  acceptance limit against the wrong strength. The number itself has not
  changed.

**Fixed**

- Iterative solver — **`solver="iterative"` returned wrong results without
  a warning.** Prescribed displacements were imposed with a penalty that
  dominated the convergence test, so conjugate gradient stopped far from
  the solution: the default configuration reported a modulus retention of
  2.35 (direct solver: 0.996) and a strength retention of 0.47 (0.95).
  The prescribed DOFs are now eliminated and the true residual is checked.
  The direct solver used the same penalty and lost precision to it: on some
  meshes displacements were off by up to 0.24 %, by an amount that depended
  on the operating system. It eliminates them too.
  Measured honestly, conjugate gradient does not converge with the default
  incomplete-LU preconditioner, which is not symmetric; that combination
  now uses BiCGSTAB, which takes under ten iterations.
- Multi-wrinkle runs — **the tension knockdown, the delamination onset and
  the damage index read the unused scalar `amplitude` and `wavelength`.**
  The same wrinkle gave a tension knockdown of 0.746 or 1.000 depending on
  them. Each wrinkle is now evaluated with its own dimensions and the
  worst governs. `summary()` and the JSON export list the wrinkles.
- Penetration gate — **the damage index is computed.** It was left at 0
  ("pristine"), so the severity band ignored it.
- Configuration — **option names are stored in their canonical spelling.**
  `loading="Tension"` passed validation and then ran the compression
  model; `solver="Iterative"` and `amplitude_profile="Gaussian"` failed
  during the run.
- Configuration — **overriding a saved configuration gives the same answer
  as writing it out.** `--config case.json --wavelength 30` kept the
  domain length of the old wavelength, and a new `--angles` kept the old
  mid-plane interfaces, so the wrinkle was off centre. Monte Carlo samples
  of `wavelength` had the same fault. Values the user pinned are kept. A
  saved `tool_flat` case can now be compared with other morphologies.
- Laminate failure report — **plies are evaluated at both faces when the
  load bends the laminate.** Only the middle of each ply was checked, so
  a single ply in bending could never fail and a `[0/90/90/0]` laminate
  was credited with twice its load. Membrane loads on symmetric laminates
  are unaffected.
- Combined load with `delta_T` — **`load_state_factor` no longer scales
  the cure stress with the load.** It overstated the failure load by about
  1 % in the case checked; re-solving at the reported factor now gives a
  failure index of 1.
- Cohesive-zone runs — **`modulus_retention` and
  `modulus_retention_global` are computed.** Both were always 1.0. The
  values are those of the undamaged coupon, as on the linear path.
- Cohesive-zone runs that stop early — **first-ply load factors refer to
  the applied strain.** They referred to the last converged increment: a
  run that stopped at 20 % of the load reported 1.07 where the coupon
  fails at 0.21. `czm_load_fraction` records how far the run got, and the
  summary says so.
- Goal seek — **looks for a dip next to the lowest scan point before
  reporting `no_crossing`.** Nine points between 1 and 90 mm missed a
  knockdown of 0.55 at 2.75 mm, and the message said no defect size fails.
- App — **a loaded case or shared link that the app cannot represent says
  so.** Multiple wrinkles, a combined load, an adjusted
  `kink_band_quadratic_coeff` and an amplitude above 5 mm were dropped or
  clamped under the message "Config loaded". The sidebar now lists every
  setting that differs from the file.
- App — **strengths and stiffness are the laminate's, or say whose they
  are.** The strength metric is labelled as the 0° ply's for
  multidirectional layups, and the before/after card shows the laminate's
  own axial modulus: it showed the ply's `E1`, 171 GPa for a
  quasi-isotropic laminate of 65.
- App — **cohesive toughness and strength follow the material.** They kept
  the values of the first material chosen, or of the case loaded before.
- App — a mesh too coarse for the wrinkle is reported, and the goal-seek
  and morphology-comparison views show the bending warning that a single
  run shows.
- Structured JSON export — **no longer fails for a penetration gate,
  multiple wrinkles, a load state or a resin-pocket material.** It raised
  after the analysis had run, and the result was lost.
- Shared links — every unusable link raises `PermalinkError`, and the
  reason is shown as plain text.
- Layups — **at most 1000 plies** in a layup string, shared link or
  uploaded file, checked before the notation is expanded.
- Saved results — **an archive with a through-width wrinkle can be opened
  again.** It saved without complaint and failed on loading. Archives
  written before this release do not hold the profile and say so.
- `Laminate.H` — **the coupling term had the wrong sign**, as if every ply
  were at minus its angle. Nothing in the package uses it.
- `CohesiveProperties.beta` — values other than 1 are refused. The law's
  strength was then not `tau_max`.
- `scripts/validate.py` fails when a prediction is NaN; it passed.

**Tests**

- **Five cohesive-zone tests that could not fail now can.** They were
  marked as expected failures as a whole, so a crash counted as a pass,
  and one had been crashing: `test_enf_monotonic.py` stopped in the solver
  before its first check. It is removed, since
  `test_enf_experimental_validation.py` covers the case on the real
  specimen. The other four assert what holds and pin each known
  disagreement at its measured value.
- Validation record — **the 50 % mixed-mode bending peak load is not
  reproducible.** It was quoted as a −2 % match with the NASA test. The
  same code gives 530 N on some processors and 404 N on others, against
  543 N measured, which showed as soon as the test could fail. Mixed-mode
  bending was already listed as not validated.
- `tests/test_independent_checks.py` checks results against hand formulas:
  thermal stress in wrinkled plies, the incompatible-mode element,
  geometric stiffness, the cohesive law, in-situ strengths, transverse
  shear stiffness and the severity index. An audit had planted bugs there
  that no test caught.

**Privacy**

- App — **an email left at the entry page is no longer stored next to the
  analyses.** The notice called the usage log anonymous, but the row with
  the email carried the same session id as that visitor's runs. Emails now
  go to a separate tab with the date only, and usage rows carry none. See
  `docs/internal/DEPLOYMENT_STREAMLIT.md` for clearing older sheets.

**Numerical results**

- No validation-ledger prediction changes (85 cases, compared at full
  precision). The direct solver's results move by at most 0.006 % in the
  retentions and load factors of eight cases checked. The other changes above affect `solver="iterative"` runs, tension
  and severity in multi-wrinkle runs, severity on the penetration-gate
  path, runs that overrode a saved configuration, and the outputs listed
  under *Fixed* for bending loads, combined loads with `delta_T` and
  cohesive-zone runs.

## [1.5.0] - 2026-12-20

Two changes in this release are **breaking**, and both are described
under Changed: the analytical tension model has two mechanisms, so its
path identifier `three_mechanism` is now `two_mechanism` in the
validation-margin regimes and the JSON export (issue #546); and three
report and export names that said something other than what they hold
are renamed (issue #512). The dependency floors are also raised
(Changed, "Packaging"). Entries under Numerical results change
predictions; read them before comparing results with 1.4.0.

### Added
- Documentation — the Model parameters page now says what the validation
  margins are (a fitted factor on the knockdown for each model, loading
  and laminate class) and where their current values are tabulated, and a
  new section, "Scope of the calibration data", gives the reasons stitched
  wet-layup laminates (Dataset L) and one-sided surface troughs
  (Dataset H) lie outside the calibrated scope.
- Documentation — **every constant of the analytical models is listed on
  one page**, `docs/model_parameters.md`: the morphology factor, the
  kink-band confinement constants and the UD-dominated threshold, the
  bending threshold, the reference mode II toughness of the tension
  model, the two penetration-depth presets and the settings of the
  validation margins. Each row gives the value, where it lives in the
  code, what it was fitted on and whether it is specific to a material
  system. `tests/test_model_parameters_doc.py` checks every value against
  the code, so the page cannot drift.
  - The reference toughness (1.0 N/mm) was a local variable inside the
    tension model; it is now the module constant
    `wrinklefe.analysis._GIIC_REF`. No prediction changes.
  - The page records its effect on the validation: halving it leaves 17
    of the 24 pooled tension cases within ±20% instead of 21, all of the
    four that leave on the conservative side; doubling it keeps 21 but
    makes 12 predictions unsafe instead of 8; neither makes any
    prediction more than 20% unsafe.
- Progressive damage — **a result says whether it can be read as a
  strength.** Two things can make `progressive_strength_MPa` something
  else, and neither was reported:
  - the damage iteration may not settle at a load increment. The solver
    knew (`ProgressiveDamageResult.converged`) and the analysis dropped
    it;
  - the load may still be rising when the strain ramp ends, so the
    "strength" is the stress at the end of the ramp.

  `AnalysisResults.progressive_status` now records, for the wrinkled run
  and the pristine baseline, whether the iteration settled, at which
  increments it did not, which increment carried the most, and whether
  the load peaked inside the ramp. `progressive_converged` and
  `progressive_reached_peak` summarise it, and `progressive_warnings()`
  says what is wrong and what to change. The warnings are printed in the
  text summary, logged, and carried in the JSON `progressive` block
  (schema 2.1), the NCR summary and the result archive (format 1.6). An
  unsettled increment after the peak is recorded but not warned about: it
  is common and does not change the strength.
  `ProgressiveDamageResult` gains `unsettled_increments`. No number
  changes.

  The first thing this exposed was the automatic ramp in tension, which
  ended before the fibres failed. That is fixed (issue #531, under
  Numerical results below).
- CLI — **`python -m wrinklefe` runs the command-line interface.** It is
  the same entry point as the `wrinklefe` script, for when the script
  directory is not on `PATH`. It used to fail with "No module named
  wrinklefe.__main__".
- Summary — **`AnalysisResults.summary()` states the first-ply-failure
  results.** The text summary, which `wrinklefe analyze` prints, showed an
  FE run's displacement and modulus retention but no strength result. It
  now lists the factor on the applied load at which the first ply fails,
  with the criterion, ply and mode, for:
  - the wrinkled laminate, from the FE field;
  - its flat FE baseline;
  - the pristine laminate by lamination theory.

  It also prints the FE strength retention and one line saying that FE
  strength is indicative, not an allowable. A thermal analytical run shows
  the lamination-theory line alone, and an analytical run without a
  thermal load shows no block.
- Failure report — **per-ply first-ply failure of the wrinkled laminate,
  from the FE field.** The per-ply table and the app's per-ply chart
  described only the flat laminate by lamination theory, which is the
  same for any wrinkle. `AnalysisResults` gains `fe_failure_report`, built
  from the wrinkled FE stress field at the applied load, and
  `fe_failure_report_pristine`, the same for the flat FE baseline the
  retention factors are formed against. For each ply they give:
  - the largest element failure index (the element mean over its Gauss
    points, the measure `retention_factors` uses, so the ratio of the two
    maxima is the retention factor);
  - its failure mode;
  - the factor on the applied load at which the ply first fails, found by
    scaling the stress field rather than as `1 / FI`.

  For the default quasi-isotropic example at 1% compression, the first
  ply fails at a load factor of 0.54 in the wrinkled laminate, against
  0.68 for the flat FE baseline and 0.70 by lamination theory.

  Where they appear:
  - JSON export (schema 1.9): a `fe_first_ply_failure` block with
    `wrinkled` and `pristine` entries, and `fe_max_FI`, `fe_min_RF`,
    `fe_critical_mode`, `fe_critical_criterion`, `fe_pristine_max_FI` and
    `fe_pristine_min_RF` in each `per_ply` row.
  - Per-ply CSV: the same six columns, appended after the existing ones.
  - App: a "Per-ply failure index, wrinkled laminate (FE)" chart with the
    flat baseline beside each ply, and the first ply failure of each. The
    lamination-theory chart moves into an expander.
  - Archive: format 1.4 stores both reports.

  `LaminateFailureReport` also gains `ply_failure_modes`, so the per-ply
  `critical_mode` is now given for every ply, not only the first- and
  last-failing ones. The two reports add about 0.5 s to an FE run,
  whatever the mesh size.
- `tool_flat` — **a core that decays toward the free face** (issue
  #469): `AnalysisConfig.tool_flat_free_face_fraction` (CLI
  `--tool-flat-free-face-fraction`), default 1.0, the unchanged
  full-amplitude core. With one face pinned and a value `f < 1`, the core
  decays linearly from full amplitude at the end of the transition to
  `f · amplitude` at the free face: waviness sharpest next to the flat,
  pinned face and a gentle bump on the other, the geometry of a wrinkle
  formed over a rod against the tool. FE geometry only (the analytical
  path reads the peak angle). It is rejected with both faces pinned or
  with no core left, and the decaying core has its own element-inversion
  bound, `amplitude · (1 − f) ≤ 0.8 · (n_plies − 1 −
  surface_transition_plies) · ply_thickness / nz_per_ply`.
- CLI — **`wrinklefe compare --morphologies`** (issue #471): a
  comma-separated list of any of the six morphologies (stack, convex,
  concave, uniform, graded, tool_flat; case-insensitive, duplicates
  dropped). The default is still stack, convex and concave. An unknown
  name exits with status 2 and lists the choices.
- **The JOSS paper's source** is in `paper/` (`paper.md`, `paper.bib`,
  and the headline parity figure), and `.github/workflows/draft-pdf.yml`
  builds it into the Journal of Open Source Software's PDF with Open
  Journals' toolchain on every change to `paper/` (download the `paper`
  artifact).

### Changed
- **Breaking** — the analytical tension model has two mechanisms, not
  three (issue #546). The fibre load-rotation term, `KD = cos²θ`, is
  removed from the minimum: it never governed a validation case (the
  matrix term governs 20 of the 24 pooled tension cases, the out-of-plane
  term the other 4), and it is the least well founded of the three, an
  axial projection with no failure criterion behind it.
  - `tension_mechanisms` no longer has a `kd_fiber` key, and its `mode` is
    `"matrix"` or `"OOP σ₃₃"`, never `"fiber"`. The app's mechanism chart
    shows the two remaining bars.
  - The model is renamed from three-mechanism to two-mechanism. The
    analytical path identifier `three_mechanism` becomes `two_mechanism`
    in `wrinklefe.core.margins` (regime keys such as
    `two_mechanism/tension/md/non-bending`), in the shipped
    `validation_margins.json` and in the JSON export's
    `validation_margin.regime.path`. Code that looks up a regime by the
    old key must use the new one.
- Validation — **mixed-mode bending is no longer presented as validated.**
  The three MMB tests (25, 50 and 75 % mode II) did not reproduce the
  NASA/TM-2020-220498 test: its lever fixture is not published, so the
  model drives the specimen with a hand-calibrated displacement ratio;
  the TM's displacement is a laser reading near the lever pivot, not the
  specimen's deflection; and the peaks are off by +75 % and −51 % at 25 %
  and 75 %.
  - The cohesive-zone model is now described as validated in pure mode I
    and mode II (DCB +12 %, ENF +5 %, four-point bend −6 % on peak load).
    `docs/theory.md` had said the mixed-mode peaks fall within about 15 %
    and the DCB peak over-predicts by about 35 %; neither was true of the
    current results.
  - The three MMB tests stay as regression checks on the solver (mode
    mixity, damage propagation), still marked as expected failures, and
    no longer draw figures. `figures/phase7_mmb_{25,50,75}_validation.png`
    are removed. The mixity synthesis figure stays, under a section of
    the validation record that says what it does and does not show.
- **Breaking** — three names that said something other than what they
  held are fixed (issue #512). Nothing is deprecated first: the old names
  are gone.

  | Was | Now | Why |
  |---|---|---|
  | Top-level `load_factor` in the structured JSON | removed; read `first_ply_failure.load_factor` and `analytical.analytical_knockdown` | One key held the pristine laminate's first-ply load factor on an FE run and the analytical knockdown on an analytical one. Both are of order one, so the number did not say which it was. |
  | `LaminateFailureReport.lpf` | `LaminateFailureReport.max_index` | It was documented as last-ply failure. It is the ply with the highest failure index at the applied load; a last-ply failure needs a progressive analysis. Its text summary says so too. |
  | `LaRC05Criterion(max_phi_c_iter=..., phi_c_tol=...)` | removed | Accepted, stored and never read: the kinking misalignment is a closed-form evaluation. Passing one now raises `TypeError`. |

  - The structured JSON's `schema_version` is **2.0**. Every other key
    is where it was.
  - The result archive format is 1.5. Archives written with `lpf` (up to
    format 1.4) still load, into `max_index`.
  - To migrate a script: replace `data["load_factor"]` with
    `data["first_ply_failure"]["load_factor"]` (check for `None` first:
    there is no report on an analytical run without a thermal load) or
    `data["analytical"]["analytical_knockdown"]`, whichever it meant;
    replace `report.lpf` with `report.max_index`; and drop the two
    LaRC05 arguments.
- Docs — **`ArcLengthSolver` and `ContinuumDamage` are labelled
  experimental** (issue #513). Both are in the API reference, but no
  analysis path uses either: no `AnalysisConfig` option selects the
  arc-length solver, and the progressive-damage solver degrades with
  `PlyDiscount`. Their docstrings, the theory page and the README now say
  so, and that their interfaces may change without a deprecation period.
  No code path changes.
- Internals — **`wrinklefe.analysis` is now a package** (issue #509, first
  step). The 6,845-line `analysis.py` is split, as a pure move, into the
  closed-form models, the configuration, the results, the FE per-ply
  failure report and the pipeline. `wrinklefe.analysis` is still the place
  to import from: every function, class and constant the module defined is
  re-exported, and so is everything it imported from the rest of the
  package (`from wrinklefe.analysis import LoadState` still works). Results
  are unchanged: the full suite, `validate.py` and `fit_margins.py` pass
  as before. Two things differ:
  - the classes now report a private module, for example
    `wrinklefe.analysis._config.AnalysisConfig` in a `repr`;
  - the standard-library and NumPy names the old module happened to
    import (`wrinklefe.analysis.np`, `.json`, `.math`...) are gone.
- Internals — **the configuration's 940-line validator is twelve functions
  in a module of its own** (issue #509, second step).
  `AnalysisConfig._validate` held every check in one method. They are now
  in `wrinklefe.analysis._validation`, one function per concern (laminate,
  wrinkle geometry, loading, placement, mesh and solver, the closed-form
  model's parameters, resin pockets, `tool_flat`, the fibre-volume
  gradient, progressive damage, cohesive zones, the multi-wrinkle list),
  and `validate_config` calls them in the order the method ran them.
  - It is a pure move: the 77 statements are the same statements in the
    same order, compared as syntax trees, with `self` renamed. Every error
    message is unchanged, and so is which error is reported when several
    fields are wrong. The full suite, `validate.py` and `fit_margins.py`
    pass as before.
  - `_config.py` falls from 2,170 lines to 1,113. `WrinkleSpec` moves to
    `wrinklefe.analysis._wrinkle_spec` so the configuration and its checks
    can both import it; `from wrinklefe.analysis import WrinkleSpec` is
    unchanged, and its `repr` now names that module.
  - New tests pin the order of the checks and that each field is refused by
    the check named for its concern and by no other.
- Internals — **the 3,000-line pipeline module is five** (issue #509, last
  step). `WrinkleAnalysis` keeps `run`, `compare_morphologies` and
  `parametric_sweep`, and inherits its other methods from one class per
  concern: the cohesive path, failure evaluation and retention, meshes
  and material zones, and the closed-form results of a run. Each class
  inherits the one it calls into, so the modules depend on each other in
  one direction.
  - It is a pure move: all 30 methods and the module's functions and
    constants are identical, compared as syntax trees. The full suite,
    `validate.py` and `fit_margins.py` pass as before.
  - No module in the package is longer than 1,200 lines; the single
    module it started as was 6,845.
  - `WrinkleAnalysis` is still `wrinklefe.analysis.WrinkleAnalysis`, and
    patching a method on it works as before. A test that patched a name
    inside `wrinklefe.analysis._pipeline` has to patch it in the module
    that now uses it.
- Performance — **progressive-damage runs take about half the time, and
  multidirectional ones now finish.** The solver gave every failed element
  a degraded material of its own. The values were the same for every
  element that failed in the same mode from the same material, but the
  failure evaluation groups elements by material object, so it made one
  LaRC05 call per failed element. On a 24-ply quasi-isotropic laminate one
  evaluation came to take twenty times longer than the FE solve it
  followed, and a run with two load increments had not finished after
  eight minutes. The degraded material is now shared between elements
  that degrade identically.
  - Results are identical to the last bit (strength, knockdown and the
    whole load history) on four reference cases: unidirectional with and
    without a resin pocket, quasi-isotropic in compression and in tension.
  - Those cases take 2.8 to 10.7 s, down from 5.9 to 20.9 s. The
    quasi-isotropic run above now takes 105 s, and 266 s at 15 increments.
- Performance — **`wrinklefe.sweep.run_sweep` no longer runs FE solves it
  throws away.** It ran a full FE analysis for each of three morphologies
  at every grid point, about 40 s apiece on its 30 × 15 mesh, and then
  returned closed-form metrics only. Those metrics are identical with and
  without the solve (tested for all three morphologies). Each point now
  runs the analytical path: the README's 3 × 3 example takes about a
  second, where its 27 solves had not finished after 19 minutes.
  - `fine_mesh=True` (and `--fine` on the module's command line) chose the
    mesh of that discarded solve and changed no returned number. It is
    still accepted, does nothing, and logs a warning.
  - For a sweep of FE results, use `WrinkleAnalysis.parametric_sweep` with
    `analytical_only=False`.
- Performance — **cohesive (delamination) solves take about a quarter
  less time, with bit-for-bit the same results.** Each Newton iteration
  rebuilt three things that never change: the displacement-jump matrix at
  each Gauss point, each cohesive element's global DOFs, and the row and
  column indices of its tangent. They are now built once. On the
  four-point-bend validation solve (200 increments, 13,846 Newton
  iterations) the time falls from 1,251 s to 903 s, and the
  load-displacement curve, the damage and the 65 non-converging increments
  are identical to the last bit. The jump matrices and index arrays are
  shared and read-only.
- App — **the Export tab's code moved out of the page script into
  functions** (issue #510, first step). The tab offers exactly what it did:
  every download and every line of text was compared before and after, for
  an analytical run, an FE run, the morphology comparison, and the analysis
  summary with and without an acceptance limit. The builders behind the
  downloads (`_results_json_payload`, `_retention_csv`, `_comparison_json`,
  `_summary_inputs`, `_summary_file_stem`) now have unit tests; before,
  only a full app run could reach that code.
- App — **the Analyze tab moved into functions too** (issue #510, second
  step). `_render_preview` draws the live preview and `_render_results`
  one run's results; the tab's block in the page script drops from 799
  lines to 63. The page renders exactly as before: all 2,630 elements of 25
  recorded cases match (novice and expert, analytical and FE, compression
  and tension, goal seek, morphology comparison, stale inputs, every
  morphology, surface pockets, layups that do not parse), with plots
  compared by image content. Now unit-tested: the numbers on the *Before /
  after* card (`_before_after`), the graded morphology's amplitude
  fractions, and the preview's three figures.
- App — **the sidebar and the three button handlers are functions, and
  the sidebar's inputs are a value** (issue #510, last step). The sidebar
  was 1,233 lines of page script that left about a hundred module-level
  names behind; the function that builds the analysis payload, which is the
  run cache key and the fingerprint the "inputs have changed" warning
  compares, read 30 of them as globals, so it could only be exercised by a
  full app run.
  - `_render_sidebar()` returns a frozen `SidebarInputs`, and
    `_assemble_cfg_payload`, `_live_cfg_payload`, `_current_config` and the
    comparison payloads take it as an argument.
  - The rule that an FE-only feature (cohesive zones, surface resin
    pockets, a transverse envelope) overrides *Analytical only* was written
    out three times; it is now `SidebarInputs.effective_analytical_only`.
  - *Run analysis*, *Find acceptable limit* and *Compare morphologies* are
    `_handle_run`, `_handle_goal_seek` and `_handle_comparison`; the
    config-sharing block and the Help tab are functions too.
  - Code outside any function falls from 2,427 lines to 664: imports,
    constants, and a page script of about 50 lines that only calls.

  The page renders exactly as before. Two recordings were compared before
  and after: the 25 result cases of the earlier steps (2,632 elements), and
  82 new cases that walk the sidebar's branches (7,490 elements): every
  material including an edited custom one, each process, cohesive zones,
  the transverse envelope with and without them, the through-thickness
  profile, both tool-flat sides, tension with a cool-down and a custom
  mesh, every goal-seek parameter and both target modes, a bad bracket, the
  comparison with too few and with three morphologies, the demo, Reset, a
  layup that does not parse at each button, and an opened permalink. Each
  case also compares the payloads the page stored. 70 new unit tests cover
  the payload: which keys it carries and when, and that a click or a
  search setting never makes a run stale.
- Packaging — **the dependency floors are raised to versions that work,
  and CI now tests them** (issue #507). `pyproject.toml` declared
  numpy>=1.24, scipy>=1.10 and matplotlib>=3.7, and CI only ever installed
  the newest versions. Installed at those floors, 8 tests fail:
  - `solver="iterative"` raises `TypeError`, because the library calls
    `cg(rtol=...)`, which SciPy added in 1.12;
  - the app uses `np.trapezoid`, which NumPy added in 2.0.

  The floors are now numpy>=2.1, scipy>=1.14 and matplotlib>=3.9, the
  versions `requirements.txt` already required and the oldest series that
  cover Python 3.10 to 3.13. A new `test-min-deps` CI job installs exactly
  those versions on Python 3.10 and runs the fast suite, with the pins
  derived from `pyproject.toml` by `scripts/min_constraints.py`. If you
  are on an older NumPy or SciPy, upgrade before installing this release.
- Documentation — **the API reference covers every public module**
  (issue #508). It documented 3 of the 12 failure modules, had no
  elements page, and left out the matplotlib plots, the cohesive mesh
  builder and the sweep module. Their docstrings, formulas included, were
  never published and never checked by `sphinx-build -W`. Added:
  - the Hashin, Puck, Tsai-Wu, Tsai-Hill, maximum-stress and
    maximum-strain criteria, the kink-band and interlaminar-damage models,
    the delamination report and the post-failure degradation models;
  - an elements page (hexahedra, the cohesive element, quadrature);
  - the 2D and 3D matplotlib plots and the plot style helpers;
  - `insert_cohesive_interface` and a sweep page.

  A new test fails when a public module is missing from the reference.
  `failure/base.py` no longer defines the reserve factor as `1 / FI`: it
  is the factor by which the load can be scaled before failure, and equals
  `1 / FI` only for an index linear in the load. Two docstrings in the
  sweep module were fixed so that they render.
- CI — **the test jobs run in parallel** (issue #504). `test-full`, which
  gates every merge, ran the whole suite serially and took 70 to 98
  minutes. It and the matrix cells now pass `-n auto` to pytest, using
  `pytest-xdist` (added to the `dev` extra). On four cores the fast lane
  takes about two minutes locally instead of six to eight. The benchmark
  suite is unchanged and still runs serially. `test-full` also uses the
  work-stealing scheduler: a few validation solves take 10 to 15 minutes
  each, and the default scheduler queued several on one worker, which
  left the job at 64 minutes.
- Meshing — **`WrinkleMesh.to_vtk` and `to_abaqus_inp` call
  `wrinklefe.io.export`.** They were an untested copy of
  `export_vtk` and `export_abaqus_inp` whose header and comment text had
  drifted from the originals. Their files now match those functions'
  output, header and comment lines included, and a missing parent
  directory is created. The nodes, cells, sets and data are unchanged.
  New tests parse both formats back and check them against the mesh.
- App — **the Cohesive Zone Modeling results show the damage onset.**
  The panel listed damage, energy and crack length but not the load at
  which delamination starts, so the loaded-end check of issue #465 never
  reached the app. It now shows the onset stress and where along the
  coupon it is (`x/L`). When the onset is at a loaded end of the model
  (a boundary-condition artefact rather than the wrinkle), a warning
  says so and gives the onset away from the ends.
- Documentation — **one-sided surface troughs are stated as outside the
  closed-form scope** (issue #461). The guidance table in Interpreting
  results gains a row for them, and the one-sided-trough section, the
  validation record (Dataset H) and the README say so. No closed-form
  knockdown is offered for a one-sided trough in compression. The
  kink-band on the `tool_flat` geometry is a screen only: 22% to 71%
  conservative on five of Shi's six troughs and 5% unsafe on the
  deepest multidirectional one. The bending bound covers
  whole-thickness waves only. The guidance is FE on the measured
  profile. A model or bound needs a second laboratory's
  one-sided-trough strengths, and none is known: Pilato et al. (2022)
  are whole-thickness waves, and Krishnappa & Gururaja's one-sided humps
  are quarantined. Text only.
- `tool_flat` — **the amplitude bound is side-aware** (issue #469). The
  transition elements next to a pinned top face are squeezed over the
  wrinkle crest, so `amplitude ≤ 0.8 · surface_transition_plies ·
  ply_thickness / nz_per_ply` stays as it was for `top` and `both`. With
  only the bottom face pinned the ramp rises going up: the crest elements
  stretch and only those over the trough lobe are squeezed, so the bound
  is now divided by the profile's trough depth fraction τ (the deepest
  trough as a fraction of the amplitude; 0.29–0.47 on Dataset M). Such
  configurations admit a 2–5 times shorter ramp; nothing that was
  accepted before changes. `AnalysisConfig`, the goal-seek search cap,
  the app's bound hint and the CLI help use the same bound
  (`wrinklefe.core.morphology.tool_flat_amplitude_bounds`).
- `CITATION.cff`'s `message` now names the concept DOI. Zenodo copies the
  message into each archived version's Notes, where the old wording,
  "please cite it as below", had nothing below it.
- Documentation — **install from PyPI.** WrinkleFE 1.4.0 is on PyPI, so
  the README, Getting started, the tutorial, the API page for the Plotly
  figures and the PyVista import error now give `pip install wrinklefe`
  (and `wrinklefe[extra]`) instead of a GitHub URL; the GitHub install
  stays documented for the unreleased development version. The README
  gains a PyPI badge, a Read the Docs badge, and a line under its
  opening sentence linking the documentation, the install command, the
  web app and the citation DOI.

### Fixed
- Validation — **the modulus figure and its table are current again, and
  the figure hides no points.** `validation/fig_modulus_validation.png`
  had not been regenerated since August.
  - Its FE points had moved since: FE mean absolute error is 7.2%, 10.5%
    and 5.7% for Datasets F, E and G, where the figure and the table in
    `docs/internal/VALIDATION.md` still showed 6.9%, 10.3% and 5.1%. The
    README already quoted the current values. No prediction changes.
  - Its legends sat inside the axes on top of three cases: Dataset G's
    uniform-waviness case (the lowest knockdown on the chart) in panel
    (a) and two Dataset E cases in panel (b). They are now under the
    axes.
  - `validate_modulus.py` averaged each case's error after rounding it
    to 0.1%, so it printed 10.6% for Dataset E's FE where the mean is
    10.54% and the plot script printed 10.5%. Both now average the
    unrounded errors.
  - `tests/test_validation/test_modulus_figure.py` keeps the legends off
    the data and, in the slow suite, keeps the README and the validation
    record equal to what the driver produces.
  - The two strength parity figures were regenerated at the same time
    and are pixel-identical to the committed ones. The seven cohesive-zone
    figures show the same curves and values and were left as they are.
- README — **two snippets could not be used as written.** The
  progressive-damage snippet is headed "UD compression" but set no layup,
  so it analysed the default 24-ply quasi-isotropic laminate and did not
  finish in twenty minutes. It now sets `angles=[0.0] * 12` and a coarse
  mesh and runs in about 10 s. The matching command,
  `wrinklefe analyze --resin-pocket --progressive --increments 15`, had
  the same gap and now names the layup and mesh too. The `run_sweep`
  snippet is the one described under Changed. Every Python block in the
  README and on the getting-started page is now executed in the slow
  suite, in order, in an empty directory (about 50 s), and every
  `wrinklefe` command shown in the README and the docs is checked
  against the CLI's argument parser, so neither can silently stop
  working.
- Examples — **`15_cure_residual_stress.py` printed a number that
  contradicted its own text.** It says a cure cool-down relieves the
  matrix under compression, so the failure index falls, and then printed
  the laminate-wide maximum, which rises (+8.5%): that maximum is fibre
  kinking in the 0° plies, which the residual transverse tension makes a
  little worse. The example now prints the two apart. In the 90° plies,
  where the index is a matrix index, it falls by 49% in compression and
  rises by 56% in tension, as the text says; the laminate-wide maximum
  rises under both. The library was right and is unchanged.
- Examples — **two more examples did not show what they said.**
  - `04_czm_delamination.py` promised non-zero interface damage and
    printed `Max interface damage: 0.0000`. Cohesive damage starts at
    about 2.75% strain on its coupon and it applied 2.5%. It now applies
    3.5% (maximum damage 0.42) and says that this strain is past first
    ply failure: it exercises the interface, it is not a design load.
  - `07_mesh_convergence.py` said the study would report a mesh that
    still needs refining. It recommends the coarsest level (the peak
    index moves 1.2% and then 0.1%), and takes about 35 s, not 90 s.
    The text now matches.
- Tests — **the example scripts are run.** Nothing executed the 18
  scripts in `examples/`, so an API change could break one unnoticed.
  Each now runs in the slow suite, in an empty working directory, and
  has to exit cleanly; all 18 did after this cycle's breaking changes.
- CLI — **an unknown `--material` is an error message, not a traceback.**
  `wrinklefe analyze`, `critical` and `converge` each looked the name up
  in the library directly, so a mistyped one ended in a `KeyError`
  traceback with exit status 1. They now print `error: unknown material
  'NAME'` with the names the library has and exit with status 2, like
  every other bad argument.
- CLI — **`wrinklefe analyze` says when it overrides an analytical-only
  request.** `--analytical-only` or `--no-fe` together with an FE-only
  feature (`--enable-czm`, a resin pocket, a fibre-volume gradient,
  progressive damage, a transverse envelope) runs the FE path, by
  design. It did so silently, so the user waited on an FE solve they
  had asked not to run. A `note:` on stderr now says the request was
  ignored and why.
- Laminate — **a ply refuses values no ply can have.** `Ply` checked
  nothing, and `AnalysisConfig` let a NaN ply angle through:
  - `AnalysisConfig(angles=[0, nan, ...])` was accepted. The shared angle
    rule compared `abs(angle) > 90`, which is false for NaN. It now raises,
    naming the ply's index.
  - `Laminate.from_angles([0, 90], material, -0.183)` returned a laminate
    with a total thickness of -0.366 mm and a modulus that looked right
    (90.6 GPa). A NaN angle or thickness returned one whose every
    stiffness was NaN.
  - A material given by name (`Ply("IM7_8552", ...)`) failed later, inside
    the stiffness assembly.

  `Ply` now raises `ValueError` for a non-finite angle or thickness and
  for a thickness that is not positive, and `TypeError` for a value that
  is not a real number or a material that is not an `OrthotropicMaterial`.
  `Laminate` raises `TypeError` for an item that is not a `Ply`. Any finite
  angle is still a ply: the ±90° limit is the layup notation's rule, and
  `Ply(material, 135, t)` equals the −45° ply. No valid laminate changes.
- Inputs — **load states, cohesive laws, wrinkle placements and boundary
  conditions refuse values they cannot hold.** A sweep of every dataclass
  a model is built from found four more that passed a bad value on.
  `AnalysisConfig` checks its own fields, so the pipeline was covered;
  these are the types used directly with the laminate and the solvers.
  - `LoadState(Nx=nan)` gave NaN strains with no error. Every field must
    now be a finite real number.
  - `CohesiveProperties` took a NaN, a negative toughness and a zero
    strength. It now requires finite positive values (`beta` may be zero),
    and a penalty stiffness high enough for the law to soften:
    `K > max(sigma_max² / (2 GIc), tau_max² / (2 GIIc))`. Below that,
    damage would start after the interface had already failed, and the
    element dissipated more than the stated toughness. `AnalysisConfig`
    applies the same rule to `czm_penalty` when cohesive zones are on, so a
    sweep fails when the config is built. The largest minimum over the
    material library is 18,000 N/mm³ against the default `czm_penalty` of
    1e6, so no default run is affected.
  - `WrinklePlacement` took a negative or fractional interface, a NaN
    phase and a profile that was not a profile.
  - `BoundaryCondition(dofs=[7])` loaded another node's DOF, because
    `3 * node + dof` does not refuse it. `dofs` must now hold 0, 1 or 2
    without repeats, `value` must be finite, an unknown `face` is refused
    when the condition is built, and giving both `face` and `node_ids` is
    an error (the node list was silently ignored).
  - `ResinPocketSpec` took a NaN centre.
  - `LinearBucklingSolver` took any reference strain and mode count. A
    zero or NaN strain failed inside ARPACK after the reference solve, a
    tensile one returned a load factor in the hundreds (861 on a small
    cross-ply), and `n_modes=2.7` was truncated to 2. The strain must
    now be finite and negative and `n_modes` an int >= 1, and an
    unknown `solver` is refused before the solve.

  No existing test, example or validation case used any of these.
- FE first ply failure — **the load factor could be too high when the
  applied strain was far from the failure strain.** The per-ply search
  looked only at each ply's eight most loaded elements at the applied
  load. Failure indices that are not linear in the load (LaRC05 fibre
  kinking) grow at different rates from element to element, so the
  element that fails first is not always among them. Quasi-isotropic
  IM7/8552, A = 0.366 mm, at 2% applied strain: the wrinkled laminate's
  first-ply failure strain was reported as 0.679% and the flat baseline's
  as 0.693%, against 0.604% and 0.688% at 0.2%, 1%, 3% and 5%. The search
  now checks its answer against every element and widens until none
  fails earlier, so the failure strain is the same at any applied strain
  (tested from 0.05% to 5%). This affects `fe_failure_report`, the
  `fe_first_ply_failure` block of the JSON export, the per-ply `fe_`
  columns and the text summary. At the default 1% strain the reported
  values do not change. The check adds about 0.7 s to a default FE run.
- Imports — **`import wrinklefe.elements.hex8` failed when it was the
  first wrinklefe import.** A script that began with `from
  wrinklefe.elements.hex8 import Hex8Element` raised `ImportError: cannot
  import name '_detJ_at_centroid_batch' from partially initialized module`.
  The element imported `wrinklefe.core`, which imported the mesh, which
  imported a Jacobian helper back from the half-loaded element module.
  Importing anything from `wrinklefe.core` first hid it, which is why no
  test saw it; the documentation build failed on the runs where it happened
  to import the element first. The helpers now live in a module that
  imports nothing else from the package, and a test imports each of the 64
  modules with no other wrinklefe module loaded.
- Analysis — **fallbacks catch numerical failures, not programming
  errors** (issue #511). Four places caught every `Exception` and carried
  on: the laminate-level failure report, the local and global
  modulus-retention estimates, and the optimiser refinement in
  `WrinkleProfile.max_angle`. A bug in the failure report logged one line
  and left `failure_report` as `None`, which also changes what the JSON
  export's `load_factor` means. Each now catches arithmetic errors,
  `RuntimeError` and `ValueError` (which `LinAlgError` subclasses); a
  `TypeError` or `AttributeError` propagates. The failure-report warning
  now carries the traceback. The `modulus_retention_failed` flags and
  their 1.0 fallbacks are unchanged.
- App — **the morphology comparison shows each morphology's own failure
  index** (issue #502). The table's max FI, governing criterion and mode
  came from the lamination-theory report of the flat laminate, which is
  the same for every morphology, so all six rows showed one value. They
  now come from the wrinkled laminate's FE report.
- Progressive damage — **`ProgressiveDamageSolver.solve()` leaves the
  caller's mesh as it found it** (issue #506). The solver degrades an
  element by replacing its entry in `mesh.element_material_override`. It
  wrote those entries into the caller's dict and left them there, so a
  second solve on the same mesh started from the damaged state: 622.8 MPa,
  then 262.2 MPa, on a four-ply test mesh. The damage now goes to a
  working copy that is on the mesh only while the solve runs. The caller's
  object is put back when the solve returns or raises, and the degraded
  materials come back on the result as `degraded_materials`.
  `WrinkleAnalysis` no longer saves and restores the attribute itself. Its
  results, and the pinned progressive-damage predictions, are unchanged.
- `AnalysisConfig` — **non-finite wrinkle geometry is rejected.** The
  amplitude, wavelength, width, domain length, domain width and ply
  thickness were checked only for sign, and `A < 0` is False for NaN. So
  a NaN amplitude passed validation and returned a NaN knockdown, an
  infinite amplitude returned a meaningless one (0.41), an infinite domain
  length crashed the mesher with an `OverflowError`, and an infinite
  wavelength failed with an unrelated "cannot convert float NaN to
  integer". Each now raises a `ValueError` naming the field, as the
  multi-wrinkle `WrinkleSpec` already did. Found by a randomised probe of
  the analytical path (2,000 configurations, no other failures).
- Materials — **non-finite material properties are rejected.** An
  `OrthotropicMaterial` card checked its moduli and strengths only for
  sign, and `val <= 0` is False for NaN, so 23 of its 31 numeric
  properties accepted NaN or infinity. A NaN compressive strength returned
  a NaN strength with no error, and an infinite Poisson ratio slipped past
  the positive-definite check (its eigenvalues are NaN) and failed later
  in the solve as a singular matrix. Every numeric property must now be
  finite (`ValueError: Xc must be finite, got nan`), wherever the card
  comes from: the constructor, `from_dict`, a `MaterialLibrary` JSON file
  (JSON accepts `NaN` and `Infinity`), or a config file or permalink with
  a custom card. The micromechanics constituents (`FiberProperties`,
  `MatrixProperties`) get the same check. The existing "must be positive"
  messages are unchanged.
- `AnalysisConfig` — **a material field must hold a material card.**
  `AnalysisConfig(material="IM7_8552")` was accepted and then failed
  inside `run()` with `'str' object has no attribute 'E1'`. The
  `material` and `resin_pocket_material` fields now raise a `TypeError`
  at construction, which for a string names the fix
  (`MaterialLibrary().get('IM7_8552')`).
- `wrinklefe.sweep` — **a two-parameter sweep that includes `phase` can
  be plotted.** A phase sweep stores each point under `custom`, and
  `plot_sweep_results` read the three named morphologies for a 2D sweep,
  so it raised `KeyError: 'stack'`. It now plots the entries present.
- `wrinklefe.sweep` — **`run_sweep` rejects a parameter it cannot sweep.**
  A name it does not pass to the analysis was ignored, so a typo such as
  `amplitde` (or `applied_stress`, listed in its defaults but never used)
  ran the default geometry at every point and returned identical results.
  An unknown name, an empty config, or an empty or non-1-D value list now
  raises a `ValueError`. The sweepable parameters are `amplitude`,
  `wavelength`, `width` and `phase`; `width` always worked and is now
  documented, and the script accepts `--sweep width`. The unused
  `applied_stress` entry is gone from the results' `defaults` block.
- `wrinklefe.sweep` — **progress is logged, not printed.** `run_sweep`,
  `save_sweep_results` and `plot_sweep_results` printed a configuration
  banner and a line per grid point to stdout. They now log at `INFO`
  through `wrinklefe.sweep.parametric_sweep`, like the rest of the
  library; the module's script entry point turns that logging on, and
  reports a bad `--sweep`/`--range` argument as a usage error (exit
  status 2) instead of printing it and exiting with status 1.
- Tsai-Wu — **an interaction coefficient that opens the 3D failure
  surface is rejected.** `TsaiWuCriterion(f12_star)` checked
  `f12_star**2 < 1`, which is the plane-stress condition. In 3D the
  coefficient is shared by F12, F13 and F23, and the surface is bounded
  only for `-0.5 <= f12_star < 1`. Below -0.5 it opens into a hyperboloid.
  With `f12_star=-0.7`, a triaxial stress whose normal components are the
  same multiple of `sqrt(Xt*Xc)`, `sqrt(Yt*Yc)` and `sqrt(Zt*Zc)` never
  failed: its failure index was negative and its reserve factor infinite
  at any magnitude. A NaN coefficient was also accepted and made every failure index NaN.
  Both now raise a `ValueError`. The default (-0.5, the Tsai-Hahn value)
  is unchanged, and the docstring now says the surface it gives is open
  along one direction, as von Mises is open along the hydrostatic axis.
  The coefficient is not exposed in the app, CLI or `AnalysisConfig`.
- Failure criteria — **the other criteria's constructor parameters are
  checked too.** Most were stored unchecked. The two that were checked,
  the kink-band angle and damage index, were checked only for sign, which
  NaN passes. As a result:
  - A NaN `BudianskyFleckKinkBand` angle or damage index reported failure
    at zero load.
  - A NaN `PuckCriterion` compression inclination parameter gave a NaN
    index, and a negative one changed the index.
  - A NaN `LaRC05Criterion` ply thickness silently used the thick-ply
    strengths, and a zero or negative one the thin-ply strengths.
  - A fracture- or kink-plane count of 0, or a non-integer count, crashed
    at the first evaluation, and `n_theta=1` searched a single plane.

  The rules now:
  - The angle, the `InterlaminarDamage` coefficients and the Puck
    inclination parameters must be finite and non-negative.
  - The damage index must be in [0, 1).
  - LaRC05's `ply_thickness` and `t_ref` must be finite and positive.
  - `n_theta` must be an integer of at least 2, and `n_psi` of at least 1.

  A bad value raises a `ValueError` (a `TypeError` for a non-integer
  count). The analysis builds only LaRC05, with its defaults and the
  already-validated ply thickness, so its results are unchanged.
- Geometry — **wrinkle profiles, `WrinkleSurface3D` and `WrinkleMesh` reject
  NaN and infinite dimensions.** Their constructors checked only signs,
  which NaN passes. Before this fix:
  - A NaN amplitude, wavelength, width or centre built a profile whose
    every displacement and angle was NaN.
  - An infinite amplitude gave a 90° maximum angle.
  - A NaN or infinite mesh length built a mesh of non-finite nodes, with
    only a logged warning.
  - A non-integer element count failed later, inside `generate()`.
  - `WrinkleConfiguration.phase_from_offset` and
    `penetration_gate.predict_from_geometry` returned NaN.

  Each now raises a `ValueError` naming the argument (a `TypeError` for a
  non-integer element count). `AnalysisConfig` already rejected these
  values, so analysis results are unchanged. The shared checks moved to
  `wrinklefe.core._checks`, and the failure criteria use them too. Their
  messages now read "must be finite and positive" or "must be finite and
  non-negative", and "must be >= N" for counts.
- Solvers — **the Newton-Raphson, arc-length and progressive-damage
  solvers reject settings that apply no load, fail nothing, or crash.**
  The settings were coerced with `int()` / `float()` and hardly bounded.
  Before this fix:
  - `NewtonRaphsonSolver(n_increments=0)` applied no load and reported
    `converged=True`, and `max_newton_iter=0` crashed with an
    `UnboundLocalError`.
  - `ProgressiveDamageSolver` returned a peak stress of 0 for a NaN
    `applied_strain`, which passed its `== 0.0` check.
  - A NaN `fi_threshold` failed no element and returned the elastic
    "peak" (1813 MPa against 623 MPa on a small UD test).
  - A non-positive `Gc_fiber` was silently clamped by the snap-back guard.
  - `max_equilibrium_iters=0` raised an `AssertionError`.
  - `ArcLengthSolver` accepted a zero or NaN arc length.

  The counts must now be at least 1 (`max_halvings_per_step` at least 0).
  Tolerances must be finite and non-negative. The arc length,
  `fi_threshold` and `Gc_fiber` must be finite and positive, and the
  strain and `delta_T` finite. `AnalysisConfig` already validated the
  settings it passes, so analysis results are unchanged. The
  progressive-damage docstring now documents `crack_band` and `Gc_fiber`.
- Puck — **the inter-fibre criterion is Puck's published 3D form, and
  recovers the strengths it is built from.** `PuckCriterion` used ad-hoc
  mode formulas. For IM7/8552 they gave:
  - An index of 0.47 at `sigma_22 = Yt`, so transverse tension failed only
    at 2.3 times the strength. Mode A never used `Yt`.
  - An index of 1.14 at `sigma_22 = -Yc`.
  - An index of 3.5e15 for pure `tau_23`: mode C divided by a
    rounding-level normal stress.
  - A reserve factor of `1/FI` although mode A was not linear in the load
    (8% off for pure `sigma_22`).
  - Mode labels B and C the wrong way round against Puck's definition,
    and dependent on the axes chosen about the fibre.

  The criterion is now the action-plane stress exposure of Puck and
  Schürmann (2002), with `R_tt = Yc / (2 (1 + p_perp_psi_c))` and the
  inclination parameters interpolated by shear direction. It gives exactly
  1 at `Yt`, `-Yc` and `S12`, is linear in the load (so `1/FI` is exact),
  and is unchanged by turning the axes about the fibre. It matches Puck's
  analytical plane-stress modes A, B and C to 1e-6 over the
  `sigma_2`–`tau_21` plane. Mode B is now a compressed fracture plane
  without transverse shear, and mode C one with it. `S23` is no longer an
  input, as in Puck's theory. The scalar and field paths share one
  implementation: a single point evaluates about 4 times faster and a
  field about 30% slower. The analysis uses LaRC05, so its results and the
  validation numbers are unchanged; anyone calling `PuckCriterion`
  directly will get different indices.
- Reserve factors — **Hashin reports the first mode to fail, and the
  per-ply export reports the reserve factor, not `1 / FI`.** A reserve
  factor is the factor by which the load can be scaled before failure, so
  scaling the stress by it must put the failure index at exactly 1. A new
  test checks that for every criterion, and two things failed it:
  - `HashinCriterion` took the reserve factor of whichever mode had the
    largest index at the applied load. Matrix compression is not linear in
    the load, so it can fail first while a fibre mode looks dominant. In
    22 of 400 random stress states the reported value was too high; in one
    it was 6.76 where the index at that load was already 4.2. It is now
    the smallest value over the four modes. The failure index and the
    reported mode are unchanged.
  - The per-ply `min_RF` column of the JSON and CSV exports, and of the
    app's per-ply CSV, was `1 / max_FI`. That holds only for an index
    linear in the load, which LaRC05 fibre kinking (the analysis default)
    is not: the default analysis exported 232 where the reserve factor is
    198. The column now carries the value from the failure report.

  `LaminateFailureReport` gains `ply_reserve_factors`, per criterion and
  ply, and the archive format goes to 1.3 to store it. An archive written
  before that loads with none, and the export then falls back to `1 / FI`.
  The top-level `load_factor`, the failure indices and the knockdowns are
  unchanged.
- Failure report — **the laminate-level first-ply-failure report is
  evaluated at the applied load.** `AnalysisResults.failure_report` feeds
  the JSON export's `load_factor`, `first_ply_failure` and `per_ply` rows,
  the per-ply CSV, and the app's per-ply failure-index chart. Its load was
  a nominal `Nx = applied_strain × 1000` N/mm, marked "approximate" in the
  code. For the default laminate that is −10 N/mm where 1% strain implies
  −2833 N/mm. So the exported load factor was 198 and the per-ply indices
  about 0.004, and neither referred to the applied strain. With
  `load_state` set, the report ignored it.

  The load is now the uniaxial resultant that strains the laminate's
  mid-plane by `applied_strain` (`Nx = applied_strain / a11`, with `a11`
  from the inverse ABD matrix), or the `load_state` when one is given. The
  default analysis now reports a load factor of 0.70: the pristine
  laminate's first ply fails, by fibre kinking, at 0.70% strain. For a
  unidirectional laminate the factor equals `Xc / (E1 × strain)` to 1e-6.

  The report describes the **flat (pristine) laminate**, by classical
  lamination theory. It never included the wrinkle and still does not: the
  same laminate gives the same report for any wrinkle. The docstrings, the
  README and the app now say so, and `first_ply_failure` gains a `basis`
  key (`"pristine_laminate_clt"`; JSON schema 1.8). The values of
  `load_factor`, `first_ply_failure` and `per_ply` therefore change for
  every FE run. The knockdowns, the retention factors and the validation
  numbers do not. On a thermal run the cure residual stress used to
  dominate the tiny nominal load, so every such run reported the
  thermal-only result (matrix tension at 3.62); it now reports the
  combined state (fibre kinking at 0.66 for the README example).
- Plotting — **the `wrinklefe.viz` plotting functions no longer change the
  user's global matplotlib settings.** Every plotting function in
  `plots_2d` and `plots_3d` called `set_publication_style()`, which
  rewrote the global `matplotlib.rcParams` for the rest of the session:
  serif fonts, 9-pt text, constrained layout, and 300-dpi tight-bbox
  saves. A user's own figures, and the web app's, changed style once any
  WrinkleFE plot had been drawn, and their `tight_layout()` calls then
  warned that the layout engine had changed. The plotting functions now
  apply the style only while they draw, through the new
  `wrinklefe.viz.publication_style()` context manager, and restore the
  settings afterwards. The figures they return look the same.
  `set_publication_style()` is unchanged, and remains the way to make
  the style, including its `savefig` defaults, the global default. Six
  test warnings went with it. Two smaller test-suite fixes came along:
  a class-scoped fixture that pytest 10 will reject, and six CSV files
  left open.
- CZM — **the delamination onset says where it is, and flags a loaded-end
  artefact** (issue #465). The model coupon's ends carry a uniform end
  displacement. Where an end meets the free edge a multidirectional
  laminate concentrates interlaminar stress. With cohesive layers near
  the outer plies (`czm_interfaces="all"`), a near-flat or mildly wrinkled
  coupon could initiate there, at a load set by the boundary condition
  rather than the wrinkle, and nothing said so. `CzmOnset` now carries
  the initiation point's `location` and `at_loaded_end` (within one
  laminate thickness of a loaded end). `CzmDamageHistory` records the
  location and a gauge-section index per increment, and
  `CzmDamageHistory.gauge_initiation()` gives the onset between the two
  end zones. The summary prints the location. When the onset is at a
  loaded end, the analysis logs a warning and the summary adds a note
  with the gauge-section onset. `initiation()` is unchanged, so no pinned
  value moves. On the default single interface near the crest, no case
  checked initiated at an end. The result archive format is 1.2 (older
  archives still load; their onset has no location).
  - The size-aware study's explanation is corrected. A near-flat coupon
    of Datasets C, D and M initiates at a loaded end, not "at the free
    edges": 459, 1486 and 313 MPa, against 2572, 3501 and 1009 MPa in
    the gauge section. C's two shallower wrinkles also initiate at the
    end. Every other wrinkled case initiates at the wrinkle, and on C and
    D every onset still lies above the pristine peak, so no conclusion
    changes.
- Validation — **the size-aware study scores the gauge-section CZM onset,
  and the CZM onset is mesh-objective after all** (issue #465).
  - The study's measure (b), and its near-flat diagnostic, now use
    `CzmDamageHistory.gauge_initiation()`, which excludes the loaded-end
    zones. Five ledger values are re-pinned: C's two shallow wrinkles
    (454 → 931 and 446 → 484 MPa) and the near-flat C, D and M coupons
    (459 → 2572, 1486 → 3501 and 313 → 1009 MPa). No knockdown, score or
    conclusion moves.
  - The validation record had said the CZM onset was not mesh-objective
    on Dataset M's shortest wrinkle (127 → 58 MPa as `nx` went
    48 → 192), and that on C it fell 11% at twice the mesh. Both were the
    loaded-end artefact taking over as the mesh was refined. In the
    gauge section the onset converges: M-MD-6 127, 124 and 123 MPa;
    C 411, 402 and 400 MPa at `nx` = 48, 96 and 144.
  - A cohesive-zone-length average of the initiation index was tried as
    a mesh-objective, size-sensitive alternative and rejected. It changes
    the onset little (+2% to +21% on Dataset M, under 1% on
    Mukhopadhyay's coupons), leaves M-MD-1 as unsafe (+66% against +62%),
    and still does not separate Mukhopadhyay's two 15.9° onsets. (A first
    version of this entry said +35% to +60%; that spike mixed points from
    different interfaces.)
- Validation record — **Dataset M's coupon geometry is described
  correctly** (issue #469). It said both faces of the rod-made wrinkles
  were flat. Per the dataset's author, only the rod-side face is flat
  (resin fills where the rod sat); the waviness is sharpest next to the
  rod and gentler through the thickness, the rod locally thickens the
  laminate so the opposite face carries a gentle bump. The DIC filmed
  that bumped back face on seven coupons and the flat front face on six,
  as the 2016 paper's per-specimen notes (and the ledger's case notes)
  record. The record now also says that the FE recipe
  (`tool_flat` pinned at the bottom with a 15-ply ramp) has the waviness
  the wrong way round, zero next to the flat face, and that analytical
  `tool_flat` is no alternative to `graded` (it equals `uniform` on that
  path). Text only: no prediction, pin or margin changes; the
  geometry-faithful FE recipe followed (see Numerical results).
- CZM — **the Newton iteration-cap hint names settings users can change**
  (issue #470). It told users to raise `max_newton_iter`, an internal
  solver argument that is not an `AnalysisConfig` field, CLI flag or app
  control; it now says to increase `czm_n_load_increments` (smaller load
  steps need fewer Newton iterations) or loosen `czm_newton_tol`, and a
  test checks that no hint names `max_newton_iter`.
- `WrinkleAnalysis.compare_morphologies(..., analytical_only=True)` no
  longer fails on `tool_flat`: each configuration is now built on the
  analytical path, so tool_flat's FE-only surface resin pockets are not
  switched on and then refused (found while adding issue #471).

### Numerical results
- Tension, analytical (issue #546): every validation-ledger prediction is
  unchanged, bit for bit (85 cases, checked at full precision), so nothing
  is re-pinned. Outside the ledger the fibre term could govern only very
  mild wrinkles, where both remaining terms are close to 1: on a sweep of
  630 tension configurations (three materials, three layups, amplitudes
  0.005–0.4 mm, wavelengths 5–80 mm, uniform and graded) it changed 152,
  all with a knockdown already above 0.997, by at most +0.0016.
- Progressive damage — **the automatic ramp in tension is sized from the
  tensile failure strain** (issue #531). Every tension run with
  `enable_progressive_damage` and no `progressive_max_strain` changes.
  Compression runs do not: their ramp is the same number to the last bit.
  - **Before.** The ramp ran to 1.8 × `Xc / E1` whatever the loading.
    For IM7/8552 that is 1.26% strain, and the fibres fail in tension at
    1.36%. A pristine baseline in tension never failed: its "strength"
    was the stress at the end of the ramp.
  - **Now.** 1.8 × `Xt / E1` in tension (2.44% for IM7/8552), 1.8 ×
    `Xc / E1` in compression. `progressive_max_strain`, when set, still
    decides.
  - **Unidirectional.** Small IM7/8552 coupon: pristine 2,160.0 MPa
    before, 2,326.0 (`Xt`) after; knockdown 0.488 before, 0.453 after.
    The old value was unsafe by 8%.
  - **Multidirectional.** The same number of increments now covers a
    longer ramp, so the steps are coarser, and in tension the result
    depends on them. Small quasi-isotropic coupon, 16 increments:
    wrinkled 532.7 MPa and pristine 574.7 before, 479.6 and 556.4 after;
    knockdown 0.927 before, 0.862 after. Between 8 and 96 increments the
    new ramp gives 0.86 to 0.98 with no trend (compression: 0.925 to
    0.929). Use more increments in tension and check that the answer
    holds; the results guide says so.
  - **A wrinkled coupon in tension may have no peak at all.** Failed
    elements keep a residual stiffness, so the load can go on rising to
    the end of any ramp. The reported number is then the stress where
    the ramp stopped, it moves with the ramp, and the run carries the
    warning.
  - **Validation ledger: Dataset M re-pinned** (`size_aware_fe`, the
    only tension set in that study). Its six progressive values rose
    from 257.0–710.3 MPa to 306.3–935.5, because the ramp for
    T700GC/2510 now ends at 3.13% strain, not 2.08%. Against the
    measured damage onset: +129.0% mean, worst +315.0% (was +84.0%,
    +226.8%), all 12 unsafe before and after. On 10 of the 12 the load
    was still rising when the ramp ended, which each row now records
    (`progressive_reached_peak`). `FE_STRENGTH_CAVEAT` says "about
    315%" where it said "about 225%". No other dataset's pin moved.
  - The two limits above are described in the results guide. By
    decision they are documented only: no warning or caveat text was
    added to the results for them (issue #533). A run whose load never
    peaked still carries the existing "load was still rising" warning.
  - The pipeline and `validation/size_aware_fe_study.py` size the ramp
    with one function, `wrinklefe.analysis._progressive_ramp_strain`.
    `ProgressiveDamageResult.reached_peak` is new.
- Progressive damage — **a failure inside the first load increment is
  interpolated.** The reported ultimate strength is the larger of the
  first-failure load, interpolated to where the failure index reaches 1,
  and the largest load carried after redistribution. When the index had
  already passed 1 in the first increment there was no interpolation: that
  increment's whole elastic stress was taken, which overstates the
  first-failure load by the factor the index had passed 1 by. The unloaded
  state is now the point before the first increment, so it is interpolated
  like every other.
  - **Who is affected.** Runs loaded in so few increments, or to so large
    a strain, that the first failure falls in the first increment. Small
    unidirectional IM7/8552 coupon, 2 increments: 1,054.8 MPa before, 937.5
    after, against 942.0 to 944.1 at 4 to 32 increments; knockdown 0.893
    before, 0.794 after, against 0.788 to 0.795. Quasi-isotropic: 393.1
    before, 369.1 after, against 369.6 to 372.0.
  - **Who is not.** Runs whose first failure falls in a later increment:
    every case above at 4 or more increments is unchanged, and so are all
    pinned validation cases, the ledger and the examples.
  - The error was unsafe: it reported more strength, and a milder
    knockdown, than the finer load history supports.
- Thermal load — **`applied_strain` is now applied to the cooled, free
  laminate** (issue #505). Only runs with `delta_T` set change.
  - **Before.** The FE prescribed the end displacement as
    `applied_strain × length` whatever the temperature. That holds the
    ends at their stress-free length while the laminate cools, so the
    contraction is restrained and the residual fibre stress of a freely
    cooled laminate never develops. Lamination theory applies a force
    and lets the laminate contract, so the two paths modelled different
    tests.
  - **Now.** The loaded end is displaced by the applied strain on top of
    the flat laminate's free thermal strain: the coupon cools with its
    ends free, then is loaded. The linear, progressive-damage and
    cohesive-zone paths all start from that state.

  Flat quasi-isotropic IM7/8552 laminate, `delta_T = -155`, 0° ply fibre
  stress:

  | Case | FE before | FE now | Lamination theory |
  |---|---|---|---|
  | Cool-down only | −2.4 MPa | −34.3 MPa | −34.3 MPa |
  | Cool-down, 1% compression | −1716.6 MPa | −1748.7 MPa | −1748.8 MPa |

  What moves with it, on runs with `delta_T` set:
  - **FE stresses, failure indices and load factors.** The same laminate
    with a 0.366 mm wrinkle: first-ply load factor 0.521 → 0.512
    wrinkled and 0.648 → 0.637 for the flat baseline. The retention
    factor barely moves (0.8040 → 0.8039), because both sides shift
    together.
  - **Progressive-damage strengths.** On a `[0/90]s` coupon in
    compression the cool-down now lowers both strengths by about 6%
    (wrinkled 459.5 → 430.6 MPa, pristine 625.1 → 592.5 MPa); the
    knockdown is 0.727 against 0.735 without the cool-down. Before, both
    strengths appeared to rise (476.0 and 637.5 MPa): the ends were
    held, and the carried stress was read without the thermal load taken
    out of the end reaction. That reading is corrected too.
  - **The cohesive-zone path** keeps the loaded end at the free thermal
    displacement through the ramp and adds the mechanical strain on top.

  The wrinkled coupon is given the same end displacement as its flat
  baseline; its own free contraction differs only through the fibre
  angle over the wrinkle. A general `load_state` is a force, so the
  laminate already contracted freely there. The measured modulus is
  still solved without the thermal load.

  New in the solvers: `NewtonRaphsonSolver(constant_boundary_conditions=...)`
  holds displacements at full value through the ramp, and
  `ProgressiveDamageSolver(thermal_end_strain=...)` offsets its ramp.
  Both default to the old behaviour.
- FE strength retention — **`retention_factors` is now the ratio of the
  two laminates' first-ply load factors, and no longer depends on the
  applied strain** (issue #503). It was the flat laminate's maximum
  failure index over the wrinkled laminate's at the applied strain. That
  is the same number only for an index linear in the load, and LaRC05
  fibre kinking is not. Quasi-isotropic IM7/8552, 8 plies, A = 0.366 mm,
  wavelength 16 mm:

  | Applied strain | Before | Now |
  |---|---|---|
  | 0.2% | 0.7763 | 0.7880 |
  | 0.5% | 0.7650 | 0.7880 |
  | 1.0% | 0.7657 | 0.7880 |
  | 2.0% | 0.7548 | 0.7880 |

  What changes with it:
  - **Every FE retention value in compression moves**: most by 1% to
    5%, a few of Datasets H and J by 6% to 8%, and Dataset H's
    unidirectional cases by 10% to 13% (0.471, 0.313 and 0.240 become
    0.532, 0.352 and 0.265, closer to the measurements). Tension values
    move by under 0.1%, because the tension modes are linear in the
    load.
  - **The validation record is regenerated**: the ledger's first-ply FE
    pins (25 of 34 changed, by −2.6% to +3.9%), the per-case files
    `validation/head_to_head_cases.csv` and `bending_mode_cases.csv`,
    the second parity figure, and the tables in the results guide,
    `VALIDATION.md` and the README. Against measurement, per dataset:

    | Dataset, first-ply FE | Before | Now |
    |---|---|---|
    | A Elhajjar, MD compression | +4.1% mean, worst +23.8% | +5.0%, worst +27.2% |
    | C Mukhopadhyay, MD compression | +38.7%, worst +48.2% | +37.2%, worst +45.6% |
    | D Wang, MD compression | +46.4%, worst +92.3% | +50.5%, worst +99.7% |
    | E Li 2024, UD glass | +30.4%, worst +61.2% | +33.8%, worst +65.4% |
    | F Li 2025, UD glass | −2.0%, worst +38.7% | +0.2%, worst +39.9% |
    | H Shi, UD carbon | −34.3% | −26.4% |
    | H Shi, MD compression | −5.3% (−7.7% to −0.9%) | −8.6% (−12.9% to −5.3%) |
    | J Thor, quasi-isotropic | −6.2% (−8.8% to −3.6%) | −6.4% (−11.9% to −1.0%) |
    | J Thor, UD carbon | −1.4%, worst +2.2% | −4.3%, worst +3.6% |
    | K Pilato, near-UD carbon | +4.2%, 4 of 5 unsafe | +0.1%, 2 of 5 unsafe |

    No conclusion in the guidance changes. One more point falls inside
    the second parity figure's ±20% band (19 of 31, from 18).
  - **The FE strength caveat changes two of its rounded figures.** On
    multidirectional compression, "about −9% to −1%" becomes "about −13%
    to −1%", and "up to about 90%" becomes "up to about 100%". This is
    the text printed on the NCR summary and in the app.
  - **Not re-measured:** the mesh-convergence statements for Datasets
    A–D, J and K, which were made with the earlier definition. Dataset
    H's was repeated: at nx = 64 every error still moves by under 2.5
    points.
  - **The validation studies use the same definition.** Their first-ply
    strength retention is the modulus retention times this ratio.
  - **App:** the per-criterion details list the two load factors, and
    the retention CSV gains `pristine_load_factor` and
    `wrinkled_load_factor`. Its `wrinkled_max_fi` is now read from the FE
    report; it used to be recovered as the baseline over the retention,
    which is no longer the wrinkled index.
  - `baseline_fi` and `retention_degenerate` keep their meaning.

  Under displacement control the ratio is one of first-ply failure
  strains; times the modulus retention it is the ratio of failure
  stresses. The analytical knockdown is unaffected.
- Validation — **Dataset M's FE geometry follows the coupons** (issue
  #469). The rod-made wrinkles are sharpest next to the flat,
  resin-filled rod face and leave a gentle bump on the other face; the
  old FE recipe (`tool_flat` pinned at the bottom with a 15-ply ramp)
  had the waviness the wrong way round. Each Dataset M case now carries
  an `fe_recipe` in the ledger: the bottom (rod) face pinned, the
  shortest ramp the side-aware bound allows (1–4 plies) and
  `tool_flat_free_face_fraction = 0.25`, a far-face bump chosen from the
  geometry before scoring (the bump was not measured). Only Dataset M's
  FE numbers move; the analytical recipe (`graded`) and every analytical
  pin, margin and headline count are unchanged.
  - First-ply FE against the measured damage onset: unsafe on 10 of 12
    (was 9), −10.2% to +155.7%, median +26.4% (was −21.7% to +154.0%,
    median +28.6%). Retention against the ultimate stays conservative
    on all 13 (−28% to −58%). With no far-face bump the worst case is
    +202%, with half the wrinkle height +121%.
  - Size-aware study (ledger `size_aware_fe`, Dataset M block
    re-pinned): progressive peak +84.0% mean, worst +226.8% (was
    +79.1%, +201.6%); cohesive-zone onset −21.8% mean, worst +62.2%,
    2 unsafe (was −23.3%, +52.2%, 2).
  - `FE_STRENGTH_CAVEAT` now says "unsafe on 10 of 12" and "about 225%
    and 60%" for the tension onset; the second parity figure has 18 of
    31 points inside ±20% (was 16).
  - The faithful geometry is slightly less safe, not safer: first-ply
    FE does not predict this interlaminar onset whatever the
    through-thickness shape.
- Tension model — **the interlaminar shear term is dropped.** The
  out-of-plane mechanism compared `τ13 = Xt·h·(2π/λ)³·A` with an
  interlaminar shear strength, but that expression is in MPa/mm, not
  MPa. The mechanism now uses the interlaminar tension `σ33` alone,
  `KD_oop = [1 + min(σ33/Yt, 1)²]^(-1/2)`, and the onset estimate becomes
  a mode I energy criterion on `σ33` (its mode II part was driven by the
  same `τ13`).
  - **No validated prediction moves.** `τ13` governed no case: all 24
    tension cases of the ledger keep their knockdown, every pin matches
    and the validation margins are unchanged.
  - **The unvalidated onset estimate moves on eight Dataset M coupons**,
    the ones with the shortest wavelengths: 0.303 → 0.324 and 0.335 →
    0.354 (multidirectional), 0.0024 → 0.0043 and 0.0066 → 0.0087 (UD).
    Against the measured onset it is now +8% to +244% on the
    multidirectional coupons (was +1% to +244%) and 94–98% below on the
    UD ones (was 95–99%); the caveat text, the theory page and the
    validation record say so. Mukhopadhyay's three onset points are
    unchanged.
  - A case in which `τ13` governed and `σ33` did not (a short wavelength
    with a small amplitude, below the interface strength in tension)
    now gets a higher `KD_oop`; no ledger case is of that kind.

## [1.4.0] - 2026-10-15

Version 1.3.0 was prepared on 2026-10-07 but never tagged or
published, so this release also carries its changes: in each category
below, the entries from 1.3.0 follow this release's own. Results files
that report version 1.3.0 came from development builds of `main`.

Several entries below quote validation counts as they stood when that
change landed. Later changes in this release superseded some of them,
and each such figure is marked. The final figures (section 1 of
`python validation/strength_error_summary.py` prints the per-dataset
errors behind each):
- The headline parity figure (`validation/fig_all_validation_parity.png`,
  the analytical prediction against each case's ultimate strength) has
  61 of 74 cases inside ±20%, none more than 20% unsafe; the 13 outside
  are all conservative.
- The second figure (`validation/fig_fe_onset_parity.png`, first-ply FE
  and onset estimates) has 16 of 31 inside. Its 8 points more than 20%
  unsafe are all Dataset M's first-ply FE onset estimates.
- Counting Mukhopadhyay's three analytical onset estimates with the
  analytical cases, 62 of 77 are within ±20%.
- Every count leaves out the quarantined Dataset L.

The results JSON schema moves from 1.2 to 1.7 in five additive steps:
1.3 (issue #439), 1.4 (#445), 1.5 (#452), 1.6 (#455) and 1.7 (#463).

### Added
- Validation — **Datasets A–D are in the validation ledger** (issue
  #462), so multidirectional compression has enough cases for a
  validation margin. Five ledger datasets, 30 cases: Elhajjar (2025)
  compression (13) and tension (7), Mukhopadhyay, Jones & Hallett (2015)
  compression (3) and tension ultimate (3), and Wang (2021) concave and
  convex compression (4). Mukhopadhyay's onset points stay out (the
  analytical onset estimate is unvalidated, issue #463).
  - Wang et al. (2021), *Polymers* 13:3204, is now cited for Dataset D
    (its reference was missing); its stated autoclave cure joins the
    process-scope evidence, which leaves the validated routes unchanged.
    The README reference list gains Wang, both Mukhopadhyay papers and
    the DOIs of Li (2024) and Li (2025).
  - Each recipe is the one `validation/plot_all_validation.py` already
    scored the case on, so every pinned `expected_analytical_kd` is the
    parity chart's value bit for bit, and the closed-form modulus
    knockdown is pinned too. A new test in
    `tests/test_validation/test_ledger.py` keeps the ledger and the
    script in step. `scripts/validate.py` shows zero drift on every
    existing case. The parity counts are unchanged (61 of 74 headline,
    16 of 31 second figure), because A–D were already plotted from the
    script.
  - `process`: Elhajjar's laminates were autoclaved or hot-pressed (per
    the author), so `route` is `null` and the source names both routes,
    which `tests/test_process.py` now checks; C and D record no route.
    `quality` is `null` throughout: none of the four sources'
    transcriptions records fibre volume fraction, porosity or the test
    standard.
  - Validation margins (reporting only; no knockdown moves):
    multidirectional compression that is not bending-dominated goes from
    2 cases (insufficient evidence) to 17, with a margin of 1.00 (the
    kink-band was conservative on all 17); the bending-dominated cell
    goes from 3 to 8 cases, still insufficient (7 of the 8 unsafe);
    multidirectional tension goes from 10 to 20 cases, margin 0.881 →
    0.896.
  - Consumers: `plot_all_validation._LEDGER_SERIES` maps the A–D series
    to their ledger datasets, so a ledger quarantine would reach them;
    `tests/test_trough_morphology.py` keeps checking C and D on the
    script recipe and leaves them out of its UD-only ledger set.
    `docs/interpreting_results.md` and `VALIDATION.md` carry the new
    margin table.
- Community — **a "Usage question" issue form**
  (`.github/ISSUE_TEMPLATE/question.yml`) that applies the `question`
  label. It replaces the new-issue chooser's "Usage question" link, which
  pointed to GitHub Discussions; Discussions are not enabled, so the link
  led nowhere. CONTRIBUTING.md points questions to the form.
- Community — **a "Contribute a validation dataset" issue form**
  (`.github/ISSUE_TEMPLATE/validation_dataset.yml`). It asks for what a
  validation-ledger entry needs: a published source and its DOI, a
  confirmation that every value comes from it, material and layup,
  manufacturing route, laminate quality,
  wrinkle geometry and how it was made, and the measured and pristine
  strengths. CONTRIBUTING.md gains a section on how a dataset enters the
  ledger, when it is quarantined and when a new manufacturing route
  comes into scope; the README points to the form.
- Docs and app — **one-sided surface troughs are steered to `tool_flat`**
  (issue #461, part 1). The bending-dominated flag (issue #439) is
  measured on the modelled geometry, and `graded` with decay floor 0
  keeps both outer surfaces flat. A trough modelled that way therefore
  read as an embedded wrinkle and got no warning: e/t 0 on Shi's UD
  troughs and at most 0.03 on the multidirectional ones, where the
  analytical knockdown on that `graded` recipe was up to 115% unsafe
  (part 2, under Changed, rescored them as `tool_flat`). As `tool_flat`
  with the tool face pinned, the 20% and 30% troughs are flagged (e/t
  0.10 to 0.18).
  - No detector was added on `graded`. Its inputs overlap the measured
    embedded wrinkles' (amplitude/thickness up to 0.207, peak angle up to
    30°, against 0.200 and 23.5° for Shi's 20% trough), so any threshold
    would also warn on embedded wrinkles.
  - New `wrinklefe.core.eccentricity.ONE_SIDED_TROUGH_ADVICE`, shown in
    the app's **Morphology** help and the CLI's `--morphology` help. The
    app also adds a caption under the `graded` decay floor. The
    `AnalysisConfig.morphology` docstring now lists `tool_flat` and says
    which morphology fits which wrinkle.
  - `docs/interpreting_results.md` gains "One-sided surface troughs:
    model them as `tool_flat`", with what each morphology reports for
    Shi's troughs. The guidance table and `VALIDATION.md` carry the
    evidence. `tests/test_trough_morphology.py` pins it, including that
    no embedded case (ledger, Datasets C, D and E) is flagged.
  - Reporting and guidance only: no knockdown, flag or margin changes,
    and `scripts/validate.py` shows zero drift.
- CZM — **a per-load-increment damage record** (issue #453).
  `AnalysisResults.czm_damage_history`
  (`wrinklefe.solver.czm_history.CzmDamageHistory`) holds, after every
  converged increment, the carried nominal stress, maximum and mean
  interface damage, the damaged (`d > 0`) and fully separated
  (`d = 1`) interface area and the initiation index. Its
  `initiation()` gives the delamination-onset load exactly (the model
  is linear until the first interface point reaches its mixed-mode
  strength, so one elastic increment is enough and the answer does not
  depend on the increment size); `separation()` the first increment
  with a traction-free point. Always recorded (one sparse product per
  increment, numerically inert); the result summary prints the onset;
  the lossless archive carries it. `NewtonRaphsonSolver` gains an
  `increment_callback` hook (observational, may stop the ramp;
  `stopped_early` in its result) that feeds the record.
  - The CZM path now carries the resin-zone tags the linear path
    computed (crest lens, `tool_flat` surface pockets) onto its rebuilt
    cohesive mesh, so `tool_flat` is combinable with `enable_czm`; it
    used to be rejected.
- Validation — **the size-aware FE study of issue #453**
  (`validation/size_aware_fe_study.py`; pinned as `size_aware_fe` in
  the ledger, with fast and slow tests). Two candidate FE strength
  measures for embedded wrinkles under flat surfaces, the
  progressive-damage peak load and the CZM delamination-onset load,
  scored against the first-ply FE on Datasets C, D, E, L-WM and M.
  Neither reaches a worst case of +15% (peak load: +109% on D, +202%
  on M's onset; CZM onset: +139% on D, +74% on L-WM, +52% on M) and
  neither tracks wrinkle depth, so **no FE strength path is offered
  for an embedded wrinkle under flat surfaces**: an explicit scope
  exclusion in `FE_STRENGTH_CAVEAT`, `docs/interpreting_results.md`,
  `VALIDATION.md` and the README, with the measured numbers.
- Validation — **Dataset H: Shi et al. (2025), the first in-repo
  multidirectional measured-strength set** (Materials 18:4503, CC BY;
  every value transcribed from the paper's text). Two 20-ply CFRP
  laminates with a one-sided 5.5 mm surface wrinkle at t/T = 10/20/30%:
  `[0]_20` (measured KD 0.638/0.494/0.400) and
  `[45/0/−45/90/45/0/−45/0/45/0]s` (0.760/0.475/0.326). New material
  card `T700_SHI2025` (vendor Tables 2–3); ledger datasets
  `shi_2025_ud_cfrp_compression` / `shi_2025_md_cfrp_compression` with
  pinned analytical and modulus baselines; `scripts/validate.py` grows
  optional recipe fields (envelope width, interfaces, z-position,
  tool-flat surface options) — existing datasets byte-identical.
  - **The FE LaRC05 retention path gets its first multidirectional
    measured-strength check and runs conservative: −7.7/−7.4/−0.9%**
    (tool_flat recipe, nx = 48; mesh-checked at nx = 64). The UD half
    is strongly conservative (−26/−37/−40%). The card's GIc/GIIc are
    literature-typical T700/epoxy values (the paper reports none);
    they set LaRC05's in-situ strengths and CZM capability.
    `FE_STRENGTH_CAVEAT` now states the multidirectional result
    instead of "has not been checked"; a slow truth-test pins it.
    *(Datasets A, C, D and J later showed the FE erring both ways on
    multidirectional laminates, and the caveat says so: see Changed.)*
  - The analytical path on the multidirectional half over-predicts
    badly (+5.8/+55.6/+115.2% — the measured severities exceed the UD
    half's, with buckling participation at t/T = 30%); on the UD half
    it is +0.2/+11.8/+25.9%, the angle-saturation pattern the
    penetration gate addresses (no gate preset calibrated for this
    material yet). Docs carry both tables. *(Those figures are on the
    `graded` recipe this entry shipped with; issue #461 corrected it to
    the one-sided `tool_flat` trough, where the analytical path is
    −59% to −71% on UD and −42% to +5% on multidirectional: see
    Changed.)*
  - Context reference: Luong et al. (2025), Composites Part B
    307:112818 (CC BY review; knockdown ranges, no case data).
- Validation — **Dataset I: Calvo et al. (2023), the first distributed
  multi-wave and first new tension strength set** (Composite Structures
  323:117498). A 22-ply M21E/IMA laminate with seven strip-induced
  waves through the thickness: measured strength KD 0.841, initial
  modulus 0.992. New material card `M21E_IMA` (the paper's measured ply
  table); the ledger's recipe gains `wrinkle_placements` (station +
  interface per wave), `decay_floor`, domain size and an explicit
  `applied_strain`. Analytical three-mechanism 0.770 (**−8.4%**, inside
  ±20%; the paper's own CLT model gives 0.643); first-ply FE 0.624
  (−25.7%, conservative by construction in tension). The paper's wave
  length/height/angle are mutually inconsistent for a sinusoid; the
  recipe matches the measured angle and documents the 9.3° literal
  reading (0.613) as a sensitivity. Parity chart at the time: 50 of 62
  points in band.
- Validation — **head-to-head model matrix** (issue #433):
  `validation/strength_error_summary.py` section 4 runs every applicable
  model on every strength dataset on the same cases, and writes
  `validation/head_to_head_cases.csv` (per case, with wrinkle angle).
  This adds FE LaRC05 on Datasets A–E, kink-band on E/F, and a blind
  transfer probe of the shipped gate presets on Shi UD carbon.
  `docs/interpreting_results.md` gains a provisional "which model, when"
  table with confidence levels.
  - On multidirectional compression below 10° peak angle the analytical
    model is conservative on all 11 cases from 3 labs, while the FE is
    unsafe on 9 of 11 (12 cases from 4 labs, FE unsafe on 9 of 12, once
    Dataset J joined).
  - Above 10° both models fail, on different datasets: analytical up
    to +115% (Shi), FE up to +92% (Wang). The earlier reading "use FE
    for severe multidirectional wrinkles", based on Shi alone, does not
    hold. *(The +115% was Shi's trough on the `graded` recipe of the
    time. With the bending bound of issue #452 and the `tool_flat`
    recipe of issue #461 the worst analytical miss above 10° is +15%,
    Thor's wave 1.)*
  - The shipped gate presets do not transfer to UD carbon: −20% with
    the moulded preset, +22% to +40% with the vacuum-bag one.
- Validation — **Datasets J and K: a second lab for severe
  multidirectional compression, and the first naturally occurring
  wrinkles** (issue #434).
  - **J, Thor et al. (2021)**, *Int. J. Material Forming* 14:19–37
    (CC BY): IM7/8552 quasi-isotropic `[0/45/−45/90]5s` and UD `[0]40`
    with whole-thickness sinusoidal waves (15.0° and 7.2°). Measured
    strength KD: quasi-isotropic 0.347 / 0.678, UD 0.252 / 0.496.
  - **K, Pilato et al. (2022)**, *Materials & Design* 222:111055
    (CC BY): coupons cut from an industrial part, near-UD carbon with
    two woven plies, natural wrinkles at 5–7°, KD 0.59–0.68. New card
    `UD_CFRP_PILATO2022`.
  - Three new ledger datasets with pinned analytical and modulus
    baselines (existing datasets untouched); parity chart then 60 of 80
    in band, legend moved outside the axes; head-to-head (section 4)
    covers J and K, including the blind gate on their UD halves.
  - **Findings.** The analytical model was +52% unsafe on Thor's severe
    quasi-isotropic wave (+15% with the bending bound of issue #452),
    the same high amplitude-to-thickness pattern as Shi's troughs on
    their `graded` recipe of the time, from an independent lab. Thor
    attribute it to bending of the wavy coupon (delamination, then
    fibre breakage). First-ply FE on the specimen's own geometry is
    within −9% to +9% on all nine J and K cases. The shipped gate
    presets are unsafe on 7 of 10 UD
    carbon cases (up to +97%). A bending-dominated model for this
    regime is issue #439.
  - `docs/interpreting_results.md` guidance table updated:
    multidirectional compression above 10° now names FE on the measured
    profile; UD carbon moves from Low to Low–moderate confidence.
- Validation — **Dataset L: Krishnappa & Gururaja (2024), a UD carbon
  set spanning many severities, added quarantined** (*Composites Part B*
  284:111688; values transcribed with citation). Wet-laid YC300/LY5052
  `[0]8` with a 90° strip (1–3 plies, 2 or 4 mm wide) inserted under the
  tool-side ply (WR), between the middle plies (WM) or under the last
  ply (WL): 18 configurations at 7.7°–30.2°, measured strength KD
  0.27–0.79.
  - New material card `YC300_LY5052` (the paper's measured E1, Xc, G12,
    S12 and shear yield strain; other entries typical values). New
    ledger dataset `krishnappa_2024_ud_cfrp_compression` with pinned
    analytical and modulus baselines; existing datasets untouched.
  - Strengths and amplitudes appear only in figures, so they were read
    from the article's vector graphics (exact plotted coordinates), and
    cross-checked against the text's pristine strength and Table 1's
    angles.
  - A case may now carry an `fe_recipe` that the FE head-to-head applies
    on top of its ledger recipe. WL uses it for a one-sided `tool_flat`
    profile, whose surface resin pockets are FE-only.
  - **Quarantined (issue #445).** The laminate is low quality: wet
    lay-up with a room-temperature cure, Vf 0.46, 4.2% porosity,
    stitching micro-wrinkles in every ply, and a pristine baseline that
    bent 15% in test (over ASTM D6641's 10% limit) and fails at 0.44%
    strain (0.60–0.77% on the other UD carbon sets). A new ledger
    `quarantine` entry keeps the dataset and its baselines but reports it
    on its own: the parity chart draws it hollow and leaves it out of
    the headline count (then still 60 of 80), and the summary,
    head-to-head and gate study tag it `[Q]` and leave it out of pooled
    figures and the guidance evidence.
  - **Findings, on its own.** The kink-band is conservative on all 18
    (mean −56%; −32% with the UD strain budget of issue #451). First-ply
    FE depends on position: **+22% to +100%
    unsafe on the embedded WM wrinkles**; −4% to +25% on WL; −50% to
    +25% on WR.
- Validation — **gate transfer study** (issue #435):
  `validation/gate_transfer_study.py` scores the shipped penetration-gate
  presets on the UD carbon datasets neither was fitted to: Shi, Thor and
  Pilato (10 cases), plus the quarantined Dataset L (18) on its own.
  - **Blind**, they are unsafe on 7 of 10 (moulded preset, worst +97%)
    and 10 of 10 (vacuum-bag, worst +179%); on L, 14 of 18 and 18 of 18.
  - **With `gamma_Y` re-fitted to one wrinkled test, unresolved.** The
    moulded shape predicted Shi's and Pilato's other cases within 2–4%,
    missed Thor's two by −29% and +15%, and failed on L (306
    predictions, MAE 17%, −42% to +71%; `gamma_Y` spans 0.105–0.349
    within one material, and one position alone still errs 9–16%).
  - Docs: the gate is documented as scoped to its material, process and
    wrinkle family. The UD carbon guidance row rests on Shi, Thor and
    Pilato, calls the one-test calibration unproven, and puts wet lay-up
    outside its scope. Tests pin the claims. No shipped prediction
    changes.
- Validation — **Dataset M: Elhajjar & Shams (2016), tension onset and
  ultimate** (issue #436; *Composites Science and Technology* 122:140,
  with the control strengths of El-Hajjar & Petersen 2011, *Composite
  Structures* 93:2400). Thirteen press-claved T700GC/2510 coupons, nine
  multidirectional and four UD, each with a rod-made one-sided wrinkle,
  a measured damage onset (the DIC limit point, interlaminar damage) and
  a measured ultimate.
  - New material card `T700GC_2510_AGATE` (AGATE allowables, Tomblin et
    al. 2002); ledger datasets `elhajjar_shams_2016_md_cfrp_tension` and
    `elhajjar_shams_2016_ud_cfrp_tension` with pinned baselines, process
    and quality metadata. Existing datasets untouched.
  - **FE onset, measured:** first-ply FE compared in absolute stress
    with the limit point (no pristine onset is reported) is unsafe on 9
    of 12 scored coupons, −22% to +154%, worst on the deepest wrinkles.
    This replaces the "conservative by construction in tension" reading,
    which holds only against the ultimate (−27% to −58% here).
    `FE_STRENGTH_CAVEAT` now says so, and a slow test pins it.
  - **Analytical against the ultimate:** the three-mechanism model is
    unsafe on 8 of 9 multidirectional coupons, by up to +30%, and on the
    larger UD wrinkles by +37% to +39%. These wrinkles are 22–36°,
    steeper than any other tension data here. The tension guidance rows
    in `interpreting_results` are updated. *(Issue #454 found these
    values were the compression floor, not the tension model. After its
    fix the model is unsafe on 3 of 9 multidirectional coupons, by up to
    +14%, and +16% to +18% on the larger UD wrinkles: see Fixed and
    Numerical results.)*
  - Strength summary section 2d, head-to-head rows for ultimate and
    onset, and the parity chart carry the dataset (then 70 of 105 points
    in band).
- Validation — **laminate-quality metadata, process routes in the
  guidance, and a scope decision** (issue #445).
  - Every ledger dataset gains a `quality` entry: fibre volume fraction,
    porosity, test standard, whether the pristine baseline met it, and the
    pristine failure strain where strength and modulus were both measured.
    Fields are `null` where the source reports nothing; only the
    quarantined wet lay-up set reports porosity or a failed validity
    check.
  - The model-choice table in `interpreting_results` gains a "Process
    route (as stated)" column: every row rests on prepreg laminates.
  - Decision: wet lay-up, infusion and RTM stay out of the validated
    scope. A literature search found one usable infusion dataset (Nelson
    et al. 2017, tension only) and none for the other two. A process
    enters the scope once two wrinkle datasets from two labs, each with an
    in-standard pristine baseline, are in the ledger.
- Analysis — **manufacturing process as an input, with an out-of-scope
  warning** (issue #445). `AnalysisConfig.manufacturing_process` (CLI
  `--process`, app **Manufacturing process**) takes `prepreg_autoclave`,
  `prepreg_press`, `prepreg_vacuum_bag`, `rtm`, `infusion`, `wet_layup`,
  `other` or `unspecified` (default; unchanged behaviour).
  - The validated scope is derived from the route each validation
    dataset documents (`wrinklefe.core.process.VALIDATION_EVIDENCE`):
    prepreg cured in an autoclave (Elhajjar, Thor), a hot press
    (Elhajjar, Li 2024) or under a vacuum bag (Li 2025). An entry may
    list more than one route (Elhajjar's T700/2510 laminates were
    autoclaved or hot-pressed, per the author). Quarantined datasets and
    datasets whose route is not stated add nothing; the ledger gains a
    `process` entry per dataset, which a test keeps in step with the
    table.
  - A route outside the scope sets `process_out_of_scope` and attaches
    `process_scope_caveat`. **Wet lay-up gets it**, with what happened
    on the quarantined wet lay-up dataset (kink-band about 56%
    conservative, about 32% since issue #451; FE up to about 100%
    unsafe).
  - Penetration-gate presets now record their fit
    (`GateParameters.fitted_materials`, `fitted_process`). A preset used
    on another material, or on a laminate whose stated route differs,
    sets `gate_out_of_scope` with `gate_scope_caveat`. A user's own gate
    is not checked.
  - The warnings reach the text summary, the results JSON (new `scope`
    block; schema **1.4**, additive), the NCR summary (JSON and
    Markdown; the process warning sits ahead of the numbers) and the
    app. Reporting only: no knockdown changes and the ledger shows no
    drift.
- Analysis — **load-path eccentricity and a bending-regime flag** (issue
  #439). Every analysis now reports `load_path_eccentricity_ratio` (e/t)
  and `load_path_eccentricity_mm`: how far the wrinkle moves the
  laminate's load path. It is the largest offset of the section's
  axial-stiffness-weighted centroid from the far-field load line.
  - Measured on the ply boundaries the FE mesh uses (new
    `WrinkleMesh.deformed_nodes()`), in about a millisecond, on
    analytical runs too.
  - `bending_dominated` is set for compression at e/t ≥ 0.10
    (`ECCENTRICITY_REGIME_THRESHOLD`), where the kink-band knockdown was
    unsafe by up to +115% on measured cases (Shi's trough on its
    `graded` recipe of the time; +52%, Thor's wave 1, since issue #461
    rescored Shi as `tool_flat`).
  - A single caveat (`BENDING_REGIME_CAVEAT`) appears in the text summary,
    the app (above the analytical metrics), the NCR summary (JSON and
    Markdown) and the results JSON. The results JSON schema goes to
    **1.3**, an additive change.
  - Reporting only: no knockdown changes. `validation/bending_mode_study.py`
    now uses the shipped measurement. Every e/t and every statistic in the
    write-up is unchanged; only fourth-decimal values of e and t_0 in its
    CSV moved, from finer sampling.
- Validation — **bending-mode investigation** (issue #439):
  `validation/bending_mode_study.py` measures each compression case's
  load-path eccentricity e/t. That is the offset of the section's
  stiffness-weighted centroid at the wrinkle, read from the case's own
  generated mesh. The study writes `validation/bending_mode_cases.csv`.
  Write-up: `docs/internal/BENDING_MODE_INVESTIGATION.md`, published as
  a docs page.
  - The deployed analytical model is never more than 15% unsafe below
    e/t = 0.10 (39 cases). Above e/t = 0.15 it is unsafe on 7 of 8,
    where first-ply FE on the specimen geometry is never unsafe (−40%
    to −1%). Using the deployed model below 0.10 and FE above cuts the
    more-than-15%-unsafe cases from 6 to 1, and the worst miss from
    +115% to +20%. *(Re-run after issues #452 and #461, see the Dataset H
    entry under Changed: above e/t = 0.15 the kink-band is unsafe on 6
    of 8, and with the bending bound only Thor's wave 1 stays more than
    15% unsafe, at +15.1%, so the FE-above-0.10 selector no longer
    improves on the shipped model.)*
  - A closed-form eccentric-column knockdown fixes the whole-thickness
    waves (Thor +52% → +15%, Elhajjar +30% → +10%) but not Shi's
    one-sided trough, so it was not shipped as a general correction.
    Issue #452 (below) then shipped it for whole-thickness waves only.
  - Recommendation: report e/t with an out-of-regime flag; prefer FE on
    the measured profile above the threshold. No shipped prediction
    changes. The `interpreting_results` guidance gains an eccentricity
    row.
- Analysis — **an eccentric-column bending bound for whole-thickness
  waves** (issue #452). A compression analysis that is
  `bending_dominated` (e/t ≥ 0.10) AND whose two outer surfaces both
  follow the load path now predicts
  `min(kink-band, (t_c/t_0) / (1 + 6 e/t_c))`.
  - "Both surfaces wavy" is measured, not looked up from the morphology
    name: `LoadPathEccentricity` gains `top_surface_offset_mm` and
    `bottom_surface_offset_mm` (each surface's own offset at the section
    of largest e) and `whole_thickness` (each moves the same way by at
    least half of e, `WHOLE_THICKNESS_SURFACE_FRACTION`). `uniform` waves
    pass; a `tool_flat` one-sided trough, and the flat-surface `graded`,
    `stack`, `convex` and `concave` morphologies, do not.
  - New `wrinklefe.core.eccentricity.bending_knockdown()`, and
    `AnalysisResults` fields `whole_thickness_wave`,
    `bending_bound_applied`, `bending_knockdown`, `kink_band_knockdown`
    and `governing_bound` (`"kink_band"` or `"bending"`; `None` in
    tension). The bound also caps a penetration-gate value.
  - The governing bound reaches the text summary (a `Governing bound:`
    line), the results JSON (`analytical` block; schema **1.5**,
    additive), the NCR summary (JSON, Markdown and the cited criteria)
    and the app.
  - The bending warning now says when the bound was applied
    (`BENDING_BOUND_CAVEAT`). A bending-dominated wrinkle that is not a
    whole-thickness wave, such as Shi's one-sided trough (Dataset H),
    gets no bound and keeps `BENDING_REGIME_CAVEAT`, now worded for that
    case, with its advice to run FE. `bending_caveat()` picks between
    them.
  - Tension is untouched: an axial pull straightens the wave, and the
    evidence is compression only.
- Reporting — **regime-conditional validation margins** (issue #455).
  The NCR summary (JSON, Markdown and PDF) and the results JSON now
  report, with every analytical knockdown, the margin that applies to it,
  its regime and the number of validation cases behind it.
  - A regime is the model path (kink-band, three-mechanism, penetration
    gate, or the FE paths), the load, the laminate type (UD-dominated at
    ≥ 75% 0° plies, otherwise multidirectional) and `bending_dominated`.
  - The margin is the factor that would have kept 95% of the regime's
    validation cases conservative: the 5% quantile of measured /
    predicted, capped at 1. It comes from a two-component Gaussian-mixture
    (fat-tail) fit, after Elhajjar (2025), not a normal assumption.
  - A regime with fewer than 10 cases reports "insufficient evidence". On
    the ledger as of this change two regimes have margins: kink-band UD
    compression, 1.00 (n = 14), and three-mechanism multidirectional
    tension, 0.881 (n = 10). Multidirectional compression has none yet.
  - New module `wrinklefe.core.margins`. The fitted table ships as
    package data (`core/validation_margins.json`), generated from the
    non-quarantined ledger by `scripts/fit_margins.py`.
    `python scripts/validate.py --update` re-pins the ledger and
    regenerates the table in one step. `python scripts/validate.py` and
    `tests/test_validation/test_margins_ledger.py` fail while it is stale.
  - The ledger's Dataset H entries gain an `eccentricity_recipe`, so
    their bending regime is measured on the one-sided trough the
    specimens have. *(Removed again by issue #461, which made that
    trough the knockdown recipe itself.)*
  - The results JSON schema goes to **1.6**, an additive change (new
    `validation_margin` block). The NCR builder accepts an optional
    `analytical_path`, and the app passes it.
  - Reporting only: no knockdown changes, `scripts/validate.py` shows
    zero drift, and the severity banding still reads the unmargined
    knockdown.
- CI — **the lint job pins its tool versions** (`requirements-lint.txt`:
  ruff, mypy, scipy-stubs), installed as a pip constraints file so the
  pins never reach the published package's extras (`wrinklefe[all]`
  includes `dev`). Unpinned, a new tool release changes the verdict with
  no change to the code: mypy 2.4.0 turned lint red on `main` and on an
  unrelated release PR at the same moment. Pinned, Dependabot (which
  updates any pip `.txt` file) proposes each upgrade as a PR whose own CI
  shows whether the tree still passes. The pre-commit ruff hook now runs
  `python -m ruff`, so a ruff earlier on `PATH` cannot stand in for the
  pinned one, and `CONTRIBUTING.md` installs with the same constraints.
  `tests/test_requirements_consistency.py` holds the new file to
  `pyproject.toml`'s ranges like the other two.
- Safety — **the FE strength outputs now carry a caveat wherever a user
  sees them.** Validation had shown the FE strength paths err on the unsafe
  side, but that was recorded only in `docs/internal/VALIDATION.md` while
  the app and the NCR summary showed FE strength numbers unqualified, in a
  tool pitched for scrap/repair/accept decisions. On the default app case
  the analytical knockdown is 0.606 and the FE "strength retention" 0.781.
  Re-measured against measured strength on current code: FE LaRC05
  over-predicted retained strength on all five non-reference Li (2025) UD
  cases, by up to +58%; the crack-band progressive-damage model
  over-predicted the most severe wrinkle (+24%, +42% on a refined mesh)
  while under-predicting milder ones. Neither has any measured-strength
  check for multidirectional laminates.
  - `wrinklefe.io.export.FE_STRENGTH_CAVEAT` and
    `PROGRESSIVE_DAMAGE_CAVEAT` hold the wording once. The NCR summary
    carries them in its data (`caveat` in the `finite_element` and
    `progressive_damage` blocks) and renders them directly under those
    blocks in the Markdown and PDF. A summary saved before this change
    still renders the warning. The disposition itself is unchanged: it
    was, and stays, driven by the analytical knockdown.
  - The app shows the caveat above the FE strength metric, and the
    metric's help text says it has over-predicted, never under-predicted.
  - `docs/interpreting_results.md` gains "How far to trust each number":
    signed errors for every validation dataset and each prediction path.
    It no longer recommends `progressive_knockdown` as "the FE answer"
    for UD compression, and adds "never let an FE strength number raise a
    knockdown".
  - `validation/strength_error_summary.py` regenerates every figure
    quoted. `tests/test_fe_strength_caveat.py` checks the caveat is
    delivered (app and NCR, and absent without FE results) and that its
    numbers stay true: the progressive figures against the ledger, the
    FE LaRC05 claims by re-running the six cases (slow lane).

### Changed
- Documentation — **pre-release cleanup.** README, CONTRIBUTING, the issue
  forms, the user guides and the internal validation and architecture
  records were checked against the code: stale claims corrected (the FE
  path evaluates LaRC05 only; first-ply FE does give a UD knockdown since
  the kinking fix; `analytical_modulus_knockdown` covers any layup;
  `wrinklefe compare` runs three morphologies), install instructions work
  before the first PyPI release, tutorial output regenerated, references
  to removed files and to never-committed notes dropped, superseded
  before/after histories trimmed to the current state with pointers to
  this file and `docs/internal/VALIDATION.md`, and the API reference gains
  `wrinklefe.io.results` and `wrinklefe.core.eccentricity`. No number
  changes.
- Validation — **Dataset H (Shi 2025) is scored on its one-sided
  trough, `tool_flat`** (issue #461, part 2). The specimens are surface
  troughs over a flat tool face, and part 1 made `tool_flat` with only
  the tool face pinned the documented morphology for that. The ledger's
  analytical recipe was `graded`, an embedded wrinkle with both surfaces
  flat; it is now the geometry the FE recipe already used (flat bottom,
  10-ply ramp). The recipe was corrected after its errors against the
  measurements were known. No model or shipped prediction changes, and
  only the six Shi baselines move. The ledger recipe sets
  `analytical_only` (a new optional recipe field of
  `scripts/validate.py`), because `tool_flat` otherwise switches on its
  FE-only surface pockets, which the analytical path refuses.
  - Analytical knockdown, signed error against the measurement: UD
    0.639/0.552/0.503 → 0.262/0.156/0.116 (+0.2/+11.8/+25.9% →
    −58.9/−68.4/−71.0%); multidirectional 0.804/0.739/0.702 →
    0.440/0.369/0.342 (+5.8/+55.6/+115.2% → −42.1/−22.4/+5.0%). The
    peak-angle kink-band applies the full peak angle where `graded`
    averaged it over the profile; on UD it also takes the card budget
    S12/Xc of issue #451.
  - The 20% and 30% troughs are flagged bending-dominated (e/t 0.10 to
    0.18); they are not whole-thickness waves, so the bending bound
    does not apply. `BENDING_REGIME_CAVEAT`, the warning such a result
    carries, quoted the +115% of the `graded` recipe; it now gives the
    flagged troughs' range on `tool_flat` (next entry).
  - Bending-mode study (issue #439), re-run: with the kink-band alone,
    3 of 50 cases are more than 15% unsafe (6 before), all
    whole-thickness waves; with the bending bound, 1 (Thor's wave 1,
    +15.1%). Above e/t = 0.15 the kink-band is unsafe on 6 of 8 (7
    before), FE on none.
  - The six modulus baselines fall by 0.3% to 1.8% (no measured
    modulus). The FE scoring is unchanged (same mesh recipe).
  - Analytical cases within ±20%: 64 → 62 of 77, the final count (the
    combined parity chart of the time: 79 → 77 of 105, before the split
    below). No analytical case is now outside the band on the unsafe
    side; the 8 unsafe parity points left are Dataset M's FE onset
    estimates.
  - Validation margins refitted: the kink-band UD margin stays 1.00
    (smallest ratio 0.998 → 1.200); the other regimes Shi feeds still
    have fewer than 10 cases. The ledger's `eccentricity_recipe` is
    removed, and `scripts/fit_margins.py` measures every regime on the
    knockdown recipe (Shi's classification is unchanged).
- Warnings — **the one-sided-trough warning explains why the kink-band
  errs conservative there** (`BENDING_REGIME_CAVEAT`, issue #461). On
  Shi's measured troughs it ranged from about 70% conservative to 5%
  unsafe, because it applies the peak misalignment angle to the whole
  section, although the misalignment fades toward the flat tool face,
  and it does not credit the straighter plies near that face with the
  load the wavy plies shed. First-ply FE on the measured geometry was
  1% to 40% conservative. The warning still says the kink-band is not
  always conservative and still advises FE on the measured profile;
  `docs/interpreting_results.md` gives the same two reasons.
- Validation — **the parity chart is split in two.**
  `validation/fig_all_validation_parity.png` now plots only the
  analytical prediction the package reports by default against each
  case's ultimate strength, one point per case: 61 of 74 inside ±20%,
  none more than 20% unsafe. The first-ply FE retention, Dataset M's
  first-ply FE onset and Mukhopadhyay's analytical onset move to a new
  `validation/fig_fe_onset_parity.png` (16 of 31 inside; the 8 more than
  20% unsafe are Dataset M's FE onset estimates). The combined chart
  counted Datasets H to L twice and mixed onset with ultimate strength
  (77 of 105). `plot_all_validation.is_headline` decides which figure a
  series belongs to; `strength_error_summary.py` prints both counts.
  Counting Mukhopadhyay's three onset estimates with the analytical
  cases, 62 of 77 are within ±20%; over this release that count went
  55 → 58 → 60 → 64 → 62 (issues #451, #452, #454, #461), and the
  combined chart 70 → 73 → 75 → 79 → 77 of 105.
- Analysis — **the analytical delamination-onset estimate is flagged as
  unvalidated** (issue #463). Against Dataset M's measured onset it is
  above the measurement on all nine multidirectional coupons, by up to
  244%, and 95–99% below it on the UD ones, whose notional interface
  flaw spans the full 16-ply thickness.
  - New `wrinklefe.analysis.ONSET_ESTIMATE_CAVEAT` and
    `AnalysisResults.analytical_onset_caveat`, set whenever
    `analytical_onset_knockdown` is.
  - The results JSON gains `analytical_onset_validated` (`false` when an
    onset is reported) and `analytical_onset_caveat` in its `analytical`
    block; schema **1.7**, additive.
  - The critical-value search logs the caveat and returns it
    (`CriticalValueResult.caveat`) when the objective is
    `onset_knockdown`; the `critical` CLI prints it, writes it to
    `--output-json`, and its `--objective` help says the objective is
    unvalidated.
  - The guidance no longer says the onset number governs a requirement
    written against onset. The value itself is unchanged; a real onset
    model is issue #465.
- Analysis — **the UD kink-band strain budget now comes from the
  material card (issue #451).** On the peak-angle compression path
  (every morphology except `graded`), a UD-dominated laminate (at least
  75% 0° plies) uses `gamma_Y_eff = S12 / Xc`, so `KD_BF = g / (g +
  theta_eff)`: Budiansky–Fleck with an intrinsic misalignment,
  normalised by the pristine `Xc`. The layup confinement model does not
  read the material and left UD carbon 58–78% conservative.
  - Multidirectional layups (at most 40% 0° plies in the validation
    set), the `graded` path and the penetration gate are unchanged, bit
    for bit.
  - A user-set `kink_band_quadratic_coeff` still applies on top of `g`.
  - `AnalysisResults.gamma_Y_eff` reports the budget actually used.
- Packaging — the PyPI author is now Rani F. Elhajjar, matching
  `CITATION.cff` (it was "Elhajjar Research Group").
- `FE_STRENGTH_CAVEAT` (app warning and NCR summary) no longer says the
  FE "ran conservative" on multidirectional laminates. It now says the
  FE has erred both ways there: about −9% to −1% on two studies (Shi
  and Thor), over-predicting retained strength by up to about 90% on
  three others. The README's FE note says the same. Slow tests pin both
  claims.
- `FE_STRENGTH_CAVEAT` adds that on a low-quality wet lay-up
  unidirectional carbon laminate with embedded wrinkles the FE
  over-predicted retained strength by up to about 100% (Dataset L,
  middle-ply wrinkles). A slow test pins it.

### Deprecated
- Export — **the legacy JSON layout is deprecated and will be removed in
  2.0.** `wrinklefe.io.export.export_results_json` (also re-exported as
  `wrinklefe.io.export_results_json`) and
  `wrinklefe.io.export.analysis_results_to_dict` raise a
  `DeprecationWarning`; use `wrinklefe.io.results.export_results_json` /
  `results_to_dict`, the structured, schema-versioned document. The two
  layouts share no result paths, so merging them was never an option
  that kept consumers working; one goes, with a release of warning.
  - The CLI's `--output-json` on `analyze`, `sweep`, `compare` and
    `critical` gains `--json-schema {legacy,structured}`. `legacy` stays
    the default for this release, byte-identical to before, and each
    write prints a one-line note to stderr; `structured` writes the
    schema-versioned document per run. In 2.0 `structured` becomes the
    only layout.
  - Example 05 and the README use the structured export.

### Removed
- Repository cleanup: eleven stale files, about 700 KB. A scratch
  calibration probe at the top level (`_calibrate_mmb25.py`; the MMB-25
  test records its own calibration), a one-off resin-pocket diagnostic
  (`validation/diag_crest_pocket.py`), six progressive-damage run CSVs
  (`validation/li_progressive_*.csv`, superseded by the ledger pins and
  regenerated by `validate_li_progressive.py`) and three unreferenced
  visualisation images (`validation/li_mesh_E.png`, `li_mesh_F.png`,
  `li_load_displacement.png`, regenerated by `viz_li_fe.py`). The
  calibration and probe scripts behind shipped constants stay.
- The completed cohesive-zone implementation plan
  (`docs/internal/CZM_PLAN.md`), already excluded from the published docs
  and partly out of date. Its still-relevant notes, how a closed interface
  behaves under compression and the static-only scope, now sit in the
  cohesive-zone section of `docs/theory.md`, and the integration tests
  that cited it point there instead. Also the two archival knockdown
  figures (`figures/validation_compression.png`, `validation_tension.png`)
  that no script regenerates; the parity chart supersedes them.
- Export — the legacy layout's `buckling`, `monte_carlo` and
  `jensen_gap` blocks are removed. They read attributes
  `AnalysisResults` has never had, so no export ever contained them.

### Fixed
- CI — **the lint job pins Streamlit for the type checker**
  (`requirements-lint.txt`: `streamlit==1.65.0`). Streamlit 1.66.0 imports
  `Never` from `typing`, which Python 3.10, this project's mypy target,
  lacks; every `st.selectbox` then resolved to its empty-options overload
  and returned `None`, and mypy reported 15 false errors in `app.py`. It
  turned lint red on `main` with no change to the code. The app and its
  runtime requirements are unaffected.
- Packaging — **a local build could ship the copyrighted validation
  papers to PyPI.** `MANIFEST.in` grafts `validation/`, which picks up
  the gitignored PDFs in `validation/papers/` on any machine that has
  them (a local sdist was 59 MB, almost all papers). PDFs are now
  globally excluded, `drafts/` is pruned, and the sdist guard
  (`scripts/check_sdist_contents.sh`, run by CI and the release
  workflow) fails the build on any `.pdf` or `drafts/` member. CI builds
  were never affected: the papers are not in the repository.
- Docs — **the install instructions pointed at PyPI, where WrinkleFE is
  not published.** `pip install wrinklefe` failed, and the clone
  instructions changed into `wrinklefe`, which does not exist on a
  case-sensitive file system (the folder is `wrinkleFE`). The README,
  getting-started guide, tutorial, CONTRIBUTING and the PyVista
  ImportError now install from GitHub (`pip install
  "git+https://github.com/elhajjar1/wrinkleFE.git"`). The README's
  feature list also gains the applicability warnings and the validation
  ledger, and its material list now names all 16 built-in cards (it
  said 11).
- Docs — **the kink-band docstrings called the law concave.**
  `BudianskyFleckKinkBand` said `1 / (1 + theta / gamma_Y)` is concave
  in the angle, so evaluating at the mean angle overestimates the mean
  knockdown, with "typical Jensen gaps of 5–15%". The law is convex: 20%
  angle scatter raises the mean knockdown by only +0.002 to +0.006, and
  the effect of scatter shows in the 5th percentile, 0.01–0.06 below
  the point value.
  - The concave response Elhajjar (2025) measured is in the depth ratio
    D/T, which only the penetration gate represents.
  - `tests/test_failure/test_kinkband_jensen.py` pins all of this: the
    law's convexity, the size of the gap through the analytical pipeline,
    and the gate's concave region below its threshold. (The plotting
    docstring was corrected earlier, in #394.)
- Analysis — **`AnalysisConfig(loading="tension")` solved the FE in
  compression.** The default `applied_strain` was a fixed `-0.01`
  whatever `loading` said, so a tension config that left the strain
  unset ran the FE in compression while the analytical path reported
  tension. The CLI's `analyze`, `converge` and `critical` commands
  inherited the same trap with `--loading tension` and no `--strain`.
  The Streamlit app was not affected because it signs the strain from
  the loading mode.
  - An unset `applied_strain` now defaults to 1 % in the `loading`
    direction: −0.01 for compression, +0.01 for tension.
  - An explicit strain whose sign contradicts `loading` now raises
    `ValueError`. Zero is allowed, and the check is skipped when
    `load_state` drives the solve.
  - On the CLI, `--loading` given over a `--config` file without
    `--strain` keeps the file's strain magnitude and gives it the new
    loading's sign.
- Analysis — **the tension knockdown on steep wrinkles was the
  compression floor, not the tension model** (issue #454). On all 13
  Dataset M coupons (Elhajjar & Shams 2016, 22–36°), the reported value
  was the kink-band knockdown that floors the tension result. It was
  unsafe on 10 of the 13, by up to +39%. Underneath, the three-mechanism
  model had collapsed: 0.32–0.44 on the multidirectional coupons and
  0.01–0.02 on the UD coupons, against a measured 0.40–0.78. Three
  defects caused the collapse, and all are fixed:
  - The graded per-ply average charged every ply the crest curvature,
    even a ply the grading leaves flat. Each ply's amplitude, and so its
    interlaminar stress, now decays with the same factor as its angle.
  - The curved-beam `σ33` / `τ13` were compared with the interface
    strength without bound, as if delamination ended the ply's load path.
    Dataset M delaminated at 11–30% of the pristine ultimate and failed
    at 40–78%. Each traction is now bounded by its interface strength
    (`KD_oop >= 1/sqrt(2)`): past it the interface sheds the traction.
    The delamination-onset criterion still uses the unbounded stresses.
  - The in-situ shear strength fell below the lamina `S12` on thick 0°
    blocks (66.5 against 154.4 MPa on a `[0]16` coupon). It is now
    bounded below by `S12`.
  - The compression floor ("tension is never worse than compression")
    is removed. A kink band is a compressive micro-buckling mode with no
    tension counterpart. The floor tied tension results to the kink-band
    strain budget (issue #451), and the tension model no longer needs it.
- Docs — **two validation claims were wrong.**
  - `docs/internal/VALIDATION.md` said every crack-band error was positive
    and quoted the refined mesh as "+15 % to +42 %". The signs are mixed:
    the "+15 %" was S-M-4's −15 % with its sign dropped. It now gives the
    per-case signs, and the re-measured FE LaRC05 figures.
  - The README said every single-wrinkle validation case sat inside the
    ±20 % band. 43 of 48 do; of the five outside it, four are conservative
    and one (+30 %) is the most severe compression wrinkle of dataset A.

- Citation — **WrinkleFE has a software DOI:
  [`10.5281/zenodo.23105908`](https://doi.org/10.5281/zenodo.23105908)**
  (issue #284). Zenodo archived the 1.2.0 release and minted it. It is the
  *concept* DOI, covering all versions and always resolving to the latest,
  and it is now in `CITATION.cff` (`doi:` and `identifiers:`, so GitHub's
  "Cite this repository" includes it) and in the README badge, plain-text
  citation and BibTeX entry. 1.2.0's own version DOI
  (`10.5281/zenodo.23105909`) is noted in the README for anyone pinning the
  exact version. Version DOIs are not committed to `CITATION.cff`: it is
  written before a release is archived, so it could only ever name the
  previous one. Zenodo ignores both fields when it reads the file, so they
  cannot affect future archiving. `tests/test_citation_doi.py` keeps the
  four copies identical.

- Failure — **LaRC05 fibre kinking now follows the published LaRC04/05
  model, so a pristine ply kinks at exactly `Xc`.** Fixed, all on
  the FE path:
  - A ply with no wrinkle could not kink at all: the old kinking branch
    rotated the stress only by the wrinkle angle, so with no wrinkle it
    reduced to a matrix check and missed fibre compression entirely.
    `retention_factors` therefore had no pristine baseline for UD layups
    (`retention_degenerate`) and the Li (2025) FE comparison had to be
    normalised to one of its own wrinkled specimens. Kinking now carries
    the intrinsic misalignment `phi_C` calibrated from `Xc` and `S_L`
    (`LaRC05Criterion.intrinsic_misalignment`), searches the kink plane,
    and adds the load-induced rotation in closed form. A pristine ply
    kinks at exactly `-Xc` for every library material (resin, which has
    no real `phi_C`, falls back to `|sigma_11| / Xc`).
  - The FE counted the wrinkle twice. `stress_local` is already in the
    wrinkled fibre frame, and the analysis also passed the wrinkle angle
    to LaRC05 as an extra misalignment, applied in the in-plane (1-2)
    plane. The FE paths (`WrinkleAnalysis`, progressive damage) now pass
    no extra angle; the kink-plane search finds the wrinkle as `tau_13`.
    `FailureEvaluator`'s `fiber_angles` is documented as an *additional*
    misalignment, to be left `None` for FE local stresses.
  - `FailureResult.reserve_factor` is now the exact load multiple to
    failure for kinking **and matrix compression**, from a bracketed
    root-find, not `1/FI`. Neither index is linear in load: kinking
    because the misalignment grows with it, matrix compression because
    friction raises the fracture-plane strength with it. For matrix
    compression `1/FI` under-read the reserve below failure (by over half
    in sampled states; pure transverse compression at half `Yc` gave 1.77
    instead of the exact 2) and over-read it past failure. Field
    evaluation keeps a fast path (`evaluate_field_indices`) that skips
    the reserve factors, used by the analysis.
  - Past the kinking instability (far beyond failure) the closed form has
    no value. The index there is `1 / reserve factor`, finite and at
    least 1, so a field never carries an `inf` that consumers filtering
    non-finite values would silently drop.
- Mesh/FE — **the fibre-angle field is now signed, and one flank of
  every wrinkle was mirror-handed.** The nodal field was
  `arctan|dz/dx|`, and the element stiffness and stress recovery rotated
  the material frame by it directly. The rotated stiffness is odd in the
  angle (its `sigma_11`–`gamma_13` coupling flips sign), and
  `rotate_stiffness_3d(C, phi, axis='y')` aligns the fibre with
  `(cos phi, 0, -sin phi)` — pinned numerically against a direct
  fourth-order tensor rotation in `tests/test_solver/test_angle_sign.py`
  — so the correct rotation is `-arctan(dz/dx)`: the unsigned field was
  right on the negative-slope flank and mirror-handed on the
  positive-slope flank of every wrinkle. `fiber_angles_at_nodes` (and
  `MeshData.fiber_angles`) now return the signed geometric angle,
  positive where the fibre tilts toward +z; the assembler and the
  stress recovery negate it. Report severities with `np.abs()` —
  `mesh_max_angle_rad` already does. (The field was documented as
  Jin et al. (2026) Eq. 3, which defines the misalignment *magnitude*
  for severity classification; the material frame needs the signed
  slope, which no magnitude can carry.)
- Convergence — `strength_retention` in `convergence_study` now ignores
  criteria flagged `retention_degenerate`, as its docstring said it did.

### Numerical results
- **Validation margins reported for multidirectional laminates change**
  (issue #462; the results JSON's and the NCR summary's
  `validation_margin` block, reporting only). Not-bending-dominated
  multidirectional compression now reports a margin of 1.00 (n = 17)
  instead of insufficient evidence; multidirectional tension reports
  0.896 (n = 20) instead of 0.881 (n = 10). No knockdown moves.
- **UD-dominated analytical compression knockdowns rise on the
  peak-angle path (issue #451).** Signed mean error: Thor (2021) UD
  −57.9% → −16.6%, Pilato (2022) −77.5% → −20.3%, Krishnappa &
  Gururaja (2024, quarantined) −55.8% → −31.7% over all 18 cases
  (−73.6% → −37.5% on the 12 WL/WR cases that move; the embedded WM
  cases are `graded` and unchanged). No case becomes
  unsafe. 20 ledger baselines are re-pinned (J-UD, K, L-WL/WR and the
  Hsiao & Daniel uniform coupon, which has no measured strength); every
  other ledger, A–D and E prediction is bit-for-bit unchanged. No
  tension result moves: issue #454 (below) removed the compression
  floor from tension, so the budget reaches compression only. The wet lay-up
  out-of-scope caveat now says the kink-band was about 32% conservative
  on Dataset L (it said 56%). Analytical cases within ±20%: 55 → 58 of
  77 (the combined parity chart of the time: 70 → 73 of 105).
- **Bending-dominated whole-thickness waves in compression get a lower
  analytical knockdown where the bending bound governs** (issue #452).
  Nothing changes below e/t = 0.10, in tension, or on a one-sided
  trough. One ledger case moved: Thor's quasi-isotropic wave 1 (J-QI-1),
  0.5271 → 0.3990 (+52.1% → +15.1% against the measurement). In the
  head-to-head, Elhajjar compression A = 0.61 mm goes 0.415 → 0.396
  (+18.5% → +13.1%) and A = 0.73 mm 0.415 → 0.353 (+29.6% → +10.4%).
  Thor's UD wave 1 and ten Krishnappa (quarantined) cases also get the
  bound, but their kink-band value, even with the UD strain budget of
  issue #451, is lower and stays. Analytical cases within ±20%, on top
  of issue #451: 58 → 60 of 77 (combined parity chart 73 → 75 of 105).
- **Analytical tension knockdowns move (issue #454); compression is
  bit-for-bit unchanged.** Dataset M, multidirectional: signed mean
  +11.7% → −4.9%, 8 → 3 of 9 unsafe, worst +29.6% → +14.2%. Dataset M,
  UD: +18.8% → −2.8%, 2 → 2 of 4 unsafe, worst +39.2% → +17.6%.
  Mukhopadhyay (C) tension: −19.9% → −12.2%. Elhajjar (B), Calvo (I) and
  the Mukhopadhyay onset are unchanged. The 13 Dataset M ledger
  baselines are re-pinned. Outside the validated set, tension results
  that the floor was holding up now come out lower (mostly `graded` with
  a non-zero `decay_floor`, and `convex`). Thick UD blocks that had
  collapsed onto the floor come out higher. Analytical cases within
  ±20%: 60 → 64 of 77 (combined parity chart 75 → 79 of 105); issue
  #461 then took it to the final 62 (see the Dataset H entry under
  Changed).
- **Tension configs that left `applied_strain` unset now run the FE in
  tension instead of compression.** This changes the FE failure
  indices, retention factors, modulus, and the CZM and progressive
  outputs. Analytical knockdowns are unchanged. Every
  in-repo validation dataset already set its strain explicitly, so no
  ledger value moves.
- **Saved configs with `loading="tension"` and a negative
  `applied_strain` (or compression with a positive one) no longer
  load.** They described a contradictory analysis; flip the strain's
  sign, or delete it to take the loading's default.
- **Every FE strength output changes**: `failure_indices`,
  `retention_factors`, `baseline_fi` and the per-element reserve factors
  from LaRC05 (MaxStress is unchanged). On the Li (2025) UD specimens,
  against a true pristine baseline now, FE LaRC05 over-predicts retained
  strength on the two most severe wrinkles (S-M-2 +16%, S-M-3 +32%) and
  under-predicts the four milder ones (−5% to −26%). Before, it
  over-predicted all five non-reference cases, by up to +58%.
  (Superseded by the fibre-angle sign fix below; the caveat and docs
  quote those final figures.)
- **The default case's FE retention rises, 0.781 → 0.937** (analytical
  knockdown unchanged, 0.606; 0.956 after the fibre-angle sign fix
  below). The old value came from matrix compression
  in a 90° ply, inflated by the double-counted wrinkle angle; fibre
  kinking in a 0° ply now governs. It holds under mesh refinement
  (0.91–0.94 at nx = 12/24/48; a reserve-factor ratio gives 0.87–0.91).
  Multidirectional FE strength still has no measured-strength check, and
  the rule stands: never let an FE strength number raise a knockdown.
- Progressive damage (`progressive_knockdown`) is unchanged on the pinned
  ledger cases: first failure there is interlaminar shear (MaxStress
  `tau_13`, index 0.989 at the S-M-2 peak), which the corrected kinking
  index (0.948, was 0.257) does not overtake.
- **The fibre-angle sign fix shifts every FE strength output again**
  (`failure_indices`, `retention_factors`, stress/strain fields on any
  wrinkled mesh; analytical predictions and the ledger are untouched).
  The mis-handed flank had inflated wrinkle-zone FI, so removing the
  artefact RAISES FE retention and makes the unsafe over-prediction of
  severe wrinkles larger: on the Li (2025) UD specimens, S-M-2 +16% →
  +20% and S-M-3 +32% → **+39%**, while the four milder, conservative
  cases improve (S-M-1 −4.9%, S-M-4 −18.7%, S-M-5 −24.1%, S-A-2
  −23.0%); `FE_STRENGTH_CAVEAT` now says "about 40%". The default
  case's FE retention rises 0.937 → 0.956. The multi-wrinkle local-FI
  elevation drops from ~6% to ~1.6% (the old margin was mostly the
  artefact); its test margin is re-pinned at 1.01.
- **Progressive damage moves with the sign fix** (unlike with the
  kinking fix — this one changes the stress field itself). Re-pinned:
  S-M-2 0.781 → 0.822 (+31% vs measured), S-M-4 0.878 → 0.924 (−2.0%),
  S-M-5 0.965 → 1.003 (+0.3%), refined-mesh S-M-2 0.891 → 0.882
  (+40%). `PROGRESSIVE_DAMAGE_CAVEAT` now reads "+31%, or +40% on a
  refined mesh"; the milder wrinkles land within a few per cent, but
  the Gf calibration predates the fix, so that agreement is fortuitous
  until recalibrated. The wrinkled-bar buckling factor re-pins 8.6487 →
  8.6257, and the FE goal-seek acceptance tests re-target (this mesh
  now retains ≥ 0.9959 at every safe amplitude).
- FE failure evaluation costs more: the kink-plane search makes LaRC05
  field evaluation about 5× slower (80k points: 0.38 → 1.8 s), and a
  default FE analysis takes 2.7 s instead of 2.2 s. A single-point
  `LaRC05Criterion.evaluate()` costs ~8.5 ms (was 0.11 ms) because it
  solves both reserve factors; `FailureEvaluator.evaluate_laminate` and
  `strength_ratio_envelope` therefore batch LaRC05 (and Puck and
  Budiansky-Fleck, whose batched path is pinned bit-identical) through
  `evaluate_field`, with identical results. A 72-point LaRC05 envelope of
  an 8-ply laminate takes 0.2 s (14 s point by point).
- **CLT first-ply failure** (`FailureEvaluator.evaluate_laminate`) picks
  the first ply by the LaRC05 reserve factor, so its first-ply load and,
  where a matrix reserve had been under-read, the first ply itself can
  change. The FE strength outputs do not use reserve factors.

## [1.2.0] - 2026-10-02

This changelog was started after the `v1.1.0` tag (2026-03-31) and never
had a 1.1.0 section, so this entry covers every change since 1.0.0,
including those that first shipped in 1.1.0.

### Added
- **Shareable permalinks** — the app's **Share this case (link)** expander
  turns the current sidebar into one URL, and opening that URL loads the
  case into a fresh sidebar (issue #281). The codec is a library module,
  `wrinklefe.io.permalink` (`encode_config` / `decode_config` /
  `permalink_url`), so links can be built and read from Python too.

  An analysis set up in the hosted app used to be trapped in the tab that
  built it. A stress engineer could not send a colleague the exact
  configured defect without dictating a dozen parameter values or
  screenshotting the sidebar; a recurring team case could not be
  bookmarked; a bug report against the app could not carry a reproducing
  link.

  Details worth knowing:

  - **One schema.** The payload is the dict `AnalysisConfig.to_dict()`
    writes to a config file, decoded through `AnalysisConfig.from_dict()`.
    Config files and links share one definition and one validator, and the
    app builds both from the same helper, so a link and a downloaded `.json`
    of the same sidebar describe the same case.
  - **A delta, and honest about it.** Only inputs that differ from the
    defaults travel, then zlib + URL-safe base64: a two-parameter case is
    132 characters of payload (979 in full), and every sidebar section
    changed plus a custom material is 700 (1250 in full). The cost of a
    delta is that a link means "these values, plus whatever the defaults
    are when it is read". The envelope carries a digest of the default
    baseline it was built against; if a later release changes a default,
    the link still opens but says that unnamed inputs now take the current
    default, rather than quietly reopening a different case.
  - **The parameter stays in the URL, and is read once.** Leaving `?cfg=`
    in the address bar keeps the link bookmarkable and makes a reload reopen
    the case. It is consumed once per session — otherwise, since it is
    still there on every Streamlit rerun, it would overwrite the visitor's
    edits each time they touched a widget. A bad payload is likewise
    reported once, not on every rerun.
  - **Untrusted input, contained.** The encoded payload is capped at 8192
    characters, and inflation is bounded through an incremental
    decompressor, so a few KB of base64 cannot expand into megabytes on the
    server (a 4 MiB zlib bomb inside the character limit is refused by the
    inflation cap specifically). Every failure — base64, zlib, JSON,
    envelope version, unknown key, out-of-range value — is one
    `PermalinkError`. In the app it becomes a plain-English message at the
    **top** of the sidebar with the decoder's reason in a caption, and the
    defaults stay in place; it never produces an error page.
  - **Inputs, not results.** A link reopens the case; the full-result
    archive (`.wfr`) is how a finished run is handed over.
  - **It works through the first-visit gate.** The acknowledgement gate
    stops the script before the sidebar on a first visit, so the link is
    consumed on the rerun after **Enter the app**, not lost. Verified in a
    real browser (headless Chromium against `streamlit run`), since
    `AppTest` cannot set query parameters: a link reopens its case through
    the gate, an edit afterwards is not overwritten, a malformed link shows
    its message in the first viewport with defaults loaded, and a link
    copied from the Share expander in one browser reopens the same case in
    a fresh one.

  Found while verifying: the first version rendered the bad-link message in
  the config-file block at the *bottom* of the sidebar — present on the
  page, so a whole-page text check passed, but below the fold for a visitor
  arriving at the top. It now renders where they land.

  Also fixes a pytest-10 deprecation in the #277 archive tests (a
  class-scoped fixture defined as an instance method).

- **Full-result archive** — `save_results` / `load_results` in
  `wrinklefe.io.archive`, with `--save-results PATH` on `wrinklefe
  analyze`, a **Download full result archive (.wfr)** button on the app's
  Export tab, and `examples/17_archive_reload_results.py` (issue #277).

  Results used to be write-only. An FE or CZM run holds the expensive
  part of the computation — per-Gauss-point stress and strain,
  failure-index and mode fields, cohesive damage, separation and
  traction — and the JSON/CSV exports deliberately reduce anything large
  to `{min, max, mean, p95, n}` so a report stays a few KB. So a CZM
  solve that took an hour could not be reopened tomorrow to render a
  different slice or a different component; a 75-point sweep produced 75
  result objects of which only scalar summaries could be kept; and
  sharing a result for someone else's post-processing meant sharing your
  terminal. The only alternatives were screenshotting everything
  immediately or solving again.

  This is the archive tier *underneath* the report exports, not a
  replacement for them:

  ```python
  from wrinklefe.io import load_results, save_results

  save_results(result, "run.wfr")
  restored = load_results("run.wfr")
  plot_displacement_3d(restored.field_results)   # viz/ unchanged
  ```

  Details worth knowing:

  - **A `.wfr` is one compressed `.npz` with a JSON manifest, and holds
    no pickle.** Each array is an entry keyed by its dotted path in the
    result graph (`field_results.stress_local`,
    `failure_report.ply_failure_indices.larc05`); scalars, strings, the
    config, the provenance block and the structure needed to rebuild the
    objects go in a `uint8` manifest under `__manifest__`. Arrays are
    written as plain numeric or unicode dtypes and read back with
    `allow_pickle=False`, so opening an archive cannot execute anything
    and does not depend on this package's class layout — a `.wfr` is
    inspectable with nothing but `numpy` and `json`, which is also what
    makes it a credible long-term format.
  - **The object graph survives, not just the values.** `field_results`
    and `mesh` share one `MeshData`, and `mesh` and the result share one
    `Laminate`; the encoder records a reference the second time it meets
    an object rather than writing it twice, so
    `restored.field_results.mesh is restored.mesh` holds. Duplicating
    them would have round-tripped every number correctly and still
    broken any plot that compares the two.
  - **Round-trip is bit-for-bit, and tested as such.** The tests compare
    SHA-256 digests of the array bytes rather than `allclose`, on both a
    plain FE run and a CZM run, and check that three `viz/` plots render
    byte-identically from the reloaded result. A 144-element FE run
    archives to 221 KB compressed, the 576-element run in the example
    to 868 KB — roughly 1.5 KB per element, which is the per-Gauss-point
    fields themselves and not overhead.
  - **`ARCHIVE_FORMAT_VERSION` is pinned in the manifest and checked on
    load**; an unknown major version raises `ArchiveFormatError` instead
    of reading what it recognises. A half-read result is worse than a
    refusal, because the numbers would still look plausible.
  - **`--save-results` runs before `--output-json`**, so the expensive
    artifact reaches disk first and a failure in the archive cannot be
    mistaken for a report problem.

  Distinct from config files (re-run the *input*) and the provenance
  block (audit the *metadata*): this preserves the *output*.

- App — **morphology comparison** (issue #263). One click runs the same
  laminate, geometry and loading across several morphologies and shows
  them together: a knockdown-per-morphology bar chart, a table
  (knockdown, strength, θ_max, morphology factor, damage index, max FI,
  governing criterion), most/least severe and the spread between them,
  and a combined CSV/JSON download.

  The morphology is usually the least-known input — amplitude and
  wavelength come off a micrograph, the through-thickness form is partly
  judgement — and the CLI has answered "how sensitive is my knockdown to
  that assumption?" with one command for a long time. The app forced a
  run per morphology with the numbers copied out by hand, because
  session state holds exactly one result.

  Details worth knowing:

  - **Each compared morphology gets the payload the app would really
    build for it.** `_assemble_cfg_payload` grew a `morphology_override`
    rather than the comparison swapping the field on a finished tuple:
    the surface-resin-pocket keys are gated on whether the morphology is
    tool-flat, so a field swap would produce a config this app never
    builds — `tool_flat` without its pinned side, or a legacy pocket
    opt-in riding on a morphology that cannot carry it. *Analytical
    only* is resolved per morphology for the same reason. With the
    override unset every key is computed exactly as before, so the run
    cache and the staleness comparison are unchanged.
  - It runs N cached single solves rather than calling
    `compare_morphologies`, so the comparison and a single run share the
    result cache in both directions and every morphology gets the same
    packaging — and the same live progress — the single-run view uses.
  - **A morphology that rejects the current inputs no longer takes the
    others down with it.** `tool_flat` refuses the app's own default
    amplitude (0.366 mm against its 0.2928 mm bound — the crest-side
    transition elements would invert), and losing four good answers to
    the fifth's validation error defeats the point of the view. Failures
    are collected, listed with their reasons, and the rest are shown.
  - Staleness ignores the sidebar **Morphology** selector, since varying
    it is the whole point, and catches every other input.
  - The comparison exports without a separate single run: it is its own
    result.

### Changed
- Docs — **the last links to the repository's old owner now use the
  canonical URL, and a test keeps it that way** (issue #284). The
  repository moved from `ranipdx-glitch` to `elhajjar1`; #395 unified seven
  sites, but three survived where it didn't search: the Streamlit
  deployment guide (which still told a deployer to pick
  `ranipdx-glitch/wrinklefe`, a repository that no longer exists under that
  name), an issue link in `VALIDATION.md`, and two in a test docstring.
  Each issue number was checked against this repository before repointing
  (a transfer preserves them). `tests/test_canonical_repo_url.py` now scans
  every tracked text file and fails on any owner or casing other than
  `github.com/elhajjar1/wrinkleFE`, naming the file and line.
- Viz — **`MORPHOLOGY_COLORS` covers every morphology `AnalysisConfig`
  accepts.** It held the three dual-wrinkle modes plus `anti-stack`, so
  `uniform`, `graded` and `tool_flat` all fell through to the `"gray"`
  fallback — fine for a single-series plot, but a chart comparing all
  six read as one series in three colours. Callers keep using
  `.get(morph, "gray")`; the fallback is still right for a name this
  package does not define.

### Added
- Validation — **the crack-band progressive-damage predictions are now
  pinned in the ledger** (`progressive_damage` section,
  `tests/test_validation/test_progressive_ledger.py`, marked `slow`).

  They previously existed only as untracked
  `validation/li_progressive_*.csv` artefacts. Between 2026-07-04 and
  2026-09-29 they drifted by up to 0.034 per case (S-M-4
  0.912 → 0.878) with nothing to catch it, and the mesh-sensitivity
  figures quoting them went stale by more than a factor of two.

  Unlike the analytical ledger, these numbers are **mesh- and
  Gf-locked**, so each pin records its full recipe (nx, ny, nz_per_ply,
  Gf, increments, residual factor, resin pocket) and a test asserts that
  it does — a mesh-locked number without its mesh is meaningless. The
  tolerance is 2 % rather than 1e-3: a load-stepping Newton solve to
  peak load is not bit-reproducible the way a closed-form knockdown is,
  and 2 % is still tight enough to have caught the drift that motivated
  this.

  Two properties are pinned beyond the values: that the calibrated mesh
  still reproduces the **measured amplitude ordering**, and that
  refinement still **changes the answer materially**. Both are claims
  VALIDATION.md makes; if either stops being true the docs are wrong,
  and now that fails loudly.

- Analysis — **`AnalysisResults.retention_degenerate`**, flagging
  criteria whose retention factor is an undefined ratio rather than a
  low one.

  `retention_factors[c] = max_FI_pristine / max_FI_wrinkled`. For an
  all-0° laminate under LaRC05 the pristine term is ~1e-10 — fibre
  kinking needs a nonzero initial misalignment and a *flat* UD coupon
  has none — so the ratio collapses to ~0 and reads as "no strength
  retained" when the truth is "this comparison does not apply here".
  Measured on the Li 2025 S-M-2 recipe: pristine 1.66e-10 against a
  wrinkled 0.682.

  The value still reports (nothing changes shape for existing
  consumers), but it is now flagged, warned about with the cause named,
  and carried into both export paths — a log warning does not reach
  someone reading the JSON.

### Changed
- Convergence — **`mesh_convergence_study` now refuses the
  `strength_retention` QoI when the retention is degenerate** instead of
  converging on the artefact. That case is worse there than anywhere
  else the value travels: the ~1e-10 is identical at every refinement,
  so the relative change between meshes is ~0 and the study reports a
  confident convergence on a meaningless number. The error names
  `max_fi` and `modulus_retention` as alternatives. Only raised when
  *every* criterion is degenerate; a partially degenerate result still
  yields the minimum over the sound ones.

### Fixed
- Docs — **the crack-band mesh-objectivity caveat in VALIDATION.md was
  stale, and its sign was wrong.** It reported refinement to nx = 36
  collapsing every case to 0.32–0.57 (errors −33 % to −62 %, MAE 46 %).
  Re-measured: 0.891 / 0.800 / 0.812, errors **+15 % to +42 %**, MAE
  25.2 %. The magnitudes are about half and the direction is reversed —
  the refined mesh is now *non-conservative*, not over-conservative.

  The conclusion (mesh-locked calibration; do not refine without
  recalibrating) is unchanged and better supported, because a finding
  not previously recorded also emerged: at nx = 36 the **amplitude
  ordering inverts** — the largest wrinkle predicts the highest retained
  strength — so the one property the crack band is credited with does
  not survive refinement.

- Docs — **VALIDATION.md's modulus table credited the package with a
  predictor it does not ship.** The "analytical MAE" column is
  `validation/validate_modulus.py`'s own `analytical_modulus_kd()`, not
  `AnalysisResults.analytical_modulus_knockdown`; the driver never calls
  the latter. The two differ by up to 12 percentage points per case, and
  the shipped one scores about twice as poorly — Dataset F mean absolute
  error **7.5 %** against the **3.8 %** the table reported. A user
  calling `WrinkleAnalysis` gets the 7.5 % predictor. Both numbers are
  now stated, attributed, and the driver's own docstring corrected.

### Changed
- Performance — **a Newton iteration was rebuilding an identical global
  stiffness matrix every time.** It is now assembled once per assembler
  and copied: a CZM run goes from 12 full assemblies to 1, and runs
  6-10 % faster end to end.

  The comment above the element-matrix cache already made the argument
  ("These depend only on geometry/material -- both fixed at construction
  -- so there is no point recomputing them per Newton iteration"). The
  same is true one level up: assembling those fixed matrices at the fixed
  DOF map gives a fixed global matrix. `_assemble_hex8_stiffness` was
  nevertheless doing a full COO build and `tocsc` on every call --
  measured at 44.8 ms against 0.8 ms for a copy on a 2,560-element mesh,
  so ~54x on that step alone.

  Honest about the end-to-end figure: **6-10 %** on CZM runs
  (min-of-5, 0.93 s -> 0.84 s at nx=14 and 1.87 s -> 1.76 s at nx=30),
  not the ~18 % the original audit note suggested. The assembly is a
  smaller share of a Newton solve than that note implied -- `spsolve`,
  the cohesive element work and stress recovery dominate. The
  redundancy itself is real and fully removed.

  Caching it is only safe because of two hazards, both handled and both
  tested rather than assumed:

  - **Callers mutate what they are given.** `assemble_tangent` adds the
    cohesive contribution into it, and
    `StaticSolver._apply_penalty_bcs` applies displacement BCs with
    `in_place=True`. So a fresh copy is returned on every call; handing
    out the cached object would let one solve's penalty terms leak into
    every later one.
  - **The element matrices are not fixed after construction.**
    `update_element` rebuilds one as the progressive-damage solver
    degrades materials, precisely so the next assembly sees the change.
    The cache is invalidated there, next to the existing `_F_thermal`
    invalidation and for the same reason.

  Verified bit-identical on five paths against references recorded from
  the previous code -- linear, CZM, progressive damage, thermal, and
  progressive + thermal -- covering both hazards. No ledger drift.
  `tests/test_assembly_cache.py` pins the build *count* as well as the
  values, since an equivalent-but-uncached regression would pass every
  value test.

- Performance — **two of the four FE solves per analysis were solving a
  problem the run had already solved.** They are now reused:
  **6.5 s -> 3.5 s** on a 2,560-element / 9,963-DOF run, 3.5x against
  the pre-optimisation baseline of 12.1 s.

  `_reaction_modulus` ran its own compression solve on the wrinkled mesh
  and again on the pristine one, to read a global reaction off each.
  When `delta_T == 0` and no `load_state` is set, those are the same
  problems the mechanical solve and its pristine baseline have already
  answered — measured, bit-identically: no differing stiffness entry,
  and `max |du| = 0.0`. The stiffness and field are handed over instead
  of being recomputed, and the solve count for such a run drops from
  four to two.

  The gate is exactly two conditions, in one named predicate
  (`_reaction_solve_duplicates_mechanical`) rather than scattered
  checks:

  - **`delta_T == 0`.** `_reaction_modulus` is deliberately thermal-free
    (issue #273 Stage 2) because it reports a *modulus*, and a cure
    residual would read as a spurious stiffness change. So a thermal
    run's mechanical solve carries a load vector the reaction solve must
    not have. Measured, that is a real difference: `max |du| = 1.1e-2`.
    The stiffness is identical even then — reusing *that* alone would
    still save an assembly, and is left as a follow-up.
  - **`load_state is None`.** Otherwise `_mechanical_bcs` returns the
    traction set of the load state (issue #275) rather than the uniaxial
    `compression_bcs` the reaction solve uses.

  The CZM path needs no condition: it returns from `run` before
  retention factors are computed, so its Newton displacement never
  reaches this code. A test pins that ordering, since the gate depends
  on it.

  `keep_stiffness=True` is set on the mechanical and pristine solves
  only when the reuse will actually happen, so a run that cannot reuse
  pays no extra memory for a retained `K`.

  Verified on six configurations — plain, thermal, load-state, both
  together, zero applied strain, and progressive damage — against
  references recorded from the previous code: **all eight pinned
  quantities per configuration bit-identical**, including every path
  that falls back. `scripts/validate.py` reports no ledger drift.
  `tests/test_reaction_solve_reuse.py` also pins the solve *count* (2
  when reusable, 4 when not), because a regression that always fell back
  would stay bit-identical while silently giving the speedup back.

- Performance — **the FE hot path does the same arithmetic with less
  work: ~1.9x faster analyses and ~30 % off the unit-test suite**, with
  every output bit-identical.

  Measured on a 2,560-element / 9,963-DOF run (nx=40, ny=8, 8-ply
  layup): **12.1 s -> 6.5 s**, stable across repeats. The `-m "not
  slow"` suite went 203.8 s -> 143.0 s. Five redundancies, none of
  which changed what is computed:

  - `Hex8Element.shape_functions` / `shape_derivatives` are pure
    functions of the natural coordinates, evaluated at the same 8 Gauss
    points for every element in the mesh — 20,480 calls with 8 distinct
    arguments, each running an 8-iteration Python loop. Now memoised.
  - `gauss_points_hex` was rebuilt in **every element constructor**
    (10,241 calls, four `meshgrid` allocations apiece) for a rule that
    depends on nothing but the quadrature order.
  - `stiffness_matrix` formed the Jacobian, then called `B_matrix`,
    which re-evaluated the shape derivatives, re-formed the same
    Jacobian and re-took its determinant. It now builds B from the
    Jacobian already in hand, through an assembler shared with
    `B_matrix` so there is still one definition of the Voigt row layout.
    The Gauss-point-aware `detJ` check (issue #45) is the one retained;
    the repeat could only ever have reached the same verdict with a
    worse message.
  - `rotated_stiffness` re-applied the **ply** rotation at every Gauss
    point, though the ply angle cannot vary within an element. Hoisted
    behind a per-element cache: eight times fewer 6x6 rotations on a
    2x2x2 rule.
  - `rotate_stiffness_3d` built `T_sigma` twice — once directly and once
    inside `strain_transformation_3d` — and `strain_transformation_3d`
    rebuilt both constant Reuter matrices from a Python list on each of
    its ~466,000 calls per analysis.

  **Not** changed: `np.linalg.inv(T_sigma)` is still an explicit inverse.
  Replacing it with the `T_epsilon^T` identity is algebraically right but
  not bit-identical (0 of 4,000 angles matched, relative differences to
  0.75), and this project pins a validation ledger to exact values.

  Verified by pinning 13 quantities — `analytical_knockdown`,
  `modulus_retention`, `modulus_retention_global`, `retention_factors`,
  and SHA-256 digests of the displacement, stress and strain fields in
  both frames — as bit-exact digests before and after: 13/13 identical
  on every run. `scripts/validate.py` reports no ledger drift.
  `tests/test_hot_path_equivalence.py` recomputes each result the slow
  way and demands `array_equal`, not `allclose`.

  Two of the caches hand the same array to every caller, so those arrays
  are returned read-only: a shared buffer written in place would corrupt
  every element built afterwards, silently. This is a behaviour change
  for anything that mutated a `gauss_points_hex` or `shape_functions`
  result in place — nothing in the package did.

### Added
- IO — **the schema-versioned results export now carries a
  `provenance` block** (schema 1.1 → 1.2).

  `wrinklefe.io.export.build_provenance` documents itself as shared "so
  the two paths can never disagree", but a third path had since been
  added — the structured exporter in `wrinklefe.io.results` — and it had
  no provenance at all. That left the *schema-versioned* document, the
  one `wrinklefe.io` points forward-looking consumers at, as the only
  export that could not support a reproducibility claim against the
  validation ledger. It now uses the same builder as the legacy
  exporter and the NCR summary.

  The block here omits `timestamp_utc`, which the legacy one keeps.
  That module guarantees byte-identical output for identical input (and
  tests it), and a wall-clock field breaks that for two writes of the
  same result. Nothing is lost: what lets a result be reproduced is the
  version set, and the write time is already recorded by the
  filesystem. `build_provenance` takes `include_timestamp` to make the
  choice explicit at the shared builder rather than by stripping the
  field at the call site.

### Fixed
- Docs — **`wrinklefe.io` and `wrinklefe.io.results` described the
  relationship between the two same-named `export_results_json`
  functions inaccurately.**

  The coexistence is deliberate and was documented, but the detail was
  wrong or missing in three ways. The prose referred to "the v1.0
  schema" when `SCHEMA_VERSION` had been `1.1` since #338. It did not
  say how far apart the two documents actually are — measured, on an FE
  run the legacy one emits 33 leaf paths and the structured one 138,
  sharing only `provenance` and the three `mesh` counts, and on an
  analytical-only run nothing outside `provenance`; no result,
  prediction or configuration value is reachable by the same path in
  both, partly through outright renames (`configuration` against
  `config`, `analytical_predictions` against `analytical`). And
  `results.py` carried two contradictory rules for when to bump
  `SCHEMA_VERSION` — the module docstring said "whenever the public
  shape changes", an inline comment said "only when non-additive" —
  which disagreed for exactly the additive case this release is. The
  rule is now stated once, as minor-for-additive and
  major-for-breaking.

  Tests now pin the overlap positively as well as negatively, so a
  future change on either side that shifts it fails rather than
  silently making the prose wrong.

### Added
- Core — **`wrinklefe.core.fit`: fit a `WrinkleProfile` to a measured
  trace** (issue #270).

  The wrinkle a user actually has to disposition is a measured one — a
  ply-boundary trace digitized off a polished-section micrograph, or a
  C-scan profile. Until now the amplitude and wavelength that drive
  every downstream number were read off an image by eye, which put an
  unquantified manual step in front of an otherwise traceable pipeline
  and left the choice of morphology to judgement.

  - `fit_profile(x, z, family)` — nonlinear least squares of one family,
    with starting guesses derived from the data (peak-to-peak amplitude,
    FFT dominant period, envelope span). `family="auto"` picks the best.
  - `rank_families(x, z)` — every family fitted and ranked, so "which
    morphology?" is answered by a number.
  - `FitResult` — the fitted profile, one-sigma parameter estimates, RMS
    residual, R², AIC/BIC, and `to_config_kwargs()` for a one-hop
    measured-trace-to-`AnalysisConfig` handoff.
  - `load_trace(path, scale=...)` — 2-column CSV with a pixel-to-mm
    factor.
  - `examples/16_fit_measured_trace.py` walks CSV → fit → knockdown.

  Two design choices deviate from the issue's literal wording, both
  because the literal version fails its own acceptance criterion:

  1. **Ranked by BIC, not by raw residual.** Three families carry four
     shape parameters and two carry three, and a four-parameter family
     can always match a three-parameter one at least as well. On data
     generated by `pure_sinusoidal` the residuals come out a tie
     (`triangular` 0.016670 against the true `pure` 0.016721 — a 0.3 %
     gap that is noise) and the raw ranking picks the wrong family. BIC
     charges for the extra parameters and recovers the generating family
     for all five. `criterion="rms"` gives the literal ordering.
  2. **Tilt is fitted jointly as a nuisance parameter, not subtracted
     beforehand.** A full-trace detrend removes the *mean*, pushing the
     far field negative where `A·exp(-dx²/w²) ≥ 0` cannot follow; on a
     Gaussian bump that costs RMS 0.0856 against 0.0043 for the joint
     fit. The two extra parameters cost every family equally, so the BIC
     ordering is unaffected. Seeding, unlike estimation, *is* taken from
     a detrended copy: under a 0.05 mm/mm tilt the raw seed puts the
     amplitude guess at twice the truth and the optimiser converges 55 %
     low.

  Scope guard, per the issue: this fits the *idealized families* to
  data. Meshing an arbitrary measured profile directly is out of scope —
  the fit residual is what tells a user when that is needed.

### Fixed
- Core — **`load_trace` read comma-separated files as a single column of
  `nan`, and a single-column file as a single row** (found while testing
  the above; both paths were new in the same change and never shipped).
  `numpy.genfromtxt(delimiter=None)` splits on whitespace only, so a CSV
  — the format the function advertises — parsed as one unusable column;
  the delimiter is now sniffed from the first data line. Separately,
  `np.atleast_2d` reshapes a one-column file into a one-*row* array,
  which passed the column check and then read `x` and `z` out of the
  same data; 1-D input is now disambiguated against the file's first
  line and rejected with the right message.
- Analysis — **a run-time `analytical_only=True` bypassed every FE-only
  guard, and three features had no guard at all** (found by audit).

  The FE-only checks lived as four separate `if self.analytical_only`
  blocks inside `AnalysisConfig._validate`. That left two gaps:

  1. `_validate` only ever sees `cfg.analytical_only`, so
     `WrinkleAnalysis(cfg).run(analytical_only=True)` on an FE-legal
     config ran straight through and dropped the feature. This is the
     *common* route, because `parametric_sweep` and
     `probabilistic_analysis` both default to the analytical path — a
     `load_state` config swept that way returned `load_state_factor =
     None` for every point with no indication why.
  2. `enable_czm`, `enable_progressive_damage` and `enable_resin_pocket`
     were accepted at construction with `analytical_only=True` and ran
     silently, producing an analytical knockdown with the requested
     physics switched off. `progressive_knockdown` defaults to `1.0`, so
     such a run reported "no knockdown" rather than "did not run".

  Both entry points now consult one table, `_FE_ONLY_FEATURES`, covering
  six features (`transverse_mode`, `load_state`, `enable_czm`,
  `enable_progressive_damage`, `enable_surface_resin_pockets`,
  `enable_vf_gradient`). `enable_resin_pocket` is **deliberately
  excluded**: it is equally FE-only, but its documented contract — the
  field comment at its definition states "No effect on the analytical
  path or when `analytical_only=True`" — is that it is a silent no-op
  there, pinned by `test_analytical_only_skips_pocket`. Guarding it would
  change documented behaviour rather than fix a defect. The resulting
  inconsistency (three per-element material features refuse, one
  documents a no-op) is recorded in
  `test_crest_pocket_is_a_documented_no_op_not_an_oversight` rather than
  resolved unilaterally. The error names
  **every** offending field, says why each needs the FE path, and
  distinguishes which entry point selected the analytical path. The test
  parametrisation is driven from the same table, so a feature added
  without a guard cannot slip through.

### Changed
- Analysis — **`AnalysisConfig(analytical_only=True, ...)` now raises for
  `enable_czm` and `enable_progressive_damage`**, which it previously
  accepted. Likewise
  `run(analytical_only=True)` now raises for any FE-only feature rather
  than running. Configs that relied on the silent drop will need
  `analytical_only=False`, or the feature turned off — which is the point:
  the previous behaviour returned a number computed without it.


### Fixed
- Solver — **`FieldResults.equivalent_resultants()` violated force
  equilibrium by up to 47 %** (found by audit). It ran a trapezoid over
  element *centroids*, so it integrated across `h - t` instead of `h` and
  omitted the outer half-element at each surface entirely; a trapezoid
  additionally smooths across the stress jump at every ply boundary. For
  `[0, 90, 90, 0]` the exact sum `s1+s2+s3+s4` degenerated to
  `s1/2+s2+s3+s4/2` — dropping half of each stiff surface ply. Recovering
  an applied `Nx = -100` gave `-52.5` at `nz_per_ply=1`, `-76.2` at 2 and
  `-92.4` at 4, converging only as O(1/nz). It is now a **midpoint rule
  over each element's own through-thickness extent**, which is exact for
  the piecewise-constant field the recovery produces: `-100` to solver
  tolerance at every mesh density. Tied nearest-columns (when the domain
  centre falls on a node or edge) are collapsed by z level, which the
  centroid form had masked.
- Solver — **`FieldResults.interlaminar_stresses()` under-reported by
  26x** (found by audit). It averaged over *all* Gauss points of *all*
  elements in the two adjoining plies — a domain average of a field whose
  mean is ~0 by equilibrium. On a flat laminate it returned exactly
  `0.0000 MPa` where the free-edge peak is ~25 MPa; on a wrinkled one,
  `0.92` against a peak of `24.5`. It now collects the Gauss points on the
  **interface side** of the two adjoining element layers and reduces each
  component to the signed value of largest magnitude. Since delamination
  is driven by the peak, and a wrinkled mesh never has a uniform
  interlaminar field, the reduction is an extremum rather than a mean —
  **a change of meaning, not just of accuracy.** Each component is reduced
  independently.

  Both methods are public and documented (as the CLT bridge and the
  delamination driver respectively) and **both had zero tests**. A
  mutation audit confirmed the cost: swapping the Voigt slots feeding
  `tau_13`/`tau_23`, and dropping the lever arm from the moment integrand,
  each left all 2167 tests green. `tests/test_solver/test_field_reporting.py`
  now covers both against independent facts — a membrane resultant must
  come back out of the through-thickness integral at any mesh density, and
  the reported interlaminar value must be one the field actually takes and
  of peak rather than plane-average magnitude. All four mutations are now
  caught.

### Numerical results
- `equivalent_resultants()` and `interlaminar_stresses()` return different
  (correct) numbers. Neither is consumed anywhere in the package, so no
  knockdown, retention, failure index or export value changes, and
  `python scripts/validate.py` shows zero ledger drift. Callers reading
  either method directly should expect the values above.


### Added
- Analysis — **general load states are reachable from `AnalysisConfig`**
  (issue #275). `AnalysisConfig.load_state` takes a `LoadState` and
  applies its membrane resultants directly, so **biaxial (`Ny`) and
  in-plane shear (`Nxy`)** states are expressible for the first time.
  The uniaxial-only surface understated exactly the cases where the FE
  path earns its cost: the transverse and shear components a combined
  state produces are what drive the matrix failure modes. Measured on a
  wrinkled `[0/45/-45/90]s` coupon, adding `Nxy = 250` to `Nx = -800`
  raises the mean ply shear stress by ~50 %, and `Ny = -400` raises the
  mean transverse compression by ~50 % — neither reachable before.

  **Strength under a combined state** is reported as a *proportional load
  factor*: `AnalysisResults.load_state_factor` is the scalar the whole
  state is multiplied by to reach first failure, with
  `load_state_factor_pristine` for the flat baseline and
  `load_state_factor_knockdown` for the ratio. Scaling the whole state is
  what "how much of this load can it take" means when the load is not a
  single number, and it reduces to the usual definition for a uniaxial
  state. Because the solve is linear the search scales the *stored*
  stress field rather than re-solving — verified by the property that
  halving the load exactly doubles the factor (0.4947 → 0.9894), and that
  the knockdown is invariant to load magnitude (0.9728 either way).

  `load_state=None` (the default) leaves the `applied_strain` path
  **bit-identical**; the load factors are computed and exported only when
  a load state is set, so `validate.py` shows zero ledger drift.

  **Scope, and what is refused rather than silently dropped.** Membrane
  components only: `Mx`/`My`/`Mxy` are rejected because the BC mapping
  applies curvature as a prescribed displacement on the same faces a
  membrane state loads with traction, so the two cannot be superposed;
  `Qx`/`Qy` have no mapping at all. A load state is also refused with
  `analytical_only=True` (the closed-form knockdown is uniaxial), with
  `enable_czm` and with `enable_progressive_damage` (both build their own
  uniaxial boundary conditions). `load_state.delta_T` must be zero —
  temperature is owned by `AnalysisConfig.delta_T`, because two places to
  set one quantity is how a sign error gets in. Every message names the
  offending component.

  Note the result-field naming: `load_factor` was already taken in this
  package for the **CLT first-ply-failure** factor (`1 / FI`), a
  different quantity on a different path that still owns the plain
  `load_factor` export key. The new fields are named for what they scale.

### Fixed
- Solver — **the CLT `LoadState` → 3-D boundary-condition mapping produced
  the wrong strain state for anything involving in-plane shear** (found
  while scoping issue #275, whose premise was that this conversion was
  already sound).

  `BoundaryHandler.load_state_to_bcs` built its BCs one resultant at a
  time, and each block loaded only the "far" face while clamping or
  symmetry-fixing the opposite one. That turns a *uniform* membrane state
  into a cantilever reaction. Two consequences, measured against the
  closed-form CLT solution on a flat `[0/45/-45/90]s` laminate:
  - **Pure `Nxy` came out 37 % high** (γ_xy 1.117e-2 vs CLT 8.130e-3),
    because shear was applied on the x-faces only. Uniform shear needs the
    *complementary* pair — traction on the y-faces as well.
  - **`Nx + Nxy` came out with the wrong sign** on the shear strain
    (−1.401e-3 vs CLT +8.130e-3), because the `Nx` block adds a
    `symmetry_y` plane on `y_min` that restrains precisely the deformation
    the shear traction is trying to produce.

  Membrane states are now applied as **self-equilibrated tractions on all
  four in-plane faces**, with rigid-body motion removed at three points
  rather than by fixing a face. Every membrane combination now reproduces
  `Laminate.midplane_strains`: uniaxial 0.4 %, biaxial 0.3 %, pure shear
  **0.4 %**, compression+shear **0.2 %**, full state 0.7 %.

  Uniaxial `Nx` and biaxial `Nx + Ny` were **already correct** and are
  unchanged — a face fix is a legitimate symmetry plane for those states.
  Nothing in the analysis pipeline reaches this mapping (it uses
  `compression_bcs`), so no knockdown, retention or validation-ledger
  number moves; `python scripts/validate.py` shows zero drift.
- Solver — **`StaticSolver._load_state_to_bcs` was a second, divergent
  implementation of the same mapping** (the "two parallel converters" of
  issue #96). It clamped the entire `x_min` face in all three DOFs,
  over-restraining the Poisson contraction, and read only `Nx` and `Nxy` —
  so `solve_load_state` on a state carrying `Ny`, `Mx` or `My` silently
  solved as though those components were zero. It now delegates to the
  single definition.
- Solver — **combining membrane (`Nx`/`Ny`/`Nxy`) and curvature
  (`Mx`/`My`) resultants is now refused** instead of silently superposed.
  The curvature terms prescribe displacement on the same faces the membrane
  terms load with traction, so the combined BC set described neither load.
  The error names both groups and suggests separate runs.
- Solver — **FE local-frame stress and strain were transformed with the
  wrong matrix and in the wrong order** (found by audit).
  `StaticSolver.recover_element_results` built one transform,
  `T_total = T_wrinkle @ T_ply` from `stress_transformation_3d`, and applied
  it to *both* the stress and the engineering-strain vector. Two distinct
  errors:
  1. **Wrong matrix for strain.** Engineering strain rotates with
     `T_eps = R T_sigma R^-1` (`R = diag(1,1,1,2,2,2)`), not `T_sigma`.
     Reusing the stress matrix mis-scaled every shear component of
     `strain_local` by a factor of two, and mixed that error into the
     normal components wherever the rotation couples normal to shear.
  2. **Wrong composition order.** The element stiffness is built as
     `C_bar = R_y(R_z(C)) = T_s(phi)⁻¹ T_s(th)⁻¹ C T_e(th) T_e(phi)`, so
     `sigma_g = C_bar eps_g` implies
     `sigma_local = T_ply @ T_wrinkle @ sigma_global` — the **ply**
     transform on the left, because the wrinkle rotation is the outer one
     and is therefore the first undone. The code had the two factors
     reversed, so `stress_local` was not the material-frame stress of the
     `stress_global` it had just computed.

  The order error vanishes identically when either angle is zero
  (`T(0) = I`), so **0 deg plies and pristine elements were always exact**
  — which is why the UD validation ledger never drifted and still shows
  zero drift after the fix. It bites on off-axis plies of a wrinkled
  laminate: measured on a `[0/45/-45/90]s` IM7/8552 coupon at A = 0.3 mm,
  `sigma_local` was off by up to **43.9 MPa (8.0 %) on the 90 deg plies**
  and ~1 % on the ±45 deg plies, against a transverse strength of order
  80 MPa. Because the failure criteria read `stress_local`, this reached
  the matrix-mode failure indices.

  Guarded going forward by an invariant that does not restate the transform
  algebra: in the material frame the *unrotated* stiffness must hold,
  `sigma_local == C_material @ eps_local`. That residual was 7.1e-3 of peak
  stress before the fix and is 6.9e-16 after. A second test records the
  physical reason the order is not arbitrary — for a 90 deg ply the wrinkle
  rotation is about that ply's own fibre axis, so material-frame `sigma_11`
  must be independent of the wrinkle angle, which only the correct order
  satisfies.

### Added
- Analysis — **the FE path now assembles the thermal initial-strain load
  vector** (issue #273, Stage 2 — *Fixes #273*). Stage 1 made
  `AnalysisConfig.delta_T` reachable on the CLT path and deliberately
  **rejected** it on the FE path, because the element formulation had no
  place to put it. It does now:
  `Hex8Element.thermal_force_vector()` integrates `∫ Bᵀ C̄ ε_th dV`,
  `GlobalAssembler.assemble_thermal_force()` scatters it into the global
  right-hand side, and stress recovery subtracts the thermal strain so
  `σ = C̄ (B u − ε_th)`. The CTE vector `[α₁, α₂, α₃, 0, 0, 0]` is rotated
  into global axes with the **inverse strain** transformation, applied in
  the same ply-z then wrinkle-y sequence the stiffness uses — because the
  wrinkle rotates the fibre frame, the CTE mismatch concentrates in
  exactly the elements where the failure criteria are evaluated, which is
  the reason to carry the term into the FE path rather than leaving it at
  laminate level. `Hex8IElement` partitions the load into `(f_u, f_a)` and
  condenses it consistently with its stiffness, and its recovered
  incompatible modes pick up `+K_aa⁻¹ f_a^th`. Internal-force assembly
  subtracts the thermal load (the element internal force is
  `K_e u_e − f^th_e`), so the CZM and progressive-damage Newton residuals
  are correct by construction. The Stage 1 refusals — config validation,
  the `run(analytical_only=False)` mirror guard, the Streamlit run
  handler, and the CLI's exit-2 — are all gone; `--delta-T` no longer
  requires `--analytical-only`. New `examples/15_cure_residual_stress.py`.
  **Verified**, not assumed: a flat `[0/90]s` IM7/8552 laminate solved
  with a statically determinate restraint reproduces the closed-form CLT
  ply stresses to **0.3 %** (issue #273 acceptance criterion 3), and free
  thermal expansion of a single element develops zero stress under
  combined ply and wrinkle rotation — the check that catches a
  stress-instead-of-strain CTE rotation, a mismatched stiffness inside the
  load integral, or a stress recovery that forgets `ε_th`.
- Docs — **the validation figures are now linked from the validation
  ledger** (issue #278). `docs/internal/VALIDATION.md` gains an
  *Interlaminar (CZM) validation evidence — Phase 7* section embedding all
  seven NASA-TM benchmark comparisons (DCB, ENF, 4PB, MMB 25/50/75, mixity
  synthesis) beside the test that regenerates each one, plus the two legacy
  knockdown snapshots marked explicitly as archival (no script in the tree
  regenerates them). Previously the directory was the repository's largest
  content while no document referenced any of it.

### Numerical results
- FE `stress_local` / `strain_local` — and therefore every failure index,
  failure mode and retention factor derived from them — change for
  laminates with **off-axis plies and a non-zero wrinkle angle**, per the
  transform fix above. UD `[0]_n` results and all pristine elements are
  **bit-identical**, and `python scripts/validate.py` shows zero ledger
  drift. On a `[0/45/-45/90]s` coupon at A = 0.3 mm the LaRC05 maximum
  failure index moves 0.8506 -> 0.8459 (-0.55 %) and the retention factor
  0.84075 -> 0.84089: small at the maximum, because that maximum sits in
  the fibre-dominated 0 deg plies which were never affected, but up to
  8 % per element in the 90 deg plies where matrix modes are assessed.
- FE stresses, failure indices and retention factors change when
  `delta_T != 0` — previously such a run was refused outright, so nothing
  that ran before produces a different number now (`delta_T == 0` is
  bit-identical, pinned by a test). Measured on a wrinkled `[0/90]s`
  IM7/8552 coupon, a ΔT = −155 cool-down adds **+35.3 MPa** of matrix
  (σ₂) tension, and adds the *same* amount under tension and compression
  — a load-independent residual, as it should be. The effect on failure is
  therefore **signed**: the LaRC05 maximum index goes 0.497 → 0.754 in
  tension (residual adds to the mechanical matrix tension) and
  0.348 → 0.214 in compression (residual relieves it). Cure residual
  stress is not a blanket penalty, and a model that reported one would be
  wrong for the compression cases this package mostly analyses.
- Two deliberate asymmetries in what carries the temperature: the pristine
  **retention baseline** is solved at the same `delta_T`, so retention
  factors compare like with like; the **measured global modulus** is
  solved at `delta_T = 0`, because a residual load adds a
  strain-*independent* offset to the reaction force and reporting that as
  a stiffness change would be a wrong number. (The legacy local-σ₁₁
  modulus proxy is derived from the single thermally-loaded field, so it
  inherits the thermal state on both sides of its ratio.)

### Changed
- Tests — **generated validation figures no longer land in a git-tracked
  path** (issue #278). The seven Phase-7 tests resolve their output through
  `tests/integration/_figure_output.validation_figure_path()`, which
  defaults to the git-ignored `figures/_generated/` and honours
  `WRINKLEFE_FIGURE_DIR`; refreshing the committed evidence is now the
  explicit `WRINKLEFE_FIGURE_DIR=figures pytest tests/integration -m
  integration`. Running the suite no longer dirties the working tree.

### Removed
- `figures/fig_page4.png` and `figures/fig_page5.png` (issue #278) — 16.2 MB
  of the directory's 18 MB, referenced by nothing. They were not PNGs: no
  PNG signature, exactly 8,400,000 bytes each (2000x1400 raw RGB), so they
  could not have rendered in GitHub, Markdown or Sphinx even if linked. The
  directory drops from 18 MB to 1.5 MB; the blobs remain in git history.

### Added
- Analysis — **thermal / cure-residual loading is reachable from
  `AnalysisConfig`** (issue #273, Stage 1 — the FE initial-strain term is
  Stage 2). The CLT machinery (`LoadState.delta_T`,
  `Laminate.thermal_resultants`, the thermal branch of
  `midplane_strains`) had been implemented and tested for a long time but
  dead-ended one layer below the pipeline, which built a hardcoded
  `LoadState(Nx=applied_strain * 1000.0)`. There is now an
  `AnalysisConfig.delta_T` (default `0.0`), a CLI `analyze --delta-T`
  flag, and an expert-mode *Temperature change from cure ΔT [°C]* input
  in the Streamlit app, so a user can finally ask "what does my knockdown
  look like including cure-induced residual stress?".
  **Sign convention, stated in the field docstring, the CLI help, the app
  tooltip, the run summary, the README and the units page:** `delta_T` is
  the temperature change *from the stress-free (cure) state*
  (`T_service − T_stress_free`), so a **cure cool-down is negative** — a
  177 °C cure taken to 22 °C service is `delta_T = -155`.
  **Scope boundary (lifted later in this same unreleased cycle by Stage
  2, above).** Stage 1 covered the analytical/CLT path only: with no FE
  thermal initial-strain load vector, a non-zero `delta_T` with
  `analytical_only=False` was **rejected at construction and again at
  `run()` time** rather than silently dropped — an FE result that quietly
  omits a load this large is a wrong number, not a missing feature. On
  the analytical path a CLT first-ply-failure report is now produced when
  `delta_T != 0` (the closed-form knockdown carries no temperature term,
  so without it the feature would have no output at all); `delta_T == 0`
  leaves that path exactly as it was, `failure_report is None` included.
  Moisture (`delta_C`, `beta1/2/3`) is deliberately **deferred**: nothing
  in the CLT solve consumes `delta_C`, so exposing it would create the
  silent no-op this change removes.
- CI — **Python 3.13 is now a required test cell, and 3.14 runs as a
  contained experiment** (issue #279 — Fixes #279). The matrix stopped
  at 3.12, so a package whose users increasingly run a 2026 distro
  default had zero signal on the two newest interpreters. 3.13 joins the
  required matrix on both Ubuntu and macOS and gains its trove
  classifier; the release workflow's wheel smoke test picks it up too, so
  a published wheel is exercised on every version the classifiers claim.
  3.14 runs in a separate non-blocking `test-experimental` job — Ubuntu
  only, `continue-on-error`, installed without the `vtk` extra, because
  VTK wheels are the expected gap on a just-released CPython and pyvista
  is lazily imported behind `pytest.importorskip`. It deliberately gets
  **no** trove classifier while its cell is allowed to fail; the matrix
  cell and the classifier get promoted together once VTK ships wheels.
  `requires-python` is unchanged: 3.10 stays the floor.
- Docs — a **Python support policy** in `CONTRIBUTING.md` (issue #279):
  every CPython in bugfix/security status is a required matrix cell and a
  classifier, the newest release may run as a non-blocking experiment
  until the scientific stack's wheels stabilise, no version gets a
  classifier while its cell can fail, and the whole thing is reviewed
  each October.
- Release automation — **tagging is now the whole release procedure**
  (issue #264 — Fixes #264). Pushing a `vX.Y.Z` tag runs
  `.github/workflows/release.yml`: build → version-check and wheel-test →
  publish → GitHub Release.
  - The **version check compares the tag against the built wheel's
    metadata**, not against a grep of `pyproject.toml` — it installs
    `dist/*.whl` into a throwaway venv and reads the version back through
    `importlib.metadata`. That proves what the artifact about to be
    uploaded declares, closing the issue #21 class of skew (a published
    artifact disagreeing with the repository) permanently.
  - The **smoke test exercises the installed wheel**, not the source
    tree, on Python 3.10/3.11/3.12: the checkout supplies only the tests,
    the package comes from a clean-venv wheel install, and a step asserts
    `wrinklefe.__file__` resolves inside site-packages before the tests
    run.
  - **PyPI publishing uses trusted publishing** (OIDC, `id-token: write`,
    a `pypi` environment) — there is no API token in repository secrets.
    The one-time trusted-publisher registration and the Zenodo archiving
    toggle are maintainer actions on those sites; their exact fields are
    documented under "Release procedure" in `CONTRIBUTING.md`.
- CI — a **`build` job on every pull request** running `python -m build`
  and `twine check dist/*` (issue #264), so packaging breakage (a bad
  classifier, a dropped `py.typed`, a MANIFEST.in typo) fails a PR instead
  of surfacing by hand at upload time.
- CI — a **`citation` job validating `CITATION.cff`** against the CFF
  1.2.0 schema with `cffconvert --validate` (issue #284). A malformed
  citation file fails silently today: GitHub's "Cite this repository"
  button just stops offering BibTeX.
- Tests — `tests/test_version.py` now also locks **`CITATION.cff`'s
  `version:` to `pyproject.toml`** (issue #284), so a version bump that
  forgets the citation file fails CI rather than advertising a version
  that was never released.
- Docs — a **"Release procedure" section in `CONTRIBUTING.md`** (issues
  #264, #284): the bump/changelog/tag sequence, the one-time PyPI
  trusted-publisher fields and Zenodo toggle, where a minted DOI gets
  inserted, and how to rehearse an upload against TestPyPI.
- Docs — **interpretation guidance, a units/conventions reference and a
  worked tutorial** (issue #378 — Fixes #378). Three new pages, wired into
  the Sphinx toctree after *Getting started*:
  - **Interpreting results** (`docs/interpreting_results.md`) — what each
    headline number is and, just as importantly, is not:
    `analytical_knockdown` (and why `analytical_onset_knockdown` is the
    tension first-load-drop), the three stiffness numbers
    (`analytical_modulus_knockdown`, the local-σ₁₁ `modulus_retention`, and
    the coupon-level `modulus_retention_global` that should be preferred),
    the FE first-ply-failure `retention_factors` and why they are degenerate
    for pristine UD compression, `progressive_knockdown` as the ultimate,
    the CZM outputs with `czm_converged` as the precondition for quoting any
    of them, and the safe-side, forward-verified semantics of the goal-seek
    acceptance limit (issue #280). Closes with the severity bands
    **transcribed from `_SEVERITY_BANDS` in `wrinklefe.io.export`**, which
    remains authoritative, carrying the export's existing non-binding MRB
    language verbatim rather than any new wording.
  - **Units & conventions** (`docs/units_conventions.md`) — one sourced
    table (mm / MPa; toughness in N/mm, numerically kJ/m²; strain and `Vf`
    as fractions; angles in degrees but misalignment stored on
    `AnalysisResults` in radians), the x/y/z and material-frame coordinate
    conventions, the sign conventions (compression-negative
    `applied_strain`, unsigned strength allowables, `delta_T` from the
    stress-free state), and the one place percent and fraction differ — the
    Streamlit app's *Applied strain magnitude [%]* input.
  - **Tutorial** (`docs/tutorial.md`) — a worked walkthrough of the real
    workflow: measure *A*, *λ*, *w* off a micrograph → configure (CLI, app
    and Python side by side, with `--save-config`) → `wrinklefe analyze` →
    read the numbers → `wrinklefe critical` for the acceptance limit →
    `build_analysis_summary` / `export_summary` for the NCR attachment.
    Every command was run and every output block is real. This is the
    issue's "notebook **or equivalent worked walkthrough**": a Markdown page
    that `sphinx-build -W` builds and CI therefore keeps honest, rather than
    a `.ipynb` with no execution infrastructure behind it.
- Examples — **the four headline capabilities that had none** (issue #378 —
  Fixes #378): `11_penetration_gate.py` (~1 s) holds `theta_max` fixed while
  varying the laminate thickness so the angle-only model is flat by
  construction and every difference is the gate, then sweeps the position
  factor and runs one coupon gated vs ungated; `12_progressive_damage.py`
  (~13 s) prints the load-increment table with its peak and post-peak load
  drop and contrasts the ultimate-strength knockdown against the degenerate
  UD first-ply-failure retention; `13_crest_resin_pocket.py` (~20 s)
  compares the crest lens off / graded / binary and sweeps its height; and
  `14_stochastic_knockdown.py` (~14 s) propagates two measurement
  distributions to percentile knockdowns with a fixed seed, an LHS-vs-Monte
  Carlo check and a rank-correlation sensitivity screen. All four run on the
  minimal install the examples CI job uses (`pip install -e .`, no extras);
  `examples/README.md` gains their rows and every existing row was
  re-verified against the directory.
- App — **live progress for FE/CZM runs** (issue #377 — Fixes #377). The
  *Run analysis* status box now carries a real progress bar driven by the
  engine's existing `WrinkleAnalysis.run(progress_callback=...)` hook, so a
  long solve reports the phase it is in rather than sitting at a frozen
  10 %: *Building laminate* (0 %) → *Computing analytical predictions*
  (5 %) → *Assembling FE mesh* (10 %) → *Solving FE system* (25 %) →
  *Evaluating failure criteria* (75 %) → *Computing retention factors*
  (90 %) → *Analysis complete* (100 %), with the percentage in the bar text
  and the current phase echoed in the status label. Users on a 30–90 s
  Streamlit Cloud CZM run can now tell a slow solve from a hung one. The
  callback is defensive by construction — fractions are clamped and any
  widget error is swallowed and logged at debug — so a cosmetic update can
  never abort a solve that is already minutes in. **Coarse during CZM and
  progressive-damage solves:** `AnalysisResults`' CZM / progressive
  sub-paths do not emit progress of their own, so those runs hold at
  *Solving FE system* (25 %) for the whole Newton-Raphson / load-increment
  loop before completing; finer emits inside those loops would be an engine
  change and are left as a follow-up.
- Physics — **compaction-driven ply-thickness / local fibre-volume-fraction
  gradient** (issue #379, Part B — Fixes #379, completing the issue; builds
  on the Part A micromechanics). New `wrinklefe.core.compaction` derives a
  per-element local `Vf` from the deformed mesh with the kinematic rule
  `Vf_local = vf_nominal · h0/h` — fibre content conserved per element while
  the thickness change absorbs or expels resin — so a wrinkle constrained by
  rigid tooling thins and thickens its plies instead of being modelled at a
  constant ply thickness. Stretched trough elements turn resin-rich (low
  `Vf`, softer); compacted crest elements turn resin-starved (high `Vf`,
  stiffer), which is the treatment #371 left as a follow-up. Local materials
  are **ratio-anchored** on the measured preset,
  `P_local = P_preset · P_micro(Vf_local) / P_micro(vf_nominal)`, applied to
  the stiffnesses and CTEs, so the micromechanics model contributes only its
  `Vf` sensitivity and none of its 12–33 % absolute error; at
  `Vf_local == vf_nominal` every ratio is exactly 1.0 and the preset object
  itself is used. **Poisson ratios and all strengths stay at the preset
  values** — no mixing rule maps `Vf` to an allowable, and inventing one
  would be quietly wrong (local failure indices still move, because the
  local stiffness redistributes stress). `Vf` is quantized onto an
  `n_bins`-value grid anchored on the nominal value, so a mesh shares a few
  dozen material objects rather than one per element. Enabled with
  `AnalysisConfig(enable_vf_gradient=True)` (plus `vf_nominal`, `vf_fiber`,
  `vf_matrix`, `vf_max`) or `wrinklefe analyze --vf-gradient`; **opt-in and
  off by default**, FE-only, and restricted in v1 to
  `morphology="tool_flat"`, whose flat outer envelope is what keeps the
  per-column thickness — and hence the resin mass — conserved
  (`surface_pocket_side="both"` is the two-caul-plate case). Elements
  compacted past `vf_max` (default 0.75) saturate with a single counted
  warning: the rule carries no lateral resin flow along the ply. See
  `examples/10_vf_gradient_compaction.py`.
- Core — **constituent-based micromechanics: fibre + matrix + fibre volume
  fraction to a ply** (issue #379, Part A — the Vf-to-properties capability
  #379 names as its own blocker; the compaction kinematics that consume it
  are a separate change). New `wrinklefe.core.micromechanics` supplies
  `FiberProperties` (transversely isotropic) and `MatrixProperties`
  (isotropic, with `from_material` so an existing neat-resin card such as
  `EPOXY_S6C10` can be reused rather than duplicated), the mixing rules —
  Voigt rule of mixtures for `E1`/`nu12`/`nu23`, Halpin–Tsai for `E2`
  (ξ = 2) and `G12` (ξ = 1), transverse isotropy for `G23`, Schapery for
  the thermal expansion coefficients — and cited constituent presets:
  `FIBER_PRESETS` for the nine fibres behind the library systems (AS4,
  T300, T700S, IM7, IM10, IM6G, T800S, S-2 glass, Kevlar 49) and
  `MATRIX_PRESETS` for the two resins with published neat-resin data
  (3501-6, 8552). `OrthotropicMaterial.from_constituents(fiber, matrix,
  Vf)` builds the ply and validates it like any other card. **Strengths are
  not predicted** — no mixing rule here maps Vf to an allowable, so
  strengths, toughnesses and cohesive tractions are carried over unchanged
  from `strengths_from=` (or left at the defaults) and do not track Vf.
  Accuracy is stated from measurement, not aspiration: rebuilt at the Vf
  each preset documents in its own comment, the model lands within 12 % on
  `E1`, 26 % on `nu12`, 33 % on `E2`, 32 % on `G12` — except Kevlar-49 /
  epoxy `G12`, over-predicted by 84 % and recorded as an `xfail` rather
  than tuned away — and `nu23` is under-predicted throughout.
  `tests/test_micromechanics.py` pins every deviation. **No behaviour
  change:** nothing in the analysis pipeline consumes the module yet, no
  existing preset value moved, and the validation ledger is unaffected.
- App — **"Find acceptable limit" mode and the acceptance limit on the NCR
  attachment** (issue #280, app slice — *Fixes #280*, completing the issue).
  The Streamlit sidebar gains a **Find acceptable limit** button directly
  under *Run analysis* (it searches the same inputs) plus an
  *Acceptable-limit settings* expander: the searched parameter (amplitude
  or wavelength), the target as either a knockdown factor or an absolute
  MPa allowable, and — in Expert mode — the bracket, scan-point count and
  root tolerance. The cost is stated before the click: the search runs on
  the analytical path (~25 evaluations, well under a second) unless the
  config enables an FE-only feature, in which case the expander warns that
  it will spend ~25 FE solves. A converged search renders the limit, the
  objective achieved at it and the evaluation count, and says plainly that
  the reported value is the **conservative** one — backed off from the raw
  `brentq` root and verified by an extra forward run — with the raw root
  quoted only for transparency. A refusal renders the engine's own message
  **verbatim** (`no_crossing` as a warning, since it can simply mean
  nothing in range fails the criterion; `non_monotonic` / `flat` /
  `target_unreachable` as errors), and the scanned curve and evaluation
  ledger are shown either way because the curve is the diagnosis. **Apply
  this limit to the sidebar** seeds the geometry widget through the #375
  pending-seed mechanism, and the stored search is flagged stale by the
  same payload hash-compare the run results use (#374).
  `io.export.build_analysis_summary` gains an optional `critical_limit=`
  mapping (additive; existing callers unaffected) that adds a
  `critical_limit` block to the summary and an *Acceptance limit
  (goal-seek)* sub-block to the Markdown and PDF attachments, carrying the
  same non-binding MRB language as the rest of the summary. The app
  attaches it **only** when the stored search converged *and* its config
  payload equals the payload the displayed results were computed from — an
  acceptance limit derived for different inputs must never ride along on an
  NCR — and captions the omission when it does not.
- Analysis — **inverse goal-seek: maximum acceptable wrinkle amplitude**
  (issue #280). New `wrinklefe.goalseek.find_critical_value(base_config, *,
  parameter='amplitude', target_knockdown=…, …)` scans the resolved search
  range, brackets the single sign change of `objective(parameter) - target`,
  root-finds with `scipy.optimize.brentq`, and then **backs the answer off
  to the safe side** so the returned value satisfies the criterion under a
  real forward evaluation rather than merely to within the root tolerance.
  Returns a `CriticalValueResult` with the critical value, the achieved
  knockdown and strength, a ready-to-run `critical_config`, the full scan
  curve and the evaluation ledger (`GoalSeekEvaluation` rows, with
  `summary()` / `plot()`). The upper bound is derived from the laminate
  thickness for amplitude and clamped by the tool_flat validation bound and
  by `mesh_shear_diagnostics`' `amplitude_safe` on the FE path; search
  direction and monotonicity are *measured* from a log-spaced scan, never
  assumed; and the search refuses — with an actionable,
  measurement-quoting message, never a scipy traceback — when the target is
  never crossed (`no_crossing`), never met (`target_unreachable`), reached
  by more than one root (`non_monotonic`, e.g. graded morphology vs
  wavelength, whose measured curve is U-shaped with an interior minimum
  near λ ≈ 3 mm), or unresolvable because the parameter is inert for the
  configuration (`flat`). FE-only config features (CZM, resin pockets,
  progressive damage, non-uniform transverse mode) force or refuse the FE
  path rather than silently no-opping, and integer mesh/ply-count fields
  are refused by name. Targets may be a knockdown factor or an absolute
  strength in MPa. New `wrinklefe critical` subcommand
  (`--parameter`/`--target-knockdown`/`--target-strength`/`--objective`/
  `--bracket`/`--max-value`/`--scan-points`/`--rtol`/`--analytical-only`/
  `--config`/`--save-config`/`--save-plot`/`--output-json`/`--output-csv`
  plus the `converge`-style geometry flags), defaulting to the analytical
  path (~25 evaluations, well under a second); exit 2 for bad input, 1 when
  no acceptable limit exists in range. New `examples/09_acceptance_limit.py`.
  The forward model is untouched (validation-ledger zero drift).
- Solver — **iterative-solver controls reachable from `AnalysisConfig`**
  (issue #265). The CG/ILU knobs that were hardcoded in
  `StaticSolver._solve_iterative` are now config fields, plumbed through
  `StaticSolver` and reachable via `--config`: `iterative_rtol` (default
  `1e-10`), `iterative_maxiter` (`10000`), `ilu_drop_tol` (`1e-4`),
  `ilu_fill_factor` (`None` → SciPy default), and `preconditioner` ∈
  {`ilu`, `jacobi`, `none`} (`ilu`) so users can pick the low-memory
  diagonal preconditioner (or none) on huge meshes. Defaults reproduce
  the previous hardcoded values bit-for-bit, so an existing iterative
  solve is unchanged (validation-ledger zero drift). Round-trip through
  `to_dict`/`from_dict`.
- Solver — **Newton/CZM convergence-failure diagnostics + actionable hint**
  (issue #262). A failed nonlinear solve used to return a bare
  `converged: False`. `NewtonRaphsonSolver.solve()` now also returns
  `failure_diagnostics` (first failing increment: index + load fraction,
  iteration count, final `||R_phys||` / BC violation / `||du||`, the tail
  of the residual history, line-search status, tangent-singular flag, and a
  classified `failure_reason` ∈ {`tangent_singular`, `diverged`,
  `stagnated`, `iteration_cap`}) and `failure_hint`, a single string naming
  the knob to turn (`czm_n_load_increments`, `czm_newton_tol`, the applied
  strain, `max_newton_iter`, or the arc-length roadmap). The `_newton_step`
  tuple return is unchanged and the numerical path is untouched, so
  converged results are bit-identical. `AnalysisResults` gains
  `czm_failure_diagnostics` / `czm_failure_hint`; the CLI prints the hint to
  stderr and the Streamlit CZM section shows it as an error on a
  non-converged `--enable-czm` run.
- App — **config upload/download and through-width transverse controls**
  (issue #375, app slice — *Fixes #375*, completing the issue). The
  Streamlit sidebar gains a **Config file** section: **Download config
  (JSON)** serialises the current effective `AnalysisConfig` from the live
  sidebar state (works before any run) and round-trips with the CLI
  `--config` / `--save-config` flags, and **Load config (JSON/YAML)**
  reads a saved case back into the sidebar. Loading parses via
  `AnalysisConfig.from_dict` (bad files surface an `st.error`, never a
  crash) and *seeds* the widgets from the config — the seed is staged in
  `session_state` and applied at the top of the sidebar before the widgets
  instantiate (then a rerun), so Streamlit's set-after-instantiate error is
  avoided; custom materials route through the custom-editor keys and stale
  results are cleared. Expert mode also exposes the through-width
  **transverse** envelope (`transverse_mode` selectbox plus span/width
  inputs); a non-uniform mode forces the FE path and is threaded into the
  run config, while the incompatible transverse+CZM combo shows a sidebar
  warning and is not threaded into an invalid config.
- CLI — **config-first sweeps/compares, transverse + stochastic exposure,
  and ergonomics** (issue #375, CLI slice). `sweep` and `compare` gain
  `--config PATH`: the file supplies the base `AnalysisConfig` (laminate,
  material, mesh, penetration gate) so a **UD amplitude sweep through the
  penetration gate** — previously impossible from the CLI — is reachable
  with `wrinklefe sweep --config ud_gate.json --parameter amplitude ...`;
  explicitly-passed geometry flags override the file via the #259
  SUPPRESS-default precedence. `analyze` exposes the through-width
  transverse surface (`--transverse-mode {uniform,gaussian_decay,
  sinusoidal_y,elliptical}`, `--transverse-span`, `--transverse-width`; a
  non-uniform mode forces the FE path) and the previously config-only
  `--nz-per-ply`, `--ply-thickness` (sets the gate D/T) and `--output-csv`.
  A new **`wrinklefe stochastic`** subcommand wraps
  `stochastic.probabilistic_analysis`: a `--config` base plus repeatable
  `--distribution FIELD:DIST:P1:P2` specs (`normal`/`uniform`/`lognormal`),
  `--n-samples`/`--seed`/`--method`, printing percentile knockdowns and
  writing JSON/CSV. `wrinklefe --version` now reads the installed package
  metadata instead of a hardcoded string. (App config upload/download and
  the app transverse controls are a separate follow-up; this slice does not
  complete #375.)
- App / CLI — **`tool_flat` surface-pocket controls live in the morphology
  definition** (issue #371, Part B — *Fixes #371*, completing the issue).
  The Streamlit Morphology selectbox gains **`tool_flat`** (Expert mode)
  with its own schematic cartoon (flat pinned face, uniform-amplitude core,
  amber resin wedges at the troughs). Selecting it renders the pinned-side
  and **surface-transition-plies** controls *directly under* the morphology
  controls — no longer in the FE expert section — alongside a live
  inversion-bound caption (max safe amplitude = `0.8 · S · t / nz`) and a
  pre-run warning naming both remedies, so the config `ValueError` is never
  the user's first feedback. Surface pockets **auto-enable** for `tool_flat`
  (no checkbox). The Analyze-tab cross-section renders the *thick* pockets
  via the actual `tool_flat` decay (pinned plies flat, uniform core); a
  fidelity test binds the analytic preview gap area to the multi-layer FE
  tagged volume (~10 %). The CLI accepts `--morphology tool-flat` (alias for
  `tool_flat`) and `--surface-transition-plies N`, with help noting the
  pockets auto-enable and the amplitude bound.
- Analysis — **`tool_flat` morphology with significant surface resin
  pockets** (issue #371, Part A). A new through-thickness decay mode /
  morphology (`morphology="tool_flat"`) models a wrinkle cured against
  rigid tooling: a uniform-amplitude core, a short linear transition over
  `surface_transition_plies` plies (new config field, default 2), and an
  **exactly-flat pinned surface** on `surface_pocket_side`
  (`"top"`/`"bottom"`/`"both"`). This fixes the root cause of the reported
  bug that surface pockets were invisible and mechanically negligible: the
  linear-decay morphologies (`stack`/`convex`/`concave`, `graded` with
  `decay_floor=0`) spread the wave across the whole thickness, so at the
  24-ply defaults (t=0.183 mm, A=0.5 mm) the outermost undulating ply moved
  only ~0.045 mm — a trough gap of **~0.25 of one ply thickness**. Under
  `tool_flat` the mismatch collects at the flat surface, so the trough
  pocket is ≈ the full amplitude (**~2.7 ply thicknesses** at defaults).
  Surface pockets **auto-enable** for `tool_flat` (they are its defining
  physics; skipped only for `analytical_only`), and the analytical path
  equals `uniform` (M_f = 1.0; the pocket effect is FE-only). Toggling the
  pockets now moves `modulus_retention_global` by a clearly significant
  margin (measured **~3.1–3.4 %** at A=0.5–0.55 mm, `surface_transition_plies=4`,
  side `both`) versus a negligible **~0.3 %** for the legacy `stack`
  morphology — a ~10× larger effect, the original complaint resolved.
  `compute_surface_resin_blend` tags **all** stretched layers in the
  multi-ply transition zone (volume-conserving), and its height metric is
  now the tilt-invariant vertical stretch (top-face minus bottom-face
  mean-z) so a realistically-localized wrinkle's in-plane slope no longer
  corrupts the gap. A verified element-inversion bound (`amplitude ≤ 0.8 ·
  surface_transition_plies · ply_thickness / nz_per_ply`) is enforced at
  construction with a message naming both remedies; multi-wrinkle / CZM /
  transverse combinations raise `NotImplementedError`. App/UX exposure of
  the new morphology is a deliberate follow-up (Part B).
- Analysis — **through-width (transverse) wrinkle surfaces reachable from
  `AnalysisConfig`** (issue #300). The already-implemented, already-tested
  `WrinkleSurface3D` transverse modes are now selectable through three new
  config fields: `transverse_mode`
  (`"uniform"`/`"gaussian_decay"`/`"sinusoidal_y"`/`"elliptical"`, default
  `"uniform"`), `transverse_span` (→ `span_y`, `None` tracks
  `domain_width`), and `transverse_width` (→ `width_y`, `None` resolves to
  `span_y / 4` — a localized mid-width patch). With the default
  `"uniform"` the pipeline still builds the bare x-only
  `GaussianSinusoidal`, so results are bit-identical (regression-safe). A
  non-uniform mode wraps the profile in a `WrinkleSurface3D` on the FE
  single-wrinkle path so the crest amplitude varies across the specimen
  width; at the same crest amplitude a localized wrinkle predicts a milder
  knockdown than the uniform baseline (real manufacturing wrinkles are
  localized, and the uniform assumption overstates the defect volume).
  FE-only and single-wrinkle for now: analytical-only, multi-wrinkle
  (`wrinkles`), and `enable_czm` combinations are rejected at construction
  with actionable messages. New `examples/transverse_wrinkle_knockdown.py`
  demonstrates localized-vs-uniform knockdown; CLI/app exposure is a
  deliberate follow-up.
- CLI — **wrinkle-defect capabilities on `analyze`** (issue #346). The
  new defect models shipped for the scripting API are now reachable from
  the command line: `--wrinkle-z-position Z` (off-mid-plane wrinkle,
  validated to `[0, 1]`), `--gate {li2024-moulded,li2025-vacbag}` (the
  two-parameter (θ, D/T) penetration gate, selecting a calibrated
  `GateParameters` preset), `--resin-pocket` (crest resin lens),
  `--surface-resin-pockets` / `--surface-pocket-side {top,bottom,both}`
  (tool-flat surface pockets), and `--progressive` / `--increments N`
  (load-stepping ultimate strength). The flags inherit the #259
  config-file precedence, so any flag left off keeps the `--config`
  value and any flag passed overrides it (and is written by
  `--save-config`); the FE-only features force the FE path with the same
  precedence as `--enable-czm` rather than silently no-op'ing under
  `--analytical-only`. The result summary now prints the progressive
  knockdown when a progressive run happened. `sweep --parameter
  wrinkle_z_position` works end-to-end over a `--config` base. The
  surface-resin-pocket flags (issue #361, newer than #346) are included
  as part of the same CLI-reachability story. Buckling was **deferred**:
  the linearized microbuckling solver is standalone diagnostic
  infrastructure with no `AnalysisConfig` knob and is documented as not a
  usable knockdown predictor, so there is no clean field to surface.
- Streamlit app — **surface resin pockets in the through-thickness
  cross-section** (issue #361, Part 4 follow-up). The Analyze-tab
  cross-section now shades the neat-resin pockets that fill the wrinkle
  troughs under a tool-flat surface, and an expert-mode sidebar toggle
  (*Surface resin pockets*, with a top/bottom/both side selector) drives
  both the preview and the FE run so a solve models exactly what the
  picture shows. The zone is rendered *analytically* — the amber fill
  between the flat tool line and the deformed outermost undulating ply —
  rather than by deforming an FE mesh at render time, so the preview
  stays responsive; a fidelity test cross-checks that rendered gap area
  against the resin volume `compute_surface_resin_blend` tags on a coarse
  mesh (agree within ~4%, well inside #361's 10% conservation tolerance).
  Shown only for tool-flat morphologies (`stack`/`convex`/`concave`, or
  `graded` with `decay_floor=0`); an incompatible morphology (`uniform`,
  or `graded` with a non-zero floor) is withheld from the config and
  flagged with a sidebar note, so a run can never build an invalid
  config. Opt-in and off by default (feature-off preview unchanged).
- Tool-flat surfaces with surface resin pockets (issue #361).
  Parts cured against rigid tooling / a caul sheet keep perfectly flat
  outer surfaces while the fibres undulate internally; the wrinkle
  troughs fill with neat resin just under the flat surface. New
  `SurfacePocketSpec` / `compute_surface_resin_blend` in
  `wrinklefe.core.resin_pocket` tag, per column, the transition element
  that stretches to span the gap between the flat surface and the
  outermost undulating ply, weighting it by the excess-stretch fraction
  `max(0, (h - h0) / h)` — exactly volume-conserving (equal to the
  integrated kinematic gap `-w(x)·decay_last`). Enabled via
  `AnalysisConfig.enable_surface_resin_pockets`, `surface_pocket_side`
  (`top`/`bottom`/`both`) and `surface_pocket_min_gap`, reusing
  `resin_pocket_material` / `resin_pocket_graded`. FE-only effect
  (`modulus_retention_global` and first-ply failure in the isotropic
  resin zone); it composes with the crest lens (per-element maximum) and
  needs no solver changes. Requires a tool-flat morphology whose decay
  reaches 0 at the chosen surface (`stack`/`convex`/`concave`, or
  `graded` with `decay_floor=0`); `uniform` and `graded` with a non-zero
  floor are rejected with a message naming the fix. Disabled by default
  (bit-identical results when off).
- Save / load an `AnalysisConfig` (issue #259).
  `AnalysisConfig.to_dict()` / `from_dict()` provide a round-trippable,
  `config_version`-stamped serialisation; `save_json` / `load_json`
  (and extension-dispatching `save` / `load`, plus optional YAML when
  PyYAML is installed) read and write config files. Library materials
  serialise by preset name, custom materials inline, and penetration-gate
  presets by their registry name (new
  `wrinklefe.core.penetration_gate.GATE_PRESETS`). Loading rejects
  unknown keys and version mismatches loudly. The `wrinklefe analyze`
  CLI gains `--config PATH` (load a config, with explicitly-passed flags
  overriding the file) and `--save-config PATH` (write the effective
  config). A follow-up will surface the same config download/upload in
  the Streamlit app.
- Streamlit app — **Through-thickness cross-section** on the Configure
  tab: a new panel that draws the deformed ply stack in the (x, z) plane
  so users can see how the wrinkle manifests through the laminate
  thickness. It reuses the real `WrinkleConfiguration.apply_to_nodes`
  field the FE mesh uses, so the picture faithfully tracks the active
  morphology, its through-thickness amplitude decay, the dual-wrinkle
  phase offset, and any in-plane amplitude profile. Each ply is a band
  coloured by fibre angle (the same hue map as the layup visualizer),
  with the wrinkle-interface plies outlined for the dual morphologies.
- Monte-Carlo / Latin-hypercube uncertainty propagation (issue #301):
  `wrinklefe.stochastic.probabilistic_analysis(base_config,
  distributions, n_samples, seed, method="lhs"|"mc")` samples
  `AnalysisConfig` fields from user distributions (`("normal", m, s)`,
  `("uniform", lo, hi)`, `("lognormal", mu, sigma)`, or any frozen
  `scipy.stats` distribution), runs the analytical path per sample, and
  returns a `ProbabilisticResults` with percentile
  knockdowns/strengths, mean ± std, the input samples for sensitivity
  scatter, an optional histogram+scatter `plot()`, and a `summary()`
  that explicitly labels the output as model-input-propagation
  statistics — **not** CMH-17 A-/B-basis allowables. Fixed seeds are
  fully reproducible; degenerate (zero-variance) distributions
  reproduce the deterministic result exactly; invalid draws fail loudly
  instead of being clipped; `n_workers` reuses the #260 process pool
  for FE-path sampling. 1000 analytical samples run in ~0.7 s for
  UD/gate configs.
- Vectorized `_laminate_modulus_knockdown` (issue #301 enabler): the
  multidirectional analytical modulus knockdown ran a per-(ply,
  x-station) Python loop (12,000 6×6 rotations/condensations), making
  every multidirectional analytical run take ~1.2 s. The wrinkle-tilt
  rotation and plane-stress condensation are now batched over the whole
  (ply, x) grid (the in-plane rotation is computed once per ply, and
  `T_sigma(θ)^-1 = T_sigma(−θ)` replaces the batched solve) — 1.18 s →
  22 ms (~52×) per analytical run, results identical to the loop
  (regression-tested against it; ledger baselines zero-drift).
- Mesh-resolution warning (issue #306): `WrinkleMesh.generate` warns
  when the hex mesh samples the wrinkle wavelength with fewer than 4
  elements (element `dx` vs `lambda`), naming the offending spacing and
  the `nx` needed — under-sampled wrinkles previously produced silent
  aliasing noise.
- CZM-capable glass/aramid presets (issue #268): `S2_GLASS_EPOXY` and
  `KEVLAR49_EPOXY` now carry representative interlaminar toughness
  (`GIc`/`GIIc` in the published glass/aramid ranges), so
  `enable_czm=True` runs for every built-in material instead of raising
  for those two. Configurations that previously errored now produce
  cohesive-damage results.
- Coordinate-aware maxima (issue #297):
  `FieldResults.max_displacement_location()` and
  `max_stress_location()` return the physical `(x, y, z)` of the
  governing node / element centroid alongside the value.
- Failure-mode breakdown plot (issue #269, part 1):
  `wrinklefe.viz.plot_failure_mode_breakdown` with a stable
  per-failure-mode colour map (`MODE_COLORS`).
- Process-parallel parametric sweeps (issue #260):
  `WrinkleAnalysis.parametric_sweep(..., n_workers=N)`,
  `wrinklefe.sweep.run_sweep(..., n_workers=N)`, and
  `wrinklefe sweep --parallel N` fan the independent per-point solves
  out over a `ProcessPoolExecutor` (`N=0` uses all CPU cores; the
  default `N=1` keeps the exact sequential path). Results are identical
  to and ordered like the sequential run — measured 3.6× at 4 workers
  on an 8-value full-FE amplitude sweep. `run_sweep` progress becomes
  completion-based in parallel mode; `KeyboardInterrupt` (or a worker
  failure) cancels the queued futures instead of draining the pool.
  Peak memory scales with workers × per-solve footprint — size `N` by
  available RAM for fine meshes.
- Vectorized `FieldResults.max_principal_stress` (issue #295): the
  per-Gauss-point Python double loop (one `np.linalg.eigvalsh` call per
  point) is replaced by a single batched eigen-solve on the
  `(n_elem, n_gp, 3, 3)` tensor stack — ~6× on a 50k-element × 8-GP
  field (4.2 s → 0.7 s on first access; results identical to 1e-10,
  regression-tested against the old loop kept as the test oracle).
  Element centroids are now computed once per `FieldResults` (lazy
  `element_centers` property) instead of rebuilt on every
  `stress_through_thickness` call (372 ms → 5 ms per query on the same
  mesh).
- Vectorized `evaluate_field` for LaRC05, Puck, and Budiansky–Fleck
  (issue #299) — the three most expensive criteria were the last ones
  running the base class's per-Gauss-point Python loop. The
  fracture-plane / action-plane searches broadcast over a
  `(N, n_theta)` grid processed in cache-sized row blocks; measured on
  an 80,000-point field: LaRC05 12.0 s → 0.51 s (23×), Puck 13.8 s →
  0.67 s (21×), kink-band 93 ms → 7 ms (13×). Failure post-processing
  no longer dwarfs the linear solve when these criteria are enabled
  (the progressive-damage crack-band loop, which evaluates
  MaxStress+LaRC05 every equilibrium iteration, inherits the speedup).
  Outputs are **bit-identical** to per-point `evaluate()` — enforced by
  a per-criterion equivalence suite using exact array equality across
  randomized samples covering every branch regime. The base-class loop
  fallback now logs at DEBUG so future criteria authors notice.
- Penetration-gate validation harness (issue #161): the calibrated UD
  gate — the only strength path sensitive to wrinkle amplitude and
  through-thickness position independently of the peak angle — is now
  pinned in the reproducible ledger. `scripts/validate.py` scores a
  per-case gate column (with drift detection and `--update` re-pinning)
  for any dataset naming a `penetration_gate` preset; the Li 2025
  dataset carries `expected_gate_kd` baselines and a per-case `z_frac`
  through-thickness position (S-A-2 rides the gate's `P(z)` factor to
  its measured near-surface KD). The issue's acceptance criteria are
  permanent regression tests: the S-M-2/4/5 amplitude trio (identical
  20° angle, measured KD 0.629/0.943/1.000) lands at +2.2 %/−0.6 %/
  −0.3 % (±15 % band), orderings asserted monotonic, all six cases
  within the ±20 % parity band. README and VALIDATION.md updated to
  document the in-repo reproducible UD validation.
- Cohesive-zone delamination in multi-wrinkle FE (issue #283):
  `enable_czm=True` now runs with an `AnalysisConfig.wrinkles` list
  instead of raising `NotImplementedError`. Cohesive layers are inserted
  along the **full length** of every nominated interface, and
  `czm_interfaces="near_crest"` nominates the interface nearest *each*
  wrinkle (deduplicated) — wrinkles sharing an interface index get one
  continuous cohesive surface, so a delamination initiating at one crest
  can propagate toward its neighbour (crest-to-crest link-up, the Li 2025
  multi-wrinkle failure pattern; see
  `examples/08_multi_wrinkle_czm_linkup.py`). Regression anchors: a
  one-entry `wrinkles` list reproduces the scalar-config CZM solution
  bit-tight; far-separated wrinkles match independent single-wrinkle
  solves within a few percent with an intact interface between them;
  scalar (named-morphology) CZM interface resolution is unchanged.
- Analytical stiffness (axial-modulus) knockdown on the analytical path:
  `AnalysisResults.analytical_modulus_knockdown`, a closed-form CLT
  series-average of the off-axis lamina modulus over the wrinkle profile
  (`analysis._profile_modulus_knockdown`). Populated for unidirectional
  layups (loading-independent, zero FE cost) — the closed-form companion
  to the FE `modulus_retention`, which previously was the only stiffness
  knockdown (the analytical path reported none). Surfaced in
  `AnalysisResults.summary()`, the `analyze --output-json` payload,
  `results_to_dict`, and the Streamlit app; validated by
  `validation/validate_modulus.py` (analytical MAE 3.9 % / 1.2 % on the
  Li 2025 / Hsiao & Daniel UD datasets).
- Resin-pocket material zone (`wrinklefe.core.resin_pocket`:
  `ResinPocketSpec`, `compute_resin_mask`, `compute_resin_blend`):
  a graded neat-epoxy lens at the wrinkle crest, tagged into the FE mesh
  via `AnalysisConfig.enable_resin_pocket` /
  `resin_pocket_graded` / `resin_pocket_material` /
  `resin_pocket_height_scale` / `resin_pocket_length_scale`. The modulus
  and fibre-misalignment angle blend together so the wrinkle defect is
  counted once. Adds `OrthotropicMaterial.isotropic()` / `.blend()` and
  an isotropic neat-epoxy card `EPOXY_S6C10`.
- Progressive-damage FE solver
  (`wrinklefe.solver.progressive_damage`: `ProgressiveDamageSolver`,
  `ProgressiveDamageResult`), enabled via
  `AnalysisConfig.enable_progressive_damage` with
  `progressive_n_increments` / `progressive_residual_factor` /
  `progressive_max_strain`. Load-steps to ultimate load with optional
  crack-band (Bažant–Oh) regularization — the first FE route to a real
  UD compression knockdown.
- Two-parameter (θ, D/T, z) penetration gate
  (`wrinklefe.core.penetration_gate`: `GateParameters`,
  `penetration_gate_kd`, `angle_floor`, `position_factor`,
  `predict_from_geometry`, `calibrate_gate`, plus presets
  `GATE_LI2024_MOULDED` and `GATE_LI2025_VACBAG`), wired through
  `AnalysisConfig.penetration_gate`. A closed-form UD predictor
  `KD = 1 − (1 − KD_angle(θ))·S(D/T)·P(z)` at zero FE cost.
- Linear buckling / geometric stiffness
  (`wrinklefe.solver.buckling`: `LinearBucklingSolver`,
  `BucklingResult`, `microbuckling_knockdown`), backed by
  `Hex8Element.geometric_stiffness_matrix` and
  `assemble_geometric_stiffness`.
- Movable wrinkle through-thickness position
  (`AnalysisConfig.wrinkle_z_position`, 0.5 = mid-plane); the graded
  decay centres there.
- `AC318_S6C10_vacbag` material card — the Li 2025 vacuum-bag
  realization of the AC318 / S6C10-800 S-glass/epoxy prepreg (measured
  Xc = 335.5 MPa, E1 = 50.8 GPa).
- `IM6G_3501_6` material card — Hercules IM6G / 3501-6 carbon/epoxy
  (Vf 0.66) from Hsiao & Daniel (1996), the material behind validation
  **Dataset G** (UD carbon, measured stiffness *and* strength knockdown).
  This brings the built-in `MaterialLibrary` to 12 cards (11
  fibre-reinforced systems + the `EPOXY_S6C10` neat-epoxy card).
- Stiffness-only validation driver (`validation/validate_modulus.py`):
  compares WrinkleFE's axial Young's-modulus knockdown — the FE
  `modulus_retention` and a closed-form CLT series-average estimate of
  the off-axis lamina modulus over the wrinkle profile — against the
  measured modulus knockdown in the UD datasets E (Li 2024), F (Li 2025),
  and G (Hsiao & Daniel 1996). It is the first stiffness (as opposed to
  strength) validation in the repository; analytical MAE 3.9 % (F) /
  1.2 % (G), FE MAE 6.9 % (F) / 5.1 % (G).
- Stiffness validation chart (`validation/plot_modulus_validation.py` →
  `validation/fig_modulus_validation.png`): the modulus counterpart of
  the strength parity chart — predicted-vs-experimental modulus knockdown
  (analytical and FE) vs misalignment angle, plus a parity panel, across
  the UD modulus datasets E/F/G.
- Combined validation parity chart
  (`validation/plot_all_validation.py` →
  `validation/fig_all_validation_parity.png`): a predicted-vs-experimental
  parity plot of all single-wrinkle cases (Datasets A–F) inside a ±20%
  band, each predicted with the model that applies to it
  (Budiansky–Fleck / three-mechanism for multidirectional A–D, the
  penetration gate for UD E/F).
- `wrinklefe sweep` and `wrinklefe compare` gained `--output-json` and
  `--output-csv`: machine-readable batch results (a JSON array of
  per-run objects matching `analyze --output-json`, and a tidy
  one-row-per-run CSV with full float precision). The stdout tables are
  unchanged.
- `examples/` directory of runnable workflow scripts (basic knockdown,
  parametric sweep, morphology comparison, CZM delamination, export
  round-trip, custom material, mesh convergence), executed in CI.
- Sphinx documentation site (`docs/`) with an autogenerated API
  reference, published configuration for Read the Docs.
- **Theory: physics & mechanics** documentation page (`docs/theory.md`):
  a consolidated, code-accurate reference for the wrinkle kinematics,
  the CLT-weighted Budiansky–Fleck kink-band (incl. the confinement /
  block-penalty yield-strain model), the tension three-mechanism
  minimum, the unidirectional penetration gate, the resin-pocket and
  progressive-damage / crack-band routes, and the cohesive-zone law.
- `mesh_convergence_study()` helper and a `wrinklefe converge` CLI
  command for refinement studies.
- Structured `logging` across the analysis pipeline; `wrinklefe ... -v`
  attaches a DEBUG stderr handler.
- Multi-wrinkle finite-element solve (`AnalysisConfig.wrinkles`),
  including overlapping/interacting wrinkles.
- Contracted layup notation in the NCR validation summary
  (`to_contracted_layup`).
- Committed validation-ledger harness (`scripts/validate.py`,
  `tests/test_validation/ledger.json`).
- `provenance` block on JSON exports and the NCR summary recording the
  installed version, numerics stack, platform, and timestamp.
- GitHub issue forms, pull-request template, and this changelog.
- Docstring examples are now executed in CI (issue #296). A dedicated
  `doctests` job runs `pytest --doctest-modules src/wrinklefe`, and
  `doctest_optionflags = "NORMALIZE_WHITESPACE ELLIPSIS"` is set. The
  runnable `>>>` examples were made exact (real expected output,
  NumPy-version-stable reprs) so they act as regression guards; examples
  that need a generated mesh or a full FE solve are marked
  `# doctest: +SKIP`. Kept out of the default `addopts` so a doc example
  cannot block the core suite. Docstring-only change — no numeric
  results shift.
- Tooling — **pre-commit hooks, a coverage floor, and an armed benchmark
  gate** (issue #376 — Fixes #376). Six tooling gaps that let quality
  regress silently, closed together; no library code changes and the
  validation ledger is zero-drift.
  - **`.pre-commit-config.yaml`**, which the repo lacked entirely. Mirrors
    the `lint` CI job exactly: `ruff check` (full pyproject ruleset) on the
    commit stage, whole-tree `mypy src/wrinklefe app.py streamlit_viz.py`
    on the pre-push stage. Both hooks are `language: system`, so they run
    the tools already installed in your `[all,dev]` environment and cannot
    drift from CI's versions — a pinned upstream mirror would install a
    second ruff/mypy and, for mypy, one without streamlit/plotly, which is
    the failure mode issue #374 fixed in CI. Install with
    `pre-commit install` and `pre-commit install --hook-type pre-push`; see
    CONTRIBUTING.md.
  - **A coverage floor** — `[tool.coverage.report] fail_under` in
    `pyproject.toml`. Coverage was measured and uploaded but never
    enforced, so a new module could land at zero coverage with no signal.
    The floor is set from a measured full-suite total, deliberately a
    couple of points below it so ordinary variation does not flake the
    build. It gates the `test-full` job, whose run is what the floor was
    measured against; the OS/Python matrix job also passes `--cov` but
    deselects the slow integration solves, so its coverage is structurally
    lower and it explicitly opts out with `--cov-fail-under=0`. The floor
    is a ratchet: raise it as coverage rises, never lower it to go green.
  - **CLI tests for `converge` and `materials`**, which had zero
    arg-parsing or wiring coverage. Sixteen tests following the existing
    patched-engine pattern: flag→config mapping, `--refine` parsing,
    `--layup`/`--material` threading, `--save-plot`, clean one-line error
    handling, and bogus-argument exit-2 cases that assert the engine never
    runs.
  - **A requirements-consistency test.** `requirements.txt` had drifted to
    `numpy>=2.1` against pyproject's `numpy>=1.24` with only a
    "keep versions in sync" comment holding the line.
    `tests/test_requirements_consistency.py` now asserts the files cannot
    contradict pyproject (which stays the source of truth for install
    metadata) while still allowing the deploy file's tighter pins.
  - **The benchmark regression gate is armed.** The 2x median compare step
    had never executed, because `tests/test_benchmarks/baseline/` was never
    bootstrapped. A baseline is now committed. See **Fixed** for the
    artifact-upload bug that made the documented bootstrap impossible.
  - **The three `.claude/skills` docs are current again.**
    `expand-mypy-coverage` and `fix-ruff-violations` still described
    migrations that completed long ago (init-file-only mypy with ~102
    errors; a `--select E9,F63,F7,F82` ruff starter scope with ~840
    deferred violations), so an agent following them verbatim would have
    *narrowed* CI scope. Both are rewritten as regression guards over the
    real, finished scopes, and `pre-commit-hooks` now points at the actual
    config above.

### Fixed
- CLT — **ply stress was recovered from the total strain under a thermal
  load** (issue #273). `Laminate.ply_stresses_global` computed
  `sigma = Qbar @ eps` with the *total* strain, which is correct only
  when `delta_T == 0`; the free-expansion part has to be removed first
  (`sigma = Qbar (eps − alpha_global · delta_T)`). Without it an
  unrestrained single ply heated with no mechanical load reported
  non-zero stress, and a cross-ply cool-down came out with the matrix
  direction in *compression* where the physics puts it in tension: for
  IM7/8552 `[0/90]s` at `delta_T = -155` the 90° transverse stress went
  from −2.25 MPa to its correct **+34.3 MPa**. The sign of the
  matrix-cracking driver was inverted — the same class of error #133
  fixed at the resultant level. The correction is gated on
  `delta_T != 0`, so every purely mechanical call is unchanged and the
  validation ledger shows zero drift.
- Docs — the **stochastic module's Jensen argument had the sign
  backwards** (issue #394 — Fixes #394). `wrinklefe.stochastic` claimed
  the compressive knockdown `1 / (1 + theta_eff / gamma_Y)` is *concave*
  in the misalignment angle, so a deterministic run at the mean input
  would overestimate the mean knockdown. The law is **convex**
  (`d²KD/dθ² = 2 / (γ_Y²(1 + θ/γ_Y)³) > 0`), and the measured gap on
  `examples/14_stochastic_knockdown.py` runs the other way (`+0.0011`,
  sampling *above* the point value) — which is why the example
  deliberately reported the gap without explaining it. Measured over
  A ∈ [0.05, 1.0] mm at λ = 16 mm, the compressive path is convex at
  every sampled point, while the **tension path and the compressive path
  below the penetration gate's `D/T` clamp are locally concave**, so the
  sign is not global. The docstring now says so and anchors on the
  robust statement the example already makes: read the percentiles
  (P5/P10 sit ~0.038 below the deterministic answer), not the sign of
  the mean gap. `viz.plot_kinkband_concavity`'s caption, title and
  `plot_jensen_gap`'s docstring carried the same inverted claim and are
  corrected — the plot itself was always drawing the convex picture. New
  tests in `tests/test_stochastic.py` measure the curvature by second
  differences instead of restating it. No numerical behaviour changes.
- Typing — `viz.plots_2d` **no longer annotates against a package that
  does not exist**. `plot_strength_distribution` and `plot_jensen_gap`
  imported `MonteCarloResults` / `JensenGapResult` from
  `wrinklefe.statistics.*` under a blanket `import-not-found` ignore, so
  mypy checked nothing about either argument. They now use local
  structural `Protocol`s naming exactly the attributes each function
  reads. (`wrinklefe.stochastic.ProbabilisticResults` is *not* the right
  target: it exposes `knockdown` / `strength_MPa` and no per-sample
  morphology labels or Jensen-gap breakdown.)
- Packaging — the **source distribution no longer ships `figures/`**
  (issue #264). An unused `setuptools-scm` in `[build-system].requires`
  installed a git file-finder into the isolated build environment, which
  swept every tracked path into the sdist — including ~17.6 MB of
  rendered PNGs, two of them 8.4 MB each, plus `.github/`, `.claude/` and
  the regenerated validation plots and CSVs. `setuptools-scm` is dropped
  (nothing consumed it; the version is static) and `MANIFEST.in` now
  declares the sdist contents explicitly, with
  `scripts/check_sdist_contents.sh` failing the build in both CI and the
  release workflow if an excluded path reappears. The sdist drops from
  3,752,180 to 949,736 bytes compressed (23.2 MB to 3.4 MB uncompressed);
  the wheel is unchanged.
- Citation — **one canonical repository URL** (issue #284).
  `CITATION.cff`, the README's plain-text and BibTeX citations, the clone
  commands and `usage_tracking.REPO_URL` spelled the repository three
  different ways (`wrinklefe`, `WrinkleFE`, `wrinkleFE`), which is how a
  citation count fragments; all now use
  `https://github.com/elhajjar1/wrinkleFE`. The README also states plainly
  that the existing DOI badge is the *article's* and that a software DOI
  follows once Zenodo archiving is enabled.
- Tooling — **the `benchmark-timings` CI artifact was always empty**
  (issue #376 — Fixes #376). `.benchmarks/` is a dot directory and
  `actions/upload-artifact@v4` skips hidden files by default, so the
  `benchmarks` job logged "No files were found with the provided path" and
  uploaded nothing while still reporting success. That made CONTRIBUTING's
  documented baseline-bootstrap procedure — "download the
  `benchmark-timings` artifact from a green `main` run" — impossible to
  follow, which is why the 2x regression gate stayed dormant for its whole
  life. Fixed with `include-hidden-files: true`.
- Phase 0 correctness batch (issue #374, *Fixes #374*) — six small hazards
  from a full-codebase scan; none change numerical results for valid runs
  (ledger zero-drift):
  - **Silent modulus-retention fallback.** The local (σ₁₁ proxy) and global
    (reaction-based) FE modulus-retention blocks swallowed every exception
    and set the no-knockdown value `1.0` (the local block logged nothing),
    so a bug in the FE stiffness path read as a clean bill of health. Both
    now log a `WARNING` with `exc_info` and set a companion boolean flag
    (`AnalysisResults.modulus_retention_failed` /
    `modulus_retention_global_failed`) so a fallback `1.0` is
    distinguishable from a genuinely computed `1.0`. The value stays a
    `float` (its many consumers call `float()`/format it); the flag is
    surfaced in `summary()` and serialised only when set.
  - **Stale app results.** `reset_inputs()` now also drops the run-derived
    `results` / `cfg_payload`, and the Analyze tab renders an "inputs have
    changed since this run" banner when the live sidebar no longer matches
    the payload the shown results were computed from. The Reset button moved
    to an `on_click` callback, fixing a latent `StreamlitAPIException` from
    writing widget-keyed state after instantiation.
  - **CI mypy blind spot.** The lint job now installs the `streamlit` extra
    so mypy type-checks the app against real streamlit/plotly types (was
    `Any`), and the documented local gate passes on `main` (the `app.py`
    `reset_inputs` loop annotation is fixed). `check_untyped_defs` is now
    enabled repo-wide and clean; the `parametric_sweep.py` "str → float |
    None" suspect was a typing false-positive (a legitimately heterogeneous
    params dict inferred too narrowly), fixed by annotating `DEFAULTS`.
  - **`.gitignore` traps.** The wholesale `examples/` and `validation/*`
    ignores hid new scripts from `git status`; replaced by per-directory
    `.gitignore`s that ignore only generated outputs, so drivers stay
    visible. Added the previously phantom
    `examples/08_multi_wrinkle_czm_linkup.py` (crest-to-crest CZM link-up)
    that the README already listed.
  - **Dead scipy guard.** Removed the `except ImportError: pass` around
    `scipy.stats.gaussian_kde` in `viz/plots_2d.py` (scipy is a hard
    dependency; the guard would have silently skipped the KDE).
- Results-export schema drift (issue #345): the structured JSON export
  (`wrinklefe.io.results.results_to_dict` / `export_results_json`) and the
  NCR validation summary (`wrinklefe.io.export.build_analysis_summary`)
  silently dropped several `AnalysisResults` fields. `results_to_dict`
  now serialises `modulus_retention_global` and `analytical_onset_knockdown`,
  and — for progressive-damage runs — a gated `progressive` block
  (`strength_MPa`, `pristine_strength_MPa`, `knockdown`, `n_increments`,
  and the `(strain, stress)` load history). The NCR markdown/PDF renderers
  now surface the global coupon modulus retention and a progressive-damage
  section, wired end-to-end from the Streamlit Export tab. A new
  dataclass-walking drift-guard test asserts every `AnalysisResults` field
  is either exported or on an explicit allowlist, so a future field cannot
  silently go unexported. Analytical-only runs are unchanged (no
  `progressive` block, no empty NCR rows).
- Dual-wrinkle amplitude contract in the FE mesh (issue #305): the
  `stack`/`convex`/`concave` morphologies build the mesh by summing two
  through-thickness–decayed displacement fields, and each constituent
  previously carried the full amplitude `A`, so the in-phase `stack` mesh
  peaked at `2A` — double the intended geometry, meshed fibre angle and FE
  knockdown, and inconsistent with the analytical
  `theta_max = arctan(2*pi*A/lambda)`. Each constituent is now generated at
  half amplitude `A/2` (`morphology._profile_at_half_amplitude`), so the
  `stack` mesh composes to exactly `A` and its fibre angle matches the
  analytical profile. Explicit multi-wrinkle `WrinkleSpec` configurations
  are unaffected (each listed wrinkle keeps its specified amplitude). See
  Numerical results.
- Linear-buckling eigensolve correctness/robustness
  (`solver/buckling.py`): for a wrinkled (non-uniform) pre-stress the
  geometric "mass" matrix `M = -K_geo` is **indefinite**, which violated
  the SPD assumption of the previous `eigsh` shift-invert. It returned
  spurious, run-to-run-varying eigenvalues — and on macOS arm64 sometimes
  no surviving positive mode at all, so `critical_load_factor` came back
  `inf` and the buckling-knockdown test flaked in CI. The solve is now the
  symmetric-definite pencil `M φ = μ K φ` (the material stiffness `K` is
  SPD), with `λ = 1/μ` and a deterministic ARPACK start vector — finite,
  reproducible, and matching a dense reference. This is infrastructure
  only; `microbuckling_knockdown` is still **not** the production UD
  predictor (see Numerical results).
- Documentation accuracy (physics audit): the README "How It Works" and
  `ARCHITECTURE.md` confinement section now show the full three-parameter
  effective yield strain `gamma_Y_eff = max(0.032 + 0.050·f_conf −
  0.010·max(n_block−1,0), 0.016)` (the block-penalty and floor terms were
  missing), document `theta_eff = M_f·theta_max` and the optional
  Argon–Fleck quadratic term, and correct the graded through-thickness
  decay scale to `max(λ/2, A)`. The `MaterialLibrary` docstring (and its
  doctest) now lists all 12 registered cards (11 fibre-reinforced systems
  + the `EPOXY_S6C10` neat-epoxy card) instead of a stale list of nine.
- API-reference docstrings (physics audit, follow-up): the LaRC05 module
  docstring described "iterative φ_c computation" and a Ramberg-Osgood
  nonlinear-shear amplification that the code does not apply — corrected
  to the linear closed-form load-induced φ_c that is actually used (the
  `max_phi_c_iter` / `phi_c_tol` parameters are documented as reserved /
  unused). The linear-buckling module docstring now carries the item-D.4
  negative-finding note (the eigenvalue over-predicts the UD wrinkle
  knockdown; use the penetration gate instead), matching the README and
  the new theory page.
- `wrinklefe sweep` now validates its inputs: an unknown `--parameter`,
  `--min >= --max`, or `--steps < 2` print a one-line error and exit
  non-zero (code 2) before any solve, instead of a raw traceback or a
  silently degenerate sweep. The `--parameter` help no longer implies
  only amplitude/wavelength/width are accepted.
- Graded-morphology compression knockdown now honours `decay_floor`
  (previously inert in compression while honoured in tension).
- JSON export stamps the real installed version instead of a hardcoded
  `0.1.0` literal.
- Latent crashes surfaced by static typing: `np.trapz` removal under
  numpy 2.0 in the stress-resultants path; `WrinkleSurface3D` attribute
  access in `max_angle` / `fiber_angles_at_nodes`.

### Changed
- Viz — the **Plotly figure library is now part of the package** as
  `wrinklefe.viz.plotly_figs` (issue #286 — Fixes #286). It used to live in
  the repository-root `streamlit_viz.py`, which the src layout keeps out of
  the wheel: `pip install wrinklefe` shipped none of the interactive 3D
  layer, so it was reachable only from a checkout. Notebook users can now
  do
  ```python
  from wrinklefe.viz import mesh3d_figure, stress_contour_figure
  ```
  after `pip install 'wrinklefe[plotly]'` — a new lean extra, so the
  interactive figures no longer require the whole Streamlit server stack
  (the `streamlit` extra still carries plotly as before).
  - **Plotly stays optional.** The names are re-exported through a PEP 562
    module `__getattr__`, so `import wrinklefe.viz` never imports plotly;
    the import happens on first attribute access, and without plotly that
    access raises an `ImportError` naming the install command rather than a
    bare `No module named 'plotly'`. Both halves are verified against the
    built **wheel** in clean venvs by the `build` CI job.
  - **`streamlit_viz.py` remains at the root as a deprecated re-export
    shim**, so `import streamlit_viz` keeps working for the hosted
    Streamlit deployment and any external references. The functions
    themselves are unchanged — the shim re-exports the very same objects.
    Deprecation is stated in its docstring only: no `DeprecationWarning`,
    because the app re-imports it on every script rerun.
  - The Plotly figure API is now in the Sphinx reference (`api/viz`),
    which it could not be while the module lived outside the package.
- Docs — **`internal/ARCHITECTURE.md`'s data flow now matches the code**
  (issue #378 — Fixes #378). The old diagram described a 2024-era pipeline
  and omitted most of what has been added since. It now follows
  `WrinkleAnalysis.run` as written: the wrinkle-field construction
  (transverse surfaces, multi-wrinkle), the analytical branch through the
  penetration gate, the ordered per-element material overrides (crest resin
  lens → surface resin pockets → compaction `Vf` gradient), the three FE
  branches (CZM, progressive damage, linear), and the retention-factor
  baseline. Adds the three defect mechanisms the modelling section omitted
  (surface resin pockets, the compaction `Vf` gradient, through-width
  transverse surfaces) and module-table rows for the capabilities that had
  none (`core/compaction.py`, `core/micromechanics.py`, `core/layup.py`,
  `core/cohesive_mesh.py`, `elements/cohesive8.py`, the remaining failure
  criteria, `convergence.py`, `goalseek.py`, `stochastic.py`,
  `io/results.py`).
- Tooling — **the benchmark compare step now runs on every build**
  (issue #376 — Fixes #376), instead of skipping for want of a baseline.
  Because no runner-generated artifact existed to seed it (see **Fixed**),
  the committed baseline is container-generated: produced on Python 3.12 so
  its pytest-benchmark machine id matches the job's storage key, but on
  different hardware from a GitHub runner. Absolute timings are therefore
  not comparable, so the step carries `continue-on-error: true` and runs as
  a visible report rather than a hard gate. CONTRIBUTING.md documents the
  three steps to promote it to blocking once a runner artifact is
  available. Also relaxes `pytest==9.1.1` to `pytest>=9,<10` in
  `requirements-test.txt` so patch upgrades are not frozen.
- App — **the analysis run is no longer wrapped in `@st.cache_data`**
  (issue #377 — Fixes #377). That decorator was what blocked live progress
  widgets (issue #242: Streamlit refuses element calls made inside a
  cache-decorated function against a layout block created outside it). The
  solve now runs uncached and the *result dict* is cached by hand in
  `st.session_state`, keyed on exactly the same hashable `cfg_payload` the
  decorator used to hash — so re-running an identical configuration is
  still instant and returns the same object. Unlike `@st.cache_data`, the
  manual cache is **bounded to the 4 most recently used payloads**: FE
  results carry mesh, displacement, stress and failure-index arrays, and
  keeping every distinct run of a browsing session was needless memory.
  *Reset to defaults* clears the cache along with the displayed results.
  `run_analysis_cached(cfg_payload, progress_callback=None)` remains the
  entry point and returns an unchanged result-dict shape; the solve itself
  now lives in an undecorated `_run_analysis`.
- Solver — **the ILU→diagonal preconditioner fallback is now loud and
  narrow** (issue #265). When the iterative solver's ILU factorisation
  fails, `StaticSolver._solve_iterative` emits a `logging.WARNING`
  *unconditionally* (previously only a `print` under `verbose`), quoting
  the original error type and message and stating that the diagonal
  (Jacobi) fallback is in effect. Only the exceptions `spilu` raises for a
  genuine factorisation failure (`RuntimeError`, `MemoryError`,
  `ValueError`) are caught; any other exception type now propagates
  instead of masquerading as "ILU failed". The CG non-convergence
  `RuntimeError` now also names the active preconditioner, the iterations
  used, the cap, and the final relative residual. No change to converged
  numerics.
- App — **surface-pocket controls relocated into the morphology
  definition** (issue #371, Part B). The standalone *Surface resin pockets*
  expander in the Expert FE section is gone; its controls now live directly
  under the Morphology selector. For `tool_flat` the pockets are implicit
  (auto-enabled, shown as a caption) with the pinned-side and
  transition-ply controls inline; the legacy tool-flat morphologies
  (`stack`/`convex`/`concave`, `graded` with `decay_floor=0`) keep an
  *advanced* opt-in whose help explains their pockets are inherently small
  (~0.25 ply thickness — use `tool_flat` for significant pockets). The
  `sb_surface_transition_plies` widget key joins `DEFAULTS` so *Reset to
  defaults* round-trips it. Rationale: under the linear-decay morphologies
  the pockets were mechanically negligible by construction (measured
  ~0.25 ply-thickness trough gap), so a tooling-dominated wrinkle belongs
  in the morphology definition, not as an add-on toggle.
- Packaging — **PyVista/VTK moved to an optional `vtk` extra** (issue
  #302). Plain `pip install wrinklefe` no longer pulls in VTK (~150 MB
  lighter) and stays headless-safe; the 3D cohesive-zone plots
  (`plot_interface_damage_3d` / `plot_crack_front_3d`) now require
  `pip install "wrinklefe[vtk]"` (also included in `[all]`). PyVista was
  already imported lazily, so `import wrinklefe`, the CLI, the Streamlit
  app, and the docs build are unaffected when it is absent; the
  `_require_pyvista` error message now names the `wrinklefe[vtk]` extra.
- Streamlit app — acknowledgment gate and intro reworded to a
  professional-tool framing (issue #333): the gate leads with what
  WrinkleFE computes rather than "free academic software", and the
  supporting copy, email placeholder, and acknowledgment checkbox use
  neutral, work-agnostic wording. Gate mechanics, the
  `WRINKLEFE_DISABLE_GATE` off-switch, usage logging, and the
  MIT/attribution facts are unchanged.
- Streamlit app — the **Configure** and **Results** tabs are merged into
  a single default **Analyze** tab (issue #334), leaving three tabs
  `["Analyze", "Export", "Help"]`. The wrinkle/laminate preview lives in
  an expander that is open before the first run and auto-collapses once
  results exist, so results lead the view after a run. Export and Help
  are unchanged. (Supersedes the #358 tab-order entry below.)
- Results-export `SCHEMA_VERSION` bumped `1.0` → `1.1` (issue #345): the
  additive `modulus_retention_global`, `analytical_onset_knockdown`, and
  gated `progressive` fields in the structured JSON export. Additive only;
  existing consumers of 1.0 fields are unaffected.
- `AnalysisConfig` now validates ply angles at construction (issue #344)
  — **breaking only for previously-accepted invalid inputs**: a config
  with `|angle| > 90` (e.g. `angles=[900.0, 0.0, 452.0]`) now raises
  `ValueError` naming the offending index and value instead of silently
  flowing a non-canonical angle into CLT trig, where the tension-mechanism
  heuristic mis-classified it (a 900° ply read as a 90° ply). The check
  reuses the shared `validate_ply_angle` rule from `core.layup` (issue
  #343), so the parser and the config validator can never drift. Valid
  layups (decimals, `±90`, long stacks) are unaffected. Follow-up:
  `Laminate.from_angles` is intentionally left unvalidated for now.
- `parse_layup` input strictness (issue #308) — **breaking for inputs
  that previously parsed**: ply-angle tokens with `|angle| > 90` (e.g.
  the repeat-count-like `[02/902]s`, which silently parsed as 2° and
  902° plies) and leading-zero tokens now raise `ValueError` instead of
  building a wrong laminate; ASCII `+-45`/`-+45` are now accepted as
  the ± shorthand. Scripts feeding the newly-rejected forms must switch
  to explicit repeat syntax (e.g. `[0_2/90_2]s`).
- Mesh aspect-ratio warning re-baselined (issue #303): the warning now
  compares each element against the mesh's own median aspect ratio and
  flags only outliers, instead of a fixed 10:1 threshold that flagged
  71–100 % of elements on typical thin-ply meshes (default runs are now
  quiet; genuinely anomalous elements still warn).
- CI enforces the full Ruff ruleset and `mypy` over the whole tree.
- Streamlit app — the **Cohesive Zone Modeling** sidebar controls now
  render only in **Expert mode**. CZM requires the full nonlinear FE
  solve, which is itself expert-only (novice mode forces
  `analytical_only=True`), so the control now sits with the other expert
  FE settings instead of the simplified novice sidebar. The analytical
  path and CZM behaviour are unchanged.
- Streamlit app — tab layout: **Configure** is now the first (default)
  tab, so the app opens on the laminate/geometry view instead of the
  intro. The old **Overview** tab moved to the end and is renamed
  **Help**. Within the Configure tab the **Wrinkle mid-surface profile**
  plot moved to the bottom, so the through-thickness cross-section leads.

### Removed
- Docs — **the internal CZM execution plan is no longer published**
  (issue #378 — Fixes #378). `docs/czm_plan.md` was a one-line shim that
  pulled `internal/CZM_PLAN.md` — a *completed* internal execution plan,
  agent-orchestration tables and all — into the user-facing Sphinx site.
  The shim is deleted and `czm_plan` is dropped from the toctree; the note
  itself stays on disk for repository readers. Sphinx skips its
  "not included in any toctree" check for any file some page `include`s,
  which is why the remaining `internal/*.md` need no marker (their shims
  still exist); removing this one's shim would have tripped that check under
  `-W`, so `internal/CZM_PLAN.md` is listed in `exclude_patterns` in
  `docs/conf.py` with the reasoning recorded there. No user-facing content
  is lost: nothing in the published docs linked to it.
- The dead `export` optional-dependency extra (`meshio` was never
  imported; native `.inp`/VTK writers need no extra).

### Numerical results
- **Thermal residual stress (issue #273, Stage 1)**: opt-in and off by
  default (`delta_T = 0.0`), so every existing result — the validation
  ledger included — is byte-identical. When it is switched on the CLT
  numbers move, as intended and as measured: on an IM7/8552
  quasi-isotropic `[0/45/-45/90]s` wrinkled coupon (graded, A = 0.5 mm,
  λ = 16 mm, compression) a `delta_T = -155` cure cool-down adds
  **+34.3 MPa** of transverse tension to every ply — 55 % of
  `Yt = 62.3 MPa` — and takes the CLT first-ply-failure load factor from
  173.3 to 3.62 (**−97.9 %**), with the critical mode flipping from
  `matrix_compression` to `matrix_tension`. The reference mechanical
  resultant the pipeline uses is deliberately small, so the thermal term
  dominates; that is precisely why omitting it from a run that asks for
  it would be a wrong number rather than a small one. The closed-form
  `analytical_knockdown` is unchanged (Budiansky–Fleck has no
  temperature term).
- **Compaction Vf gradient (issue #379, Part B)**: opt-in and off by
  default, so every existing result — the ledger included — is unchanged.
  When it is switched on for a `tool_flat` run the FE numbers move, as
  intended and as measured: on a 24-ply UD two-caul case (`tool_flat`,
  `surface_pocket_side="both"`, A = 0.25 mm, IM7/8552, 40 × 4 mm domain)
  `modulus_retention_global` goes 0.937591 with the binary surface pockets
  to 0.944565 with the gradient (+0.006974, +0.744 %) — the compacted crest
  band stiffens more than the resin-rich trough softens, and the
  continuous field replaces a binary neat-resin tag. Against a wrinkle with
  no trough treatment at all (0.957389) the gradient is 0.012824 *softer*,
  so it lands between the two, as the physics implies. 64 of 1920 elements
  saturate at the `vf_max = 0.75` cap at that amplitude.
- **Penetration gate × multi-wrinkle (issue #342)**: with a
  `penetration_gate` preset and the geometry supplied via
  `AnalysisConfig.wrinkles`, the gate previously took its angle from the
  wrinkle specs but its penetration `D/T` from the leftover scalar
  `cfg.amplitude` (typically the unused 0.366 default) — a silently
  plausible wrong knockdown (0.98 instead of 0.64 on the issue's repro).
  The gate now evaluates per spec — `theta_i = arctan(2πA_i/λ_i)`,
  `D_i/T = A_i/T`, and `z_i = (ply_interface+1)/n_plies` through the
  position factor `P(z)` (`cfg.wrinkle_z_position` is a scalar-path
  parameter and is ignored when specs are present) — and returns the
  weakest-link (minimum) knockdown over the wrinkles. Scalar-config gate
  results are unchanged (pinned ledger baselines show zero drift); any
  gate × `wrinkles` configuration returns different (correct) values.
- **LaRC05 / Puck last-bit normalization (issue #299)**: the scalar
  `evaluate()` paths now square via an explicit product (`x * x`)
  instead of `x ** 2` — scalar `np.float64` pow routes through libm and
  could land 1 ULP away from the exact product the vectorized field
  path computes. Failure indices from these two criteria may therefore
  shift by at most one floating-point ULP (≈ 1e-16 relative) toward the
  exactly-rounded value; no physical or tolerance-visible change.
- **Linear-buckling microbuckling knockdown**: with the eigensolve
  corrected (indefinite `-K_geo` handled via the symmetric-definite
  pencil), the bifurcation load of the homogenised ply-mesh *rises* with
  the wrinkle (tilted fibres carry less destabilising axial pre-stress;
  e.g. the Li 20 mm coupon goes pristine λ ≈ 8.30 → amplitude-0.6 wrinkle
  λ ≈ 8.65), so `microbuckling_knockdown` returns ≈ 1.0 (no knockdown)
  rather than the spurious sub-1.0 values the old indefinite-`M` solve
  produced. This sharpens the documented negative finding (item D.4): the
  linear eigenvalue gets the wrinkle-knockdown *sign* wrong, which is why
  the UD wrinkle knockdown is taken from the penetration gate. No
  production prediction path consumes `microbuckling_knockdown`, so no
  user-facing knockdown changes.
- **Penetration gate**: when `AnalysisConfig.penetration_gate` is set to
  a `GateParameters` preset, `analytical_knockdown` (and
  `analytical_strength_MPa`) are computed from the two-parameter
  (θ, D/T, z) gate instead of Budiansky–Fleck, so UD configurations
  return different (calibrated) knockdowns. The default
  `penetration_gate=None` preserves previous results bit-for-bit.
- **Graded compression `decay_floor`**: configurations that set
  `decay_floor` under compression now produce different (correct)
  knockdowns. The default `decay_floor=0.0` preserves previous results
  bit-for-bit.
- **Multi-wrinkle fibre angles**: fibre-misalignment fields now derive
  from the slope of the composed displacement field ("compose then
  differentiate"). FE results shift for dual-wrinkle morphologies
  (`stack`/`convex`/`concave`) wherever through-thickness decay < 1 or
  wrinkles overlap; single-wrinkle results are unchanged. Analytical
  predictions are unaffected.
- **Dual-wrinkle mesh amplitude (issue #305)**: the `stack`/`convex`/
  `concave` FE meshes previously peaked at up to `2A` because each of the
  two summed constituents carried the full amplitude `A`. Each constituent
  is now half amplitude, so the in-phase `stack` mesh peaks at exactly `A`
  and its meshed fibre angle drops to the analytical
  `arctan(2*pi*A/lambda)` (roughly halved). FE-derived quantities (fibre
  angles, FE knockdown, stiffness retention) shift for these three
  morphologies; single-wrinkle (`uniform`/`graded`) and explicit
  `WrinkleSpec` multi-wrinkle configurations are unchanged, and analytical
  predictions (which already used the configured `A`) are unaffected.

## [1.0.0]

Initial public release: analytical Budiansky–Fleck knockdown plus a 3-D
finite-element pipeline with LaRC05/Hashin/Puck ply failure and
cohesive-zone delamination; five wrinkle morphologies; the material
library; JSON/CSV/Abaqus/VTK export; a command-line interface; and the
Streamlit web application.

[Unreleased]: https://github.com/elhajjar1/wrinkleFE/compare/v1.6.0...HEAD
[1.6.0]: https://github.com/elhajjar1/wrinkleFE/releases/tag/v1.6.0
[1.5.0]: https://github.com/elhajjar1/wrinkleFE/releases/tag/v1.5.0
[1.4.0]: https://github.com/elhajjar1/wrinkleFE/releases/tag/v1.4.0
[1.2.0]: https://github.com/elhajjar1/wrinkleFE/releases/tag/v1.2.0
[1.0.0]: https://github.com/elhajjar1/wrinkleFE/releases/tag/v1.0.0
