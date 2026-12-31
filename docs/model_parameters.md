# Model parameters

Every constant that the closed-form (analytical) models use and that is
not read from the material card, in one place: its value, where it lives
in the code, what it was fitted on or where it comes from, and whether it
is specific to a material system.

`tests/test_model_parameters_doc.py` evaluates each **Code** expression
and checks it against the **Value** column, so this page cannot drift from
the code. A change to any of these values is a change to the predictions;
record it under "Numerical results" in the changelog.

**Material-specific** means the value was fitted to tests on particular
material systems and may need recalibration for another; such a value
should be treated as a default, not a property of composites in general.

## Wrinkle morphology

| Parameter | Symbol | Value | Code | Fitted on or source | Material-specific |
|---|---|---|---|---|---|
| Morphology-factor asymmetry, compression | $\alpha$ | 0.288 | `wrinklefe.core.morphology._LOADING_PARAMS["compression"]["alpha_asym"]` | calibrated from wavy plate theory (`wrinklefe.core.morphology`); used for the dual-wrinkle cases of Elhajjar (2025) | yes |
| Plies in the linear transition of a tool-flat wrinkle (default) | | 2 | `wrinklefe.analysis.AnalysisConfig().surface_transition_plies` | modelling choice | no |

The morphology factor is $M_f = \exp(-\alpha \sin\varphi)$, with $\varphi$
the phase offset between two wrinkles: 1 for stack, 0.75 for convex and
1.33 for concave.

## Compression: kink-band model

| Parameter | Symbol | Value | Code | Fitted on or source | Material-specific |
|---|---|---|---|---|---|
| Critical shear strain with no lateral support | $\gamma_0$ | 0.032 | `wrinklefe.analysis._GAMMA_Y_UD` | multidirectional carbon/epoxy compression tests (validation Datasets A and C) | yes |
| Confinement coefficient | $a$ | 0.05 | `wrinklefe.analysis._ALPHA_CONF` | as $\gamma_0$ | yes |
| Penalty per extra contiguous 0° ply | $b$ | 0.01 | `wrinklefe.analysis._BETA_BLOCK` | as $\gamma_0$ | yes |
| Lower limit of the multidirectional critical strain | $\gamma_0/2$ | 0.016 | `wrinklefe.analysis._GAMMA_Y_FLOOR` | as $\gamma_0$ | yes |
| Share of 0° plies at which the blend towards the UD strain budget starts | | 0.4 | `wrinklefe.analysis._UD_BLEND_START` | not fitted: the largest share among the multidirectional validation laminates | no |
| Share of 0° plies at which the blend towards the UD strain budget ends | | 0.875 | `wrinklefe.analysis._UD_BLEND_END` | not fitted: 7 of 8 plies, just below the only near-UD validation laminate (16 of 18, 88.9%) | no |
| Share of 0° plies above which a laminate is UD-dominated | | 0.75 | `wrinklefe.analysis._UD_DOMINATED_FRACTION` | chosen from the validation laminates (none lies between 40% and 89% of 0° plies); since issue #569 a classification for the scope of the penetration gate only, no longer a switch in the strain budget | no |

For unidirectional and near-unidirectional laminates (from 87.5% 0°
plies) on the peak-angle path the critical shear strain is read from the
material card, $\gamma_\text{UD} = S_{12}/X_c$, and takes no constant from
this page. Between 40% and 87.5% it is blended linearly with the layup
value above, and on the `graded` path the block penalty $b$ fades out
over the same range (issue #569, [theory](theory.md) §2.2). The two ends
of that range are set by a gap in the validation data, not by data: no
validation laminate has between 40% and 88.9% 0° plies, so every
validation case keeps its value and nothing tests the values in between.

## Compression: eccentric-column bending bound

| Parameter | Symbol | Value | Code | Fitted on or source | Material-specific |
|---|---|---|---|---|---|
| Load-path eccentricity above which a case is bending-dominated | $e/t_0$ | 0.1 | `wrinklefe.core.eccentricity.ECCENTRICITY_REGIME_THRESHOLD` | chosen from the validation data (Dataset A errors cross zero near 0.10) | no |
| Surface displacement, as a share of $e$, that makes a wave whole-thickness | | 0.5 | `wrinklefe.core.eccentricity.WHOLE_THICKNESS_SURFACE_FRACTION` | modelling choice | no |

The bound $\mathrm{KD}_\text{bend} = (t_c/t_0)/(1 + 6e/t_c)$ has no fitted
constant: the 6 is the section modulus of a rectangular section,
$I/(t_c/2) = t_c^2/6$ per unit width.

## Tension: two-mechanism model

| Parameter | Symbol | Value | Code | Fitted on or source | Material-specific |
|---|---|---|---|---|---|
| Reference mode II fracture toughness in the in-situ shear strength | $G_\text{II}^\text{ref}$ | 1.0 N/mm | `wrinklefe.analysis._GIIC_REF` | of the order of carbon/epoxy prepregs; one value for every material | yes |

The in-situ transverse strength $Y_t^\text{is} = 1.12\sqrt{2}\,Y_t$ is the
thin-ply value of Pinho et al. (2005) and has no fitted constant.

**Sensitivity of the validation to $G_\text{II}^\text{ref}$.** On the 24
pooled tension cases (validation Datasets B, C, I and M), halving it to
0.5 N/mm leaves 15 of the 24 within ±20% of the measurement instead of
19, all four of those that leave the band on the conservative side;
doubling it to 2.0 N/mm puts 20 within but makes 11 predictions unsafe
instead of 7. Neither change makes any prediction more than 20% unsafe.
(Before issue #567 lowered the `graded` tension predictions the
baseline was 21 within and 8 unsafe.)
The unidirectional coupons do not respond: their thick 0° block takes the
lamina strength $S_{12}$, which bounds the in-situ value from below.

## Unidirectional penetration-depth model

Two fitted presets, each on one S-glass/epoxy prepreg cured by one route.
Both are material- and process-specific. Applied without refitting to
ten unidirectional carbon cases, the vacuum-bag preset over-predicts the
strength on all ten (by up to 179%) and the molded preset on none (it
under-predicts by up to 82%).

| Parameter | Symbol | Value | Code | Fitted on or source | Material-specific |
|---|---|---|---|---|---|
| Angle scale, molded preset | $\gamma_g$ | 0.0408 | `wrinklefe.core.penetration_gate.GATE_LI2024_MOULDED.gamma_Y` | Li et al. (2024), molded S-glass/epoxy | yes |
| Penetration at full effect, molded preset | $d_0$ | 0.3072 | `wrinklefe.core.penetration_gate.GATE_LI2024_MOULDED.dt0` | as above | yes |
| Penetration exponent, molded preset | $p$ | 0.237 | `wrinklefe.core.penetration_gate.GATE_LI2024_MOULDED.p` | as above | yes |
| Angle scale, vacuum-bag preset | $\gamma_g$ | 0.6215 | `wrinklefe.core.penetration_gate.GATE_LI2025_VACBAG.gamma_Y` | Li et al. (2025), vacuum-bag S-glass/epoxy | yes |
| Penetration at full effect, vacuum-bag preset | $d_0$ | 0.122 | `wrinklefe.core.penetration_gate.GATE_LI2025_VACBAG.dt0` | as above | yes |
| Penetration exponent, vacuum-bag preset | $p$ | 4.31 | `wrinklefe.core.penetration_gate.GATE_LI2025_VACBAG.p` | as above | yes |
| Through-thickness position exponent, vacuum-bag preset | $q$ | 5.26 | `wrinklefe.core.penetration_gate.GATE_LI2025_VACBAG.position_q` | one pair of specimens (Li et al. 2025) | yes |

The molded preset has no position term ($P = 1$). It was refitted in
December 2026, when the knockdowns of Li et al. (2024) were put on the
pristine strength the source papers give (1216 MPa, the prepreg
supplier's value on 2 mm coupons) in place of 830 MPa, a value in
neither paper; before, its three constants were 0.2577, 0.0938 and 0.59.
Its $d_0$ of 0.3072 is above the deepest wrinkle it was fitted to
($D/T$ = 0.105), so the depth at which the full effect is reached is
extrapolated.

## Validation margins (regime factors)

| Parameter | Symbol | Value | Code | Fitted on or source | Material-specific |
|---|---|---|---|---|---|
| Coverage of the margin (one minus the quantile) | | 0.95 | `wrinklefe.core.margins.COVERAGE` | choice | no |
| Components of the Gaussian mixture | | 2 | `wrinklefe.core.margins.N_COMPONENTS` | choice, after Elhajjar (2025) | no |
| Lower limit of a component's standard deviation, in $\ln r$ | | 0.05 | `wrinklefe.core.margins.SIGMA_FLOOR` | order of the coupon-to-coupon scatter of a strength | no |
| Fewest cases for which a margin is reported | | 10 | `wrinklefe.core.margins.MIN_CASES` | two per free parameter of the mixture | no |
| Share of 0° plies above which a regime is UD-dominated | | 0.75 | `wrinklefe.core.margins.UD_DOMINATED_FRACTION` | the cut the kink-band model used until issue #569; any cut between 40% and 89% sorts the validation cases the same way | no |

The mixture is fitted to $\ln r$, the logarithm of the measured over
predicted knockdown, by maximum likelihood with the
expectation–maximization algorithm. It is started from every split of the
sorted residuals into two contiguous groups of at least two, and the fit
with the highest likelihood is kept, so the same residuals always give the
same margin.

The margin of a regime is a factor on the knockdown for that model,
loading and laminate class (layup), never above 1. The factors themselves
are fitted, not fixed: `python scripts/fit_margins.py` refits them from the
non-quarantined cases of the validation ledger, and the current table is in
[Interpreting results](interpreting_results.md), section
"`validation_margin`". Where a regime has fewer than ten cases no factor is
given, and the bias (mean measured over predicted knockdown), the
coefficient of variation and the smallest ratio of its cases are the
better summary of how far a prediction can be trusted.

## Analysis length

| Parameter | Symbol | Value | Code | Fitted on or source | Material-specific |
|---|---|---|---|---|---|
| Window about a single wrinkle for the graded strength average and the load-path eccentricity, in wavelengths | $L_s/\lambda$ | 3 | `wrinklefe.core.wrinkle.CLOSED_FORM_WINDOW_WAVELENGTHS` | not fitted: the default model length, at which every validation case on these two paths was run; no other window has been compared with a measurement | no |
| Default model length, in wavelengths | $L/\lambda$ | 3 | `wrinklefe.analysis.AnalysisConfig(wavelength=1.0).domain_length` | modelling choice; the FE mesh length and the gauge length of the closed-form modulus knockdown, which depends on it | no |

Since issue #564 the model length `domain_length` no longer sets the
closed-form strength of a single wrinkle. The graded average rises
towards 1 with the length it is taken over, so it is taken over the
fixed window in the first row, and the load line of the eccentricity
joins the two ends of the same window. A multi-wrinkle layout is still
measured between the ends of the model for its eccentricity.

The through-thickness decay length of the graded profile average is
$s = \max(\lambda/2, A)$, a formula with no fitted constant.

## Scope of the calibration data

The constants on this page were fitted, and the predictions validated, on
flat prepreg coupons containing embedded wrinkles or whole-thickness waves.
Two kinds of specimen in the validation ledger fall outside that scope:

- **Stitched fabric made by wet layup** (Dataset L, Krishnappa and
  Gururaja 2024; quarantined, issue #445). The laminate differs in fiber
  architecture and quality (fiber volume fraction 0.46, porosity 4.2%,
  stitching micro-wrinkles in every ply), which no model represents, and
  its pristine coupons bent 15% in test against the 10% that ASTM D6641
  allows, so each knockdown measures laminate quality and the test as well
  as the wrinkle. Its cases are scored but kept out of the pooled counts
  and of the validation margins. See [Interpreting results](interpreting_results.md),
  section "`manufacturing_process`".
- **One-sided surface troughs** (Dataset H, Shi et al. 2025). The
  misalignment decays to nothing at the flat tool face and the trough
  bends the laminate; a model that reads the misalignment angle
  represents neither, and the source does not report how the trough
  decays through the thickness, so that geometry has to be assumed. The
  cases are scored with the `tool_flat` morphology, a recipe set after
  their errors were known (issue #461), and the kink-band model is up to
  71% conservative on them. See [Interpreting results](interpreting_results.md),
  section "One-sided surface troughs".
