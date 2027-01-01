# Model parameters

Every constant that the closed-form (analytical) models use and that is
not read from the material card, in one place: its value, where it lives
in the code, what it was set on or where it comes from, and whether it
is specific to a material system.

`tests/test_model_parameters_doc.py` evaluates each **Code** expression
and checks it against the **Value** column, so this page cannot drift from
the code. A change to any of these values is a change to the predictions;
record it under "Numerical results" in the changelog.

**Set on** says which data the value was chosen or fitted on. "Fitted" is
used only where the fit is documented and can be repeated. A value that was
chosen by comparison with test data, with no record of a fit, says so.

**Material-specific** means the value was set on tests of particular
material systems and may need recalibration for another; such a value
should be treated as a default, not a property of composites in general.

## Wrinkle morphology

| Parameter | Symbol | Value | Code | Set on, or source | Material-specific |
|---|---|---|---|---|---|
| Morphology-factor asymmetry, compression | $\alpha$ | 0.288 | `wrinklefe.core.morphology._LOADING_PARAMS["compression"]["alpha_asym"]` | in the package since version 1.0, there attributed to wavy plate theory; neither a derivation nor a fit is documented | not known |
| Morphology-factor asymmetry, tension (reported angle and damage index only) | | 0.033 | `wrinklefe.core.morphology._LOADING_PARAMS["tension"]["alpha_asym"]` | as above | not known |
| Morphology-factor offset, tension (reported angle and damage index only) | | 0.183 | `wrinklefe.core.morphology._LOADING_PARAMS["tension"]["alpha_offset"]` | as above | not known |
| Plies in the linear transition of a tool-flat wrinkle (default) | | 2 | `wrinklefe.analysis.AnalysisConfig().surface_transition_plies` | modelling choice | no |
| Envelope of an embedded wrinkle or a wave (default) | $w$ | 12 mm | `wrinklefe.analysis.AnalysisConfig().width` | an input with a fixed default, which does not follow the wavelength; no validation case uses the default (see "Constants of the validation data") | no |

In compression the morphology factor is $M_f = \exp(-\alpha \sin\varphi)$,
with $\varphi$ the phase offset between two wrinkles: 1 for stack, 0.75 for
convex and 1.33 for concave. The tension knockdown does not read the factor.
It acts on the dual-wrinkle options and on a list of wrinkles with phase
offsets (`AnalysisConfig.wrinkles`) only, and no closed-form prediction of
the validation ledger uses either: the four "convex" and "concave"
laminates it used to be compared with (Dataset D) are surface humps and
dents and are now modelled as such.

The shapes `rod`, `dent`, `hump` and `strip` add no constant: their section
and their weights follow from the height, the length and the ply positions
([theory](theory.md) §1.1, §2.5 and §3). Two choices in them are not
measured. In tension the waviness of a rod wrinkle and a dent fades over the
length of the bump or to the far face, whichever is nearer, and that of a
hump over at most half the thickness. And the envelope of a bump is its own
length.

## Compression: kink-band model

| Parameter | Symbol | Value | Code | Set on, or source | Material-specific |
|---|---|---|---|---|---|
| Critical shear strain with no lateral support | $\gamma_0$ | 0.032 | `wrinklefe.analysis._GAMMA_Y_UD` | a rounded value chosen by comparison with compression strengths of the two carbon/epoxy laminates of Datasets A and C; no fit is documented (see below) | yes |
| Confinement coefficient | $a$ | 0.05 | `wrinklefe.analysis._ALPHA_CONF` | as $\gamma_0$ | yes |
| Penalty per extra contiguous 0° ply | $b$ | 0.01 | `wrinklefe.analysis._BETA_BLOCK` | a rounded value chosen by comparison with the three compression strengths of Dataset C, with the errors on Datasets A and D held within set limits | yes |
| Lower limit of the multidirectional critical strain | $\gamma_0/2$ | 0.016 | `wrinklefe.analysis._GAMMA_Y_FLOOR` | half of $\gamma_0$, a choice that keeps a long 0° block from driving the strain to zero | yes |
| Share of 0° plies at which the blend towards the UD strain budget starts | | 0.4 | `wrinklefe.analysis._UD_BLEND_START` | not fitted: the largest share among the multidirectional validation laminates | no |
| Share of 0° plies at which the blend towards the UD strain budget ends | | 0.875 | `wrinklefe.analysis._UD_BLEND_END` | not fitted: 7 of 8 plies, just below the only near-UD validation laminate (16 of 18, 88.9%) | no |
| Share of 0° plies above which a laminate is UD-dominated | | 0.75 | `wrinklefe.analysis._UD_DOMINATED_FRACTION` | chosen from the validation laminates (none lies between 40% and 89% of 0° plies); since issue #569 a classification for the scope of the penetration gate only, no longer a switch in the strain budget | no |

**What $\gamma_0$, $a$ and $b$ were set on.** $\gamma_0$ and $a$ date from
version 1.0 and $b$ from May 2026, when it lowered the mean absolute error
on Dataset C's three compression strengths from 0.241 to 0.224 and raised
those on Datasets A and D by 0.004 and 0.017. The strengths of Dataset A
they were compared with then are not the 30 coupon strengths in the ledger
now: they were recorded as midpoints of groups of points, do not match the
source's figure, and their origin is not established. The geometry of all
three datasets, and the stiffness of a ±45° ply, have been corrected since.
The constants were **not** set again. On the corrected data a change of any
one of them by 25% leaves the number of compression cases within ±20% at 37
of 52 and moves the mean error by at most 0.7 points, because the bending
bound, which has no constant, governs 36 of them.

For unidirectional and near-unidirectional laminates (from 87.5% 0°
plies) on the peak-angle path the critical shear strain is read from the
material card, $\gamma_\text{UD} = S_{12}/X_c$, and takes no constant from
this page. Between 40% and 87.5% it is blended linearly with the layup
value above, and on the profile-averaged path (`graded`, `rod`, `dent`,
`hump`) the block penalty $b$ fades out over the same range (issue #569, [theory](theory.md) §2.2). The two ends
of that range are set by a gap in the validation data, not by data: no
validation laminate has between 40% and 88.9% 0° plies, so every
validation case keeps its value and nothing tests the values in between.

## Compression: eccentric-column bending bound

| Parameter | Symbol | Value | Code | Set on, or source | Material-specific |
|---|---|---|---|---|---|
| Load-path eccentricity above which a result is flagged bending-dominated | $e/t_0$ | 0.1 | `wrinklefe.core.eccentricity.ECCENTRICITY_REGIME_THRESHOLD` | chosen in the study of issue #439, where the kink band alone began to miss by more than 15% on the unsafe side (on the values Dataset A had then); a reporting flag that changes no knockdown | no |
| Surface displacement, as a share of $e$, that makes a wave whole-thickness | | 0.5 | `wrinklefe.core.eccentricity.WHOLE_THICKNESS_SURFACE_FRACTION` | modelling choice | no |
| Height of a hump, as a share of the thickness, above which its bound is held at 0.75 | $h/t_0$ | 0.5 | `wrinklefe.core.eccentricity.HUMP_BOUND_HEIGHT` | the height at which $(1+h/t_0)^2/(1+4h/t_0)$ is lowest | no |

The bound $\mathrm{KD}_\text{bend} = (t_c/t_0)/(1 + 6e/t_c)$ has no fitted
constant: the 6 is the section modulus of a rectangular section,
$I/(t_c/2) = t_c^2/6$ per unit width. $t_c$ and $e$ follow from the height
of the wrinkle ([theory](theory.md) §2.5). It is compared at any
eccentricity, for a whole-thickness wave, a wrinkle over a rod, a dent and
a hump.

## Tension: two-mechanism model

| Parameter | Symbol | Value | Code | Set on, or source | Material-specific |
|---|---|---|---|---|---|
| Reference mode II fracture toughness in the in-situ shear strength | $G_\text{II}^\text{ref}$ | 1.0 N/mm | `wrinklefe.analysis._GIIC_REF` | assumed; one value for every material, because measured values scatter widely | yes: a property of the material, held at one value |
| Upper limit of the ratio of interlaminar tension to transverse strength in the out-of-plane mechanism | $\sigma_{33}/Y_t$ | 1 | `wrinklefe.analysis._SIGMA33_RATIO_LIMIT` | assumed: a delaminated ply can still carry load in its plane | no |

The in-situ transverse strength $Y_t^\text{is} = 1.12\sqrt{2}\,Y_t$ is the
thick-ply value for an embedded ply of Pinho et al. (2005) and has no fitted
constant.

**Sensitivity of the validation to $G_\text{II}^\text{ref}$.** Of the 48
pooled tension cases (validation Datasets B, C, I, J and M) 42 are within
±20% of the measurement. Halving it to 0.5 N/mm leaves 38, all four of
those that leave the band on the conservative side; doubling it to 2.0 N/mm
puts 44 within but makes 17 predictions unsafe instead of 13. Neither change
makes any prediction more than 20% unsafe. The unidirectional coupons do
not respond: their thick 0° block takes the lamina strength $S_{12}$, which
bounds the in-situ value from below.

**What the cap on $\sigma_{33}/Y_t$ is worth.** It holds the out-of-plane
knockdown of a 0° ply at $1/\sqrt{2}$ or above. Without it 18 instead of 42
of the 48 pooled tension cases lie within ±20%. The other 30 are all
predicted too low, by up to 79%.

## Unidirectional penetration-depth model

Two presets fitted by least squares, each on one S-glass/epoxy prepreg
cured by one route.
Both are material- and process-specific. Applied without refitting to
ten unidirectional carbon cases, the vacuum-bag preset over-predicts the
strength on all ten (by up to 179%) and the molded preset on none (it
under-predicts by up to 82%).

| Parameter | Symbol | Value | Code | Set on, or source | Material-specific |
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

| Parameter | Symbol | Value | Code | Set on, or source | Material-specific |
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

The margin of a regime describes how far the predictions of that model,
loading and laminate class (layup) missed on the validation cases, as a
factor that is never above 1. It is not a correction to apply to a
prediction and not a design margin. The factors themselves
are fitted, not fixed: `python scripts/fit_margins.py` refits them from the
non-quarantined cases of the validation ledger, and the current table is in
[Interpreting results](interpreting_results.md), section
"`validation_margin`". Where a regime has fewer than ten cases no factor is
given, and the bias (mean measured over predicted knockdown), the
coefficient of variation and the smallest ratio of its cases are the
better summary of how far a prediction can be trusted.

## Analysis length

| Parameter | Symbol | Value | Code | Set on, or source | Material-specific |
|---|---|---|---|---|---|
| Window about a single wrinkle for the average over the wrinkle profile, in wavelengths | $L_s/\lambda$ | 3 | `wrinklefe.core.wrinkle.CLOSED_FORM_WINDOW_WAVELENGTHS` | not fitted: the default model length, at which every validation case on this path was run; windows of 2 and 5 wavelengths give 80 and 78 of the 100 pooled cases within ±20%, against 79 | no |
| Points of that average (trapezoid rule) | | 6001 | `wrinklefe.analysis._N_STRENGTH_PTS` | numerical: within about 2e-6 of the converged average on the validation cases | no |
| Default model length, in wavelengths | $L/\lambda$ | 3 | `wrinklefe.analysis.AnalysisConfig(wavelength=1.0).domain_length` | modelling choice; the FE mesh length and the gauge length of the closed-form modulus knockdown, which depends on it | no |

Since issue #564 the model length `domain_length` no longer sets the
closed-form strength of a single wrinkle. The average over the profile
rises towards 1 with the length it is taken over, so it is taken over the
fixed window in the first row. The load-path eccentricity is measured from
the flat laminate, so no length enters it; the window only bounds the
stretch that is searched for the largest offset. A multi-wrinkle layout is
searched over the whole model.

The through-thickness decay length is $s = \max(\lambda/2, A)$, a formula
with no fitted constant. The weight around it is Gaussian in compression
and linear in tension.

## Constants of the validation data, not of the models

The lengths of the 60 wrinkles of Datasets A and B are not reported and are
estimated from their heights in the ledger, $\ell = 3.77\,h^{0.52}$ (mm).
The exponent is a least-squares fit to 24 measured wrinkles of the ledger
(the six rod-made sizes of Dataset M and the 18 strip-made ones of Dataset
L), with a standard error of 0.10; 3.77 is the coefficient of the rods. A
test recomputes both. The package does not use this relation:
`wrinklefe.analysis.estimate_wavelength_from_amplitude` holds an older rule
that rests on no recorded measurement. A length is an input you should
measure.

The envelopes of the pooled cases are assumed: 0.75 wavelengths for the
embedded wrinkles (Dataset C) and one wavelength for the waves through the
whole thickness (Datasets J and K), whose knockdown does not depend on it.
The envelope is set by the user (`width`), and the knockdown of an embedded
wrinkle in compression depends on it.

## Scope of the data

The predictions are compared with tests on flat prepreg coupons that carry
an embedded wrinkle, a whole-thickness wave, a wrinkle made over a rod, a
surface dent or hump, or wrinkles over internal strips
([Interpreting results](interpreting_results.md)). One dataset of the ledger
falls outside that scope:

- **Stitched fabric made by wet layup** (Dataset L, Krishnappa and
  Gururaja 2024; quarantined, issue #445). The laminate differs in fiber
  architecture and quality (fiber volume fraction 0.46, porosity 4.2%,
  stitching micro-wrinkles in every ply), which no model represents, and
  its pristine coupons bent 15% in test against the 10% that ASTM D6641
  allows, so each knockdown measures laminate quality and the test as well
  as the wrinkle. Its cases are scored but kept out of the pooled counts
  and of the validation margins. See [Interpreting results](interpreting_results.md),
  section "`manufacturing_process`".

Three limits of what is inside the scope:

- **Surface dents** rest on two studies that share a layup, a coupon size
  and the nominal depths (Datasets D and H), **humps** on two coupons, and
  **strips** on one coupon, in tension only.
- **The fading through the thickness** was not measured on any rod-made
  coupon, and the length is estimated for 60 of the 73.
- The shapes, the use of the bending bound for bumps at one face and the
  distances the waviness fades over were chosen with the measured strengths
  known. The comparison is a retrospective benchmark, not a blind test.
