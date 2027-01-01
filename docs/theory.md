# Theory: physics & mechanics

This page is the mechanics reference behind WrinkleFE: how a wrinkle's
geometry is turned into a strength and stiffness knockdown under in-plane
compression or tension, what each model assumes, and where each one applies. It mirrors the implementation
in `src/wrinklefe/` (with the controlling functions named inline) so the
documented physics and the code cannot drift.

WrinkleFE separates the problem into a **fast analytical screen** and an
optional **3-D finite-element solve**, both driven by one
{class}`~wrinklefe.analysis.AnalysisConfig`. The guiding split:

- **Multidirectional laminates** are governed by *fibre-scale kinking
  (compression)* or *competing matrix-cracking and delamination mechanisms
  (tension)*, which depend mainly on the peak fibre-misalignment angle.
  Use the angle-based analytical models.
- **Unidirectional laminates** show a strong dependence on how deep the
  wrinkle penetrates the thickness *at a fixed angle* — an effect the
  angle-only models cannot capture (they are scale-invariant). Use the
  penetration gate on the material it was calibrated on (§6).

## 1. Wrinkle kinematics

A wrinkle is an out-of-plane ripple of the plies. The canonical profile
(`core/wrinkle.py`, {class}`~wrinklefe.core.wrinkle.GaussianSinusoidal`)
is a sinusoidal carrier under a Gaussian envelope:

$$
z(x) = A \, \exp\!\left(-\frac{(x-x_0)^2}{w^2}\right)\, \cos\!\left(\frac{2\pi (x-x_0)}{\lambda}\right)
$$

where $A$ is the **half-amplitude** (peak displacement of the wrinkled
mid-surface from the flat reference; peak-to-trough height is $2A$),
$\lambda$ the wavelength (crest-to-crest period), $w$ the longitudinal
envelope decay length, and $x_0$ the crest position. Other profiles
(rectangular/tapered, triangular, pure-sinusoidal, Gaussian bump) share
the same $(A, \lambda, w)$ contract; see the
{class}`~wrinklefe.core.wrinkle.WrinkleProfile` docstrings.

The local fibre-misalignment angle is the profile slope,
$\theta(x) = \arctan\!\big(\mathrm{d}z/\mathrm{d}x\big)$. The analytical
models reduce the wrinkle to a single **peak misalignment angle** using
the closed form for a pure cosine:

$$
\theta_{\max} = \arctan\!\left(\frac{2\pi A}{\lambda}\right)
$$

This deliberately uses the *un-attenuated* amplitude $A$ (not the
envelope-reduced numerical maximum), so that the angle follows from the
height and the length of a wrinkle, which are what tests report, and not
from an envelope that they rarely do.

For unidirectional laminates a second geometric measure matters — the
**through-thickness penetration**

$$
D/T = \frac{A}{T}, \qquad T = n_\text{plies}\, t_\text{ply}
$$

i.e. how far the wrinkle reaches through the laminate thickness $T$.

### 1.1 Shape through the thickness

The profile above is the displacement of the most wrinkled ply. The
**morphology** says how it varies through the thickness, and that decides
which plies are misaligned and whether the section bends. The closed form
has six single-wrinkle shapes (`core/morphology.py`):

| `morphology` | Shape | `amplitude` | `wavelength` | Largest at | Outer faces |
|---|---|---|---|---|---|
| `uniform` | wave through the whole thickness | half the trough-to-crest height | wave length | every ply | both follow the wave |
| `graded` | embedded wrinkle | half the height | wave length | `wrinkle_z_position` (mid-thickness) | both flat |
| `rod` | wrinkle over a rod: the plies arch over a resin pocket at the tool face | the full height $h$ | $2\ell$ | `wrinkled_face` | one filled with resin; the other flat, or following with `decay_floor` of $h$ |
| `dent` | surface dent | the full depth $h$ | $2\ell$ | `wrinkled_face` | one pushed in, the other flat |
| `hump` | surface hump | the full height $h$ | $2\ell$ | `wrinkled_face` | one pushed out, the other flat |
| `strip` | wrinkle over an internal strip, `strip_plies_above` plies below a face | half the height | bump length | the ply on the strip | flat below the strip; the face above bulges by `decay_floor` |

A rod, a dent and a hump are single **bumps**: a sine of height $h$ that
rises and falls once over the length $\ell$. Written with the profile
above, that is an amplitude $h$ and a wavelength $2\ell$, which gives the
peak angle $\arctan(\pi h/\ell)$ of the bump's flank, and an envelope of
$\ell$ (`AnalysisConfig.envelope_width`; the `width` field is not read).
These four shapes have a closed form only. The finite-element path refuses
them, because it has no mesh of the same geometry; `tool_flat` is the
nearest one it can mesh. `tool_flat` on the analytical path is read as
`uniform`, at its peak angle.

## 2. Compression — Budiansky–Fleck kink-band

Under axial compression a wavy 0° ply fails by **fibre kink-banding**:
the misaligned fibres rotate, the matrix shears, and a band of buckled
fibres forms. The Budiansky–Fleck model gives the kink-band knockdown as
a function of the misalignment angle and the matrix shear-yield strain.
WrinkleFE wraps it in a *Classical-Lamination-Theory (CLT) stiffness
weighting* so it applies to real layups (`wrinklefe.analysis`,
`WrinkleAnalysis._compute_analytical`):

$$
\mathrm{KD}_\text{lam} = f_0\, \mathrm{KD}_\text{BF} + (1 - f_0),
\qquad
\mathrm{KD}_\text{BF} = \frac{1}{1 + r + c_\text{AF}\, r^2},
\quad r = \frac{\theta_\text{eff}}{\gamma_{Y,\text{eff}}}
$$

with $\theta_\text{eff} = M_f\, \theta_{\max}$ (morphology factor folded
in, §2.3). The denominator is the Argon–Fleck quadratic extension; its
coefficient $c_\text{AF}$ (`kink_band_quadratic_coeff`) defaults to **0**,
recovering the classical *linear* Budiansky–Fleck floor
$\mathrm{KD}_\text{BF} = 1/(1 + \theta_\text{eff}/\gamma_{Y,\text{eff}})$.

### 2.1 CLT stiffness weighting $f_0$

Only the 0° plies kink; off-axis plies carry through at full strength and
redistribute load. $f_0$ is the **axial-stiffness fraction** carried by
the 0° plies, not a simple ply count:

$$
f_0 = \frac{n_0\,Q^{0}_{11}}{n_0\,Q^{0}_{11} + n_{45}\,Q^{45}_{11} + n_{90}\,Q^{90}_{11}}
$$

with $Q^{0}_{11}=E_{11}$, $Q^{90}_{11}=E_{22}$ and, for a ±45° ply, the
transformed stiffness of lamination theory from the reduced stiffnesses of
the ply:

$$
Q^{45}_{11} = \tfrac14(Q_{11}+Q_{22}) + \tfrac12 Q_{12} + G_{12},
\qquad
Q_{11} = \tfrac{E_{11}}{q},\;\; Q_{22} = \tfrac{E_{22}}{q},\;\;
Q_{12} = \tfrac{\nu_{12}E_{22}}{q},\;\;
q = 1-\nu_{12}^2 E_{22}/E_{11}
$$

(`_zero_ply_stiffness_share`; until December 2026 the ±45° ply counted
with $E_{11}/4 + E_{22}/4 + G_{12}/2$, 8% to 12% too low for a carbon ply,
19% for AC318 glass and 25% for S-2 glass, which made the 0° plies' share
too large.) The $(1-f_0)$ term in $\mathrm{KD}_\text{lam}$ is the
off-axis plies riding through at $\mathrm{KD}=1$.

The models know these three kinds of ply only: 0° (less than 5° off), ±45°
(more than 40° and less than 50°) and 90° (more than 85°). A wrinkled laminate with a ply at any other
angle is refused with a message naming it. The models were calibrated and
validated on such layups and have no rule for how much load, say, a 30°
ply carries or whether it kinks.

### 2.2 Layup-dependent yield strain (confinement)

The matrix shear-yield strain is not a constant — it depends on how much
lateral support the 0° plies receive (`_effective_gamma_Y`,
`_confined_fraction`):

$$
\gamma_{Y,\text{eff}} = \max\!\Big(
\underbrace{0.032}_{\gamma_{Y,\text{UD}}}
+ \underbrace{0.050}_{\alpha_\text{conf}} f_\text{conf}
- \underbrace{0.010}_{\beta_\text{block}} \max(n_\text{block}-1,\,0),
\;\; \underbrace{0.016}_{\text{floor}} \Big)
$$

- $f_\text{conf}\in[0,1]$ is the **confinement fraction**: each 0° ply
  scores $1.0$ if *both* neighbours are off-axis (or a free surface),
  $0.5$ if one is, $0.0$ if it is buried inside a 0° block. Dispersion
  raises $\gamma_{Y,\text{eff}}$ and so reduces the knockdown.
- $n_\text{block}$ is the **longest run of consecutive 0° plies**. The
  block penalty captures that the inner 0° faces of a thick block are
  bracketed by another 0° ply that does *not* restrain kink-band lateral
  expansion, so blocked 0-plies kink at a lower applied shear strain than
  the neighbour score alone implies.
- The result is floored at $0.016$ (half the UD value) so a long block
  cannot drive a degenerate knockdown, and the block penalty is
  suppressed for pure UD `[0]_n`, which keeps $0.032$. Between the two the
  penalty fades out with the share of 0° plies (issue #569, below), so one
  off-axis ply no longer halves the budget of a UD laminate.

The three constants are rounded values. They were set on compression
strengths of two carbon/epoxy laminates with the errors on a third in
view, and no fit of them is documented; see
[Model parameters](model_parameters.md) for what each was set on.

Net effect: a dispersed `[0/45/90/-45]s` is far more wrinkle-tolerant
than a blocked `[0_4/90_4]s`.

**UD-dominated laminates: a material-anchored budget (issue #451).** The
confinement model was set on multidirectional laminates and does not read
the material. On the peak-angle path (`uniform`, `tool_flat`, the dual
wrinkles and wrinkle lists) a unidirectional or near-unidirectional
laminate, with at least 87.5% 0° plies, takes its strain budget from the material card
instead (`_ud_kink_strain_budget`); from 40% to 87.5% the card's budget
is blended in (issue #569, below):

$$
\gamma_{Y,\text{eff}} = g = \frac{S_{12}}{X_c},
\qquad
\mathrm{KD}_\text{BF} = \frac{g}{g + \theta_\text{eff}} \;\;(c_\text{AF}=0)
$$

This is Budiansky–Fleck with an intrinsic misalignment $\phi_0$:
$\sigma_c = \tau_Y/(\gamma_Y + \phi_0 + \theta)$, and at $\theta = 0$ it
must give the pristine $X_c$, so $\gamma_Y + \phi_0 = \tau_Y/X_c \approx
S_{12}/X_c$. LaRC05 anchors its intrinsic misalignment to $X_c$ and
$S_{12}$ the same way. The validation cards give $g$ = 0.069–0.107,
against the confinement model's 0.032 for pure UD and its 0.016 floor
(where a near-UD laminate with a few 90° plies lands). The confinement
model left whole-thickness UD carbon waves 58–78% conservative (Thor,
Pilato); with $g$ they are −10% to −23%. Every multidirectional
validation layup has at most 40% 0° plies, so its result is unchanged.

The profile-averaged path (§2.4: `graded`, `rod`, `dent` and `hump`) keeps
$\gamma_{Y,\text{eff}}$ even for UD, because the average already raises
the knockdown. With $g$ there the kink-band value of Shi's shallowest UD
dent would read +19% instead of +1%.
The UD carbon cases on this path are Shi's three dents (the kink band sets
the 10% one, +1%; the bending bound of §2.5 the other two, −7% and −23%)
and the quarantined Krishnappa mid-plane strips (−7% to −34%). The reported
`gamma_Y_eff` is the budget the path actually used.

**Between multidirectional and UD: a blend (issue #569).** The two
rules above used to meet at two switches. The block penalty was skipped
for pure UD only, so `[0_7/90]` sat on the 0.016 floor where `[0]_8` had
0.032, and its `graded` retention was 0.44 against 0.56. And $g$
started at 75% 0° plies, so a 20-ply laminate kept 12% of its strength
with 14 plies at 0° and 36% with 15. Both are replaced by one weight on
the share of 0° plies $f$ (`_ud_blend_weight`):

$$
w = \min\!\Big(\max\!\Big(\frac{f - 0.40}{0.875 - 0.40},\,0\Big),\,1\Big)
$$

$$
\gamma_{Y,\text{eff}} =
\begin{cases}
(1-w)\,\gamma_{Y,\text{layup}} + w\,g & \text{peak-angle path}\\[2pt]
\gamma_{Y,\text{layup}} + w\,\max(0.032 - \gamma_{Y,\text{layup}},\,0) & \text{graded path}
\end{cases}
$$

where $\gamma_{Y,\text{layup}}$ is the confinement formula at the top
of this section (`_layup_gamma_Y`; the two lines are
`_peak_angle_gamma_Y` and `_effective_gamma_Y`). On the `graded` path
only the block penalty fades: a budget the confinement raises above
0.032 is kept.

The two constants, 0.40 and 0.875, are **set by a gap in the validation
data and not fitted to data**. Every multidirectional validation layup
has at most 40% 0° plies and the only near-UD one (Pilato, 16 of 18
sub-plies) has 88.9%. The blend starts where the multidirectional data
end and stops at 7 of 8 plies, just short of Pilato, so $w$ is exactly 0
or 1 on every validation layup and no validation result moves. What
this does and does not establish:

- No laminate with between 40% and 88.9% 0° plies has been tested
  against these models. There the budget is an interpolation between two
  validated ends. The straight line is the simplest choice; any other
  monotonic curve across the gap would reproduce the validation set
  equally well, and would give different numbers inside it.
- The steps are gone: from 8 to 20 plies at 0° in that 20-ply family the
  largest change for one ply is 0.022 of knockdown on the peak-angle
  path and 0.010 on the `graded` path (0.24 and 0.12 before).
- Up to 40% 0° plies the confinement model stands as it is. Its block
  penalty is steep there: in the same family, where every added 0° ply
  lengthens a block, one ply moves the knockdown by up to 0.12.

### 2.3 Morphology factor $M_f$

Real wrinkles come in pairs at adjacent interfaces. The morphology factor
(`core/morphology.py`) scales the effective angle by the phase offset
$\varphi$ between two wrinkle centrelines:

$$
M_f(\varphi) = \exp\!\big(-\alpha_\text{asym}\sin\varphi - \alpha_\text{offset}(1 - |\cos\varphi|)\big)
$$

| Morphology | Phase $\varphi$ | $M_f$ (compression) | Meaning |
|---|---|---|---|
| `stack` | $0$ | $1.0$ (baseline) | aligned crests |
| `convex` | $+\pi/2$ | $<1$ | interface bulges outward (least damaging) |
| `concave` | $-\pi/2$ | $>1$ | interface pinches inward (most damaging) |

with $\alpha_\text{asym}=0.288$, $\alpha_\text{offset}=0$ in compression
(in tension $0.033$ and $0.183$). For $N$ wrinkles the factors combine as
a geometric mean; every single-wrinkle shape has $M_f=1$. (Wang et al.'s
"convex" and "concave" laminates, which this factor used to be compared
with, are surface humps and dents and are now scored as such.)

**Amplitude contract in the FE mesh.** The morphology factor above scales
the *analytical* angle. The FE mesh builds the same paired-wrinkle geometry
by *summing* the two constituents' through-thickness–decayed displacement
fields (`apply_to_nodes`). To keep the mesh consistent with the definition
of $A$ as the peak deflection of the wrinkle (§1, peak-to-trough $=2A$),
each of the two constituents of a `stack`/`convex`/`concave` morphology is
generated at **half amplitude** $A/2$, so the in-phase (`stack`) sum peaks
at exactly $A$ rather than $2A$. This makes the meshed fibre angle equal
the analytical $\theta_{\max}=\arctan(2\pi A/\lambda)$ for the `stack`
morphology, and the phase-offset morphologies (`convex`/`concave`) partly
cancel below $A$. (Explicit multi-wrinkle configurations built through the
`WrinkleSpec` API bypass this convention: each listed wrinkle carries the
amplitude the caller specifies.) See issue #305.

### 2.4 Averaging over the wrinkle profile

For `graded`, `rod`, `dent` and `hump` the misalignment occupies only part
of the length and the thickness, and the Budiansky–Fleck knockdown is
averaged over the wrinkle profile rather than evaluated at a single angle
(`_profile_proportional_kd`). The longitudinal average uses the
*analytical* slope of $z(x)$ at 6001 points, integrated with the trapezoid
rule over a window of three wavelengths centred on the wrinkle (see "The
averaging window" below); on the validation cases it is within about 2e-6
of the converged value. (Until December 2026 it was a plain mean of 500
points, up to about 0.0012 too high and 0.0005 to 0.0007 on the validation
cases.) The through-thickness average weights each ply $p$ by a Gaussian
envelope:

$$
\Phi_p = \text{decay\_floor} + (1 - \text{decay\_floor})
\exp\!\left(-\frac{(z_p - z_c)^2}{2\sigma^2}\right),
\quad \theta_{xz} = \theta_x\,\Phi_p
$$

centred at $z_c = \texttt{wrinkle\_z\_position}\cdot T$ (mid-plane by
default) for `graded`, and at the wrinkled face for a rod, a dent and a
hump, with $z_p$ the mid-height of the ply and decay scale $\sigma = \texttt{through\_thickness\_decay\_scale}$
(auto default $\max(\lambda/2, A)$). `decay_floor` $=0$ is a fully
embedded wrinkle that fades to flat at the surfaces; `decay_floor` $=1$
gives the geometry of `uniform`, but **not its kink-band knockdown**:
`graded` averages the kink-band knockdown over the wrinkle's profile and
`uniform` takes the peak angle, which is lower (0.83 against 0.61 for
$A = 0.4$ mm, $\lambda = 16$ mm in the default laminate). Both outer faces
then follow the wave, so the bending bound of §2.5 applies to both, and the
reported knockdowns are 0.65 and 0.61. Model a wave
through the whole thickness as `uniform`. The **tension** graded path uses a
*linear* through-thickness taper instead of the Gaussian (section 3).
The two are different laws for the same input: the linear taper falls
to zero at the surfaces, where the Gaussian, at its default scale,
usually leaves most plies near the full angle. The same holds for the
surface shapes. The weight in compression is therefore part of the
averaging model and not a statement about the shape: with
$\sigma = \lambda/2$, 79% of the misalignment is still counted at the flat
face of the dents of Datasets D and H, and 92% at the flat faces of
Dataset C.

**A wave that repeats along the part** has no envelope: give `width` many
wavelengths. The average then has no straight part, so it is lower than for a
single wrinkle of the same size. No validation case is of this kind. On the
one strength it was compared with, of a specimen since left out of the
validation data, it is 46% too low ([Validation](validation.md), "Hsiao &
Daniel (1996), formerly Dataset G").

**The averaging window (issue #564).** The longitudinal average depends
on the length it is taken over: the straight part of a longer window
pulls it towards 1. The window is therefore part of the model. It is
three wavelengths, $1.5\lambda$ either side of the wrinkle centre
(`wrinklefe.core.wrinkle.CLOSED_FORM_WINDOW_WAVELENGTHS`), whatever the
model length `domain_length`. Until issue #564 it was `domain_length`
itself, so the retention of the same wrinkle in `[0]_16` read 0.44 in a
32 mm model and 0.93 in a 300 mm one; it is now 0.56 in both. Three
wavelengths is not a fitted value. It is the default model length, with
which the strain budget of §2.2 was set and at which every compression
validation case on this path is run, and windows of 2 and 5 wavelengths
give 80 and 78 of the 100 pooled cases within ±20%, against 79. A model
shorter than the window does not shorten it: the closed form describes the
wrinkle as specified, not the part of it the model holds. `domain_length`
still sets the FE mesh and the gauge length of the modulus knockdown
(§5), which is a gauge-length effect and does tend to 1 as the model
grows.

### 2.5 Eccentric bending of the wrinkled section

A wrinkle that moves an outer surface of the laminate, or leaves a pocket
of resin under the plies, moves the load path: the plies that carry the
load at the crest have their centroid a distance $e$ from the load line,
in a section of thickness $t_c$, and the section bends. The load line is
that of the flat laminate, because the load enters the coupon where it is
flat. The section is treated as an eccentric column. Its outer fibres
carry $\sigma\,(t_0/t_c)(1 + 6e/t_c)$, so

$$
\mathrm{KD}_\text{bend} = \frac{t_c / t_0}{1 + 6\,e/t_c},
\qquad
\mathrm{KD} = \min(\mathrm{KD}_\text{kink}, \mathrm{KD}_\text{bend})
$$

where $\mathrm{KD}_\text{kink}$ is the Budiansky–Fleck value above (or
the penetration gate's, §4.1). The 6 is the section modulus of a
rectangle, $t_c^2/6$ per unit width; nothing in the bound is fitted. With
$h$ the full height and $f$ = `decay_floor`:

| Shape | $t_c$ | $e$ | $\mathrm{KD}_\text{bend}$ |
|---|---|---|---|
| `uniform` wave ($h = 2A$) | $t_0$ | $A$ | $1/(1 + 3h/t_0)$ |
| `rod` | $t_0 - (1-f)\,h$ | $(1+f)\,h/2$ | for $f=0$: $(1-h/t_0)^2/(1+2h/t_0)$ |
| `dent` | $t_0 - h$ | $h/2$ | $(1-h/t_0)^2/(1+2h/t_0)$ |
| `hump` | $t_0 + h$ | $h/2$ | $(1+h/t_0)^2/(1+4h/t_0)$, for $h \ge t_0/2$: $0.75$ |
| `graded` | measured | measured; about 0 with `decay_floor` = 0 and the wrinkle at mid-thickness | not applied with `decay_floor` = 0; with a floor, $(t_c/t_0)/(1 + 6e/t_c)$ when both outer faces follow the load path |
| `strip` | — | not computed | tension only |

A dent costs more than a hump of the same height, because it thins the
section where the hump thickens it, as Wang et al. (2021) measured (0.635
and 0.419 against 0.729 and 0.677 for 10% and 20% of the thickness). The
resin pocket beside a rod is not counted as section.

`rod`, `dent` and `hump` take $t_c$ and $e$ from the table
(`wrinklefe.core.eccentricity.single_bump_section`). For every other
morphology $e$ is measured on the generated ply boundaries as the largest
offset of the axial-stiffness-weighted centroid from the flat laminate's
own (`wrinklefe.core.eccentricity.load_path_eccentricity`), and the bound
is compared when both outer surfaces follow the load path
(`whole_thickness_wave`). A `tool_flat` trough, one face pinned flat by
the tool, is not a whole-thickness wave and gets no bound: enter it as a
`dent`, a `hump` or a `rod`. (Until December 2026 $e$ was measured from the
line through the two ends of the three-wavelength window, which gave
$1.1A$ for a wave whose envelope is as long as its wavelength.)

The bound is compared at any $e/t$ (issue #565). At $e/t \ge 0.10$ a
compression result is also **flagged** `bending_dominated` (issue #439),
which is for reporting only.

**What it is.** Linear beam theory for a homogeneous section: a screening
bound (issue #452). The growth of the offset under load and the restraint
of the grips are neglected, which act in opposite directions; the wrinkles
are often shorter than the laminate is thick, so plane sections are an
approximation; and taking the lower of two values neglects any interaction
between bending and kinking. For a hump the formula is lowest, 0.75, at
$h/t_0 = 0.5$ and rises beyond it, because it counts the plies of the hump
as sound section; a higher hump keeps the 0.75, and a goal-seek on the
height in compression ends there. The highest hump measured is 20% of the thickness.
On the 52 compression cases of the closed-form validation set it governs
36. Without it 22 of the 52 are more than 20% unsafe, with it 10.
Tension is not bounded: it straightens the wrinkle.

## 3. Tension — two competing mechanisms

In tension a wrinkled 0° ply can fail two ways, and the *more severe*
governs (`_tension_knockdown_analytical`):

$$
\mathrm{KD}_0 = \min\!\big(\mathrm{KD}_\text{matrix},\; \mathrm{KD}_\text{oop}\big),
\qquad
\mathrm{KD}_\text{lam} = f_0\, \mathrm{KD}_0 + (1 - f_0)
$$

with the same CLT weighting $f_0$ as compression.

A third term, fibre load-rotation ($\mathrm{KD}_\text{fiber} =
\cos^2\theta$, the axial projection of the load in a misaligned fibre),
was dropped in issue #546. It never governed a validation case. Where it
could govern, on wrinkles whose knockdown is above 0.997, it lowered the
result by at most 0.0016.

**1. In-situ matrix cracking** — a Hashin/LaRC $\sigma_{22}$–$\tau_{12}$
interaction at the misalignment angle, using *in-situ* (thin/thick-ply
constrained) strengths:

$$
\sigma_\text{fail} = \left[\left(\frac{\sin^2\theta}{Y_t^\text{is}}\right)^2
+ \left(\frac{\sin\theta\cos\theta}{S_{12}^\text{is}}\right)^2\right]^{-1/2},
\qquad
\mathrm{KD}_\text{matrix} = \min\!\left(\frac{\sigma_\text{fail}}{X_t},\,1\right)
$$

The transverse in-situ strength is $Y_t^\text{is} = 1.12\sqrt{2}\,Y_t$;
the shear in-situ strength uses the Camanho thin-ply formula for a linear
shear response over the thickness $t_\text{eff}$ of the thickest block of
0° plies, bounded below by the lamina strength:

$$
S_{12}^\text{is} = \max\!\left(\sqrt{\frac{8\,G_{12}\,G_\text{II}^\text{ref}}{\pi\, t_\text{eff}}},\; S_{12}\right)
$$

with $G_\text{II}^\text{ref}$ = 1 N/mm for every material. (Until December
2026 the formula had $1/\Lambda_{22}$, the compliance of the transverse
crack problem, in place of $G_{12}$.) The strengths were derived for
in-plane loading, where the neighbouring plies hold back a crack through a
ply; using them on planes parallel to the plies is an assumption.

The thin-ply formula falls as $1/\sqrt{t_\text{eff}}$; past the
thin/thick transition it would drop below the strength measured on thick
UD coupons, which an in-situ strength cannot do (neighbouring plies only
raise it). The bound is reached at a block thickness of
$8\,G_{12}\,G_\text{II}^\text{ref}/(\pi S_{12}^2)$, which is 0.45 mm (three
plies) for T700GC/2510 and 1.6 mm for IM7/8552: a $[0]_{16}$ block
of T700GC/2510 gives 66.5 MPa against $S_{12}$ = 154.4 MPa (issue #454),
where one 0.152 mm ply of it in a multidirectional laminate reaches 266 MPa
and a block of two 188 MPa.

**2. Curved-beam out-of-plane delamination** — the wrinkle curvature
generates an interlaminar tension, a mode-I $\sigma_{33}$ at the crest
(peak curvature):

$$
\sigma_{33} = X_t\, h_\text{eff}\, \kappa_{\max}, \quad
\kappa_{\max} = \left(\tfrac{2\pi}{\lambda}\right)^2 A
$$

bounded by the interface strength it is compared with:

$$
\mathrm{KD}_\text{oop} = \left[1 + \min(\sigma_{33}/Y_t,\,1)^2\right]^{-1/2}
\;\ge\; 1/\sqrt{2}
$$

An interlaminar shear term at the inflection,
$\tau_{13} = X_t\, h_\text{eff}\,(2\pi/\lambda)^3 A$, was part of this
mechanism until it was dropped: it is not dimensionally consistent
(MPa/mm against a strength in MPa), and it governed no prediction in the
validation ledger.

The quadratic interaction treats the interlaminar stress as a load the
bonded interface keeps carrying, which holds only up to its strength.
Past it the interface delaminates and softens (the cohesive-zone
picture), shedding the traction instead of transmitting more, and the
misaligned ply's own fibre and matrix mechanisms set its ultimate.
Dataset M measured both events on every coupon: delamination at 11–30%
of the pristine ultimate (the DIC limit point), fibre failure at
40–78%. Read unbounded, the curved-beam stress made the delamination
terminal and drove $\mathrm{KD}_\text{oop}$ to 0.01–0.24 on those
coupons. Below the interface strength nothing changes. A separate
delamination-*onset* knockdown, a mode I energy criterion driven by the
unbounded $\sigma_{33}$ at a notional interface flaw, is reported
alongside the ultimate value. It is unvalidated (issue #463): against
Dataset M's measured onset it is above the measurement on every
multidirectional coupon, by up to about 260%, and 94–98% below it on the
UD ones, whose notional interface flaw spans the full thickness. The output flags it (`analytical_onset_caveat`).

For `graded`, `rod`, `dent`, `hump` and `strip` the 0° plies are averaged at
their local angle $\theta_p = B_p\,\theta_{\max}$, and each ply's amplitude,
and so its curvature and interlaminar stress, decays with the same factor
$B_p$ (issue #454). `uniform`, the dual-wrinkle modes and `tool_flat` take the
peak angle and the full amplitude in every 0° ply. For `graded` the taper is
linear in the ply index $p$ (ply centres, $0$ to $n-1$):

$$
B_p = \text{decay\_floor} + (1 - \text{decay\_floor})\,
\max\!\left(0,\; 1 - \frac{|p - p_c|}{P}\right),
\qquad
P = \min\!\left(\frac{\sigma}{t_\text{ply}},\; \frac{n}{2}\right)
$$

with $p_c = \texttt{wrinkle\_z\_position}\cdot(n-1)$ and $\sigma$ the
decay scale of section 2.4. When the decay scale reaches the surfaces,
$P = n/2$: a mid-plane taper is zero at the laminate surfaces, and an
outer ply, evaluated at its centre half a ply inside, keeps $1/n$ of
the angle and of the amplitude.

**The surface shapes** (`closed_form_ply_weights`) measure the taper from
the wrinkled face. With $z$ the distance of the ply's mid-height from it
over the laminate thickness and $s = \max(\lambda/2, A)/t_0$:

- `rod` and `dent`: $B = f + (1-f)\max(0,\, 1 - z/\min(s, 1))$, with
  $f$ = `decay_floor` (0 for a dent). The waviness fades over the length of
  the bump, or to the far face if that is nearer.
- `hump`: the same, with a reach of at most half the thickness.
- `strip`: 0 for the plies below the strip, and above it
  $B = f + (1-f)(k + \tfrac12)/K$ for the $k$-th of the $K$ plies counted
  from the face, so it falls from 1 at the strip to $f$, the bulge of the
  face over the height of the strip. A coupon with strips at several
  depths is run once per strip, and the lowest result is its prediction.

None of these fadings was measured on the rod-made coupons, 43 of the 48
tension cases, and the predictions are sensitive to them.

Until issue #567 the cap on $P$ in the `graded` taper was $(n-1)/2$,
which put the zero at
the centres of the outer plies. A laminate whose only 0° plies are the
outer ones then reported no tension loss at any amplitude, and the
result depended strongly on the ply count. For a 0.8 mm wrinkle with
the other inputs at their defaults:

| Layup | Zero at the outer ply centres | Now |
|---|---|---|
| $[0/90]_s$ | 1.000 | 0.980 |
| $[0/\pm45/90]_s$ | 1.000 | 0.997 |
| $[0]_2$ | 1.000 | 0.527 |
| $[0]_4$ | 0.633 | 0.508 |
| $[0]_{24}$ | 0.392 | 0.356 |

What this taper is and is not:

- The $1/n$ is geometric, not fitted, and no dataset isolates a surface
  ply. The FE mesh of a mid-plane `graded` wrinkle is flat from each
  surface to the centre of the outer ply and reaches $1/(n-1)$ of the
  amplitude at that ply's inner face, so $1/n$ for the whole ply is
  near the top of what the mesh gives it.
- The values in the table are regression baselines, not validated
  predictions. A thin laminate with outer 0° plies still loses little
  in the closed form (0.980 for $[0/90]_s$ under a wrinkle taller than
  the laminate), and it is still not the law the compression path uses
  (0.611 for the same input).
- Where the decay scale is shorter than the half-thickness
  ($\sigma < n\,t_\text{ply}/2$: a wavelength below the laminate
  thickness and an amplitude below half of it), the taper ends inside
  the laminate and 0° plies beyond it are still flat. A thick laminate
  whose only 0° plies are at the surfaces then still returns exactly 1.

**Where this was seen: Dataset M.** Its coupons (`[0/45/90/-45/0/45/-45/0]s`
and `[0]16`) have 0° plies at the surfaces and steep, short wrinkles made
over a rod. They were scored as `graded`, an embedded wrinkle at
mid-thickness, until December 2026, and that recipe drove both issue #454
and issue #567 (the record is in `docs/internal/VALIDATION.md`). As `rod`
wrinkles, with the waviness largest at the pocket, the nine
multidirectional coupons are predicted at −17% to +12% (mean −2.2%) and
the four unidirectional ones at +2% to +3%. No constant was changed for
it, but the shape and the distance the waviness fades over were chosen
with these strengths known, so the agreement is in-sample.

The tension knockdown is **not** bounded by the compression value: a
kink band is a compressive micro-buckling failure with no counterpart
in tension, so its knockdown cannot bound a tension failure. (Earlier
versions applied that floor; issue #454 removed it. The CHANGELOG
records the effect on Dataset M.)

## 4. The unidirectional scale effect

The angle-based models above are **scale-invariant**: at a *fixed* peak
misalignment angle they return the same knockdown regardless of how deep
the wrinkle runs through the thickness. The Li UD glass/epoxy grids show
this is wrong for unidirectional material — at $\theta\approx20°$ the
measured knockdown spans $0.63 \to 1.00$ as $D/T$ falls. WrinkleFE adds
three UD-specific capabilities.

### 4.1 Penetration gate $(\theta, D/T, z)$

A closed-form UD predictor (`core/penetration_gate.py`) that is both
*scale-aware* (depends on $D/T$) and *position-aware* (depends on the
wrinkle's through-thickness location):

$$
\mathrm{KD} = 1 - \big(1 - \mathrm{KD}_\text{angle}(\theta)\big)\, S(D/T)\, P(z)
$$

$$
\mathrm{KD}_\text{angle}(\theta) = \frac{1}{1 + \theta_\text{rad}/\gamma_Y},
\quad
S(D/T) = \min\!\Big(1, (D/T \,/\, dt_0)^{p}\Big),
\quad
P(z) = \big(2\min(z, 1-z)\big)^{q}
$$

$\mathrm{KD}_\text{angle}$ is the Budiansky–Fleck angle floor, $S$ is the
penetration gate (a steep power law that drops the knockdown as the
wrinkle penetrates deeper), and $P$ is the through-thickness position
factor (1 at mid-plane, $\to 0$ at a free surface, so a near-surface
wrinkle is far milder). Two calibrated presets ship, **one per material
realization** (they cannot share a normalization — see the validation
ledger):

| Preset | $\gamma_Y$ | $dt_0$ | $p$ | $q$ (position) | Dataset |
|---|---|---|---|---|---|
| `GATE_LI2024_MOULDED` | 0.0408 | 0.3072 | 0.237 | — (none) | E (moulded) |
| `GATE_LI2025_VACBAG` | 0.6215 | 0.1220 | 4.31 | 5.26 | F (vacuum-bag) |

`predict_from_geometry` maps $(A,\lambda, n_\text{plies}, t_\text{ply})$
to $(\theta_{\max}, D/T)$; `AnalysisConfig.penetration_gate` routes
`analytical_knockdown` through the gate. On a `uniform` wave in compression
the bending bound of §2.5 still applies, and the lower of the two is
reported. The gate is **UD-scoped** (do not apply
to multidirectional laminates) and costs no FE solve. The fitted
$\gamma_Y$ absorbs the fibre *bending* stiffness / couple-stress length
scale that a homogenised continuum cannot resolve — compressive kinking
strength is, in the state of the art, a calibrated quantity.

### 4.2 Resin-pocket material zone

A machined cosine insert leaves a fibre-free **neat-epoxy lens** at the
wrinkle crest (`core/resin_pocket.py`). `ResinPocketSpec` describes a
raised-cosine lens, `compute_resin_mask` flags the hex elements inside it,
and `compute_resin_blend` returns a graded weight $w\in[0,1]$ (1 at the
lens centre). The FE path then blends the modulus,
$(1-w)\,\text{host} + w\,\text{resin}$ (the isotropic `EPOXY_S6C10` card),
**and** scales the fibre-misalignment angle by $(1-w)$ so the soft
inclusion and the kink-band are counted *once*, not twice.

### 4.3 Progressive-damage FE (past first-ply failure)

A single linear solve gives only the first-ply failure index (§5), the
onset of failure, not the load a UD coupon finally carries. The
`ProgressiveDamageSolver` (`solver/progressive_damage.py`) instead ramps
the applied strain in increments, re-solving and degrading newly-failed
elements (ply-discount by failure-mode family, residual factor 0.1) using
a combined **MaxStress + LaRC05** criterion. The ultimate strength is the
maximum of the first-failure load (interpolated to global $\mathrm{FI}=1$,
which pins the pristine baseline to $X_c$, or $X_t$ in tension) and the
peak redistributed stress over the load history. Left to itself the ramp
ends at 1.8 times the fibre failure strain in the direction of loading,
$X_c/E_1$ in compression and $X_t/E_1$ in tension.

An optional **crack-band (Bažant–Oh) regularization** (`crack_band=True`,
off by default and not used by `AnalysisConfig.enable_progressive_damage`)
targets mesh objectivity for the dominant fibre-compression mode: the
linear-softening end point is scaled by the element size $h$,

$$
r_f = \frac{2\,G_{c,\text{fiber}}\, E_1}{X_c^2\, h},
\qquad
d = 1 - \frac{r_f - r}{r\,(r_f - 1)}
$$

so the dissipated energy per crack area equals the fibre-kink fracture
energy $G_{c,\text{fiber}}$ regardless of mesh, degrading $E_1$,
$\nu_{12}$, $\nu_{13}$. The loading variable $r$ is the inverse of the
factor at which the element fails, taken on its effective stress (the
fibre stress divided by $1-d$), so it keeps growing with the strain while
the element sheds load. An element longer than
$2 G_{c,\text{fiber}} E_1 / X_c^2$ cannot soften and fails at once; a
warning says so. On the Li (2025) coupons the strengths change by at most
6% between 16 and 36 elements along the length (see
[Interpreting results](interpreting_results.md)).

### 4.4 Linear buckling — a documented negative finding

Compressive failure of a wavy UD laminate is at root a geometric
instability, so a linearized-buckling route was tried
(`solver/buckling.py`): assemble the geometric stiffness $K_\text{geo}$
from a pre-stressed solve and solve the eigenproblem
$K\,\phi = \lambda\, M\,\phi$ with $M = -K_\text{geo}$, taking the
smallest positive $\lambda$, and
`microbuckling_knockdown` $= \lambda_\text{wrinkled}/\lambda_\text{pristine}$.
For a non-uniform (wrinkled) pre-stress $M$ is **indefinite**, which is
solved correctly as the symmetric-definite pencil $M\,\phi = \mu\,K\,\phi$
($K$ is SPD), $\lambda = 1/\mu$.
**This does not work for the wrinkle knockdown — it gets the sign
wrong**: with the eigenproblem solved correctly the bifurcation load
*rises* with the wrinkle (tilting the fibres out of the load path reduces
the destabilising axial pre-stress), so `microbuckling_knockdown`
$\to 1$ (no knockdown) instead of the measured drop, because (1) the
wrinkled structure is imperfection-sensitive (Koiter — bifurcation sits
far below the limit load) and (2) buckling of the homogenised ply-mesh is
*structural* buckling of the soft region, not the sub-ply *fibre kinking*
that governs. $K_\text{geo}$ is retained as correct, tested
infrastructure for genuine structural-buckling analyses, but it is
**not** used as the UD wrinkle predictor. See
[Wrinkle modelling findings](wrinkle_modeling_findings.md) (item D.4).

## 5. Finite-element mechanics

The FE path (`core/mesh.py`, `elements/`, `solver/`) deforms a structured
hexahedral mesh to the wrinkle profile and assigns each element its local
fibre-misalignment angle, then solves the linear (or, for damage,
load-stepped) system and evaluates ply failure.

- **Elements.** 8-node hexahedra (`elements/hex8.py`) with
  $2\times2\times2$ Gauss integration (`elements/gauss.py`).
  `hex8.py` also supplies the per-element geometric stiffness
  $K_\text{geo}$ used by the buckling route. An incompatible-modes
  variant with a better bending response (`elements/hex8i.py`) exists as
  a standalone class: no solver or analysis option uses it.
- **Ply failure — LaRC05.** The default FE criterion
  (`failure/larc05.py`) is the Pinho/Camanho 3-D criterion: fibre tension,
  fibre **kinking** under compression, in-situ matrix strengths, and a
  fracture-plane search for matrix failure. Kinking follows the published
  LaRC04/05 model: an intrinsic misalignment $\varphi_C$, fixed by $X_c$,
  $S_L$ and $\eta_L$ so that a pristine ply kinks exactly at
  $\sigma_{11} = -X_c$; a search over the kink plane $\psi$ about the
  fibre axis; the load-amplified misalignment
  $\varphi = (\tau_{12\psi} \pm (G_{12}-X_c)\varphi_C)/(G_{12}+\sigma_{11}-\sigma_{2\psi})$;
  and a Mohr–Coulomb check in the misaligned frame. The FE evaluates it
  on stresses already rotated into the local wrinkled-fibre frame, so an
  out-of-plane wrinkle reaches it as $\tau_{13}$ on a $\psi \approx 90°$
  plane. The progressive-damage UD path also carries a plain MaxStress
  $|\sigma_{11}|\ge X_c$ check (§4.3). Other criteria available through
  `FailureEvaluator`: Hashin, Puck, Tsai-Wu, Tsai-Hill, maximum stress,
  and maximum strain.
- **Effective laminate stiffness** comes from Classical Lamination Theory
  (`core/laminate.py`): the ABD matrices $A=\sum \bar{Q}_k t_k$,
  $B=\tfrac12\sum \bar{Q}_k(z_k^2-z_{k-1}^2)$,
  $D=\tfrac13\sum \bar{Q}_k(z_k^3-z_{k-1}^3)$, an FSDT transverse-shear
  $H$ matrix with shear-correction factor $5/6$, thermal resultants, and
  effective membrane moduli $E_x, E_y, G_{xy}, \nu_{xy}$ from $A^{-1}$.
- **Stiffness (modulus) knockdown.** The analysis reports three estimates
  of the axial Young's-modulus knockdown $E_x/E_{x,0}$. The FE
  `modulus_retention` is the ratio of the wrinkled to pristine mean
  fibre-direction stress at a fixed applied strain (any layup). The FE
  `modulus_retention_global`, the one to prefer, is the same ratio for the
  axial reaction on the loaded face divided by the area of that face. The
  analytical path additionally returns a closed-form
  `analytical_modulus_knockdown`, evaluated with no FE solve. For a UD
  single wrinkle (`analysis._profile_modulus_knockdown`) it is a
  Classical-Lamination-Theory series-average of the off-axis lamina
  modulus
  $1/E_x(\theta)=\cos^4\theta/E_1+(1/G_{12}-2\nu_{12}/E_1)\sin^2\theta\cos^2\theta+\sin^4\theta/E_2$
  over the wrinkle profile (the same off-axis-compliance integration as
  Hsiao & Daniel 1996); any other layup or multi-wrinkle layout uses its
  laminate (A-matrix) generalization
  (`analysis._laminate_modulus_knockdown`), which reduces to the UD
  result for $[0]_n$. It is loading-independent. Its average runs over
  the model length `domain_length`, which is the gauge length of this
  modulus: around one local wrinkle it tends to 1 as the model grows
  (0.91 at three wavelengths, 0.98 at 300 mm for the default wrinkle in
  `[0]_16`), as a longer extensometer would read. The strength average
  of §2.4 does not follow `domain_length`. On the measured moduli of one
  UD S-glass set (Li 2025) the mean absolute error is 7.1% for the FE
  `modulus_retention` and 7.5% for the closed form. No carbon laminate is in that comparison
  (`validation/validate_modulus.py`); on Thor's carbon coupons the closed
  form is 42% and 45% too high on the long wave. See the
  [validation page](validation.md). Stiffness is more wrinkle-tolerant
  than strength.

### 5.1 Cohesive-zone delamination (CZM)

For interlaminar cracking at the wrinkle, zero-thickness 8-node cohesive
elements (`elements/cohesive8.py`) carry a **bilinear
traction–separation** law. The effective opening uses a Macaulay bracket
on the normal component so compression does not open damage:

$$
\delta_\text{eff} = \sqrt{\langle\delta_n\rangle_+^2 + \beta^2(\delta_s^2 + \delta_t^2)}
$$

A scalar damage $d$ accumulates **monotonically** in $[0,1]$; tractions
are the damaged secant $T_i = (1-d)\,K\,\delta_i$, except that a *closed*
interface ($\delta_n<0$) transmits the full penalty $K\,\delta_n$ in the
normal direction (no $(1-d)$ reduction — closed surfaces carry normal load
fully) while shear still uses the damaged secant. Mixed-mode fracture
follows **Benzeggagh–Kenane**:

$$
G_c(\psi) = G_{Ic} + (G_{IIc} - G_{Ic})\left(\frac{G_{II}}{G_I + G_{II}}\right)^{\eta},
\quad \eta = 1.45
$$

with the mode ratio frozen at initiation (path-independent envelope). No
friction is modelled between closed damaged surfaces. A closed interface
transmits normal compression in full: pure compression causes no damage,
and compression with shear damages the interface on the mode-II envelope.
The law is static, with no fatigue, rate or thermal effects. The full nonlinear
solve uses Newton–Raphson with backtracking line search
(`solver/nonlinear.py`). The cohesive stiffness it iterates with is the
damaged secant $(1-d)\,K$, not the derivative of the traction, which is
negative where the interface softens. A converged step is in equilibrium
to within `czm_newton_tol` all the same, but convergence there is linear
rather than quadratic: a step can be accepted while the damage is still
growing, and a solve may stop before the full load. An arc-length
continuation exists (`solver/arclength.py`) but is experimental: no
analysis option uses it, and it does not yet handle DCB-style snap-back.

The CZM is validated against the NASA/TM-2020-220498 IM7/8552 coupon
data in pure mode I and mode II, under `tests/integration/`: the peak
load is within 12 % on DCB (mode I, +12 %), ENF (mode II, +5 %) and
four-point bend (mode II, −6 %). One of the DCB test's five checks
fails, the smoothness of the softening branch, not the peak. **Mixed-mode
bending is not validated**: the MMB tests could not reproduce the test's
lever loading or its displacement measurement, and their peaks are off
by +75 % and −51 % at 25 % and 75 % mode II. They are kept as regression
checks only (`docs/internal/VALIDATION.md`, "Mixed-mode bending:
attempted, not matched").

### 5.2 Inverting the model — what monotonicity can and cannot be assumed

The acceptance question ("what is the largest amplitude we can accept?")
inverts every model above, and the inverse is only well posed where the
forward curve is monotone. {func}`~wrinklefe.goalseek.find_critical_value`
therefore **measures** the curve rather than assuming it.

- **Amplitude.** $\mathrm{KD}(A)$ is monotonically decreasing at fixed
  $\lambda$ on both pathways, so the acceptance limit is unique. For a
  quasi-isotropic $[0/45/-45/90]_{3s}$ IM7/8552 laminate in compression
  the curve also *saturates*: measured $\mathrm{KD} = 0.4418$ at
  $A = 4.392$ mm, $0.4283$ at $A = 100$ mm and $0.4279$ at
  $A = 10^{6}$ mm. That floor is a property of **this** layup — the
  0° fraction $f_0$ bounds how much axial stiffness the misaligned plies
  can lose — and is not a general law: on the same configuration
  `modulus_knockdown` keeps falling well past it (0.332 at $A = 4.392$,
  0.151 at $A = 10^{6}$), and a graded $[0]_{24}$ wrinkle at
  $\lambda = 1$ mm, $A = 4.392$ mm reaches $\mathrm{KD} = 0.025$.
  On a whole-thickness wave the bending bound (§2.5) keeps the curve
  decreasing: it falls with $A$ and is compared at every $e/t$, so it
  adds no step (issue #565).
- **Wavelength.** Monotonicity **fails** for `morphology="graded"`. The
  through-thickness Gaussian widens with wavelength
  ($\sigma_\text{eff} = \max(\lambda/2, A)$), so decreasing $\lambda$
  raises $\theta_\text{eff}$ while narrowing the affected band. The
  measured curve for $A = 0.5$ mm, $[0]_{24}$, `graded` is U-shaped with
  an interior minimum near $\lambda \approx 3$ mm:

  | $\lambda$ (mm) | 1 | 2 | 3 | 4 | 8 | 16 | 32 | 128 |
  |---|---|---|---|---|---|---|---|---|
  | KD | 0.442 | 0.144 | 0.123 | 0.134 | 0.228 | 0.508 | 0.795 | 0.955 |

  A root-find that assumed monotonicity here would return whichever side
  of the minimum it happened to bracket — a safe-sounding acceptance
  limit for a configuration that fails catastrophically just inside it.
- **Saturated parameters.** Under the penetration gate, knockdown can be
  bit-exactly constant over a finite interval of `ply_thickness`, and a
  near-surface wrinkle ($z = 0.042$) varies by only $1.4\times10^{-6}$
  across three decades of amplitude. Neither admits a resolvable root.

A scan proves neither monotonicity nor uniqueness — it only detects sign
changes on the grid it evaluates. That is why the search refuses
(`non_monotonic`, `flat`, `no_crossing`, `target_unreachable`) rather
than returning a root it cannot justify, and why the grid is log-spaced:
a linear grid over a wide range walks straight past an interior
extremum.

## 6. Scope, calibration, and honest limitations

- **Use the angle-based analytical models for multidirectional laminates,
  the penetration gate for unidirectional laminates of the material it
  was calibrated on.** At a fixed angle the UD knockdown still varies
  with $D/T$, which only the gate captures. The shipped presets do not
  transfer to UD carbon: on the same 10 cases the vacuum-bag preset is
  unsafe on all (up to +179%) and the moulded preset on none (it is up
  to 82% conservative); see
  [Interpreting results](interpreting_results.md) for which number to
  carry there.
- **The UD gate is material-realization specific.** The moulded (E) and
  vacuum-bag (F) realizations of the same prepreg give contradictory
  knockdown at the same $(\theta, D/T)$, so they ship as two cards and
  two presets and cannot share an absolute normalization. Their pristine
  strengths are not on the same footing either: F's 335.5 MPa was
  measured on the tested laminate, while E's knockdowns are over the
  prepreg supplier's 1216 MPa, measured on 2 mm coupons, because no
  pristine moulded laminate of the tested thicknesses was tested.
- **Compressive kinking strength is calibrated, not first-principles.**
  The physical matrix-shear-yield strain over-predicts the kink knockdown
  ~10×; the fitted $\gamma_Y$ absorbs fibre-bending physics the
  homogenised continuum cannot resolve (findings D.2/D.4). The one
  exception is a UD-dominated laminate on the peak-angle path, whose
  budget $S_{12}/X_c$ is read from the material card (§2.2, issue #451);
  the profile-averaged path and every multidirectional layup keep the
  empirical confinement model. Between 40% and 87.5% 0° plies the two are blended
  by a rule that no test supports (§2.2, issue #569).
- **The quantitative comparison with experiment lives in the
  [validation ledger](validation.md)**, whose pinned predictions
  `tests/test_validation/` checks, and in its two parity figures (the
  CZM coupon checks are under `tests/integration/`, §5.1). Elsewhere
  the tests assert physical-sanity properties (monotonicity, morphology
  ordering, mode bookkeeping), not experimental agreement.
- **Through-thickness position** ($P(z)$) is fit to a single near-surface
  data point and is indicative; multi-wrinkle interaction and a unified
  E/F calibration remain open.

For the modelling programme that produced these choices (items D.1–D.5),
see [Wrinkle modelling findings](wrinkle_modeling_findings.md); for the
predicted-vs-experimental scorecard see the
[validation page](validation.md); for the public surface that exposes
every model, see the [API reference](api/index.rst).

## Symbols

| Symbol | Meaning |
|---|---|
| $A$ | wrinkle half-amplitude (mm); peak-to-trough $=2A$. For a rod wrinkle, a dent and a hump, the full height $h$ |
| $h$, $\ell$ | full height and length of a single bump (mm), $\lambda = 2\ell$ |
| $t_c$, $e$ | section thickness at the crest, offset of its centroid from the load line (mm) |
| $\lambda$ | wrinkle wavelength (mm) |
| $w$ | longitudinal envelope decay length (mm) |
| $T$, $t_\text{ply}$ | laminate thickness, single-ply thickness (mm) |
| $\theta_{\max}$, $\theta_\text{eff}$ | peak / morphology-scaled misalignment angle |
| $D/T$ | through-thickness penetration $A/T$ |
| $f_0$ | axial-stiffness fraction of the 0° plies |
| $f_\text{conf}$, $n_\text{block}$ | confinement fraction, longest 0° block |
| $\gamma_{Y,\text{eff}}$ | effective matrix shear-yield strain (kink-band strain budget) |
| $g = S_{12}/X_c$ | material-anchored budget for UD-dominated laminates (issue #451) |
| $M_f$ | morphology factor (phase-dependent) |
| $\mathrm{KD}$ | knockdown = wrinkled strength / pristine strength |
| $d$, $G_c$ | cohesive damage variable, fracture toughness |
