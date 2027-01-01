# Overview

WrinkleFE predicts the strength and stiffness knockdown of composite
laminates that contain fibre-waviness (wrinkle) defects, under in-plane
compression or tension. Interlaminar (short-beam) shear, bending loads and
porosity are not assessed. It pairs fast
closed-form models with full 3-D finite-element analysis behind a single
{class}`~wrinklefe.analysis.AnalysisConfig`, so the same wrinkle geometry
can be screened analytically in milliseconds and then, when needed,
solved on a structured hexahedral mesh.

## Analytical knockdown

The analytical path reduces a wrinkle to its peak fibre-misalignment
angle and applies angle-based knockdown models: in compression, a
CLT-weighted Budiansky–Fleck kink-band law with layup-dependent
confinement (a UD-dominated laminate takes its strain budget from the
material card, issue #451, blended in from 40% 0° plies, issue #569),
capped by an eccentric-column bending bound where the wrinkle moves the load
path (a wave through the whole thickness, a wrinkle over a rod, a dent or a
hump; issue #452); in tension, a two-mechanism model (in-situ matrix cracking and
curved-beam interlaminar delamination). These run
from `amplitude`, `wavelength`, and `width` without meshing.

## 3-D finite element

The FE path deforms a structured hexahedral mesh to the wrinkle profile
and evaluates ply failure with the LaRC05 criterion (Hashin, Puck,
Tsai–Wu and others are available through
{class}`~wrinklefe.failure.evaluator.FailureEvaluator`), with optional
cohesive-zone modelling (CZM) for studying delamination (a
[research output](interpreting_results.md#research-outputs)).

## Wrinkle shapes

Pick the `morphology` by what the outer surfaces of the part do:

- both stay flat: `graded` (an embedded wrinkle), or a dual-wrinkle mode
  (`stack`, `convex`, `concave`);
- both are wavy: `uniform` (a wave through the whole thickness);
- one is pushed in or out and the other is flat: `dent` or `hump`;
- the plies arch over a resin pocket at the tool face: `rod`;
- the plies arch over a strip or dropped plies inside the laminate, in
  tension: `strip`.

`rod`, `dent`, `hump` and `strip` have a closed-form knockdown and no mesh.
For a finite-element run of a one-sided wrinkle use `tool_flat`, the nearest
geometry that has one. The
{class}`~wrinklefe.analysis.AnalysisConfig` API page is the full
parameter reference, and [Units & conventions](units_conventions.md)
defines the geometry inputs.

Beyond the named morphologies, arbitrary **multi-wrinkle layouts** are
supported through `AnalysisConfig.wrinkles` — a list of
{class}`~wrinklefe.analysis.WrinkleSpec` entries, each with its own
amplitude, wavelength, width, ply interface, and phase offset (which
sets its longitudinal position).
The displacement and fibre-angle fields derive from the composed
wrinkle field ("compose then differentiate"), the penetration gate
scores each wrinkle on its own geometry and takes the weakest link, and
CZM inserts cohesive surfaces along the full length of every
wrinkle-nominated interface — so a delamination initiating at one crest
can propagate toward a neighbouring wrinkle on the same interface
(crest-to-crest link-up).

## Unidirectional wrinkle-defect capabilities

Angle-based models are scale-invariant: at a *fixed* misalignment angle
they cannot reproduce the strong dependence of UD compressive strength
on how deep the wrinkle penetrates through the thickness. WrinkleFE adds
three capabilities aimed at unidirectional laminates:

- **Penetration gate (θ, D/T, z).** A closed-form UD knockdown predictor
  in `wrinklefe.core.penetration_gate` that is both scale-aware (it
  depends on the through-thickness penetration `D/T = A/T`, not just the
  angle) and position-aware (it accounts for the wrinkle's
  through-thickness location). Calibrated presets `GATE_LI2024_MOULDED`
  and `GATE_LI2025_VACBAG` (Li 2024/2025 UD glass/epoxy) ship with the
  package, and `AnalysisConfig.penetration_gate` routes the analytical
  knockdown through it. On a `uniform` wave in compression the eccentric
  bending bound still applies, and the lower of the two is reported. The
  presets are material-scoped: on UD carbon
  they do not transfer as shipped, the vacuum-bag preset being unsafe on
  every case tested and the moulded one up to 82% conservative (see
  [Interpreting results](interpreting_results.md)).
- **Resin-pocket material zone.** `wrinklefe.core.resin_pocket` tags the
  hex elements inside a resin lens at the wrinkle crest and assigns them
  an isotropic epoxy card (the built-in `EPOXY_S6C10`), capturing the
  soft, fibre-free inclusion a machined wrinkle leaves at the crest.
  Enabled and shaped via `AnalysisConfig.enable_resin_pocket`,
  `resin_pocket_graded`, `resin_pocket_material`,
  `resin_pocket_height_scale`, and `resin_pocket_length_scale`.
- **Progressive-damage FE.** `wrinklefe.solver.progressive_damage`
  (`ProgressiveDamageSolver`) load-steps a ply-discount FE solve to
  ultimate load — the only FE route that carries UD compression past
  first-ply failure; a [research output](interpreting_results.md#research-outputs), not an allowable. Controlled by
  `AnalysisConfig.enable_progressive_damage`,
  `progressive_n_increments`, `progressive_residual_factor`, and
  `progressive_max_strain`.

A movable wrinkle is supported through
`AnalysisConfig.wrinkle_z_position`, the through-thickness location of
the wrinkle as a fraction of the laminate thickness (`0.5` = mid-plane),
which also feeds the penetration gate's position factor.

In short: **use the angle-based analytical models for multidirectional
laminates, and the penetration gate for unidirectional laminates of the
material it was calibrated on**, because at a fixed angle the UD
knockdown still varies with through-thickness penetration. Which number
to carry in each case is set out in
[Interpreting results](interpreting_results.md).

For the full mechanism-by-mechanism derivation — kink-band confinement,
the tension two-mechanism minimum, the penetration gate, the
progressive-damage crack-band, and the cohesive law — see the
[Theory: physics & mechanics](theory.md) page. See the
[API reference](api/index.rst) for the full public surface and the
[validation page](validation.md) for how these models compare against
experiment.
