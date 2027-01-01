# WrinkleFE Architecture

## Module Dependency Diagram

```
core ←─→ elements ──→ solver ──→ analysis ──→ sweep, convergence,
  │                     ↑           ↑          goalseek, stochastic, io
  ├──→ failure ─────────┴───────────┘
  └──→ viz
```

`core` is the base layer. Two of its mesh modules borrow element-level
helpers from `elements` (`core/mesh.py` the hex8 centroid Jacobian,
`core/cohesive_mesh.py` the cohesive element), so those two packages
import each other. `failure` depends only on `core`; `solver` uses
`failure` for progressive damage. The drivers on the right import
`analysis`. `viz` needs only `core` at import time, and `cli` imports
the rest lazily.

## Data Flow

```
AnalysisConfig          User-specified parameters (amplitude, wavelength,
       │                morphology, loading, layup, material, mesh density,
       │                and the opt-in defect/solver features below)
       ▼
WrinkleAnalysis.run     Orchestrates the full pipeline:
       │
       │   1.  Build Laminate from material + stacking sequence
       │   2.  Create the wrinkle field — GaussianSinusoidal profile in a
       │       WrinkleConfiguration; a WrinkleSurface3D wrapper when a
       │       non-uniform `transverse_mode` varies A across the width;
       │       a WrinkleSpec list when `wrinkles` (multi-wrinkle) is set
       │   3.  Analytical predictions — BF kink-band (compression) or the
       │       two-mechanism tension model, OR the (theta, D/T, z)
       │       penetration gate when `penetration_gate` is set; plus the
       │       closed-form modulus knockdown and the damage index
       │         3a. load-path eccentricity, the bending-regime flag and
       │             the eccentric-column bending bound; process scope
       │         3b. CLT first-ply failure under a thermal load (`delta_T`)
       │   4.  Generate WrinkleMesh -> MeshData (structured hex), then the
       │       per-element material overrides, in order:
       │         4a2. crest resin lens        (`enable_resin_pocket`)
       │         4a3. surface resin pockets   (`enable_surface_resin_pockets`,
       │              auto-enabled for the `tool_flat` morphology)
       │         4a4. compaction Vf gradient  (`enable_vf_gradient`; supersedes
       │              the binary surface-pocket tag, composes with the lens)
       │         4b.  mesh-based max fibre angle (accounts for the decay mode)
       │   5.  FE solve, branching:
       │         - CZM              -> NewtonRaphsonSolver over cohesive
       │           (`enable_czm`)      interface elements; returns early
       │         - progressive      -> ProgressiveDamageSolver on the wrinkled
       │           damage             mesh AND a pristine baseline (ultimate
       │                              strength), then the linear solve below
       │         - linear (default) -> StaticSolver with the loading's BCs
       │   6.  Evaluate failure on the FE field (FailureEvaluator)
       │   6b. Retention factors vs a pristine baseline solve
       ▼
AnalysisResults         Analytical + FE knockdowns, eccentricity and bending
                        flag, modulus retention (local and global), FPF
                        retention factors, progressive
                        ultimate strengths and load history, CZM damage /
                        energy / crack lengths, damage fields, morphology
                        factors, mesh data, field results
```

With `analytical_only=True` the run stops after step 3 (no mesh, solve,
failure evaluation or retention); every defect feature in 4a is opt-in
and FE-only.

Around that core sit the modules that *drive* the pipeline rather than
extend it: `sweep/parametric_sweep.py` and `convergence.py` sweep it,
`goalseek.py` inverts it (the largest defect still meeting a target,
backed off to the safe side and forward-verified), and `stochastic.py`
propagates input distributions through it.

## Public API

```python
from wrinklefe.analysis import WrinkleAnalysis, AnalysisConfig, AnalysisResults

config = AnalysisConfig(
    amplitude=0.366, wavelength=16.0, width=12.0,
    morphology="concave", loading="compression",
)
result = WrinkleAnalysis(config).run()
print(result.summary())
```

For lower-level access:

```python
from wrinklefe.core.material import OrthotropicMaterial, MaterialLibrary
from wrinklefe.core.laminate import Laminate, LoadState
from wrinklefe.core.wrinkle import GaussianSinusoidal
from wrinklefe.core.morphology import WrinkleConfiguration, MORPHOLOGY_PHASES
from wrinklefe.core.mesh import WrinkleMesh, MeshData
from wrinklefe.solver.static import StaticSolver
from wrinklefe.failure.evaluator import FailureEvaluator
```

## Core Modules

| Module | Description |
|--------|-------------|
| `core/material.py` | `OrthotropicMaterial` dataclass + `MaterialLibrary` (17 built-in fibre-reinforced systems + 1 isotropic neat-epoxy card) |
| `core/laminate.py` | `Laminate`, `Ply`, `LoadState`; Classical Lamination Theory ABD matrices |
| `core/wrinkle.py` | `GaussianSinusoidal` wrinkle profile: z(x) = A exp(-x^2/w^2) cos(2pi x/lam) |
| `core/morphology.py` | `WrinkleConfiguration`, `WrinklePlacement`, `MORPHOLOGY_PHASES`; phase-to-Mf mapping; `CLOSED_FORM_SHAPES` (`rod`, `dent`, `hump`, `strip`) and `closed_form_ply_weights`, the shapes without a mesh |
| `core/mesh.py` | `WrinkleMesh` generates structured hex mesh; returns `MeshData` (nodes, elements, fiber angles) |
| `core/transforms.py` | Stress/strain coordinate transforms between material and global frames |
| `core/penetration_gate.py` | `GateParameters`, `penetration_gate_kd` -- closed-form UD (theta, D/T, z) penetration-gate knockdown; calibration presets `GATE_LI2024_MOULDED`, `GATE_LI2025_VACBAG` |
| `core/resin_pocket.py` | `ResinPocketSpec`, `compute_resin_mask`, `compute_resin_blend` -- graded neat-epoxy lens at the wrinkle crest; also `SurfacePocketSpec` / `compute_surface_resin_blend` (tool-flat trough pockets) and the shared `element_heights` metric |
| `core/compaction.py` | `VfGradientSpec`, `compute_vf_field` -- compaction-driven local fibre-volume-fraction / ply-thickness gradient (`Vf = vf_nominal * h0/h`), materials scaled by the micromechanics `Vf` ratio |
| `core/micromechanics.py` | Constituent (fibre + matrix + `Vf`) to ply constants; `FIBER_PRESETS` / `MATRIX_PRESETS`. Used as a *ratio* by `compaction`, not for absolute cards |
| `core/layup.py` | `parse_layup`, `to_contracted_layup`, `validate_ply_angle` -- single source of truth for contracted layup notation and the `\|angle\| <= 90` rule |
| `core/cohesive_mesh.py` | `insert_cohesive_interface` -- splits a hex8 mesh at a z-plane and inserts zero-thickness cohesive elements |
| `core/eccentricity.py` | `load_path_eccentricity`, `single_bump_section`, `bending_knockdown`, `bending_caveat` -- load-path eccentricity e/t, the bending-regime flag and the eccentric-column bending bound (issues #439, #452); `ONE_SIDED_TROUGH_ADVICE` |
| `core/process.py` | `ManufacturingProcess`, `VALIDATION_EVIDENCE`, `process_scope_caveat`, `gate_scope_caveat` -- the manufacturing route and the validated-scope warnings (issue #445) |
| `core/margins.py` | `regime_for`, `build_margin_table`, `lookup_margin`, `margin_for_results` -- regime-conditional validation margins (issue #455), read from the generated package data `core/validation_margins.json` |
| `core/fit.py` | `fit_profile`, `rank_families`, `load_trace` -- least-squares fit of a wrinkle profile family to a measured trace |
| `elements/hex8.py` | Standard 8-node hexahedral element stiffness, B-matrix, and `geometric_stiffness_matrix` (initial-stress K_geo) |
| `elements/hex8i.py` | `Hex8IElement` -- incompatible-modes hex element (improved bending). Standalone: no solver uses it |
| `elements/gauss.py` | Gauss quadrature points and weights (1D/3D) |
| `elements/cohesive8.py` | 8-node zero-thickness cohesive interface element with the bilinear traction-separation law and Benzeggagh-Kenane mode mixity |
| `solver/static.py` | `StaticSolver` -- direct or iterative linear solve |
| `solver/assembler.py` | `GlobalAssembler` -- global stiffness assembly from element contributions; also `assemble_geometric_stiffness` (K_geo) for buckling |
| `solver/boundary.py` | `BoundaryCondition`, `BoundaryHandler` -- apply Dirichlet/Neumann BCs |
| `solver/results.py` | `FieldResults` -- displacement, stress, strain fields over the mesh |
| `solver/nonlinear.py` | `NewtonRaphsonSolver` -- displacement-controlled nonlinear static solve |
| `solver/arclength.py` | `ArcLengthSolver` -- Crisfield cylindrical arc-length continuation. Experimental: no analysis path uses it |
| `solver/progressive_damage.py` | `ProgressiveDamageSolver`, `ProgressiveDamageResult` -- load-stepping ply-discount damage to ultimate load (optional crack-band fibre-mode regularization) |
| `solver/buckling.py` | `LinearBucklingSolver`, `BucklingResult`, `microbuckling_knockdown` -- linearized (eigenvalue) buckling from the geometric stiffness |
| `solver/czm_history.py` | `CzmDamageRecorder`, `CzmDamageHistory`, `CzmOnset` -- per-increment record of cohesive damage on the CZM path, including the delamination-onset load (issue #453) |
| `failure/base.py` | `FailureCriterion` ABC and `FailureResult` dataclass |
| `failure/larc05.py` | LaRC05 composite failure criterion implementation |
| `failure/hashin.py`, `puck.py`, `tsai_wu.py`, `tsai_hill.py`, `max_stress.py`, `max_strain.py` | The other ply-level criteria behind the same `FailureCriterion` ABC |
| `failure/kinkband.py` | Budiansky-Fleck kink-band classes shared with the analytical path |
| `failure/delamination.py` | `build_delamination_report` -- interfacial delamination, from the cohesive damage state, as a failure mode alongside the ply criteria |
| `failure/progressive.py` | Material-degradation strategies applied after a criterion detects damage: `PlyDiscount` (used by the progressive solver) and `ContinuumDamage` (experimental: no analysis path uses it) |
| `failure/evaluator.py` | `FailureEvaluator` applies criteria across all elements; `LaminateFailureReport` |
| `viz/plots_2d.py` | 2D matplotlib plots (wrinkle profiles, knockdown curves, distributions) |
| `viz/plots_3d.py` | 3D plots: matplotlib mesh/contour/mode-shape renders, plus optional PyVista cohesive-interface damage and crack-front plots (the `vtk` extra) |
| `viz/style.py` | Publication styling constants and helpers |
| `viz/plotly_figs.py` | Interactive Plotly mesh, contour and failure-index figures for the app (optional `plotly` extra, loaded lazily) |
| `sweep/parametric_sweep.py` | Cross-product sweep over amplitude/wavelength/phase (each point run for the three named morphologies); JSON output and PNG plots |
| `convergence.py` | `mesh_convergence_study` -- refines `nx`/`ny`/`nz_per_ply` until the FE numbers settle |
| `goalseek.py` | `find_critical_value`, `CriticalValueResult` -- inverse goal-seek for the largest defect meeting a target, backed off to the safe side and forward-verified |
| `stochastic.py` | `probabilistic_analysis`, `ProbabilisticResults` -- LHS / Monte-Carlo propagation of input distributions to percentile knockdowns (explicitly *not* A-/B-basis values) |
| `analysis/` | Top-level orchestrator, a package imported as `wrinklefe.analysis`. `WrinkleAnalysis` (with `run`, `compare_morphologies` and `parametric_sweep`) is in `_pipeline.py` and inherits the rest of its methods from one class per concern: the cohesive path (`_czm_path.py`), failure evaluation and retention (`_evaluation.py`), meshes and material zones (`_mesh_zones.py`) and the closed-form results of a run (`_analytical_path.py`), over shared solve helpers in `_common.py`. `AnalysisConfig` is in `_config.py`, the checks it runs on itself in `_validation.py`, `WrinkleSpec` in `_wrinkle_spec.py`, `AnalysisResults` in `_results.py`, the closed-form models in `_analytical.py`, and the FE per-ply failure report in `_fe_report.py`. The submodules are private; everything is re-exported from the package |
| `cli.py` | Entry point referenced by `[project.scripts]` (the `wrinklefe` command) |
| `io/export.py` | Legacy JSON (deprecated since 1.3; `io/results.py` replaces it), Abaqus `.inp`, and legacy VTK export (no extra dependencies); the NCR validation summary (`build_analysis_summary`, `recommend_disposition`, `_SEVERITY_BANDS`, `export_summary`) |
| `io/results.py` | Schema-versioned JSON (`SCHEMA_VERSION` 2.2) and per-ply CSV export, complementing `io/export.py` |
| `io/archive.py` | `save_results`, `load_results` -- lossless archive of a full `AnalysisResults` (`.wfr`) for reloading without re-solving |
| `io/permalink.py` | `encode_config`, `decode_config`, `permalink_url` -- an `AnalysisConfig` encoded in a URL (the app's share links) |

## Wrinkle-defect modelling

A group of modules adds defect-aware physics on top of the baseline
wrinkled-mesh FE path. Each is opt-in and composes with the others through
`MeshData`'s per-element material override.

- **Resin-pocket material zone** (`core/resin_pocket.py`). The machined cosine
  insert that creates the wrinkle in the Li UD glass/epoxy datasets is co-cured
  bulk epoxy, so the lens it leaves at the crest is fibre-free, soft, isotropic
  matrix rather than homogenised composite. `ResinPocketSpec` describes the
  lens geometry; `compute_resin_mask` flags the hex elements whose centroids
  fall inside it and `compute_resin_blend` produces a graded `(1 - w) * host +
  w * resin` weight. The defect is counted once: the modulus is blended in and
  the fibre-misalignment angle is scaled by `(1 - w)` (`MeshData.resin_angle_scale`)
  so the resin and kink-band paths do not double-count. The neat-epoxy card is
  `EPOXY_S6C10`, built via `OrthotropicMaterial.isotropic`.

- **Progressive-damage FE** (`solver/progressive_damage.py`). The linear path
  reports only a first-ply failure index, i.e. the onset of failure, not
  the load the coupon finally carries. The
  `ProgressiveDamageSolver` ramps the applied strain in increments, re-solving
  with the `StaticSolver` and degrading newly-failed elements (ply-discount, by
  failure-mode family) until each increment settles; the peak carried stress
  over the history is the ultimate strength. An optional crack-band (Bažant-Oh)
  regularization of the dominant fibre-compression mode makes it
  mesh-objective (within 6 % on the Li (2025) coupons; VALIDATION.md). This is the
  only FE route that carries UD compression past first-ply failure, and a
  research output rather than an allowable.

- **Penetration gate** (`core/penetration_gate.py`). The angle-only
  Budiansky-Fleck knockdown is scale-invariant and cannot reproduce the strong
  dependence of compressive strength on through-thickness penetration `D/T`.
  The closed-form UD predictor is `KD = 1 - (1 - KD_angle(theta)) * S(D/T) * P(z)`,
  with `GateParameters` carrying the calibrated `(gamma_Y, dt0, p)` (and an
  optional position exponent). `penetration_gate_kd` / `predict_from_geometry`
  evaluate it, `calibrate_gate` least-squares-fits it, and the presets
  `GATE_LI2024_MOULDED` / `GATE_LI2025_VACBAG` cover the two AC318/S6C10
  realizations. It is wired into the analysis via `AnalysisConfig.penetration_gate`.

- **Linear buckling / geometric stiffness** (`solver/buckling.py`). Compressive
  failure of a wrinkled UD laminate is at root a geometric instability that a
  fixed-geometry static solve cannot capture. `elements/hex8.py` supplies the
  per-element `geometric_stiffness_matrix` and `solver/assembler.py` the
  `assemble_geometric_stiffness` (K_geo); `LinearBucklingSolver` then solves the
  generalized eigenproblem `K phi = -lambda K_geo phi`, and
  `microbuckling_knockdown` returns the ratio of wrinkled to pristine critical
  load factors. Kept as structural-buckling infrastructure.

- **Surface resin pockets** (`core/resin_pocket.py`, `SurfacePocketSpec` /
  `compute_surface_resin_blend`). The complement of the crest lens. A part
  cured against rigid tooling or a caul sheet has a perfectly flat outer
  surface: the undulation is confined to the interior and the wrinkle
  troughs fill with neat resin just under that flat surface. The FE path
  tags, in the chosen outer band(s), the transition element spanning the
  gap between the flat surface and the outermost undulating ply, and blends
  in the resin card by the excess-stretch fraction. This *is* the defining
  physics of the `tool_flat` morphology, so it auto-enables there (without
  it the flat pinned surface would silently stretch fibre elements over the
  troughs). Requires a tool-flat surface: `uniform`, and `graded` with a
  non-zero `decay_floor`, leave wavy surfaces and are rejected.

- **Compaction Vf / ply-thickness gradient** (`core/compaction.py`, with
  `core/micromechanics.py`). A wrinkle constrained by tooling does not keep
  a constant ply thickness: resin is squeezed out of the compacted regions
  and pools where the geometry opens up. `Vf_local = vf_nominal * h0 / h`
  (fibre content conserved) drives per-element materials obtained by
  scaling the preset card with the micromechanics `Vf` *ratio*, so the
  model's absolute bias cancels and only the trend survives — stiffnesses
  and CTEs move, Poisson ratios and all strengths stay at the preset
  values. It is the continuous generalization of the binary surface-pocket
  tag and supersedes it when enabled; the crest lens composes unchanged.

- **Through-width (transverse) wrinkle surfaces**
  (`AnalysisConfig.transverse_mode`, `core/wrinkle.py`'s
  `WrinkleSurface3D`). Real manufacturing wrinkles are localized across the
  specimen width, not uniform across it. The non-uniform modes decay the
  amplitude toward the edges (`gaussian_decay`), ripple it across the width
  (`sinusoidal_y`), or confine it to a mid-width patch (`elliptical`).
  FE-only — the variation exists only in the mesh — and not combinable with
  multi-wrinkle or CZM; `uniform` (the default) builds the bare x-only
  profile bit-identically.

- **Movable through-thickness position** (`AnalysisConfig.wrinkle_z_position`).
  The wrinkle centre's through-thickness position is a fraction of the laminate
  thickness (`0.5` = mid-plane); the graded per-ply decay and the resin lens
  centre there, and the penetration gate's position factor `P(z)` makes a
  near-surface wrinkle far milder than a mid-plane one.

## Logging

Library modules report progress through standard `logging` with one module-level logger each (`logging.getLogger(__name__)`), all under the `wrinklefe` hierarchy (e.g. `wrinklefe.analysis`, `wrinklefe.solver.static`, `wrinklefe.failure.evaluator`). The `wrinklefe.analysis` package is the one exception to "each": its submodules share the package's logger, so a record's name did not change when the module was split. Conventions:

- **DEBUG** — per-element/per-iteration detail (assembly progress, Newton residuals, preconditioner setup).
- **INFO** — one-line milestones (mesh built, solve timings, failure-criteria peaks, analysis complete with knockdown).
- **WARNING** — degraded-but-continuing situations (non-converged increments, preconditioner fallback, mesh decay-ratio feasibility).

The library never calls `logging.basicConfig` or attaches handlers; that is left to the application. The CLI's `-v`/`--verbose` flag attaches a stderr handler and sets the `wrinklefe` logger to DEBUG; without it the default output is unchanged. The legacy `verbose=` parameters on solver APIs are deprecated and ignored.

## Confinement Model

The matrix yield strain `gamma_Y` is not a fixed constant -- it depends on how much lateral support neighboring off-axis plies provide to the 0-degree plies that fail by kink-banding. Each 0-degree ply is scored by whether its neighbors are off-axis (confined) or also 0-degree (unconfined). The effective yield strain is a **three-parameter** model:

```
gamma_Y_eff = max(0.032 + 0.050 * f_confined
                        - 0.010 * max(n_block_max - 1, 0),  0.016)
```

where `f_confined` is the weighted confinement fraction (0 = unconfined UD, 1 = every 0-deg ply bracketed by off-axis neighbours) and `n_block_max` is the longest run of consecutive 0-deg plies. The `0.050 * f_confined` term rewards dispersion; the `0.010 * (n_block_max - 1)` **block penalty** captures that the inner 0-deg faces of a thick 0-block are bracketed by another 0-deg ply that does *not* restrain kink-band lateral expansion, so blocked 0-plies kink at a lower applied shear strain than the neighbour-counting score alone predicts. The result is floored at `0.016` (half the UD value) so a long block cannot drive `gamma_Y_eff` to zero (a degenerate Budiansky-Fleck knockdown). The block penalty is suppressed for pure UD `[0]_n` (no off-axis plies) so UD stays at `0.032`. Since issue #569 it fades out towards UD on the profile-averaged path: above 40% 0-deg plies a budget below `0.032` is raised towards it linearly, reaching it at 87.5% (the peak-angle path is described next). This means dispersed layups like `[0/45/90/-45]s` are significantly more resistant to wrinkle-induced knockdown than blocked layups like `[0_4/90_4]s`.

**UD-dominated exception (issues #451, #569).** On the peak-angle compression path (`uniform`, `tool_flat`, the dual wrinkles and lists) a laminate with at least 87.5% 0-deg plies does not use the confinement model: its budget is the material card's `S12 / Xc` (`_ud_kink_strain_budget`), blended in from 40% 0-deg plies, so `KD_BF = g / (g + theta_eff)` with the default `c_AF = 0`. This is Budiansky-Fleck with an intrinsic misalignment, normalised by the pristine `Xc`. The profile-averaged path (`graded`, `rod`, `dent`, `hump`) keeps `gamma_Y_eff`, and every multidirectional validation layup (at most 40% 0-deg plies) is unchanged. `AnalysisResults.gamma_Y_eff` reports the budget the path actually used.
