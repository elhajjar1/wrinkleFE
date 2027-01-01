# Tutorial: from micrograph to NCR attachment

A worked, end-to-end walkthrough of the workflow a stress engineer
actually runs: **measure** a wrinkle on a micrograph, **configure** the
analysis, **run** it, **read** the numbers, **derive the acceptance
limit**, and **export** the validation summary that gets attached to a
Nonconformance Report.

Every command below is real and every output block is trimmed but
unedited, produced on a minimal install (`pip install -e .`, no
extras). Your own run will differ in the date and provenance lines the
summary records.

The case: a 24-ply quasi-isotropic IM7/8552 panel, `[0/45/-45/90]_3s`,
with a single out-of-plane wrinkle found at the mid-thickness during
ultrasonic inspection and confirmed on a sectioned micrograph.

## 1. Measure the wrinkle

Three numbers come off the micrograph, all in millimetres (see
[Units & conventions](units_conventions.md)):

| Symbol | Config field | How to read it off the section |
|--------|--------------|--------------------------------|
| *A* | `amplitude` | The **half**-amplitude: `A = (z_max − z_min) / 2` of the wrinkled mid-surface against the flat reference. The peak-to-trough height you measure directly is `2A`. (For a bump at one face, `rod`, `dent` or `hump`, the full height, with `wavelength` twice its length.) |
| *λ* | `wavelength` | Crest-to-crest distance of the underlying cosine carrier along the load direction. |
| *w* | `width` | Longitudinal envelope decay length about the wrinkle centre — the Gaussian 1/e length over which the wrinkle dies away. |

For this panel the section gives a peak-to-trough height of 0.48 mm
(so `A = 0.24 mm`), a crest-to-crest spacing of 18 mm, and a wrinkle
that fades out over roughly 10 mm either side.

The fourth input is the **morphology** — how the wrinkle sits through
the thickness. `stack` (two aligned wrinkles, the dual-wrinkle baseline)
is the right default for an interior wrinkle spanning a ply interface;
`concave` is the most damaging in compression and `convex` the least.
A dent, a hump or a wrinkle over a rod is a different shape and has its own
name, because it bends the section: look at both faces of the part.
The [overview](overview.md) has the full set, and
[Interpreting results](interpreting_results.md) says how to choose.

## 2. Configure

Two equivalent paths.

### CLI

Pass the measurements as flags and write the effective configuration to
a file with `--save-config`, so the run is reproducible and the exact
inputs can be attached to the NCR:

```bash
wrinklefe analyze \
    --amplitude 0.24 --wavelength 18.0 --width 10.0 \
    --morphology stack --loading compression \
    --layup "[0/45/-45/90]_3s" --material IM7_8552 \
    --save-config wrinkle_NCR.json
```

`--save-config` writes every resolved field, not just the ones you
typed:

```text
{
  "amplitude": 0.24,
  "amplitude_profile": "constant",
  "amplitude_profile_axis": "x",
  "amplitude_profile_decay_length": null,
  "analytical_only": false,
  "angles": [
    0.0,
    45.0,
    ...
```

Re-running from the file reproduces the case exactly, and any flag on
the same command line overrides the stored value:

```bash
wrinklefe analyze --config wrinkle_NCR.json                  # reuse verbatim
wrinklefe analyze --config wrinkle_NCR.json --amplitude 0.30 # one override
```

### Streamlit app

```bash
pip install "wrinklefe[streamlit]"
streamlit run app.py   # from a clone of the repository
```

The sidebar carries the same fields — *Amplitude A [mm]*, *Wavelength λ
[mm]*, *Envelope width w [mm]*, the morphology selector, the layup and
material pickers. One difference to watch: the app's strain input is
*Applied strain magnitude [%]* and takes the magnitude only (the sign
comes from the loading mode), while the library and CLI take a signed
fraction — `1.0 %` in the app is `applied_strain = -0.01` in compression.
See [Units & conventions](units_conventions.md#percent-vs-fraction-the-one-place-they-differ).

### Python

```python
from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis

config = AnalysisConfig(
    amplitude=0.24, wavelength=18.0, width=10.0,
    morphology="stack", loading="compression",
)
result = WrinkleAnalysis(config).run()
```

`AnalysisConfig.save_json` / `load_json` are the API equivalents of
`--save-config` / `--config`.

## 3. Run

The command above already ran the analysis while saving the config
(about ten seconds — the analytical path alone is milliseconds; the FE
solve is the rest):

```text
=================================================================
  WrinkleFE Analysis Results
=================================================================

  Configuration:
    Morphology:      stack
    Amplitude:       0.240 mm
    Wavelength:      18.0 mm
    Width:           10.0 mm
    Amplitude profile: constant (d=None, axis=x)
    Loading:         compression
    Applied strain:  -0.0100

  Analytical Predictions:
    Morphology factor M_f:  1.0000
    Max angle theta_max:    4.79 deg (0.0836 rad)
    Effective angle:        4.79 deg (0.0836 rad)
    Damage index D:         0.2253
    Combined knockdown:     0.6961
    Modulus knockdown:      0.9811
    0-degree ply strength:  835.3 MPa
      (not the laminate's: apply the knockdown to its own pristine strength)
    Load-path eccentricity: e/t = 0.006 (e = 0.027 mm)
    Governing bound:        kink_band

  Mesh:
    Nodes:    4625
    Elements: 3456
    DOFs:     13875

  FE Results:
    Max displacement: 5.443343e-01 mm
    Modulus retention (local σ₁₁):  0.9983
    Modulus retention (global E_x): 0.9979

  First ply failure (factor on the applied load):
    Wrinkled laminate (FE):  0.610  (larc05, ply 15, fiber_kinking)
    Flat baseline (FE):      0.682  (larc05, ply 23, fiber_kinking)
    Pristine laminate (CLT): 0.700  (larc05, ply 0, fiber_kinking)
    FE strength retention:   larc05 0.8942
    FE strength is indicative, not an allowable: its accuracy depends on
    the laminate and the loading. See docs/interpreting_results.md.
=================================================================
```

Add `--analytical-only` to skip the FE solve when you only need the
closed-form screen, or `--no-fe` for the same effect.

## 4. Read the numbers

[Interpreting results](interpreting_results.md) is the full reference;
here is what this run says.

- **Combined knockdown 0.6961.** The predicted compressive strength of
  the wrinkled laminate is 69.61 % of the pristine one — a 30 % strength
  loss — from the Budiansky–Fleck kink-band path at a peak fibre
  misalignment of 4.79°. It is a ratio against the *pristine* laminate,
  not a margin against a design allowable.
- **0-degree ply strength 835.3 MPa.** The knockdown times the
  material's `Xc`, which is the strength of a 0° ply. It is not this
  quasi-isotropic laminate's strength: multiply the laminate's own
  pristine strength by 0.6961 for that.
- **Damage index D = 0.2253.** Reporting only — nothing in the knockdown
  is derived from it — but the severity banding reads it as a second,
  independent metric.
- **Modulus knockdown 0.9811 (closed form) and modulus retention
  0.9979 (FE, global).** The wrinkle costs about 30 % of the strength
  but under 2 % of the axial stiffness. That asymmetry is the point:
  **stiffness retention is not strength retention**, and a
  stiffness-based screen would have passed this wrinkle. Of the two FE
  numbers, quote `modulus_retention_global` (the coupon-level reaction
  response), not the local σ₁₁ proxy.
- **Load-path eccentricity e/t = 0.006.** Far below the 0.10 at which a
  compression result is flagged `bending_dominated`, so the kink-band
  knockdown is in its regime and no bending bound applies
  (`Governing bound: kink_band`).

Severity, from the bands in
[Interpreting results](interpreting_results.md#severity-bands): a
knockdown of 0.6961 lands in **Major** (≥ 0.50), while D = 0.2253 lands
in *Moderate* (< 0.40). The worst tier governs, so the recommendation is
Major — governed by residual strength.

## 5. Derive the acceptance limit

The forward question is "what does this wrinkle cost?". The question a
disposition is written around is the inverse: **"how large a wrinkle
could we have accepted?"** `wrinklefe critical` root-finds it:

```bash
wrinklefe critical --config wrinkle_NCR.json \
    --target-knockdown 0.85 --save-config wrinkle_NCR_limit.json
```

```text
============================================================
  WrinkleFE Critical-Value Search: amplitude
  Morphology: stack | Loading: compression | Analytical path
============================================================

  Objective: knockdown >= 0.8500   (direction: decreasing)
  Range:     [0.000000, 4.392000]  (lower: zero, upper: laminate_thickness)
  Scan:      9 points, log-spaced, 1 sign change

       amplitude    Knockdown   phase
------------------------------------------------------------
          0.0000       1.0000   scan
          0.0044       0.9890   scan
          0.0118       0.9712   scan
          0.0316       0.9286   scan
          0.0848       0.8404   scan
          0.2275       0.7041   scan
          0.6103       0.5671   scan
          1.6372       0.4801   scan
          4.3920       0.4439   scan
->        0.0780       0.8500   verify
------------------------------------------------------------

  Largest acceptable amplitude: 0.077971
  Achieved knockdown:  0.850005  (target 0.850000, rtol 1.0e-03)
  Criterion satisfied: knockdown 0.850005 >= 0.850000
  Forward-model evaluations: 15   (0.26 s)
============================================================
Critical configuration written to: wrinkle_NCR_limit.json
```

Read the `verify` row, not the scan: the answer is **backed off to the
safe side and re-evaluated**, so `0.077971 mm` satisfies
`knockdown >= 0.85` under a real forward run rather than by
interpolation. The measured 0.24 mm is more than three times that limit,
which is why this wrinkle is a Major nonconformance and not a paperwork
exercise.

A refusal is a returned outcome, not an exception — always check
`result.status` and read `result.message` before quoting a limit.

## 6. Export the NCR validation summary

`build_analysis_summary` assembles the geometry, laminate, engineering
results, cited criteria and the *non-binding* recommended disposition;
`export_summary` writes it as Markdown, JSON or PDF. The acceptance
limit rides along only when it was derived for this same configuration.

```python
import numpy as np

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis
from wrinklefe.goalseek import find_critical_value
from wrinklefe.io import build_analysis_summary, export_summary

config = AnalysisConfig.load_json("wrinkle_NCR.json")
result = WrinkleAnalysis(config).run()
limit = find_critical_value(config, target_knockdown=0.85)

summary = build_analysis_summary(
    defect={
        "amplitude_mm": config.amplitude,
        "wavelength_mm": config.wavelength,
        "width_mm": config.width,
        "morphology": config.morphology,
        "loading": config.loading,
        "ply_thickness_mm": config.ply_thickness,
        "n_plies": len(config.angles),
        "layup": config.angles,
        "material_name": config.material.name,
    },
    engineering={
        "analytical_knockdown": result.analytical_knockdown,
        "analytical_strength_MPa": result.analytical_strength_MPa,
        "damage_index": result.damage_index,
        "max_angle_deg": np.degrees(result.max_angle_rad),
        "effective_angle_deg": np.degrees(result.effective_angle_rad),
        "morphology_factor": result.morphology_factor,
        "fe": {
            "modulus_retention": result.modulus_retention,
            "modulus_retention_global": result.modulus_retention_global,
            "retention_factors": result.retention_factors,
        },
    },
    critical_limit={
        "parameter": "amplitude",
        "parameter_units": "mm",
        "objective": "knockdown",
        "target": 0.85,
        "critical_value": limit.critical_value,
        "achieved_knockdown": limit.achieved_knockdown,
        "method": "analytical",
        "n_evaluations": limit.n_evaluations,
        "rtol": limit.rtol,
    },
    config=config,
    warnings=result.validity_warnings(),
    reference="NCR-2026-0417",
    prepared_by="R. Stress",
)

export_summary(summary, "NCR-2026-0417-wrinkle.md", fmt="md")
```

The rendered attachment (sections 3 and 5 shown, with the
validation-margin definition and the FE-strength caveat notes trimmed
from section 3; the file also carries the date, tool version,
provenance, geometry, laminate, the analysis settings and cited
criteria):

```markdown
## 3. Engineering analysis (WrinkleFE)

- Analytical knockdown: **0.6961** (69.61% residual strength)
- Validation margin: **insufficient evidence** (7 validation cases in this regime; at least 10 needed)
- Margin regime: kink-band (analytical, Budiansky-Fleck); compression; multidirectional; not bending-dominated (n = 7)
- 0° ply strength: 835.3 MPa (not the laminate's: apply the knockdown to the laminate's own pristine strength)
- Damage index D: **0.2253**
- Max fibre misalignment: 4.789°
- Effective fibre angle: 4.789°
- Morphology factor: 1

**Finite-element evaluation**

- Modulus retention (local σ₁₁ proxy): 0.9983
- Modulus retention (global coupon E_x/E_x0): 0.9979
- Min strength retention: 0.8942
- Governing criterion: — (mode: —, ply: —)

**Acceptance limit (goal-seek)**

- Largest acceptable amplitude: **0.07797** mm
- Criterion: knockdown ≥ 0.85
- Achieved at that value: knockdown 0.85
- Method: analytical path, 15 forward evaluations, rtol 0.001
- Basis: Largest value still satisfying the target under a real forward
  evaluation: the root-find is backed off to the safe side and
  re-verified, so this is not an interpolation of the scan curve.

## 5. Recommended disposition (NON-BINDING)

> **Load cases covered:** This assessment covers fibre waviness under
  in-plane compression or tension. Interlaminar (short-beam) shear,
  bending loads and porosity are not assessed. A wrinkle that is mild in
  compression can be severe in interlaminar shear, and a passing
  short-beam shear test does not clear a wrinkle.

- **Severity:** Major
- **Recommended path:** REPAIR or REWORK per a qualified procedure with
  full MRB substantiation. Customer/DER concurrence is likely required.
- **Rationale:** Predicted residual strength is 69.6% of pristine
  (≈30.4% strength loss); damage index D = 0.225. Severity is governed
  by residual strength (analytical knockdown). Loading is
  compression-dominated: of the in-plane loads this tool covers,
  compression is the most severe for fibre wrinkles (kink-band /
  micro-buckling driven), so treat the recommendation conservatively.
- **Required approvals:** [Design Engineering, Stress, Quality, Customer/DER]
```

The attachment closes with the language every WrinkleFE summary carries:

> This validation summary was prepared with WrinkleFE decision-support
> tooling and is intended as an attachment to a Nonconformance Report.
> The analysis and recommendation are advisory and do not constitute a
> final material disposition. A qualified Material Review Board must
> review, may modify, and formally approve the disposition.

The summary deliberately carries no NCR number, part/serial, work order
or MRB sign-off: that paperwork lives on the NCR this is attached to.
`fmt="json"` writes the structured form and `fmt="pdf"` a paginated PDF;
the Streamlit app exposes the same generator on its **Export** tab.

## Where to go next

- The wrinkle here is multidirectional. For a **unidirectional**
  laminate in compression the angle-only knockdown is scale-invariant
  and misses the penetration effect — use the penetration gate
  (`--gate li2025-vacbag`) on the glass/epoxy its presets were fitted
  to, and the progressive-damage FE path (`--progressive`) to study the
  mechanism. For other UD materials see
  [Interpreting results](interpreting_results.md#which-number-governs).
  See also [getting started](getting_started.md) and
  `examples/11_penetration_gate.py` / `examples/12_progressive_damage.py`.
- Measurement uncertainty on *A* and *λ* propagates to the knockdown:
  `wrinklefe stochastic` (and `examples/14_stochastic_knockdown.py`)
  turn input distributions into percentile knockdowns.
- The `examples/` directory holds runnable scripts for every workflow,
  each with its expected runtime in the header.
