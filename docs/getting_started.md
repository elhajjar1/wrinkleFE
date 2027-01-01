# Getting started

## Install

Install WrinkleFE from PyPI:

```bash
pip install wrinklefe                # core: analytical + FE pipeline
pip install "wrinklefe[streamlit]"   # + the Streamlit web app
pip install "wrinklefe[vtk]"         # + 3D cohesive-zone PyVista plots (pulls in VTK)
```

The `vtk` extra is optional — the plain install stays lean and
headless-safe (no VTK); add it only for the 3D cohesive-zone renders.

From a clone, `pip install -e ".[all]"` installs everything including
the dev tooling (and the `vtk` extra). For the unreleased development
version, `pip install "git+https://github.com/elhajjar1/wrinkleFE.git"`.

## A five-minute analysis

```python
from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis

config = AnalysisConfig(
    amplitude=0.366, wavelength=16.0, width=12.0,
    morphology="stack", loading="compression",
)
result = WrinkleAnalysis(config).run()
print(result.summary())
```

`amplitude` is the **half-amplitude** in mm (peak displacement of the
wrinkled mid-surface from the flat reference); `wavelength` is the
crest-to-crest period; `width` is the longitudinal envelope decay
length. (For a bump at one face, `rod`, `dent` or `hump`, `amplitude` is
the full height and `wavelength` twice the length.) All lengths are
millimetres. The geometry inputs are defined in
[Units & conventions](units_conventions.md), the morphologies in the
[overview](overview.md), and every field with its default on the
{class}`~wrinklefe.analysis.AnalysisConfig` API page.

## Unidirectional wrinkle knockdown (penetration gate)

For *unidirectional* laminates the angle-only models under-predict the
scale effect: at a fixed misalignment angle the compressive knockdown
still drops as the wrinkle penetrates deeper through the thickness. The
penetration-gate model captures this from two inputs — the peak angle
`theta_deg` and the through-thickness penetration `D/T = A/T` — using a
calibrated preset:

```python
from wrinklefe.core.penetration_gate import (
    penetration_gate_kd,
    predict_from_geometry,
    GATE_LI2025_VACBAG,
)

# From the two model inputs directly:
kd = penetration_gate_kd(theta_deg=10.0, dt=0.12, params=GATE_LI2025_VACBAG)
print(f"knockdown = {kd:.3f}")

# Or straight from the wrinkle geometry (A, lambda, layup):
kd_geom = predict_from_geometry(
    amplitude=0.5, wavelength=15.0,
    n_plies=14, ply_thickness=0.183,
    params=GATE_LI2025_VACBAG,
)
print(f"knockdown = {kd_geom:.3f}")
```

`GATE_LI2025_VACBAG` (and `GATE_LI2024_MOULDED`) are calibrated to the
Li 2024/2025 UD glass/epoxy grids; `penetration_gate_kd` also takes an
optional `z_position` (0.5 = mid-plane) for the through-thickness
position factor. To route a full `AnalysisConfig` run through the gate,
set `AnalysisConfig.penetration_gate = GATE_LI2025_VACBAG`. (On a
`uniform` wave in compression the eccentric bending bound still applies, and
the lower of the two is reported.) The gate is
**UD-scoped** — do not apply it to multidirectional / blocked laminates
— and the shipped presets are **material-scoped**: they were fitted to
one glass/epoxy prepreg and do not transfer to UD carbon as shipped. On
the same ten carbon cases one preset is unsafe on every case and the
other is up to 82% conservative (see
[Interpreting results](interpreting_results.md)).

For the FE side, `AnalysisConfig.enable_resin_pocket=True` tags a soft
epoxy lens at the wrinkle crest, and
`AnalysisConfig.enable_progressive_damage=True` load-steps the solve to
ultimate load, past first-ply failure; both are documented on the
{class}`~wrinklefe.analysis.AnalysisConfig` API page.

The same pipeline is available from the command line:

```bash
wrinklefe analyze --amplitude 0.366 --wavelength 16 --morphology stack
wrinklefe sweep --parameter amplitude --min 0.1 --max 0.5 --steps 8 \
    --no-analytical-only --parallel 4   # full-FE sweep on 4 processes
wrinklefe converge --tolerance 0.01   # mesh-convergence study
wrinklefe stochastic --distribution amplitude:normal:0.4:0.05 \
    --n-samples 1000 --seed 11        # percentile knockdowns
wrinklefe critical --target-knockdown 0.85   # maximum acceptable amplitude
wrinklefe materials                   # list the material library
```

An `analyze` run can be saved to a config file and reloaded later.
`--save-config PATH` writes the effective configuration; `--config PATH`
reloads it, with any flag on the same command line overriding the file
value:

```bash
wrinklefe analyze --amplitude 0.4 --morphology concave --save-config case.json
wrinklefe analyze --config case.json                  # reuse verbatim
wrinklefe analyze --config case.json --amplitude 0.9  # override one value
```

The same round-trip is available on {class}`~wrinklefe.analysis.AnalysisConfig`
via `to_dict` / `from_dict` and `save_json` / `load_json`.

## Runnable examples

The repository's `examples/` directory contains scripts for the common
workflows — from a basic knockdown, parametric sweeps and morphology
comparison through CZM delamination, the penetration gate, progressive
damage, uncertainty propagation, cure residual stress, fitting a
measured micrograph trace and deriving an acceptance limit (the maximum
wrinkle amplitude that still meets a target knockdown). Each states its
expected runtime and output in its header, `examples/README.md` lists
them all, and CI executes them on every push.
