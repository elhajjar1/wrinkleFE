#!/usr/bin/env python3
"""Recompute every validation-ledger case and compare against baselines.

One command from a clean checkout:

    python scripts/validate.py            # recompute + compare, exit 1 on drift
    python scripts/validate.py --update   # re-pin baselines after a deliberate change

The ledger (tests/test_validation/ledger.json) carries, per case, the
full analysis recipe, the measured experimental knockdown, and a pinned
``expected_analytical_kd`` computed by the current code. This script is
the reproducible harness named in issue #254 as the precondition for
re-landing the graded compression decay fix (reverted in 00584b4): run
it before and after a model change and every row that moved is visible,
with measured-vs-predicted error statistics per dataset.

Issue #326 extends the same guard to the **stiffness** (axial-modulus)
knockdown: cases that also pin ``expected_analytical_modulus_kd`` have
their ``analytical_modulus_knockdown`` recomputed and compared the same
way, so the closed-form CLT modulus estimate (added in #324) can no
longer drift silently. ``--update`` re-pins both baselines.

Issue #455: the regime-conditional validation margins shipped in
``src/wrinklefe/core/validation_margins.json`` are fitted from the pinned
values (``scripts/fit_margins.py``). A plain run also fails when that
table is stale, and ``--update`` regenerates it after re-pinning, so a
deliberate model change needs one command.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = REPO / "tests" / "test_validation" / "ledger.json"

sys.path.insert(0, str(REPO / "src"))


def case_config(dataset: dict, case: dict, *, with_gate: bool = False):
    """Build the AnalysisConfig for one ledger case (the reference recipe).

    Recipe fields default to the dataset level, but a case may override
    ``morphology``, ``layup``, ``ply_thickness_mm``, ``material`` or
    ``loading`` (used by Dataset G, whose uniform and graded specimens
    differ in morphology, layup and ply thickness).

    With ``with_gate=True`` (and the dataset naming a ``penetration_gate``
    preset), the config also carries the calibrated penetration gate and
    the case's through-thickness position ``z_frac`` (default 0.5,
    mid-plane) — the recipe for the UD gate path (issues #161 / D.3),
    whose ``analytical_knockdown`` is the gate value instead of plain
    Budiansky-Fleck.
    """
    from wrinklefe.analysis import AnalysisConfig
    from wrinklefe.core.layup import parse_layup
    from wrinklefe.core.material import MaterialLibrary

    def field(key):
        return case[key] if key in case else dataset[key]

    def optional(key, cfg_key=None, cast=float):
        # Optional recipe fields (dataset-level, case-overridable):
        # Dataset H's one-sided surface trough needs an envelope width
        # that is not the wavelength, interfaces near the top surface
        # and a through-thickness position on the PLAIN path too.
        if key in case or key in dataset:
            kwargs[cfg_key or key] = cast(field(key))

    kwargs = {}
    optional("width_mm", "width")
    optional("interface_1", cast=int)
    optional("interface_2", cast=int)
    optional("wrinkle_z_position")
    optional("surface_pocket_side", cast=str)
    optional("surface_transition_plies", cast=int)
    optional("enable_surface_resin_pockets", cast=bool)
    # A 'tool_flat' recipe auto-enables its FE-only surface pockets
    # unless the config is analytical-only, and the analytical path then
    # refuses them, so Dataset H's one-sided trough recipe says it is
    # analytical (issue #461). FE scoring re-enables the pockets.
    optional("analytical_only", cast=bool)
    optional("decay_floor")
    # Optional: AnalysisConfig's unset strain is 1 % in the ``loading``
    # direction, and an explicit value must agree with it in sign.
    optional("applied_strain")
    optional("domain_length_mm", "domain_length")
    optional("domain_width_mm", "domain_width")
    # Distributed multi-wave recipes (Dataset I): every wave shares the
    # case's amplitude / wavelength / width and is placed at its own
    # longitudinal station and ply interface. A station x maps to the
    # phase offset that shifts the domain-centred profile there.
    placements = case.get("wrinkle_placements",
                          dataset.get("wrinkle_placements"))
    if placements:
        from wrinklefe.analysis import WrinkleSpec

        lam = float(case["wavelength_mm"])
        width = float(kwargs.get("width", lam))
        centre = float(kwargs.get("domain_length", 0.0)) / 2.0
        kwargs["wrinkles"] = [
            WrinkleSpec(
                amplitude=case["amplitude_p2p_mm"] / 2.0,
                wavelength=lam,
                width=width,
                ply_interface=int(pl["ply_interface"]),
                phase_offset=2.0 * math.pi * (float(pl["x_mm"]) - centre) / lam,
            )
            for pl in placements
        ]
    if with_gate:
        import wrinklefe.core.penetration_gate as pg

        preset_name = dataset["penetration_gate"]
        kwargs["penetration_gate"] = getattr(pg, preset_name)
        kwargs["wrinkle_z_position"] = float(case.get("z_frac", 0.5))

    return AnalysisConfig(
        amplitude=case["amplitude_p2p_mm"] / 2.0,
        wavelength=case["wavelength_mm"],
        width=kwargs.pop("width", None) or case["wavelength_mm"],
        morphology=field("morphology"),
        loading=field("loading"),
        material=MaterialLibrary().get(field("material")),
        angles=parse_layup(field("layup")),
        ply_thickness=field("ply_thickness_mm"),
        **kwargs,
    )


def run_case(dataset: dict, case: dict) -> float:
    """Recompute one case's analytical *strength* knockdown."""
    from wrinklefe.analysis import WrinkleAnalysis

    cfg = case_config(dataset, case)
    return float(
        WrinkleAnalysis(cfg).run(analytical_only=True).analytical_knockdown
    )


def run_case_both(dataset: dict, case: dict) -> tuple[float, float]:
    """Recompute the analytical strength and modulus knockdowns in one solve.

    Returns ``(strength_kd, modulus_kd)``. The modulus knockdown is the
    closed-form CLT series-average ``analytical_modulus_knockdown`` (#324),
    which is 1.0 for any non-unidirectional / degenerate config.
    """
    from wrinklefe.analysis import WrinkleAnalysis

    cfg = case_config(dataset, case)
    result = WrinkleAnalysis(cfg).run(analytical_only=True)
    return (
        float(result.analytical_knockdown),
        float(result.analytical_modulus_knockdown),
    )


def run_case_gate(dataset: dict, case: dict) -> float:
    """Recompute one case's penetration-gate strength knockdown.

    Requires the dataset to name a ``penetration_gate`` preset. The gate
    (issue #161 / item D.3) is the UD strength path that is sensitive to
    amplitude and through-thickness position independently of the peak
    angle — the axis plain Budiansky-Fleck cannot see.
    """
    from wrinklefe.analysis import WrinkleAnalysis

    cfg = case_config(dataset, case, with_gate=True)
    return float(
        WrinkleAnalysis(cfg).run(analytical_only=True).analytical_knockdown
    )


def _margins_module():
    """``scripts/fit_margins.py``, loaded by path (issue #455)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "fit_margins", REPO / "scripts" / "fit_margins.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--update", action="store_true",
        help="re-pin expected_analytical_kd to the current code's output "
             "and regenerate the validation margins from the re-pinned "
             "ledger",
    )
    args = parser.parse_args(argv)

    ledger = json.loads(LEDGER.read_text())
    tol = float(ledger["rel_tolerance"])
    failures = 0

    for dataset in ledger["datasets"]:
        has_gate = "penetration_gate" in dataset
        print(f"\n=== {dataset['name']}  ({dataset['reference']})")
        gate_hdr = (
            f"   {'KD gate':>8} {'gate pin':>9} {'drift%':>8} {'err%':>7}"
            if has_gate else ""
        )
        print(
            f"{'case':<10} {'KD meas':>8} {'KD pred':>9} {'pinned':>9} "
            f"{'drift%':>8} {'meas err%':>10}   "
            f"{'Em meas':>8} {'Em pred':>9} {'Em pin':>9} {'drift%':>8}"
            f"{gate_hdr}"
        )
        str_errors = []
        mod_errors = []
        gate_errors = []
        for case in dataset["cases"]:
            predicted, predicted_mod = run_case_both(dataset, case)

            # --- strength knockdown (pinned for every case) ---
            pinned = float(case["expected_analytical_kd"])
            drift = abs(predicted - pinned) / max(abs(pinned), 1e-30)
            flag = ""
            if not drift <= tol:  # so that a NaN counts as drift
                flag = "  <-- DRIFT"
                failures += 1
            meas = case.get("measured_kd")
            if meas is not None:
                meas_err = 100.0 * (predicted - meas) / meas
                str_errors.append(abs(predicted - meas))
                meas_s = f"{meas:>8.3f}"
                meas_err_s = f"{meas_err:>10.1f}"
            else:
                meas_s = f"{'--':>8}"
                meas_err_s = f"{'--':>10}"

            # --- modulus knockdown (only where a baseline is pinned) ---
            if "expected_analytical_modulus_kd" in case:
                pinned_mod = float(case["expected_analytical_modulus_kd"])
                drift_mod = (
                    abs(predicted_mod - pinned_mod)
                    / max(abs(pinned_mod), 1e-30)
                )
                if not drift_mod <= tol:
                    flag += "  <-- MOD DRIFT"
                    failures += 1
                meas_mod = case.get("measured_kd_modulus")
                if meas_mod is not None:
                    mod_errors.append(abs(predicted_mod - meas_mod))
                    meas_mod_s = f"{meas_mod:>8.3f}"
                else:
                    meas_mod_s = f"{'--':>8}"
                mod_cols = (
                    f"   {meas_mod_s} {predicted_mod:>9.4f} "
                    f"{pinned_mod:>9.4f} {100 * drift_mod:>8.3f}"
                )
                if args.update:
                    case["expected_analytical_modulus_kd"] = round(
                        predicted_mod, 6
                    )
            else:
                mod_cols = ""

            # --- penetration-gate knockdown (UD datasets, issue #161) ---
            gate_cols = ""
            if has_gate:
                predicted_gate = run_case_gate(dataset, case)
                pinned_gate = case.get("expected_gate_kd")
                if pinned_gate is not None:
                    drift_gate = (
                        abs(predicted_gate - float(pinned_gate))
                        / max(abs(float(pinned_gate)), 1e-30)
                    )
                    if not drift_gate <= tol:
                        flag += "  <-- GATE DRIFT"
                        failures += 1
                    drift_gate_s = f"{100 * drift_gate:>8.3f}"
                    pin_gate_s = f"{float(pinned_gate):>9.4f}"
                else:
                    drift_gate_s = f"{'--':>8}"
                    pin_gate_s = f"{'--':>9}"
                if meas is not None:
                    gate_errors.append(abs(predicted_gate - meas))
                    gate_err_s = (
                        f"{100 * (predicted_gate - meas) / meas:>+7.1f}"
                    )
                else:
                    gate_err_s = f"{'--':>7}"
                gate_cols = (
                    f"   {predicted_gate:>8.4f} {pin_gate_s} "
                    f"{drift_gate_s} {gate_err_s}"
                )
                if args.update:
                    case["expected_gate_kd"] = round(predicted_gate, 6)

            print(
                f"{case['case']:<10} {meas_s} "
                f"{predicted:>9.4f} {pinned:>9.4f} {100 * drift:>8.3f} "
                f"{meas_err_s}{mod_cols}{gate_cols}{flag}"
            )
            if args.update:
                case["expected_analytical_kd"] = round(predicted, 6)
        if str_errors:
            mae = sum(str_errors) / len(str_errors)
            print(
                f"MAE strength vs measured KD: {mae:.4f}  "
                f"({len(str_errors)} cases)"
            )
        if mod_errors:
            mae_m = sum(mod_errors) / len(mod_errors)
            print(
                f"MAE modulus  vs measured KD: {mae_m:.4f}  "
                f"({len(mod_errors)} cases)"
            )
        if gate_errors:
            mae_g = sum(gate_errors) / len(gate_errors)
            print(
                f"MAE gate     vs measured KD: {mae_g:.4f}  "
                f"({len(gate_errors)} cases)"
            )

    margins = _margins_module()
    if args.update:
        LEDGER.write_text(json.dumps(ledger, indent=2) + "\n")
        print(f"\nBaselines re-pinned in {LEDGER.relative_to(REPO)}")
        table = margins.build_table(ledger)
        out = margins.write(table)
        print(f"Validation margins regenerated in {out.relative_to(REPO)}")
        print(margins.format_table(table))
        return 0
    stale = margins.check()
    if stale:
        print("\nThe validation margins (issue #455) are stale:")
        for diff in stale:
            print(f"  {diff}")
        print("Regenerate them with 'python scripts/fit_margins.py --write' "
              "(or 'python scripts/validate.py --update').")
    else:
        print("\nThe validation margins match the pinned ledger.")
    if failures:
        print(
            f"\n{failures} case(s) drifted beyond rel_tolerance={tol}. "
            "If the change is intentional, re-pin with --update and "
            "explain the move in the commit message."
        )
        return 1
    if stale:
        return 1
    print("\nAll cases match the pinned baselines.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
