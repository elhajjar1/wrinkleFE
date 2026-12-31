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


def _recipe(dataset: dict, case: dict, *, fe: bool = False) -> dict:
    """The recipe fields of one case: the dataset's, overridden by its own.

    With ``fe=True`` the ``fe_recipe`` of the dataset and then of the case
    replace the fields the finite-element model reads differently, because
    it has no mesh of the closed-form shape (a rod, a dent, a hump, a
    strip) or needs one the closed form does not. A field set to null is
    left out.
    """
    fields = {**dataset, **case}
    if fe:
        fields.update(dataset.get("fe_recipe", {}))
        fields.update(case.get("fe_recipe", {}))
    return {k: v for k, v in fields.items() if v is not None}


def case_configs(dataset: dict, case: dict, *, with_gate: bool = False,
                 fe: bool = False) -> list:
    """Build the AnalysisConfigs of one ledger case (the reference recipe).

    One configuration for every case but a coupon with strips at several
    depths, whose ``stations`` list the fields that differ between them:
    the coupon fails at the weakest, so its prediction is the lowest one
    (:func:`governing_result`).

    Recipe fields default to the dataset level, but a case may override
    any of them (Dataset G's uniform and graded specimens differ in
    morphology, layup and ply thickness). ``fe=True`` builds the
    configuration the finite-element scoring runs (:func:`_recipe`).

    With ``with_gate=True`` (and the dataset naming a ``penetration_gate``
    preset), the config also carries the calibrated penetration gate and
    the case's through-thickness position ``z_frac`` (default 0.5,
    mid-plane) — the recipe for the UD gate path (issues #161 / D.3),
    whose ``analytical_knockdown`` is the gate value instead of plain
    Budiansky-Fleck.
    """
    recipe = _recipe(dataset, case, fe=fe)
    return [_build_config({**recipe, **station}, with_gate=with_gate)
            for station in recipe.get("stations", [{}])]


def case_config(dataset: dict, case: dict, *, with_gate: bool = False,
                fe: bool = False):
    """The AnalysisConfig of a ledger case that has a single one.

    Raises ``ValueError`` for a coupon with several stations; use
    :func:`case_configs` there.
    """
    configs = case_configs(dataset, case, with_gate=with_gate, fe=fe)
    if len(configs) != 1:
        raise ValueError(
            f"case {case['case']!r} has {len(configs)} stations, so it has "
            f"no single configuration; use case_configs()"
        )
    return configs[0]


def _build_config(recipe: dict, *, with_gate: bool):
    """One ``AnalysisConfig`` from the recipe fields of the ledger."""
    from wrinklefe.analysis import AnalysisConfig
    from wrinklefe.core.layup import parse_layup
    from wrinklefe.core.material import MaterialLibrary

    kwargs: dict = {}

    def optional(key, cfg_key=None, cast=float):
        # Optional recipe fields (dataset-level, case-overridable).
        if key in recipe:
            kwargs[cfg_key or key] = cast(recipe[key])

    optional("width_mm", "width")
    optional("interface_1", cast=int)
    optional("interface_2", cast=int)
    optional("wrinkle_z_position")
    optional("surface_pocket_side", cast=str)
    optional("surface_transition_plies", cast=int)
    optional("tool_flat_free_face_fraction")
    optional("enable_surface_resin_pockets", cast=bool)
    # Closed-form shapes: the face a rod, dent or hump is at, and the
    # plies between a strip and that face.
    optional("wrinkled_face", cast=str)
    optional("strip_plies_above", cast=int)
    # A 'tool_flat' recipe auto-enables its FE-only surface pockets
    # unless the config is analytical-only, and the analytical path then
    # refuses them (issue #461). FE scoring re-enables the pockets.
    optional("analytical_only", cast=bool)
    optional("decay_floor")
    # Optional: AnalysisConfig's unset strain is 1 % in the ``loading``
    # direction, and an explicit value must agree with it in sign.
    optional("applied_strain")
    optional("domain_length_mm", "domain_length")
    optional("domain_width_mm", "domain_width")
    # Distributed multi-wave recipes (Dataset I's FE model): every wave
    # shares the amplitude / wavelength / width and is placed at its own
    # longitudinal station and ply interface. A station x maps to the
    # phase offset that shifts the domain-centred profile there.
    placements = recipe.get("wrinkle_placements")
    if placements:
        from wrinklefe.analysis import WrinkleSpec

        lam = float(recipe["wavelength_mm"])
        width = float(kwargs.get("width", lam))
        centre = float(kwargs.get("domain_length", 0.0)) / 2.0
        kwargs["wrinkles"] = [
            WrinkleSpec(
                amplitude=recipe["amplitude_p2p_mm"] / 2.0,
                wavelength=lam,
                width=width,
                ply_interface=int(pl["ply_interface"]),
                phase_offset=2.0 * math.pi * (float(pl["x_mm"]) - centre) / lam,
            )
            for pl in placements
        ]
    if with_gate:
        import wrinklefe.core.penetration_gate as pg

        kwargs["penetration_gate"] = getattr(pg, recipe["penetration_gate"])
        kwargs["wrinkle_z_position"] = float(recipe.get("z_frac", 0.5))

    return AnalysisConfig(
        amplitude=recipe["amplitude_p2p_mm"] / 2.0,
        wavelength=recipe["wavelength_mm"],
        width=kwargs.pop("width", None) or recipe["wavelength_mm"],
        morphology=recipe["morphology"],
        loading=recipe["loading"],
        material=MaterialLibrary().get(recipe["material"]),
        angles=parse_layup(recipe["layup"]),
        ply_thickness=recipe["ply_thickness_mm"],
        **kwargs,
    )


def governing_result(dataset: dict, case: dict, *, with_gate: bool = False):
    """The analytical result that sets one case's prediction.

    The only result of the case, or the one with the lowest knockdown for
    a coupon with several stations.
    """
    from wrinklefe.analysis import WrinkleAnalysis

    results = [WrinkleAnalysis(cfg).run(analytical_only=True)
               for cfg in case_configs(dataset, case, with_gate=with_gate)]
    return min(results, key=lambda r: r.analytical_knockdown)


def run_case(dataset: dict, case: dict) -> float:
    """Recompute one case's analytical *strength* knockdown."""
    return float(governing_result(dataset, case).analytical_knockdown)


def run_case_both(dataset: dict, case: dict) -> tuple[float, float]:
    """Recompute the analytical strength and modulus knockdowns.

    Returns ``(strength_kd, modulus_kd)``. The modulus knockdown is the
    closed-form CLT series-average ``analytical_modulus_knockdown`` (#324).
    A dataset with ``modulus_from_fe_recipe`` takes it from its FE recipe:
    Dataset I's measured modulus is that of the whole coupon with its
    seven waves, while its strength is that of the weakest strip.
    """
    from wrinklefe.analysis import WrinkleAnalysis

    result = governing_result(dataset, case)
    modulus = result
    if dataset.get("modulus_from_fe_recipe"):
        modulus = WrinkleAnalysis(case_config(dataset, case, fe=True)).run(
            analytical_only=True)
    return (
        float(result.analytical_knockdown),
        float(modulus.analytical_modulus_knockdown),
    )


def run_case_gate(dataset: dict, case: dict) -> float:
    """Recompute one case's penetration-gate strength knockdown.

    Requires the dataset to name a ``penetration_gate`` preset. The gate
    (issue #161 / item D.3) is the UD strength path that is sensitive to
    amplitude and through-thickness position independently of the peak
    angle — the axis plain Budiansky-Fleck cannot see.
    """
    return float(governing_result(
        dataset, case, with_gate=True).analytical_knockdown)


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
