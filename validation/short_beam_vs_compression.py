#!/usr/bin/env python3
"""The same six wrinkles in short-beam shear and in compression.

Li (2024), Dataset E, compressed laminates holding resin inserts 4 and 5
at three thicknesses. Li (2027) cut short-beam coupons with the same two
inserts, the same prepreg and the same three thicknesses. This script
lines the six pairs up and prints the strength each test kept.

Nothing here is a model or a score: it compares two measurements.

What limits the comparison:

* neither study tested its own pristine coupons, so both retentions rest
  on a borrowed strength (in compression the prepreg supplier's 1216 MPa,
  measured on 2 mm coupons, against laminates of 4.2 to 8.4 mm; in
  shear a size formula);
* six pairs from two insert shapes: enough to show that the two tests
  need not agree, not enough for a rule to convert one into the other;
* some neighbours in the ranking are closer than the coupon scatter.

Run::

    python validation/short_beam_vs_compression.py
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_all_validation import E_GRID  # noqa: E402
from short_beam_data import ShortBeamCase, load_study  # noqa: E402
from validate_modulus import E_CASES  # noqa: E402

STUDY = "li_2027_ud_glass_insert_wrinkles"


@dataclass(frozen=True)
class SharedWrinkle:
    """One insert at one thickness, tested both ways."""

    short_beam: ShortBeamCase
    compression_case: str
    compression_retention: float

    @property
    def shear_retention(self) -> float:
        return self.short_beam.retention


def shared_wrinkles() -> list[SharedWrinkle]:
    """The pairs, matched on ply count and insert length.

    The match uses the data, not the case names. ``E_GRID`` carries the
    strengths and ``E_CASES`` the ply counts and lengths; they are joined
    on the peak angle and penetration both of them list.
    """
    strength = {(angle, dt): kd for angle, dt, kd in E_GRID}
    compression = {
        (plies, length): (case, strength[angle, dt])
        for case, plies, _height, length, angle, dt, _modulus in E_CASES
    }
    pairs = []
    for case in load_study(STUDY).cases:
        key = (case.plies_above + case.plies_below, case.insert_length_mm)
        if key in compression:
            name, retention = compression[key]
            pairs.append(SharedWrinkle(case, name, retention))
    return pairs


def rank_order(pairs: list[SharedWrinkle], retention: str) -> list[str]:
    """Short-beam case names, largest loss first."""
    return [p.short_beam.case
            for p in sorted(pairs, key=lambda p: getattr(p, retention))]


def main() -> None:
    pairs = shared_wrinkles()
    print("Strength kept by the same wrinkle in two tests "
          "(Li 2027 short-beam shear, Li 2024 compression)")
    print(f"{'short-beam':>10} {'compression':>12} {'T mm':>5} {'insert mm':>11} "
          f"{'shear kept':>11} {'compr. kept':>12} {'shear loss':>11} {'compr. loss':>12}")
    for p in pairs:
        c = p.short_beam
        insert = f"{c.insert_height_mm:g} x {c.insert_length_mm:g}"
        print(f"{c.case:>10} {p.compression_case:>12} {c.thickness_mm:>5g} {insert:>11} "
              f"{p.shear_retention:>11.3f} {p.compression_retention:>12.3f} "
              f"{100 * (1 - p.shear_retention):>10.0f}% "
              f"{100 * (1 - p.compression_retention):>11.0f}%")
    shear = rank_order(pairs, "shear_retention")
    compression = rank_order(pairs, "compression_retention")
    print("\nWorst first, short-beam shear:", ", ".join(shear))
    print("Worst first, compression:     ", ", ".join(compression))
    print("Same order:", "yes" if shear == compression else "no")


if __name__ == "__main__":
    main()
