#!/usr/bin/env python3
"""Does the linear elastic FE model predict the short-beam strength lost to a
wrinkle?  It does not.  This script records the attempt.

The tests are those of Li et al., Acta Mech. Sin. 43, 760364 (2027), DOI
10.1007/s10409-026-60364-x: short-beam shear (ASTM D2344) on unidirectional
AC318/S6C10 glass/epoxy with a cured cosine resin insert at mid-thickness.
Specimens 4-3, 4-4 and 4-5 of the 4 mm series are modelled, and a flat one.

**Amplitude convention.** The paper's Aw is the full height of the insert as
DESIGNED; the heights in the specimens were not measured, and the paper says
the inserts deformed.  The model uses the half-amplitude A = Aw/2 with
wavelength Lw, as the project does for this group's compression tests
(Dataset E).

**Model.** 10 plies of 0.42 mm (4.2 mm, called 4 mm in the paper), 24 mm
long on a 16 mm span, half the 4 mm width with symmetry, one element across.
No contact: the 90 mm nose is an elliptical pressure over 2.7 mm, about the
Hertz contact length at the pristine failure load.  Linear elastic.

**Strength measure.** The index is the ply-frame ``|tau_13|`` over the
element's own shear strength ``S13``; the second column is the LaRC05 index.
Both are read in the shear spans, a quarter of the thickness clear of the
contacts and in the middle half of the layers.  The loss is the flat
specimen's index over the wrinkled one's, minus one.  The measured loss is
against a pristine strength (79.1 MPa) the paper takes from an earlier study
of the same group, not from a specimen of this one.

**Sensitivity run.** The neat-resin card of the lens has the plies' shear
strength (60 MPa on both), so the model holds no weak phase.  The second
table lowers the lens strength until specimen 4-4 matches, then applies the
same value to the other two.  That is a fit, not a prediction.  The value has
no use beyond this script: it nearly doubles between the first two meshes,
and it is about a fifth of the card's.

Run::

    python validation/short_beam_fe_study.py               # about a minute
    python validation/short_beam_fe_study.py --meshes coarse fine finer
"""
from __future__ import annotations

import argparse
import functools
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from wrinklefe.core.laminate import Laminate  # noqa: E402
from wrinklefe.core.material import MaterialLibrary  # noqa: E402
from wrinklefe.core.mesh import MeshData, WrinkleMesh  # noqa: E402
from wrinklefe.core.morphology import WrinkleConfiguration  # noqa: E402
from wrinklefe.core.resin_pocket import (  # noqa: E402
    ResinPocketSpec,
    compute_resin_blend,
)
from wrinklefe.core.wrinkle import GaussianSinusoidal  # noqa: E402
from wrinklefe.failure.evaluator import FailureEvaluator  # noqa: E402
from wrinklefe.failure.larc05 import with_resin  # noqa: E402
from wrinklefe.solver.boundary import BoundaryHandler  # noqa: E402
from wrinklefe.solver.static import StaticSolver  # noqa: E402

PLY = MaterialLibrary().get("AC318_S6C10")
RESIN = MaterialLibrary().get("EPOXY_S6C10")

N_PLIES, T_PLY = 10, 0.42
THICKNESS = N_PLIES * T_PLY
LENGTH, SPAN, WIDTH = 24.0, 16.0, 4.0
PATCH = 2.7
FORCE = 1000.0          # N on the full width; everything scales with it

#: Specimen: designed insert height Aw (mm), length Lw (mm), measured change
#: of short-beam strength (%, the paper's Table 3).
SPECIMENS = {
    "4-3": (0.5, 3.6, -0.07),
    "4-4": (1.0, 7.4, -29.43),
    "4-5": (1.5, 11.0, -45.27),
}

#: Elements along the length and per ply.
MESHES = {"coarse": (96, 2), "fine": (192, 4), "finer": (288, 6)}


@dataclass(frozen=True)
class Solution:
    """What the study reads from one solve, at the study load."""

    beam_ratio: float       # mid-plane shear at the quarter span over beam theory
    larc05: float           # largest LaRC05 index in the gauge
    shear: np.ndarray       # (n,) largest |tau_13| of each gauge element, MPa
    resin: np.ndarray       # (n,) resin fraction of the same elements

    def shear_index(self, resin_strength: float | None = None) -> float:
        """Largest shear index, with the lens resin at *resin_strength*.

        The strength of a blended element follows the package's linear blend
        of the two cards.  It does not enter the elastic solve.
        """
        lens = RESIN.S13 if resin_strength is None else resin_strength
        return float((self.shear / (
            (1.0 - self.resin) * PLY.S13 + self.resin * lens)).max())


def build(
    mesh_name: str, specimen: str | None, lens: bool
) -> tuple[MeshData, Laminate]:
    """Mesh of one specimen; ``None`` is the flat one."""
    nx, nz_per_ply = MESHES[mesh_name]
    laminate = Laminate.from_angles([0.0] * N_PLIES, PLY, ply_thickness=T_PLY)
    wrinkle = None
    if specimen is not None:
        height, wavelength, _measured = SPECIMENS[specimen]
        wrinkle = WrinkleConfiguration.from_morphology_name(
            "graded",
            GaussianSinusoidal(
                amplitude=height / 2.0, wavelength=wavelength,
                width=wavelength / 2.0, center=LENGTH / 2.0),
            interface1=N_PLIES // 2 - 1, interface2=N_PLIES // 2,
            decay_floor=0.0)
    mesh = WrinkleMesh(
        laminate=laminate, wrinkle_config=wrinkle, Lx=LENGTH, Ly=WIDTH / 2.0,
        nx=nx, ny=1, nz_per_ply=nz_per_ply).generate()
    if specimen is not None and lens:
        z = mesh.nodes[:, 2]
        weight = compute_resin_blend(mesh, ResinPocketSpec.from_wrinkle(
            amplitude=height / 2.0, wavelength=wavelength,
            center_x=LENGTH / 2.0, z_center=0.5 * float(z.min() + z.max())))
        mesh.resin_material = RESIN
        mesh.resin_blend = weight
        mesh.resin_blend_materials = {
            int(e): PLY.blend(RESIN, float(weight[e]))
            for e in np.flatnonzero(weight > 0.0)}
    return mesh, laminate


def _larc05(
    mesh: MeshData, laminate: Laminate, stress: np.ndarray
) -> np.ndarray:
    """LaRC05 index of every Gauss point, each lens element on its own
    blended card, as the package evaluates a resin pocket."""
    materials = [ply.material for ply in laminate.plies]
    contexts = laminate.in_situ_contexts()
    ids = mesh.ply_ids.copy()
    for e, material in (mesh.resin_blend_materials or {}).items():
        contexts.append(with_resin(
            contexts[int(mesh.ply_ids[e])], mesh.resin_fraction(e)))
        ids[e] = len(materials)
        materials.append(material)
    index, _modes = FailureEvaluator.default_criteria().evaluate_field(
        stress, materials, ids, contexts=contexts)
    return np.asarray(index["larc05"])


@functools.cache
def solve(
    mesh_name: str, specimen: str | None = None, lens: bool = False
) -> Solution:
    """Solve one specimen on one mesh."""
    mesh, laminate = build(mesh_name, specimen, lens)
    field = StaticSolver(mesh, laminate).solve(
        BoundaryHandler.three_point_bend_bcs(
            mesh, SPAN, FORCE / 2.0, patch_length=PATCH,
            load_profile="hertz", half_width=True))
    gauge = mesh.bending_gauge_elements(SPAN, PATCH, band=0.5)
    shear = np.abs(field.stress_local[..., 4])

    # The two layers at mid-thickness, 2 mm long at each quarter of the span,
    # where the paper reads its strain.
    layer = np.arange(mesh.n_elements) // (mesh.nx * mesh.ny)
    x = field.element_centers[:, 0]
    window = np.abs(np.abs(x - LENGTH / 2.0) - SPAN / 4.0) <= 1.0
    below = shear[window & (layer == mesh.nz // 2 - 1)][:, 1::2]
    above = shear[window & (layer == mesh.nz // 2)][:, 0::2]
    beam = 0.75 * FORCE / (WIDTH * THICKNESS)

    resin = (np.zeros(mesh.n_elements) if mesh.resin_blend is None
             else mesh.resin_blend)
    return Solution(
        beam_ratio=float(np.concatenate([below, above]).mean() / beam),
        larc05=float(_larc05(mesh, laminate, field.stress_local)[gauge].max()),
        shear=shear[gauge].max(axis=1),
        resin=resin[gauge],
    )


def loss(
    mesh_name: str, specimen: str, lens: bool = True,
    resin_strength: float | None = None,
) -> float:
    """Predicted change of short-beam strength (%), by the shear index."""
    flat = solve(mesh_name).shear_index()
    wrinkled = solve(mesh_name, specimen, lens).shear_index(resin_strength)
    return 100.0 * (flat / wrinkled - 1.0)


def loss_larc05(mesh_name: str, specimen: str, lens: bool = True) -> float:
    """The same by the LaRC05 index."""
    return 100.0 * (
        solve(mesh_name).larc05 / solve(mesh_name, specimen, lens).larc05 - 1.0)


def fitted_resin_strength(mesh_name: str, specimen: str) -> float:
    """Shear strength of the lens resin (MPa) that gives the measured loss,
    by bisection; NaN where no positive strength does."""
    target = SPECIMENS[specimen][2]
    low, high = 1e-3, RESIN.S13
    if not (loss(mesh_name, specimen, resin_strength=low) < target
            < loss(mesh_name, specimen, resin_strength=high)):
        return float("nan")
    for _ in range(50):
        middle = 0.5 * (low + high)
        if loss(mesh_name, specimen, resin_strength=middle) < target:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Short-beam shear FE study")
    parser.add_argument(
        "--meshes", nargs="+", choices=list(MESHES),
        default=["coarse", "fine"],
        help="meshes to run (finer adds about three minutes)")
    names = parser.parse_args(argv).meshes

    print("Half-amplitude = Aw/2 of the DESIGNED insert height.\n")
    print("1. Flat specimen: mid-plane shear stress over beam theory")
    for name in names:
        nx, nz_per_ply = MESHES[name]
        flat = solve(name)
        print(f"   {name:7s} {nx:3d} x {nz_per_ply * N_PLIES:2d} elements: "
              f"{flat.beam_ratio:.3f}")

    print("\n2. Change of short-beam strength (%): predicted by the shear "
          "index (LaRC05 in brackets)")
    print("   specimen  lens  " + "".join(f"{n:>18s}" for n in names)
          + "   measured")
    for specimen, (_height, _length, measured) in SPECIMENS.items():
        for lens in (False, True):
            cells = "".join(
                f"{loss(n, specimen, lens):10.1f} "
                f"({loss_larc05(n, specimen, lens):5.1f})" for n in names)
            print(f"   {specimen:8s}  {'yes' if lens else 'no':4s}  {cells}"
                  f"{measured:11.1f}")

    print("\n3. FIT, not a prediction: a weaker resin in the lens")
    print(f"   Both cards have S13 = {PLY.S13:g} MPa. Shear-index loss (%) "
          f"for a lens strength of")
    for name in names:
        fitted = fitted_resin_strength(name, "4-4")
        strengths = [60.0, 50.0, 40.0, 30.0, 20.0, fitted]
        print(f"   {name:7s} " + "".join(f"{s:8.1f}" for s in strengths)
              + "   measured")
        for specimen, (_height, _length, measured) in SPECIMENS.items():
            print(f"   {specimen:7s} " + "".join(
                f"{loss(name, specimen, resin_strength=s):8.1f}"
                for s in strengths) + f"{measured:11.1f}")
    print("   The last strength is the one that matches 4-4 on that mesh: 6.8, "
          "12.1 and 13.2 MPa\n   on the coarse, fine and finer mesh, so not "
          "converged on the first two.")


if __name__ == "__main__":
    main()
