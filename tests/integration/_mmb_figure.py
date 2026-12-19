"""The predicted-vs-experimental figure of the three MMB validation tests.

``test_mmb_25``, ``test_mmb_50`` and ``test_mmb_75_experimental_validation``
drew the same figure from three copies of one function. Each copy:

* put the legend inside the axes at the lower right, on top of the start
  of the test curve;
* gave the title's second line and the x-axis label one line each, so
  both ran off the edges of the figure;
* wrote the FE peak's value in a text box beside the point, which on the
  75 % case lay on the FE curve.

Here the legend sits under the plot, the title and the axis label are
broken into lines that fit, and the FE peak's value is in its legend
entry, so no text is drawn over the data. The curves, the axis limits
and the file each test writes are as before.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend for CI/test runs.
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

#: Width as before; taller, to make room for the legend under the plot.
FIGSIZE = (7.5, 7.0)
DPI = 150


@dataclass(frozen=True)
class MmbFigureSpec:
    """What differs between the three MMB figures."""

    #: Mode-II share of the test, in per cent: 25, 50 or 75.
    mmr_pct: int
    #: The digitised test curve, ``(delta_II [mm], P [N])`` rows.
    experimental_pd: Sequence[Sequence[float]]
    #: The test's peak load, N.
    experimental_peak_n: float
    #: The test's mixed-mode toughness, N/mm.
    gc_nmm: float
    tau_max: float
    delta_ratio: float
    h_arm: float
    a0: float
    #: 25 %: the quoted peak is the curve's first peak, not its maximum.
    first_peak: bool = False
    #: 75 %: the last digitised points are the unstable post-peak drop,
    #: drawn dotted and left out of the scatter band.
    split_post_peak: bool = False


def _fe_markers(result: dict) -> tuple[float, float, float, float, int, int]:
    """``(delta_ff, P_ff, delta_max, P_max, i_ff, i_max)``.

    Two reference points on the FE curve: the first full element
    failure (the FE analogue of the test's unstable propagation, and
    the load the tests assert on) and the largest load over the ramp.
    Without a full failure the first is the second.
    """
    cd = np.asarray(result["delta_II"], dtype=float)
    cP = np.asarray(result["P"], dtype=float)
    i_max = int(np.argmax(cP))
    i_ff = int(result["i_first_full_fail"])
    if i_ff > 0:
        return float(cd[i_ff]), float(cP[i_ff]), float(cd[i_max]), \
            float(cP[i_max]), i_ff, i_max
    return float(cd[i_max]), float(cP[i_max]), float(cd[i_max]), \
        float(cP[i_max]), i_ff, i_max


def axis_limits(result: dict, spec: MmbFigureSpec) -> tuple[float, float]:
    """``(x_max, y_top)``, as the three tests computed them.

    The x axis runs to about twice the FE first-failure displacement or
    to the end of the test curve, whichever is further. The y axis has
    headroom above the FE peak and the test peak, without letting the
    FE curve's post-peak excursion stretch the plot.
    """
    cP = np.asarray(result["P"], dtype=float)
    delta_ff, P_ff, *_ = _fe_markers(result)
    exp = np.asarray(spec.experimental_pd, dtype=float)
    x_max = max(2.0 * max(delta_ff, 0.1), float(exp[:, 0].max())) * 1.05
    y_ref = max(P_ff, spec.experimental_peak_n)
    if cP.max() > y_ref:
        y_top = min(1.5 * y_ref, float(cP.max()) * 1.05)
    else:
        y_top = y_ref * 1.30
    return x_max, max(y_top, y_ref * 1.20)


def build_mmb_figure(result: dict, spec: MmbFigureSpec) -> Figure:
    """Draw one MMB comparison figure and return it, unsaved."""
    cd = np.asarray(result["delta_II"], dtype=float)
    cP = np.asarray(result["P"], dtype=float)
    delta_ff, P_ff, delta_max, P_max, i_ff, i_max = _fe_markers(result)

    fig = plt.figure(figsize=FIGSIZE, layout="constrained")
    ax = fig.add_subplot()

    exp = np.asarray(spec.experimental_pd, dtype=float)
    if spec.split_post_peak:
        i_peak = int(np.argmax(exp[:, 1]))
        loading, drop = exp[: i_peak + 1], exp[i_peak:]
    else:
        loading, drop = exp, None

    peak_words = "first peak " if spec.first_peak else ""
    ax.fill_between(
        loading[:, 0], 0.9 * loading[:, 1], 1.1 * loading[:, 1],
        color="tab:orange", alpha=0.18,
        label="Experimental scatter band ($\\pm$10 %)",
    )
    ax.plot(
        loading[:, 0], loading[:, 1],
        linestyle="--", color="tab:orange", linewidth=2.0,
        marker="o", markersize=4,
        label=(
            f"Experimental P-$\\delta$ (NASA/TM-2020-220498 §4.16, "
            f"MMR={spec.mmr_pct} %, {peak_words}"
            f"$P_\\mathrm{{peak}}$ $\\approx$ "
            f"{spec.experimental_peak_n:.0f} N)"
        ),
    )
    if drop is not None:
        # Unstable propagation after the peak (Section 4.16.2).
        ax.plot(
            drop[:, 0], drop[:, 1],
            linestyle=":", color="tab:orange", linewidth=1.5,
            marker="o", markersize=4, alpha=0.7,
            label="Experimental post-peak drop (unstable)",
        )

    ax.plot(
        cd, cP,
        linestyle="-", color="tab:blue", linewidth=2.0,
        label=(
            f"FE prediction (CZM, $\\tau_\\max$ = {spec.tau_max:.0f} MPa, "
            f"$\\delta_I/\\delta_{{II}}$ = {spec.delta_ratio:.2f})"
        ),
    )
    ax.axvline(
        delta_ff, color="tab:blue", linestyle=":", linewidth=1.2, alpha=0.7,
    )
    ax.plot(
        [delta_ff], [P_ff],
        marker="o", color="tab:blue", markersize=8, zorder=5,
        label=(
            f"FE peak (first $d > 0.99$): {P_ff:.1f} N "
            f"at $\\delta_{{II}}$ = {delta_ff:.2f} mm"
        ),
    )
    x_max, y_top = axis_limits(result, spec)
    if i_ff > 0 and i_max != i_ff:
        where = "above the plotted range" if P_max > y_top else "for context"
        ax.plot(
            [delta_max], [P_max],
            marker="x", color="tab:gray", markersize=8, zorder=5,
            label=f"FE max(P) over the ramp: {P_max:.0f} N, {where}",
        )

    ax.set_xlabel(
        "Midspan downward displacement, $\\delta_{II}$ [mm]\n"
        "(the experimental axis is a laser-extensometer reading; "
        "see the test's docstring)"
    )
    ax.set_ylabel("Total lever load, $P = |P_I| + |P_{II}|$ [N]")
    ax.set_title(
        f"NASA/TM-2020-220498 MMB {spec.mmr_pct} % MMR — "
        f"Predicted vs Experimental\n"
        f"IM7/8552, h$_\\mathrm{{arm}}$ = {spec.h_arm:.2f} mm (calibrated), "
        f"a$_0$ = {spec.a0:.1f} mm\n"
        f"G$_c$({spec.mmr_pct / 100:g}) = {spec.gc_nmm:.3f} N/mm (exp), "
        f"$\\delta_I/\\delta_{{II}}$ = {spec.delta_ratio:.1f}",
        fontsize=11,
    )
    ax.set_xlim(0.0, x_max)
    ax.set_ylim(0.0, y_top)
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.legend(loc="outside lower center", fontsize=8.5, framealpha=0.92)
    return fig


def save_mmb_figure(result: dict, spec: MmbFigureSpec, out_path: Path) -> None:
    """Draw the figure and write it to *out_path*."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = build_mmb_figure(result, spec)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
