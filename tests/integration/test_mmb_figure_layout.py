"""Layout of the three MMB validation figures (``_mmb_figure.py``).

They used to put the legend over the start of the test curve, run the
title and the x-axis label off the figure's edges, and float the FE
peak's value in a text box that on the 75 % case lay on the FE curve.
These tests draw each figure from a synthetic result shaped like the
real ones (no solve, so they run in the fast suite) and check that no
text covers the data or leaves the figure, and that the axis limits are
the ones the tests always used.
"""

from __future__ import annotations

import numpy as np
import pytest
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D

from . import (
    test_mmb_25_experimental_validation as mmb25,
)
from . import (
    test_mmb_50_experimental_validation as mmb50,
)
from . import (
    test_mmb_75_experimental_validation as mmb75,
)
from ._mmb_figure import axis_limits, build_mmb_figure

_SPECS = {25: mmb25._FIGURE_SPEC, 50: mmb50._FIGURE_SPEC, 75: mmb75._FIGURE_SPEC}


def _result(shape: str) -> dict:
    """An FE result shaped like one of the real ones.

    ``steep``: the load runs far above the plotted range (25 %).
    ``sawtooth``: it rises in steps with drops (50 %).
    ``ramp``: it climbs steadily past the test curve (75 %).
    ``no_failure``: nothing fails fully, so the two markers coincide.
    """
    delta = np.linspace(0.0, 3.0, 201)
    if shape == "steep":
        P = 2200.0 * delta
        i_ff = 18
    elif shape == "sawtooth":
        P = 1250.0 * delta - 60.0 * (np.floor(delta * 12) % 2)
        i_ff = 28
    elif shape == "ramp":
        P = 520.0 * delta + 140.0 * np.sqrt(delta)
        i_ff = 36
    else:
        P = 400.0 * delta
        i_ff = -1
    return {"delta_II": delta, "P": np.maximum(P, 0.0), "i_first_full_fail": i_ff}


_CASES = [
    (25, "steep"), (50, "sawtooth"), (75, "ramp"),
    (25, "no_failure"), (75, "no_failure"),
]


@pytest.fixture(params=_CASES, ids=lambda c: f"mmb{c[0]}-{c[1]}")
def drawn(request):
    import matplotlib.pyplot as plt

    mmr, shape = request.param
    result = _result(shape)
    fig = build_mmb_figure(result, _SPECS[mmr])
    fig.canvas.draw()
    yield fig, fig.axes[0], result, _SPECS[mmr]
    plt.close(fig)


def _drawn_ticklabels(ax) -> list:
    """The tick labels matplotlib draws: those inside the axis range."""
    out = []
    for labels, locs, (lo, hi) in (
        (ax.get_xticklabels(), ax.get_xticks(), ax.get_xlim()),
        (ax.get_yticklabels(), ax.get_yticks(), ax.get_ylim()),
    ):
        out += [lab for lab, loc in zip(labels, locs, strict=True)
                if lo - 1e-9 <= loc <= hi + 1e-9]
    return out


def _inside(box, outer, tol=1.0) -> bool:
    return (box.x0 >= outer.x0 - tol and box.x1 <= outer.x1 + tol
            and box.y0 >= outer.y0 - tol and box.y1 <= outer.y1 + tol)


class TestNothingCoversTheData:
    def test_the_legend_is_under_the_axes(self, drawn):
        fig, ax, _result, _spec = drawn
        (legend,) = fig.legends
        assert ax.get_legend() is None
        assert legend.get_window_extent().y1 <= ax.get_window_extent().y0

    def test_the_legend_is_under_the_axis_label(self, drawn):
        fig, ax, _result, _spec = drawn
        legend = fig.legends[0].get_window_extent()
        label = ax.xaxis.label.get_window_extent()
        assert legend.y1 <= label.y0

    def test_no_text_is_drawn_inside_the_axes(self, drawn):
        """The FE peak's value is in the legend, not in a text box that
        can land on a curve."""
        _fig, ax, _result, _spec = drawn
        assert len(ax.texts) == 0

    def test_the_fe_peak_value_is_in_the_legend(self, drawn):
        fig, _ax, result, _spec = drawn
        texts = [t.get_text() for t in fig.legends[0].get_texts()]
        i_ff = result["i_first_full_fail"]
        i = i_ff if i_ff > 0 else int(np.argmax(result["P"]))
        peak = f"{result['P'][i]:.1f} N"
        assert any(t.startswith("FE peak") and peak in t for t in texts), texts


class TestEverythingFits:
    def test_title_labels_ticks_and_legend_are_inside_the_figure(self, drawn):
        fig, ax, _result, _spec = drawn
        renderer = fig.canvas.get_renderer()
        box = fig.bbox
        parts = [ax.title, ax.xaxis.label, ax.yaxis.label,
                 *_drawn_ticklabels(ax)]
        for text in parts:
            if text.get_text():
                assert _inside(text.get_window_extent(renderer), box), (
                    text.get_text()
                )
        assert _inside(fig.legends[0].get_window_extent(renderer), box)

    def test_the_title_does_not_touch_the_axes(self, drawn):
        fig, ax, _result, _spec = drawn
        assert ax.title.get_window_extent().y0 >= ax.get_window_extent().y1

    def test_the_plot_keeps_most_of_the_figure(self, drawn):
        """The legend and the wrapped text must not squeeze the data."""
        fig, ax, _result, _spec = drawn
        share = ax.get_window_extent().height / fig.bbox.height
        assert share > 0.5


class TestDataAsBefore:
    def test_the_axis_limits_follow_the_old_formula(self, drawn):
        _fig, ax, result, spec = drawn
        x_max, y_top = axis_limits(result, spec)
        assert ax.get_xlim() == (0.0, x_max)
        assert ax.get_ylim() == (0.0, y_top)
        # the formula the three tests carried, spelt out once more
        cP = np.asarray(result["P"])
        i_ff = result["i_first_full_fail"]
        i = i_ff if i_ff > 0 else int(np.argmax(cP))
        exp = np.asarray(spec.experimental_pd)
        delta_ff, P_ff = result["delta_II"][i], cP[i]
        assert x_max == pytest.approx(
            max(2.0 * max(delta_ff, 0.1), exp[-1, 0]) * 1.05
        )
        y_ref = max(P_ff, spec.experimental_peak_n)
        expected = (min(1.5 * y_ref, cP.max() * 1.05) if cP.max() > y_ref
                    else 1.30 * y_ref)
        assert y_top == pytest.approx(max(expected, 1.20 * y_ref))

    def test_the_test_curve_is_drawn_in_full(self, drawn):
        _fig, ax, _result, spec = drawn
        exp = np.asarray(spec.experimental_pd)
        orange = [ln for ln in ax.get_lines() if ln.get_color() == "tab:orange"]
        drawn_x = np.concatenate([ln.get_xdata() for ln in orange])
        assert set(np.round(exp[:, 0], 9)) <= set(np.round(drawn_x, 9))

    def test_the_fe_curve_is_drawn_as_computed(self, drawn):
        _fig, ax, result, _spec = drawn
        (fe,) = [ln for ln in ax.get_lines()
                 if ln.get_color() == "tab:blue" and len(ln.get_xdata()) > 2]
        np.testing.assert_array_equal(fe.get_ydata(), result["P"])


class TestTheThreeCases:
    def test_only_the_75_percent_case_splits_off_the_post_peak_drop(self):
        import matplotlib.pyplot as plt

        for mmr, spec in _SPECS.items():
            fig = build_mmb_figure(_result("ramp"), spec)
            ax = fig.axes[0]
            dotted = [ln for ln in ax.get_lines()
                      if ln.get_color() == "tab:orange" and ln.get_linestyle() == ":"]
            assert len(dotted) == (1 if mmr == 75 else 0)
            (band,) = [c for c in ax.collections if isinstance(c, PolyCollection)]
            exp = np.asarray(spec.experimental_pd)
            band_x = band.get_paths()[0].vertices[:, 0]
            # the band covers the loading branch only
            assert band_x.max() == pytest.approx(
                exp[: int(np.argmax(exp[:, 1])) + 1, 0].max()
            )
            plt.close(fig)

    def test_each_title_names_its_mixity(self):
        import matplotlib.pyplot as plt

        for mmr, spec in _SPECS.items():
            fig = build_mmb_figure(_result("ramp"), spec)
            title = fig.axes[0].get_title()
            assert f"MMB {mmr} % MMR" in title
            assert f"G$_c$({mmr / 100:g})" in title
            assert title.count("\n") == 2
            plt.close(fig)

    def test_the_markers_are_where_the_result_says(self, drawn):
        _fig, ax, result, _spec = drawn
        points = [ln for ln in ax.get_lines()
                  if isinstance(ln, Line2D) and len(ln.get_xdata()) == 1]
        i_ff = result["i_first_full_fail"]
        i_max = int(np.argmax(result["P"]))
        expected = {i_ff if i_ff > 0 else i_max}
        if i_ff > 0 and i_ff != i_max:
            expected.add(i_max)
        got = {int(np.argmin(np.abs(result["delta_II"] - ln.get_xdata()[0])))
               for ln in points}
        assert got == expected


def test_the_figure_is_written_where_it_is_asked(tmp_path):
    out = tmp_path / "nested" / "mmb.png"
    mmb50._save_comparison_plot(_result("sawtooth"), out)
    assert out.stat().st_size > 20_000
