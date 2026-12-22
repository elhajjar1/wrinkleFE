"""The modulus validation figure and the numbers quoted beside it.

``validation/fig_modulus_validation.png`` had not been regenerated since
August 2026. By December its FE points had moved (FE mean absolute error
6.9 / 10.3 / 5.1 % had become 7.2 / 10.5 / 5.7 % for Datasets F, E and
G), ``docs/internal/VALIDATION.md`` still quoted the old column while the
README quoted the new one, and the figure's legends sat inside the axes
on top of three cases: Dataset G's uniform-waviness case in panel (a)
and two Dataset E cases in panel (b).

These tests keep the legends off the data (fast) and the quoted numbers
equal to what the driver produces (slow: it solves the 17 FE cases).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "validation"))

import plot_modulus_validation as pmv  # noqa: E402
import validate_modulus as vm  # noqa: E402

#: ``(dataset, angle, kd_exp, kd_analytical, kd_fe)`` rows that reach
#: every corner of both panels, the three datasets' real corners among
#: them (G's uniform case at 15 deg / 0.57, E's lowest at 0.76).
_SPREAD = [
    (ds, angle, exp, an, fe)
    for ds in ("E", "F", "G")
    for angle in (5.0, 15.0, 30.0)
    for exp, an, fe in (
        (0.47, 0.47, 0.47), (0.57, 0.56, 0.51), (0.76, 0.94, 0.98),
        (1.02, 1.02, 1.02), (0.47, 1.02, 1.02), (1.02, 0.47, 0.47),
    )
]


@pytest.fixture
def figure():
    import matplotlib.pyplot as plt

    fig = pmv.build_figure(_SPREAD)
    fig.canvas.draw()
    yield fig
    plt.close(fig)


class TestNothingIsHidden:
    def test_both_panels_have_a_legend(self, figure):
        assert len(figure.axes) == 2
        assert all(ax.get_legend() is not None for ax in figure.axes)

    def test_each_legend_lies_outside_its_axes(self, figure):
        for ax in figure.axes:
            legend = ax.get_legend().get_window_extent()
            axes = ax.get_window_extent()
            assert legend.y1 <= axes.y0, "the legend overlaps the plot area"

    def test_no_point_lies_under_a_legend(self, figure):
        from matplotlib.collections import PathCollection

        # (a) draws measured, analytical and FE; (b) analytical and FE.
        for ax, n_series in zip(figure.axes, (3, 2), strict=True):
            legend = ax.get_legend().get_window_extent()
            n_points = 0
            for collection in ax.collections:
                if not isinstance(collection, PathCollection):
                    continue  # the corridor band, not a set of points
                offsets = np.asarray(collection.get_offsets())
                if offsets.size == 0:
                    continue  # a legend-only proxy
                for x, y in ax.transData.transform(offsets):
                    n_points += 1
                    assert not legend.contains(x, y)
            assert n_points == n_series * len(_SPREAD)

    def test_the_legends_fit_inside_the_figure(self, figure):
        box = figure.bbox
        for ax in figure.axes:
            legend = ax.get_legend().get_window_extent()
            assert legend.x0 >= box.x0 and legend.x1 <= box.x1
            assert legend.y0 >= box.y0

    def test_the_figure_is_written_where_it_is_asked(self, tmp_path, monkeypatch):
        """``main(out)`` lets a test or a reviewer render the figure
        without overwriting the committed one."""
        monkeypatch.setattr(pmv, "_rows", lambda: _SPREAD)
        out = tmp_path / "modulus.png"
        pmv.main(out)
        assert out.stat().st_size > 10_000


class TestAverages:
    def test_the_plot_averages_unrounded_errors(self):
        rows = [("F", 10.0, 1.0, 1.1004, 1.2004), ("F", 10.0, 1.0, 1.1104, 1.2104),
                ("F", 10.0, 1.0, 1.1204, 1.2204), ("F", 10.0, 1.0, 1.1114, 1.2114),
                ("E", 5.0, 0.9, 0.9, 0.9), ("G", 5.0, 0.9, 0.9, 0.9)]
        n, an, fe = pmv.maes(rows)["F"]
        assert n == 4
        assert an == pytest.approx(11.065)
        assert fe == pytest.approx(21.065)

    def test_the_driver_does_too(self, capsys):
        """It averaged each row's error after rounding it to 0.1 %, which
        printed 10.6 % for Dataset E's FE where the mean is 10.54 %."""
        rows = [vm._row("F", f"c{i}", 10.0, 1.0, 1.0, kd, "measured")
                for i, kd in enumerate((1.1004, 1.1104, 1.1204, 1.1114))]
        capsys.readouterr()
        _an, fe = vm.mean_abs_errors(rows)["F"]
        assert fe == pytest.approx(11.065)
        # the rounded rows average to 11.025, which prints as 11.0
        rounded = np.mean([abs(r["err_fe_pct"]) for r in rows])
        assert f"{rounded:.1f}" == "11.0" and f"{fe:.1f}" == "11.1"

    def test_the_private_columns_stay_out_of_the_csv(self):
        row = vm._row("F", "c", 10.0, 1.0, 1.0, 1.1, "measured")
        public = [k for k in row if not k.startswith("_")]
        assert public == [
            "dataset", "case", "alpha_deg", "kd_exp", "kd_basis",
            "kd_analytical", "kd_fe", "err_an_pct", "err_fe_pct",
        ]


def _percentages(text: str) -> list[float]:
    return [float(m) for m in re.findall(r"(\d+(?:\.\d+)?) ?%", text)]


@pytest.mark.slow
class TestQuotedNumbers:
    @pytest.fixture(scope="class")
    def maes(self):
        return pmv.maes(pmv._rows())

    def test_the_validation_record_quotes_the_driver(self, maes):
        text = (_ROOT / "docs" / "internal" / "VALIDATION.md").read_text()
        for ds, label in (("F", "| F — Li (2025)"), ("G", "| G — Hsiao & Daniel (1996)"),
                          ("E", "| E — Li (2024), indicative")):
            (line,) = [ln for ln in text.splitlines() if ln.startswith(label)]
            _n, an, fe = maes[ds]
            assert _percentages(line) == [round(an, 1), round(fe, 1)], line

    def test_the_readme_quotes_the_driver(self, maes):
        text = " ".join((_ROOT / "README.md").read_text().split())
        _n, an_f, fe_f = maes["F"]
        _n, an_g, fe_g = maes["G"]
        assert (
            f"the script's estimate lands at {an_f:.1f} % MAE (F) / "
            f"{an_g:.1f} % (G) and the FE at {fe_f:.1f} % (F) / "
            f"{fe_g:.1f} % (G)"
        ) in text

    def test_the_numbers_are_the_ones_pinned_here(self, maes):
        """What the page and the record say today. A change in the FE
        modulus moves these, and the figure has to be regenerated with
        them."""
        assert {ds: (n, round(an, 1), round(fe, 1))
                for ds, (n, an, fe) in maes.items()} == {
            "F": (6, 3.9, 7.1), "E": (9, 7.7, 10.5), "G": (2, 1.2, 5.7),
        }
