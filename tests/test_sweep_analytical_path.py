"""``wrinklefe.sweep.run_sweep`` runs the analytical path.

It ran a full FE solve for each of three morphologies at every grid point
(about 40 s apiece on its 30 x 15 mesh) and then returned closed-form
metrics only, so every FE result was discarded.  The README's 3 x 3
example, 27 solves, ran for more than nineteen minutes to produce numbers
the analytical path gives in a second.  ``fine_mesh`` chose the mesh of
that discarded solve and changed no returned value.
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np
import pytest

from wrinklefe.analysis import WrinkleAnalysis
from wrinklefe.sweep import parametric_sweep as ps
from wrinklefe.sweep import run_sweep

_GRID = {
    "amplitude": np.linspace(0.183, 0.549, 3),
    "wavelength": np.linspace(8.0, 24.0, 3),
}


def _spy_on_run(monkeypatch) -> list:
    calls: list = []
    original = WrinkleAnalysis.run

    def run(self, analytical_only=None):
        calls.append(analytical_only)
        return original(self, analytical_only=analytical_only)

    monkeypatch.setattr(WrinkleAnalysis, "run", run)
    return calls


def test_every_point_runs_the_analytical_path(monkeypatch):
    calls = _spy_on_run(monkeypatch)
    run_sweep(_GRID)
    assert len(calls) == 9 * len(ps.MORPHOLOGIES)
    assert all(mode is True for mode in calls)


def test_a_phase_sweep_runs_the_analytical_path_too(monkeypatch):
    calls = _spy_on_run(monkeypatch)
    sweep = run_sweep({"phase": np.linspace(0.0, math.pi, 4)})
    assert calls == [True] * 4
    for point in sweep["results"].values():
        assert set(point) == {"custom"}
        assert 0.0 < point["custom"]["knockdown_factor"] <= 1.0


def test_the_readme_grid_takes_seconds_not_minutes():
    start = time.perf_counter()
    sweep = run_sweep(_GRID)
    elapsed = time.perf_counter() - start
    assert elapsed < 20.0
    assert len(sweep["results"]) == 9
    for point in sweep["results"].values():
        assert set(point) == set(ps.MORPHOLOGIES)
        for metrics in point.values():
            assert 0.0 < metrics["knockdown_factor"] <= 1.0
            assert metrics["failure_stress_MPa"] > 0.0


def test_a_deeper_wrinkle_still_knocks_down_more():
    sweep = run_sweep({"amplitude": np.array([0.1, 0.3, 0.6])})
    knockdowns = [
        sweep["results"][float(a)]["stack"]["knockdown_factor"]
        for a in (0.1, 0.3, 0.6)
    ]
    assert knockdowns[0] > knockdowns[1] > knockdowns[2]


@pytest.mark.slow
@pytest.mark.parametrize("morphology", ["stack", "convex", "concave"])
def test_the_fe_solve_never_changed_a_returned_number(morphology):
    """What made the FE solve pure waste: the metrics the sweep returns
    are the same with it and without it."""
    params = dict(ps.DEFAULTS, morphology=morphology)
    config = ps._make_config(params)
    analytical = ps._result_to_metrics(
        WrinkleAnalysis(config).run(analytical_only=True)
    )
    with_fe = ps._result_to_metrics(WrinkleAnalysis(config).run())
    assert analytical == with_fe


def test_fine_mesh_changes_nothing_and_says_so(caplog):
    grid = {"amplitude": np.array([0.2, 0.4])}
    coarse = run_sweep(grid)
    with caplog.at_level(logging.WARNING, logger=ps.logger.name):
        fine = run_sweep(grid, fine_mesh=True)
    assert fine["results"] == coarse["results"]
    assert any("fine_mesh has no effect" in r.message for r in caplog.records)


def test_no_warning_without_fine_mesh(caplog):
    with caplog.at_level(logging.WARNING, logger=ps.logger.name):
        run_sweep({"amplitude": np.array([0.2, 0.4])})
    assert not [r for r in caplog.records if "fine_mesh" in r.message]


def test_the_config_no_longer_sets_a_mesh():
    """A mesh the sweep never solves on should not look chosen."""
    from wrinklefe.analysis import AnalysisConfig

    default = AnalysisConfig()
    for fine in (False, True):
        config = ps._make_config(dict(ps.DEFAULTS), fine_mesh=fine)
        assert (config.nx, config.ny) == (default.nx, default.ny)
