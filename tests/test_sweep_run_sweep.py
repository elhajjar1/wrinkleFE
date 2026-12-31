"""Smoke tests for the multi-parameter batch sweep module (issue #1).

``WrinkleAnalysis.parametric_sweep`` already has thorough coverage in
``tests/test_analysis_sweep.py`` (issues #13, #44, #49).  The higher-level
``wrinklefe.sweep.run_sweep`` helper — which adds multi-parameter
cross-product sweeps, JSON serialisation, and the
``wrinklefe.sweep.parametric_sweep`` script entry point — had no
dedicated tests.  These cover the public surface relied on by issue #1
(batch parametric sweep capability).
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from wrinklefe.analysis import AnalysisResults
from wrinklefe.sweep import run_sweep, save_sweep_results


def _stub_run(self, analytical_only=None):
    """Return a deterministic stub AnalysisResults capturing the config.

    ``run_sweep`` only reads a handful of scalar fields off the result via
    ``_result_to_metrics``; populating those with the swept amplitude makes
    the test assertions self-checking without paying for a real solve.
    """
    res = AnalysisResults(config=self.config)
    a = float(self.config.amplitude)
    # Drive the extracted metrics off amplitude so we can verify the grid.
    res.analytical_knockdown = max(0.0, 1.0 - a)
    res.analytical_strength_MPa = 1500.0 * res.analytical_knockdown
    res.max_angle_rad = float(np.arctan(2.0 * np.pi * a / self.config.wavelength))
    res.effective_angle_rad = res.max_angle_rad
    res.morphology_factor = 1.0
    return res


class TestRunSweepSingleParameter:
    """Single-parameter sweep via the higher-level batch helper."""

    def test_amplitude_sweep_produces_one_entry_per_value(self):
        amps = np.array([0.2, 0.4, 0.6])
        with patch(
            "wrinklefe.sweep.parametric_sweep.WrinkleAnalysis.run", _stub_run
        ):
            out = run_sweep({"amplitude": amps})

        assert out["swept_params"] == ["amplitude"]
        assert out["param_values"]["amplitude"] == pytest.approx(amps.tolist())
        # One entry per swept value, keyed by float.
        assert sorted(out["results"].keys()) == pytest.approx(amps.tolist())
        # Each entry has the three named morphologies populated.
        for v in amps:
            morphs = out["results"][float(v)]
            assert set(morphs) == {"stack", "convex", "concave"}
            assert morphs["stack"]["knockdown_factor"] == pytest.approx(1.0 - v)

    def test_phase_sweep_uses_single_custom_morphology(self):
        """Phase sweeps run a single morphology per point (issue #49)."""
        phases = np.array([0.0, 0.5, 1.0])
        with patch(
            "wrinklefe.sweep.parametric_sweep.WrinkleAnalysis.run", _stub_run
        ):
            out = run_sweep({"phase": phases})

        assert out["swept_params"] == ["phase"]
        # Phase sweeps key the per-morphology dict as 'custom' (one entry,
        # not the three named morphologies), and stamp phase_rad/phase_deg
        # so downstream plotting can find them.
        for v in phases:
            point = out["results"][float(v)]
            assert set(point) == {"custom"}
            assert point["custom"]["phase_rad"] == pytest.approx(v)


class TestRunSweepCrossProduct:
    """Multi-parameter cross-product sweep — the headline batch feature."""

    def test_two_param_grid_yields_cartesian_product(self):
        amps = np.array([0.2, 0.4])
        wls = np.array([12.0, 20.0])

        with patch(
            "wrinklefe.sweep.parametric_sweep.WrinkleAnalysis.run", _stub_run
        ):
            out = run_sweep({"amplitude": amps, "wavelength": wls})

        # swept_params is sorted alphabetically inside run_sweep.
        assert out["swept_params"] == ["amplitude", "wavelength"]
        # 2 x 2 = 4 grid points, keyed by stringified tuple.
        assert len(out["results"]) == 4
        expected_keys = {
            str((float(a), float(w))) for a in amps for w in wls
        }
        assert set(out["results"]) == expected_keys

        # Each point has all three morphologies and the swept amplitude
        # propagates into the knockdown via the stub.
        for key, morphs in out["results"].items():
            a, _ = eval(key)  # safe: only floats produced by run_sweep
            assert morphs["stack"]["knockdown_factor"] == pytest.approx(1.0 - a)


class TestSaveSweepResults:
    """JSON serialisation round-trip — the persistence surface for batch
    sweeps that callers wire into downstream analysis / plotting."""

    def test_save_sweep_results_writes_loadable_json(self, tmp_path: Path):
        amps = np.array([0.2, 0.4])
        with patch(
            "wrinklefe.sweep.parametric_sweep.WrinkleAnalysis.run", _stub_run
        ):
            out = run_sweep({"amplitude": amps})

        filepath = save_sweep_results(out, str(tmp_path))
        assert Path(filepath).exists()
        data = json.loads(Path(filepath).read_text())
        assert data["swept_params"] == ["amplitude"]
        # JSON keys are strings, but the underlying floats round-trip.
        assert set(data["results"].keys()) == {"0.2", "0.4"}
        # Sanity: the recorded knockdowns match our stub.
        assert data["results"]["0.2"]["stack"]["knockdown_factor"] == pytest.approx(
            0.8
        )


_PATCH = "wrinklefe.sweep.parametric_sweep.WrinkleAnalysis.run"


class TestRunSweepRejectsWhatItCannotSweep:
    """A name the sweep does not pass to the analysis used to be ignored:
    every point ran the default geometry and the sweep returned identical
    results. An empty config ran one default point; an empty value list
    raised ``IndexError``."""

    @pytest.mark.parametrize("bad", ["amplitde", "applied_stress", "loading"])
    def test_unknown_parameter_raises(self, bad):
        with patch(_PATCH, _stub_run), pytest.raises(
            ValueError, match=rf"cannot sweep \['{bad}'\]"
        ):
            run_sweep({bad: np.array([0.2, 0.4])})

    def test_empty_config_raises(self):
        with patch(_PATCH, _stub_run), pytest.raises(
            ValueError, match="sweep_config is empty"
        ):
            run_sweep({})

    @pytest.mark.parametrize("values", [np.array([]), [], 0.3,
                                        np.zeros((2, 2))])
    def test_empty_or_non_1d_values_raise(self, values):
        with patch(_PATCH, _stub_run), pytest.raises(
            ValueError, match=r"sweep_config\['amplitude'\] must be a "
                              r"non-empty 1-D sequence"
        ):
            run_sweep({"amplitude": values})

    @pytest.mark.parametrize("extra", [{}, {"amplitude": [0.2, 0.4]}])
    def test_width_is_refused_because_no_metric_depends_on_it(self, extra):
        """Issue #575: every row of a width sweep was identical."""
        with patch(_PATCH, _stub_run), pytest.raises(
            ValueError, match="cannot sweep 'width': no metric"
        ):
            run_sweep({"width": [8.0, 16.0], **extra})

    @pytest.mark.parametrize("name, values", [
        ("amplitude", [0.2, 0.4]), ("wavelength", [12.0, 20.0]),
        ("phase", [0.0, 1.0]),
    ])
    def test_every_accepted_parameter_changes_the_metrics(self, name, values):
        from wrinklefe.sweep.parametric_sweep import VALID_PARAMS

        assert VALID_PARAMS == {"amplitude", "wavelength", "phase"}
        first, second = run_sweep({name: values})["results"].values()
        for morphology, metrics in first.items():
            assert (metrics["knockdown_factor"]
                    != second[morphology]["knockdown_factor"])

    def test_the_mpa_value_says_whose_strength_it_is(self):
        """The default layup is quasi-isotropic, not unidirectional."""
        out = run_sweep({"amplitude": [0.2]})
        for metrics in out["results"][0.2].values():
            assert metrics["strength_basis"] == "0-degree ply"

    def test_defaults_report_only_what_the_analysis_uses(self):
        with patch(_PATCH, _stub_run):
            out = run_sweep({"amplitude": [0.2, 0.4]})
        # applied_stress was listed here but never reached AnalysisConfig.
        assert set(out["defaults"]) == {"wavelength", "width"}


class TestRunSweepLogsInsteadOfPrinting:
    def test_progress_goes_to_the_logger_not_stdout(self, capsys, caplog):
        with patch(_PATCH, _stub_run), caplog.at_level(
            "INFO", logger="wrinklefe.sweep.parametric_sweep"
        ):
            run_sweep({"amplitude": [0.2, 0.4]})
        assert capsys.readouterr().out == ""
        text = caplog.text
        assert "Parametric sweep configuration" in text
        assert "[2/2] amplitude=0.4000 done" in text
        assert "Sweep complete: 2 points" in text

    def test_save_logs_the_path(self, tmp_path, capsys, caplog):
        with patch(_PATCH, _stub_run):
            out = run_sweep({"amplitude": [0.2, 0.4]})
        capsys.readouterr()
        with caplog.at_level("INFO", logger="wrinklefe.sweep.parametric_sweep"):
            path = save_sweep_results(out, str(tmp_path))
        assert capsys.readouterr().out == ""
        assert f"Saved: {path}" in caplog.text


class TestPlotSweepResults:
    @pytest.fixture(autouse=True)
    def _agg(self):
        import matplotlib

        matplotlib.use("Agg")
        yield
        import matplotlib.pyplot as plt

        plt.close("all")

    def test_two_parameter_sweep_with_phase_plots(self, tmp_path):
        """A phase sweep stores each point under 'custom', and the 2D plot
        used to read the three named morphologies: KeyError 'stack'."""
        from wrinklefe.sweep import plot_sweep_results

        with patch(_PATCH, _stub_run):
            out = run_sweep({"amplitude": [0.2, 0.4], "phase": [0.0, 1.0]})
        plot_sweep_results(out, str(tmp_path))
        assert [p.name for p in tmp_path.glob("*.png")] == [
            "sweep_amplitude_phase_knockdown_custom.png"
        ]

    def test_two_parameter_morphology_sweep_still_plots_all_three(
        self, tmp_path
    ):
        from wrinklefe.sweep import plot_sweep_results

        with patch(_PATCH, _stub_run):
            out = run_sweep({"amplitude": [0.2, 0.4], "wavelength": [12.0, 20.0]})
        plot_sweep_results(out, str(tmp_path))
        assert sorted(p.name for p in tmp_path.glob("*.png")) == sorted(
            f"sweep_amplitude_wavelength_knockdown_{m}.png"
            for m in ("stack", "convex", "concave")
        )


class TestScriptArguments:
    def test_validate_args_raises_instead_of_exiting(self):
        from wrinklefe.sweep.parametric_sweep import validate_args

        with pytest.raises(ValueError, match="'height' is not a valid"):
            validate_args(["height"], [[0.1, 0.2, 3]])
        with pytest.raises(ValueError, match="min .* >= max"):
            validate_args(["amplitude"], [[0.5, 0.2, 3]])
        with pytest.raises(ValueError, match="'width' is not a valid"):
            validate_args(["width"], [[8.0, 16.0, 3]])
        validate_args(["wavelength"], [[8.0, 16.0, 3]])

    def test_main_reports_a_bad_argument_as_a_usage_error(self, capsys):
        from wrinklefe.sweep.parametric_sweep import main

        with patch("sys.argv", ["parametric_sweep", "--sweep", "height",
                                "--range", "0.1", "0.2", "3"]), \
                pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 2
        assert "'height' is not a valid sweep parameter" in (
            capsys.readouterr().err
        )
