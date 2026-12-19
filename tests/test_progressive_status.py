"""A progressive-damage result says whether it can be read as a strength.

Two things can make ``progressive_strength_MPa`` something other than a
strength, and neither was reported:

- the damage iteration can fail to settle at a load increment: elements
  are still failing when the iteration limit is reached, so the stress
  recorded there is not an equilibrium value.  The solver knew
  (``ProgressiveDamageResult.converged``) and the analysis dropped it;
- the load can still be rising when the strain ramp ends, in which case
  the "strength" is the stress at the end of the ramp.  A unidirectional
  IM7/8552 baseline in tension was the standing example until issue #531:
  the automatic ramp stopped at 1.26 % strain and the fibres fail at
  1.36 %.  A ``progressive_max_strain`` set too short still does it.

Both reach the result, the text summary, the JSON and the NCR summary.
"""

from __future__ import annotations

import dataclasses
import json
import logging

import pytest

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis
from wrinklefe.core.laminate import Laminate
from wrinklefe.core.material import MaterialLibrary
from wrinklefe.core.mesh import WrinkleMesh
from wrinklefe.io.export import build_analysis_summary, render_summary_markdown
from wrinklefe.io.results import SCHEMA_VERSION, results_to_dict
from wrinklefe.solver.progressive_damage import ProgressiveDamageSolver

_GOOD = {
    "converged": True, "unsettled_increments": [], "peak_increment": 6,
    "settled_through_peak": True, "reached_peak": True,
    "failed_at_increment": 7, "n_failed_elements": 40,
}


def _status(**changes) -> dict:
    """Both runs fine, with ``run__key=value`` overrides."""
    status = {"wrinkled": dict(_GOOD), "pristine": dict(_GOOD)}
    for name, value in changes.items():
        run, key = name.split("__")
        status[run][key] = value
    return status


@pytest.fixture(scope="module")
def analytical():
    return WrinkleAnalysis(AnalysisConfig()).run(analytical_only=True)


def _with(result, status):
    return dataclasses.replace(
        result,
        progressive_strength_MPa=812.5,
        progressive_pristine_strength_MPa=1050.0,
        progressive_knockdown=0.7738,
        progressive_history=[(0.001, 520.0), (0.002, 812.5), (0.003, 640.0)],
        progressive_status=status,
    )


# ----------------------------------------------------------------------
# 1. The flags and the warnings, on hand-built statuses
# ----------------------------------------------------------------------

class TestWarnings:
    def test_no_progressive_run_has_no_status(self, analytical):
        assert analytical.progressive_status is None
        assert analytical.progressive_converged is None
        assert analytical.progressive_reached_peak is None
        assert analytical.progressive_warnings() == []

    def test_two_good_runs_have_nothing_to_say(self, analytical):
        result = _with(analytical, _status())
        assert result.progressive_converged is True
        assert result.progressive_reached_peak is True
        assert result.progressive_warnings() == []
        assert "WARNING" not in result.summary().split("Progressive Damage")[1]

    def test_an_unsettled_increment_after_the_peak_is_not_a_warning(
        self, analytical
    ):
        """The post-peak cascade often does not settle, and that leaves
        the strength where it is."""
        result = _with(analytical, _status(
            wrinkled__converged=False, wrinkled__unsettled_increments=[12],
        ))
        assert result.progressive_converged is True
        assert result.progressive_warnings() == []
        assert result.progressive_status["wrinkled"]["converged"] is False

    @pytest.mark.parametrize("run, named", [
        ("wrinkled", "wrinkled run"), ("pristine", "pristine baseline"),
    ])
    def test_an_unsettled_increment_before_the_peak_names_its_run(
        self, analytical, run, named
    ):
        result = _with(analytical, _status(**{
            f"{run}__converged": False,
            f"{run}__unsettled_increments": [5],
            f"{run}__settled_through_peak": False,
        }))
        assert result.progressive_converged is False
        (warning,) = result.progressive_warnings()
        assert "did not settle" in warning
        assert named in warning
        assert "progressive_n_increments" in warning
        other = "pristine baseline" if run == "wrinkled" else "wrinkled run"
        assert other not in warning

    def test_a_ramp_that_ended_rising_names_its_run_and_the_remedy(
        self, analytical
    ):
        result = _with(analytical, _status(pristine__reached_peak=False))
        assert result.progressive_reached_peak is False
        assert result.progressive_converged is True
        (warning,) = result.progressive_warnings()
        assert "still rising when the strain ramp ended" in warning
        assert "pristine baseline" in warning
        assert "progressive_max_strain" in warning

    def test_both_problems_give_both_warnings(self, analytical):
        result = _with(analytical, _status(
            wrinkled__settled_through_peak=False,
            pristine__settled_through_peak=False,
            pristine__reached_peak=False,
        ))
        first, second = result.progressive_warnings()
        assert "wrinkled run and pristine baseline" in first
        assert "pristine baseline" in second

    def test_the_summary_prints_the_warning_under_the_numbers(self, analytical):
        result = _with(analytical, _status(pristine__reached_peak=False))
        block = result.summary().split("Progressive Damage")[1]
        assert "Strength knockdown: 0.7738" in block
        assert "WARNING: the load was still rising" in block
        assert max(len(line) for line in block.splitlines()) <= 65

    def test_a_status_from_an_older_version_is_read_leniently(self, analytical):
        """A missing key is not a problem reported."""
        result = _with(analytical, {"wrinkled": {}, "pristine": {}})
        assert result.progressive_warnings() == []
        assert result.progressive_converged is True


# ----------------------------------------------------------------------
# 2. The exports
# ----------------------------------------------------------------------

class TestExports:
    def test_the_json_block_carries_the_flags(self, analytical):
        result = _with(analytical, _status(
            wrinkled__settled_through_peak=False,
            wrinkled__unsettled_increments=[2],
        ))
        block = results_to_dict(result)["progressive"]
        assert block["converged"] is False
        assert block["reached_peak"] is True
        assert block["runs"]["wrinkled"]["unsettled_increments"] == [2]
        assert len(block["warnings"]) == 1
        json.dumps(block)

    def test_the_json_flags_are_null_without_a_status(self, analytical):
        result = dataclasses.replace(
            _with(analytical, None), progressive_status=None
        )
        block = results_to_dict(result)["progressive"]
        assert block["converged"] is None
        assert block["reached_peak"] is None
        assert block["warnings"] == []
        assert block["knockdown"] == pytest.approx(0.7738)

    def test_the_schema_is_a_minor_bump(self):
        major, minor = (int(part) for part in SCHEMA_VERSION.split("."))
        assert (major, minor) >= (2, 1)
        assert major == 2

    def _summary(self, warnings):
        defect = {
            "amplitude_mm": 0.3, "wavelength_mm": 16.0, "width_mm": 12.0,
            "morphology": "stack", "loading": "compression",
            "ply_thickness_mm": 0.183, "n_plies": 24, "layup": [0.0] * 24,
            "material_name": "IM7_8552",
        }
        engineering = {
            "analytical_knockdown": 0.61, "analytical_strength_MPa": 730.0,
            "damage_index": 0.4, "max_angle_deg": 8.0,
            "effective_angle_deg": 8.0, "morphology_factor": 1.0, "fe": None,
            "progressive": {
                "knockdown": 0.77, "strength_MPa": 812.5,
                "pristine_strength_MPa": 1050.0,
                "converged": not warnings, "reached_peak": True,
                "warnings": warnings,
            },
        }
        return build_analysis_summary(defect=defect, engineering=engineering)

    def test_the_ncr_summary_prints_a_warning_beside_the_numbers(self):
        warning = "the damage iteration did not settle (wrinkled run)."
        summary = self._summary([warning])
        block = summary["engineering_analysis"]["progressive_damage"]
        assert block["converged"] is False
        assert block["warnings"] == [warning]
        markdown = render_summary_markdown(summary)
        assert "> **Warning:** The damage iteration did not settle" in markdown
        assert markdown.index("Progressive knockdown") < markdown.index(
            "> **Warning:**"
        )

    def test_the_ncr_summary_has_no_warning_for_a_good_run(self):
        markdown = render_summary_markdown(self._summary([]))
        assert "Progressive knockdown" in markdown
        assert "> **Warning:**" not in markdown

    def test_a_summary_built_without_the_flags_still_renders(self):
        """Callers that pass the three numbers alone keep working."""
        summary = self._summary([])
        for key in ("converged", "reached_peak", "warnings"):
            summary["engineering_analysis"]["progressive_damage"].pop(key)
        assert "Progressive knockdown" in render_summary_markdown(summary)


# ----------------------------------------------------------------------
# 3. The solver records which increments did not settle
# ----------------------------------------------------------------------

def _coupon():
    material = MaterialLibrary().get("IM7_8552")
    laminate = Laminate.from_angles([0.0] * 4, material, 0.183)
    mesh = WrinkleMesh(
        laminate=laminate, wrinkle_config=None,
        Lx=16.0, Ly=2.0, nx=6, ny=1, nz_per_ply=1,
    ).generate()
    return mesh, laminate


class TestSolver:
    def test_a_settled_run_has_no_unsettled_increments(self):
        mesh, laminate = _coupon()
        result = ProgressiveDamageSolver(
            mesh, laminate, applied_strain=-0.012, n_increments=6,
        ).solve()
        assert result.converged is True
        assert result.unsettled_increments == []

    def test_an_iteration_limit_of_one_leaves_the_failing_increments_unsettled(
        self,
    ):
        """One pass per increment cannot both degrade and confirm that
        nothing more fails, so every increment that degrades anything is
        unsettled."""
        mesh, laminate = _coupon()
        result = ProgressiveDamageSolver(
            mesh, laminate, applied_strain=-0.012, n_increments=6,
            max_equilibrium_iters=1,
        ).solve()
        assert result.n_failed_elements > 0
        assert result.converged is False
        assert result.unsettled_increments
        assert all(1 <= i <= 6 for i in result.unsettled_increments)
        assert result.unsettled_increments == sorted(
            set(result.unsettled_increments)
        )
        assert min(result.unsettled_increments) >= result.failed_at_increment

    def test_converged_is_the_absence_of_unsettled_increments(self):
        mesh, laminate = _coupon()
        for limit in (1, 10):
            result = ProgressiveDamageSolver(
                mesh, laminate, applied_strain=-0.012, n_increments=4,
                max_equilibrium_iters=limit,
            ).solve()
            assert result.converged is (not result.unsettled_increments)


# ----------------------------------------------------------------------
# 4. End to end
# ----------------------------------------------------------------------

def _run(loading: str, **kwargs):
    return WrinkleAnalysis(AnalysisConfig(
        amplitude=0.3, wavelength=12.0, width=8.0, morphology="stack",
        loading=loading, material=MaterialLibrary().get("IM7_8552"),
        angles=[0.0] * 8, ply_thickness=0.183,
        domain_length=24.0, domain_width=4.0, nx=10, ny=2, nz_per_ply=1,
        enable_progressive_damage=True, progressive_n_increments=16,
        **kwargs,
    )).run()


@pytest.mark.slow
class TestEndToEnd:
    def test_a_compression_run_reports_two_good_runs(self):
        result = _run("compression")
        assert set(result.progressive_status) == {"wrinkled", "pristine"}
        for run in result.progressive_status.values():
            assert set(run) == set(_GOOD)
            assert run["reached_peak"] is True
            assert run["settled_through_peak"] is True
        assert result.progressive_warnings() == []

    def test_a_baseline_that_never_fails_is_reported(self, caplog):
        """A ramp that ends before the fibres fail: 1.26 % strain, where
        the automatic tension ramp ended before issue #531."""
        material = MaterialLibrary().get("IM7_8552")
        ramp_end = 1.8 * material.Xc / material.E1
        assert ramp_end < material.Xt / material.E1
        with caplog.at_level(logging.WARNING, logger="wrinklefe.analysis"):
            result = _run("tension", progressive_max_strain=ramp_end)
        pristine = result.progressive_status["pristine"]
        assert pristine["reached_peak"] is False
        assert pristine["failed_at_increment"] is None
        assert result.progressive_reached_peak is False
        assert "pristine baseline" in result.progressive_warnings()[0]
        assert "WARNING: the load was still rising" in result.summary()
        assert any(
            "Progressive damage: the load was still rising" in r.message
            for r in caplog.records
        )
        # the "strength" is the stress at the end of the ramp
        assert result.progressive_pristine_strength_MPa == pytest.approx(
            material.E1 * ramp_end, rel=0.02
        )
        assert result.progressive_pristine_strength_MPa < material.Xt

    def test_the_automatic_tension_ramp_reaches_the_peak(self):
        """Issue #531: sized from ``Xt / E1``, the ramp passes the fibre
        failure strain, so the baseline fails and reports ``Xt``."""
        result = _run("tension")
        assert result.progressive_reached_peak is True
        assert result.progressive_warnings() == []
        material = MaterialLibrary().get("IM7_8552")
        assert result.progressive_pristine_strength_MPa == pytest.approx(
            material.Xt, rel=0.02
        )

    def test_the_status_survives_an_archive_round_trip(self, tmp_path):
        from wrinklefe.io.archive import load_results, save_results

        result = _run("compression")
        path = save_results(result, tmp_path / "run.wfr")
        loaded = load_results(path)
        assert loaded.progressive_status == result.progressive_status
        assert loaded.progressive_warnings() == []
