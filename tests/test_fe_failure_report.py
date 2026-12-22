"""Per-ply first-ply failure of the wrinkled laminate, from the FE field.

``AnalysisResults.failure_report`` is the flat laminate by lamination
theory: it gives the same per-ply table for any wrinkle.  The per-ply
answer for the part as modelled is ``fe_failure_report``, built from the
wrinkled FE stress field, with ``fe_failure_report_pristine`` the same for
the flat FE baseline the retention factors are formed against.
"""

from __future__ import annotations

import csv
import io
import json
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from wrinklefe.analysis import (
    _FE_REPORT_CANDIDATES,
    _FE_REPORT_WIDENINGS,
    AnalysisConfig,
    WrinkleAnalysis,
    _fe_failure_report,
)
from wrinklefe.core.laminate import Laminate, LoadState
from wrinklefe.core.material import MaterialLibrary
from wrinklefe.failure.evaluator import FailureEvaluator
from wrinklefe.failure.larc05 import LaRC05Criterion
from wrinklefe.failure.max_stress import MaxStressCriterion
from wrinklefe.io.results import (
    failure_report_plain,
    per_ply_csv_text,
    per_ply_rows,
    ply_failure_summary,
    results_to_dict,
)

QI = [0, 45, -45, 90, 90, -45, 45, 0]


def _run(**kwargs):
    base = dict(amplitude=0.366, wavelength=16.0, width=12.0, angles=QI,
                material=MaterialLibrary().get("IM7_8552"),
                ply_thickness=0.183, nx=24, ny=4)
    base.update(kwargs)
    # ``nx=None`` / ``ny=None`` ask for the default mesh.
    base = {k: v for k, v in base.items() if v is not None}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        analysis = WrinkleAnalysis(AnalysisConfig(**base))
        return analysis, analysis.run(analytical_only=False)


@pytest.fixture(scope="module")
def wrinkled():
    return _run()


@pytest.fixture(scope="module")
def material():
    return MaterialLibrary().get("IM7_8552")


def _field(evaluator, stress, materials, ids):
    fi, modes = evaluator.evaluate_field(stress, materials, ids)
    return fi, modes


class _PowerLaw:
    """A criterion whose index is ``|s11| ** p``, with ``p = s22 / s11``.

    Scaling the stress leaves ``p`` alone, so an element with ``s11 = c``
    has the index ``(factor * c) ** p`` and fails at ``factor = 1 / c``
    exactly.  Each element can be given its own growth rate, which is what
    LaRC05 fibre kinking does in a real field, but here the answer is
    known in closed form.  Every element reports the same mode.
    """

    name = "power_law"

    def evaluate_field_indices(self, stress, material, fiber_angles=None):
        stress = np.asarray(stress, dtype=float)
        s11 = stress[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            power = np.where(s11 != 0.0, stress[:, 1] / s11, 1.0)
        return np.abs(s11) ** power, np.full(stress.shape[0], "power")


def _power_law_report(levels, powers, material):
    """The report for one ply of elements with index ``level ** power``."""
    levels = np.asarray(levels, dtype=float)
    powers = np.asarray(powers, dtype=float)
    stress = np.zeros((levels.size, 2, 6))
    stress[..., 0] = levels[:, None]
    stress[..., 1] = (levels * powers)[:, None]
    criterion = _PowerLaw()
    index, mode = criterion.evaluate_field_indices(stress.reshape(-1, 6), material)
    ply_ids = np.zeros(levels.size, dtype=int)
    return _fe_failure_report(
        SimpleNamespace(criteria=[criterion]), stress, [material], ply_ids,
        ply_ids, 1,
        {"power_law": index.reshape(levels.size, 2)},
        {"power_law": mode.reshape(levels.size, 2)},
    )


# ----------------------------------------------------------------------
# The helper, on small fields with known answers
# ----------------------------------------------------------------------

class TestHelper:
    def test_linear_criterion_on_a_known_field(self, material):
        """Max stress is linear: the ply index is the largest element mean
        and the reserve factor its inverse."""
        evaluator = FailureEvaluator([MaxStressCriterion()])
        # 4 elements x 2 Gauss points; plies 0 and 1 have two elements each.
        s11 = np.array([[0.2, 0.4], [0.6, 0.6], [0.1, 0.1], [0.5, 0.3]])
        stress = np.zeros((4, 2, 6))
        stress[..., 0] = s11 * material.Xt
        ply_ids = np.array([0, 0, 1, 1])
        fi, modes = _field(evaluator, stress, [material, material], ply_ids)
        report = _fe_failure_report(
            evaluator, stress, [material, material], ply_ids, ply_ids, 3,
            fi, modes,
        )
        np.testing.assert_allclose(
            report.ply_failure_indices["max_stress"], [0.6, 0.4, 0.0]
        )
        np.testing.assert_allclose(
            report.ply_reserve_factors["max_stress"][:2], [1 / 0.6, 1 / 0.4],
            rtol=1e-6,
        )
        # Ply 2 has no elements: unloaded.
        assert report.ply_reserve_factors["max_stress"][2] == np.inf
        assert report.ply_failure_modes["max_stress"][2] == ""
        assert report.ply_failure_modes["max_stress"][0] == "fiber_tension"
        assert report.fpf["max_stress"]["ply"] == 0
        assert report.fpf["max_stress"]["load_factor"] == pytest.approx(1 / 0.6)
        assert report.max_index["max_stress"]["ply"] == 0
        assert (report.critical_criterion, report.critical_ply) == ("max_stress", 0)

    def test_a_mode_with_a_lower_index_can_fail_first(self, material):
        """LaRC05 kinking grows faster than the load.  Ten matrix-tension
        elements at an index of 0.32 fail at 3.125; one kinking element at
        0.30 fails at 2.86.  The kinking element is outside the highest
        few by index, so it is found only as the first of its mode."""
        criterion = LaRC05Criterion(ply_position="unidirectional")
        evaluator = FailureEvaluator([criterion])
        n_tension = _FE_REPORT_CANDIDATES + 2
        stress = np.zeros((n_tension + 1, 2, 6))
        stress[:n_tension, :, 1] = 0.32 * material.Yt
        stress[n_tension, :, 0] = -0.35 * material.Xc
        ply_ids = np.zeros(n_tension + 1, dtype=int)
        fi, modes = _field(evaluator, stress, [material], ply_ids)
        kink = criterion.evaluate(stress[n_tension, 0], material)
        assert kink.mode == "fiber_kinking" and kink.index < 0.32

        report = _fe_failure_report(
            evaluator, stress, [material], ply_ids, ply_ids, 1, fi, modes,
        )
        assert report.ply_failure_indices["larc05"][0] == pytest.approx(0.32)
        assert report.ply_failure_modes["larc05"][0] == "matrix_tension"
        assert report.ply_reserve_factors["larc05"][0] == pytest.approx(
            kink.reserve_factor, rel=1e-5
        )
        assert kink.reserve_factor < 1 / 0.32

    @pytest.mark.parametrize(
        ("crowd", "first", "factor"),
        [
            # Overloaded: ten elements at an index of 4 fail at 0.5; one
            # at 3 grows more slowly and has already failed at 1/3.
            ((2.0, 2.0), (3.0, 1.0), 1.0 / 3.0),
            # Underloaded: ten at 0.5 fail at 2.0; one at 0.36 grows
            # faster and gets there at 1/0.6.
            ((0.5, 1.0), (0.6, 2.0), 1.0 / 0.6),
        ],
    )
    def test_the_first_to_fail_need_not_rank_high_at_the_applied_load(
        self, material, crowd, first, factor
    ):
        """Within one mode, indices that are not linear in the load grow
        at different rates, so the order at the applied load is not the
        order of failure.  The element that fails first here is outside
        the highest few and shares their mode, so only checking the answer
        against every element finds it."""
        n_crowd = _FE_REPORT_CANDIDATES + 2
        levels = [crowd[0]] * n_crowd + [first[0]]
        powers = [crowd[1]] * n_crowd + [first[1]]
        assert first[0] ** first[1] < crowd[0] ** crowd[1]  # ranks below

        report = _power_law_report(levels, powers, material)
        assert report.ply_failure_indices["power_law"][0] == pytest.approx(
            crowd[0] ** crowd[1]
        )
        assert report.ply_reserve_factors["power_law"][0] == pytest.approx(
            factor, rel=1e-6
        )
        assert report.fpf["power_law"]["load_factor"] == pytest.approx(
            factor, rel=1e-6
        )

    def test_a_field_ranked_backwards_still_gets_the_first_failure(
        self, material
    ):
        """The worst case for a search that starts from the highest
        indices: the higher an element ranks at the applied load, the
        later it fails.  More elements fail early than the search may add
        by widening, so it has to fall back to the whole ply."""
        n = _FE_REPORT_CANDIDATES * (_FE_REPORT_WIDENINGS + 4)
        levels = np.linspace(2.0, 3.0, n)            # fails at 1 / level
        index_at_load = np.linspace(16.0, 3.5, n)    # falls as level rises
        powers = np.log(index_at_load) / np.log(levels)

        report = _power_law_report(levels, powers, material)
        assert report.ply_failure_indices["power_law"][0] == pytest.approx(16.0)
        assert report.ply_reserve_factors["power_law"][0] == pytest.approx(
            1.0 / 3.0, rel=1e-6
        )

    def test_each_element_uses_its_own_material(self, material):
        """A resin-pocket element is evaluated with its own, weaker card,
        through the material index, while staying in its ply."""
        from dataclasses import replace

        weak = replace(material, Xt=material.Xt / 4.0, name="weak")
        evaluator = FailureEvaluator([MaxStressCriterion()])
        stress = np.zeros((2, 1, 6))
        stress[..., 0] = 0.2 * material.Xt
        material_ids = np.array([0, 1])
        ply_ids = np.array([0, 0])
        fi, modes = _field(evaluator, stress, [material, weak], material_ids)
        report = _fe_failure_report(
            evaluator, stress, [material, weak], material_ids, ply_ids, 1,
            fi, modes,
        )
        assert report.ply_failure_indices["max_stress"][0] == pytest.approx(0.8)
        assert report.ply_reserve_factors["max_stress"][0] == pytest.approx(
            1.25, rel=1e-6
        )


# ----------------------------------------------------------------------
# On a real analysis
# ----------------------------------------------------------------------

class TestOnAnAnalysis:
    def test_reports_exist_only_with_an_fe_solve(self, wrinkled):
        _, result = wrinkled
        assert result.fe_failure_report is not None
        assert result.fe_failure_report_pristine is not None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            analytical = WrinkleAnalysis(
                AnalysisConfig(analytical_only=True)
            ).run()
        assert analytical.fe_failure_report is None
        assert analytical.fe_failure_report_pristine is None

    def test_the_first_ply_failure_strain_does_not_depend_on_the_applied_strain(
        self,
    ):
        """The laminate's first ply fails at one strain, whatever strain
        the run was made at.  The load factor is that strain over the
        applied one.

        At 2% the most loaded elements are not the first to fail, and a
        search among the highest indices alone returned another strain
        there than at every other applied strain."""
        failure_strain = {"wrinkled": [], "flat": []}
        for applied in (0.002, 0.01, 0.02, 0.05):
            _, result = _run(
                nx=None, ny=None, loading="compression", applied_strain=-applied,
            )
            for key, report in (
                ("wrinkled", result.fe_failure_report),
                ("flat", result.fe_failure_report_pristine),
            ):
                failure_strain[key].append(
                    100.0 * applied * report.fpf["larc05"]["load_factor"]
                )
        # To 1e-4, not tighter: LaRC05 finds its kink plane numerically,
        # which leaves the index, and so the root, good to about 1e-5.
        for key, expected in (("wrinkled", 0.45876), ("flat", 0.69149)):
            np.testing.assert_allclose(
                failure_strain[key], failure_strain[key][0], rtol=1e-4
            )
            assert failure_strain[key][0] == pytest.approx(expected, rel=1e-3)

    def test_ratio_of_the_load_factors_is_the_retention_factor(self, wrinkled):
        """Retention is the wrinkled laminate's first-ply load factor over
        the flat baseline's (issue #503), not the ratio of the two maximum
        indices: those differ here because LaRC05 kinking is not linear in
        the load."""
        _, result = wrinkled
        w = result.fe_failure_report.fpf["larc05"]["load_factor"]
        p = result.fe_failure_report_pristine.fpf["larc05"]["load_factor"]
        assert w / p == pytest.approx(
            result.retention_factors["larc05"], rel=1e-12
        )
        assert 0.5 < result.retention_factors["larc05"] < 1.0

        fi_w = result.fe_failure_report.ply_failure_indices["larc05"].max()
        fi_p = result.fe_failure_report_pristine.ply_failure_indices["larc05"].max()
        assert fi_p == pytest.approx(result.baseline_fi["larc05"], rel=1e-12)
        # The wrinkle raises the index and lowers the load factor.
        assert fi_w > 1.2 * fi_p
        assert fi_p / fi_w != pytest.approx(
            result.retention_factors["larc05"], rel=1e-3
        )

    def test_the_retention_does_not_depend_on_the_applied_strain(self):
        """A strength retention is a property of the laminate and its
        wrinkle.  The ratio of maximum indices moved by about 3% between
        0.2% and 2% applied strain; the ratio of load factors does not."""
        retention, index_ratio = [], []
        for applied in (0.002, 0.005, 0.01, 0.02):
            _, result = _run(loading="compression", applied_strain=-applied)
            retention.append(result.retention_factors["larc05"])
            fi_w = result.fe_failure_report.ply_failure_indices["larc05"].max()
            index_ratio.append(result.baseline_fi["larc05"] / fi_w)
        # To 1e-4: the index is good to about 1e-5 (see the test above).
        np.testing.assert_allclose(retention, retention[0], rtol=1e-4)
        # The old definition, on the same runs, does move.
        assert max(index_ratio) - min(index_ratio) > 0.01
        assert (
            result.fe_failure_report.fpf["larc05"]["load_factor"]
            < result.fe_failure_report_pristine.fpf["larc05"]["load_factor"]
        )

    def test_scaling_the_field_by_the_reserve_factor_fails_each_ply(
        self, wrinkled
    ):
        """Checked over every element of the ply, not only the candidates
        the helper searched."""
        analysis, result = wrinkled
        laminate = analysis._build_laminate()
        evaluator, materials, ids, contexts = analysis._failure_eval_inputs(
            laminate, result.mesh
        )
        stress = result.field_results.stress_local
        ply_ids = np.asarray(result.mesh.ply_ids)
        gauge = result.mesh.gauge_elements()
        rf = result.fe_failure_report.ply_reserve_factors["larc05"]
        fi = result.fe_failure_report.ply_failure_indices["larc05"]
        for k in range(len(QI)):
            elements = np.flatnonzero((ply_ids == k) & gauge)
            scaled, _ = evaluator.evaluate_field(
                rf[k] * stress[elements], materials, ids[elements],
                contexts=contexts,
            )
            assert scaled["larc05"].mean(axis=-1).max() == pytest.approx(
                1.0, abs=2e-5
            ), k
        # Kinking and friction make the index non-linear in the load, so
        # these are not 1 / FI.
        assert not np.allclose(rf, 1.0 / fi, rtol=0.01)

    def test_no_wrinkle_gives_the_baseline(self):
        _, flat = _run(amplitude=0.0)
        w, p = flat.fe_failure_report, flat.fe_failure_report_pristine
        np.testing.assert_allclose(
            w.ply_failure_indices["larc05"], p.ply_failure_indices["larc05"],
            rtol=1e-9,
        )
        np.testing.assert_allclose(
            w.ply_reserve_factors["larc05"], p.ply_reserve_factors["larc05"],
            rtol=1e-6,
        )
        assert w.ply_failure_modes == p.ply_failure_modes

    def test_flat_fe_baseline_is_close_to_lamination_theory(self, wrinkled):
        """Two independent routes to the pristine laminate.  The FE has
        free edges and loaded ends, so they agree to a few percent."""
        _, result = wrinkled
        fe = result.fe_failure_report_pristine.fpf["larc05"]["load_factor"]
        clt = result.failure_report.fpf["larc05"]["load_factor"]
        assert fe == pytest.approx(clt, rel=0.06)

    def test_tension_fibre_failure_is_linear(self):
        """A UD laminate with a mild wrinkle fails in tension by fibre
        tension, which is linear: there the reserve factor is 1 / FI."""
        _, result = _run(angles=[0] * 8, loading="tension",
                         applied_strain=0.004, amplitude=0.02)
        report = result.fe_failure_report
        assert set(report.ply_failure_modes["larc05"]) == {"fiber_tension"}
        np.testing.assert_allclose(
            report.ply_reserve_factors["larc05"],
            1.0 / report.ply_failure_indices["larc05"],
            rtol=1e-5,
        )


class TestLaminateReportModes:
    def test_evaluate_laminate_records_the_mode_of_every_ply(self, material):
        laminate = Laminate.from_angles(QI, material, 0.183)
        report = FailureEvaluator.default_criteria().evaluate_laminate(
            laminate, LoadState(Nx=-900.0)
        )
        modes = report.ply_failure_modes["larc05"]
        assert len(modes) == len(QI) and all(modes)
        assert modes[report.fpf["larc05"]["ply"]] == report.fpf["larc05"]["mode"]
        assert modes[3] == "matrix_compression"  # the 90-degree plies


# ----------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------

class TestExport:
    def test_json_block_names_both_bases(self, wrinkled):
        _, result = wrinkled
        data = results_to_dict(result)
        block = data["fe_first_ply_failure"]
        assert block["wrinkled"]["basis"] == "wrinkled_laminate_fe"
        assert block["pristine"]["basis"] == "pristine_laminate_fe"
        for side, report in (("wrinkled", result.fe_failure_report),
                             ("pristine", result.fe_failure_report_pristine)):
            fpf = report.fpf["larc05"]
            assert block[side]["criterion"] == "larc05"
            assert block[side]["ply_index"] == fpf["ply"]
            assert block[side]["mode"] == fpf["mode"]
            assert block[side]["load_factor"] == pytest.approx(fpf["load_factor"])
            assert block[side]["failure_index"] == pytest.approx(fpf["fi"])
        # The lamination-theory block is still there, and still pristine.
        assert data["first_ply_failure"]["basis"] == "pristine_laminate_clt"
        json.dumps(data, allow_nan=False)

    def test_per_ply_rows_carry_all_three_reports(self, wrinkled):
        _, result = wrinkled
        rows = results_to_dict(result)["per_ply"]
        w = result.fe_failure_report
        p = result.fe_failure_report_pristine
        c = result.failure_report
        for k, row in enumerate(rows):
            assert row["max_FI"] == pytest.approx(c.ply_failure_indices["larc05"][k])
            assert row["fe_max_FI"] == pytest.approx(w.ply_failure_indices["larc05"][k])
            assert row["fe_min_RF"] == pytest.approx(w.ply_reserve_factors["larc05"][k])
            assert row["fe_critical_mode"] == w.ply_failure_modes["larc05"][k]
            assert row["fe_critical_criterion"] == "larc05"
            assert row["fe_pristine_max_FI"] == pytest.approx(
                p.ply_failure_indices["larc05"][k]
            )
            assert row["fe_pristine_min_RF"] == pytest.approx(
                p.ply_reserve_factors["larc05"][k]
            )
            # Every ply now names its mode, not only the critical one.
            assert row["critical_mode"] == c.ply_failure_modes["larc05"][k]

    def test_analytical_run_has_empty_fe_values(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = WrinkleAnalysis(AnalysisConfig(analytical_only=True)).run()
        data = results_to_dict(result)
        assert data["fe_first_ply_failure"] is None
        assert all(row["fe_max_FI"] is None for row in data["per_ply"])
        text = per_ply_csv_text(data["per_ply"])
        for row in csv.DictReader(io.StringIO(text)):
            assert row["fe_max_FI"] == row["fe_min_RF"] == ""

    def test_plain_copy_is_json_safe_and_gives_the_same_rows(self, wrinkled):
        _, result = wrinkled
        reports = (result.failure_report, result.fe_failure_report,
                   result.fe_failure_report_pristine)
        plain = [failure_report_plain(r) for r in reports]
        json.dumps(plain, allow_nan=False)
        assert per_ply_rows(QI, *plain) == per_ply_rows(QI, *reports)
        assert plain[1]["load_factor"] == pytest.approx(
            result.fe_failure_report.fpf["larc05"]["load_factor"]
        )
        assert failure_report_plain(None) is None

    def test_plain_copy_turns_an_infinite_reserve_into_none(self):
        plain = failure_report_plain({
            "ply_failure_indices": {"a": [0.0, 0.5]},
            "ply_reserve_factors": {"a": [np.inf, 2.0]},
        })
        assert plain["ply_reserve_factors"] == {"a": [None, 2.0]}
        assert plain["critical_criterion"] is None
        assert plain["critical_ply"] is None
        summary = ply_failure_summary(plain, 0)
        assert summary["max_FI"] == 0.0 and summary["min_RF"] is None

    def test_summary_falls_back_for_a_report_without_ply_modes(self):
        """Such a report names the mode only for its critical ply."""
        old = {
            "ply_failure_indices": {"a": [0.2, 0.9]},
            "critical_criterion": "a", "critical_ply": 1,
            "critical_mode": "fiber_kinking",
        }
        assert ply_failure_summary(old, 1)["critical_mode"] == "fiber_kinking"
        assert ply_failure_summary(old, 0)["critical_mode"] is None
        assert ply_failure_summary(None, 0) == {
            "max_FI": None, "min_RF": None,
            "critical_mode": None, "critical_criterion": None,
        }
