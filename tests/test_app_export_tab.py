"""The app's Export tab (issue #510).

The tab's code sat inline in the page script, where only a full app run
could reach it.  It is now ``_render_export_tab`` and a set of builders
that turn the cached payloads into the text or document each download
carries.  This module covers:

1. The builders, as plain functions: no Streamlit run, no solve.
2. ``AppTest`` runs on the analytical path (a few seconds) that pin what
   the tab offers before a run, after one, and once the analysis summary
   has been generated.
3. That the tab's module-level block stays a single call.
"""

from __future__ import annotations

import ast
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

# ``app.py`` lives at the repo root, not under ``src/``.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

pytest.importorskip("streamlit", reason="Streamlit not installed.")
pytest.importorskip(
    "streamlit.testing.v1", reason="Streamlit testing API not available."
)

pytestmark = pytest.mark.viz

_RUN_BUTTON = "Run analysis"
_SUMMARY_BUTTON = "Generate analysis summary"
_RESULT_DOWNLOADS = [
    "Download results as JSON",
    "Download per-ply results as CSV",
]
_SUMMARY_DOWNLOADS = [
    "Download summary (PDF)",
    "Download summary (Markdown)",
    "Download summary (JSON)",
]


def _app_path() -> str:
    return str(_REPO_ROOT / "app.py")


@pytest.fixture(scope="module")
def app_module():
    import app as app_module  # noqa: WPS433 — test-time import.

    return app_module


def _cfg_payload() -> tuple:
    """A run configuration in the app's cached form: a tuple of pairs."""
    return (
        ("amplitude", 0.366),
        ("wavelength", 16.0),
        ("width", 12.0),
        ("morphology", "stack"),
        ("loading", "compression"),
        ("ply_thickness", 0.183),
        ("angles_tuple", (0.0, 45.0, -45.0, 90.0)),
        ("material_tuple", (("name", "IM7/8552"), ("E1", 171420.0))),
    )


# ----------------------------------------------------------------------
# 1. The builders
# ----------------------------------------------------------------------

class TestComparisonJson:
    def test_carries_the_rows_and_the_shared_configuration(self, app_module):
        rows = [{"morphology": "stack", "knockdown": 0.62},
                {"morphology": "convex", "knockdown": 0.71}]
        doc = json.loads(app_module._comparison_json(rows, _cfg_payload()))
        assert doc["morphologies"] == rows
        assert doc["wrinklefe_version"] == app_module._app_wrinklefe_version()
        assert doc["configuration"]["amplitude"] == 0.366

    def test_leaves_out_the_one_input_that_differs_per_row(self, app_module):
        doc = json.loads(app_module._comparison_json([], _cfg_payload()))
        assert "morphology" not in doc["configuration"]

    def test_tuples_become_lists(self, app_module):
        doc = json.loads(app_module._comparison_json([], _cfg_payload()))
        assert doc["configuration"]["angles_tuple"] == [0.0, 45.0, -45.0, 90.0]


class TestStripArrays:
    def test_drops_arrays_and_internal_handles_at_any_depth(self, app_module):
        results = {
            "analytical_knockdown": 0.62,
            "_result": object(),
            "field": np.zeros(3),
            "fe": {
                "modulus_retention": 0.97,
                "stress": np.ones((2, 2)),
                "_mesh": object(),
                "plies": [{"fi": 0.4, "sigma": np.zeros(2)}],
            },
        }
        assert app_module._strip_arrays(results) == {
            "analytical_knockdown": 0.62,
            "fe": {"modulus_retention": 0.97, "plies": [{"fi": 0.4}]},
        }

    def test_leaves_the_input_alone(self, app_module):
        results = {"field": np.zeros(3), "fe": {"_mesh": 1, "kept": 2}}
        app_module._strip_arrays(results)
        assert set(results) == {"field", "fe"}
        assert results["fe"] == {"_mesh": 1, "kept": 2}

    @pytest.mark.parametrize("value", [None, 1.5, "text", True])
    def test_scalars_pass_through(self, app_module, value):
        assert app_module._strip_arrays(value) is value


class TestResultsJsonPayload:
    def _payload(self, app_module, results=None):
        return app_module._results_json_payload(
            _cfg_payload(),
            results if results is not None else {"analytical_knockdown": 0.62},
            tool_version="9.9.9",
            timestamp_utc="2026-01-02T03:04:05+00:00",
        )

    def test_stamps_the_version_and_the_time(self, app_module):
        assert self._payload(app_module)["meta"] == {
            "wrinklefe_version": "9.9.9",
            "timestamp_utc": "2026-01-02T03:04:05+00:00",
        }

    def test_config_names_the_layup_and_material_plainly(self, app_module):
        config = self._payload(app_module)["config"]
        assert config["angles"] == [0.0, 45.0, -45.0, 90.0]
        assert config["material"] == {"name": "IM7/8552", "E1": 171420.0}
        assert "angles_tuple" not in config
        assert "material_tuple" not in config
        assert config["morphology"] == "stack"

    def test_is_valid_json_once_the_arrays_are_gone(self, app_module):
        payload = self._payload(
            app_module,
            {"analytical_knockdown": 0.62, "field": np.zeros(4),
             "_result": object()},
        )
        assert json.loads(json.dumps(payload))["results"] == {
            "analytical_knockdown": 0.62
        }

    def test_leaves_the_cached_configuration_alone(self, app_module):
        cfg = _cfg_payload()
        self._payload(app_module)
        assert cfg == _cfg_payload()


def _csv_rows(text: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(text)))


def _fe_with_reports() -> dict:
    """An FE payload as the app caches it: retention, the flat baseline's
    maximum indices, and the two per-ply reports."""
    return {
        "retention_factors": {"larc05": 0.8, "tsai_wu": 0.5},
        "baseline_fi": {"larc05": 1.4, "tsai_wu": 0.9},
        "fe_report": {
            "ply_failure_indices": {
                "larc05": [1.9, 0.6, 1.7], "tsai_wu": [2.0, 0.4, 1.8],
            },
            "ply_reserve_factors": {
                "larc05": [0.56, 1.9, 0.62], "tsai_wu": [0.5, None, 0.55],
            },
        },
        "fe_report_pristine": {
            "ply_failure_indices": {
                "larc05": [1.4, 0.5, 1.4], "tsai_wu": [0.9, 0.3, 0.9],
            },
            "ply_reserve_factors": {
                "larc05": [0.7, 2.2, 0.7], "tsai_wu": [1.0, None, 1.0],
            },
        },
    }


class TestRetentionCsv:
    def test_one_row_per_criterion(self, app_module):
        text = app_module._retention_csv(_fe_with_reports())
        assert text.splitlines()[0] == (
            "criterion,retention_factor,pristine_max_fi,wrinkled_max_fi,"
            "pristine_load_factor,wrinkled_load_factor"
        )
        rows = _csv_rows(text)
        assert [r["criterion"] for r in rows] == ["larc05", "tsai_wu"]
        assert [float(r["retention_factor"]) for r in rows] == [0.8, 0.5]

    def test_it_lists_the_load_factors_the_retention_is_the_ratio_of(
        self, app_module
    ):
        """The first-ply load factor is the smallest per-ply one."""
        rows = _csv_rows(app_module._retention_csv(_fe_with_reports()))
        assert float(rows[0]["wrinkled_load_factor"]) == 0.56
        assert float(rows[0]["pristine_load_factor"]) == 0.7
        assert float(rows[0]["wrinkled_load_factor"]) / float(
            rows[0]["pristine_load_factor"]
        ) == pytest.approx(float(rows[0]["retention_factor"]))

    def test_a_ply_that_cannot_fail_is_left_out_of_the_minimum(
        self, app_module
    ):
        """The cached report stores an infinite reserve factor as None."""
        rows = _csv_rows(app_module._retention_csv(_fe_with_reports()))
        assert float(rows[1]["wrinkled_load_factor"]) == 0.5
        assert float(rows[1]["pristine_load_factor"]) == 1.0

    def test_the_wrinkled_index_is_read_from_the_fe_report(self, app_module):
        """It used to be recovered as the baseline over the retention.
        That is the retention's old definition; here it would give 1.75,
        not the 1.9 the wrinkled field has."""
        rows = _csv_rows(app_module._retention_csv(_fe_with_reports()))
        assert float(rows[0]["pristine_max_fi"]) == 1.4
        assert float(rows[0]["wrinkled_max_fi"]) == 1.9
        assert 1.4 / 0.8 == pytest.approx(1.75)

    def test_a_payload_without_the_reports_leaves_their_cells_empty(
        self, app_module
    ):
        """A result cached before the FE reports existed."""
        rows = _csv_rows(app_module._retention_csv({
            "retention_factors": {"larc05": 0.8},
            "baseline_fi": {"larc05": 0.4},
        }))
        assert float(rows[0]["retention_factor"]) == 0.8
        assert float(rows[0]["pristine_max_fi"]) == 0.4
        assert rows[0]["wrinkled_max_fi"] == ""
        assert rows[0]["pristine_load_factor"] == ""
        assert rows[0]["wrinkled_load_factor"] == ""

    def test_no_baseline_leaves_its_cell_empty(self, app_module):
        rows = _csv_rows(app_module._retention_csv(
            {"retention_factors": {"larc05": 0.8}}
        ))
        assert rows[0]["pristine_max_fi"] == ""


class TestRetentionDetails:
    def test_each_criterion_carries_what_its_retention_is_formed_from(
        self, app_module
    ):
        details = app_module._retention_details(_fe_with_reports())
        assert details["larc05"] == {
            "retention": 0.8,
            "pristine_load_factor": 0.7,
            "wrinkled_load_factor": 0.56,
            "pristine_max_fi": 1.4,
            "wrinkled_max_fi": 1.9,
        }

    def test_first_ply_load_factor_without_a_report_is_none(self, app_module):
        assert app_module._first_ply_load_factor(None, "larc05") is None
        assert app_module._first_ply_load_factor({}, "larc05") is None
        assert app_module._first_ply_load_factor(
            {"ply_reserve_factors": {"larc05": [None, None]}}, "larc05"
        ) is None


class TestSummaryInputs:
    def test_defect_block_describes_the_wrinkle_and_laminate(self, app_module):
        defect, _ = app_module._summary_inputs(dict(_cfg_payload()), {})
        assert defect["amplitude_mm"] == 0.366
        assert defect["wavelength_mm"] == 16.0
        assert defect["ply_thickness_mm"] == 0.183
        assert defect["n_plies"] == 4
        assert defect["layup"] == [0.0, 45.0, -45.0, 90.0]
        assert defect["material_name"] == "IM7/8552"
        assert defect["morphology"] == "stack"
        assert defect["loading"] == "compression"

    def test_process_defaults_when_the_run_did_not_record_one(
        self, app_module
    ):
        defect, _ = app_module._summary_inputs(dict(_cfg_payload()), {})
        assert (
            defect["manufacturing_process"]
            == app_module.DEFAULT_MANUFACTURING_PROCESS
        )
        cfg = dict(_cfg_payload(), manufacturing_process="rtm")
        defect, _ = app_module._summary_inputs(cfg, {})
        assert defect["manufacturing_process"] == "rtm"

    def test_an_analytical_run_has_no_fe_block(self, app_module):
        _, engineering = app_module._summary_inputs(
            dict(_cfg_payload()),
            {"analytical_knockdown": 0.62, "max_angle_deg": 8.2},
        )
        assert engineering["analytical_knockdown"] == 0.62
        assert engineering["max_angle_deg"] == 8.2
        assert engineering["fe"] is None
        assert engineering["progressive"] is None

    def test_an_fe_run_carries_the_fe_headlines_only(self, app_module):
        fe = {
            "modulus_retention": 0.97,
            "modulus_retention_global": 0.99,
            "retention_factors": {"larc05": 0.77},
            "retention_degenerate": [],
            "critical_criterion": "larc05",
            "critical_mode": "fiber_kinking",
            "critical_ply": 0,
            "ply_failure_indices": {"larc05": [1.5, 0.5]},
            "stress": np.zeros(3),
        }
        _, engineering = app_module._summary_inputs(
            dict(_cfg_payload()), {"fe": fe, "progressive": {"peak": 1.2}}
        )
        assert engineering["fe"] == {
            "modulus_retention": 0.97,
            "modulus_retention_global": 0.99,
            "retention_factors": {"larc05": 0.77},
            "retention_degenerate": [],
            "critical_criterion": "larc05",
            "critical_mode": "fiber_kinking",
            "critical_ply": 0,
        }
        assert engineering["progressive"] == {"peak": 1.2}

    def test_a_configuration_without_a_layup_still_builds(self, app_module):
        defect, _ = app_module._summary_inputs({}, {})
        assert defect["n_plies"] == 0
        assert defect["layup"] == []
        assert defect["material_name"] is None


class TestSummaryFileStem:
    @pytest.mark.parametrize(
        ("reference", "stem"),
        [
            ("NCR 1234 rev B", "NCR_1234_rev_B"),
            ("  NCR-77  ", "NCR-77"),
            ("", "wrinkle_analysis_summary"),
            (None, "wrinkle_analysis_summary"),
            ("   ", "wrinkle_analysis_summary"),
        ],
    )
    def test_reference_becomes_the_file_name(
        self, app_module, reference, stem
    ):
        assert app_module._summary_file_stem(reference) == stem


# ----------------------------------------------------------------------
# 2. What the tab offers
# ----------------------------------------------------------------------

def _fresh_app(timeout: float = 600.0):
    """An AppTest past the acknowledgement gate, on the analytical path."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(_app_path(), default_timeout=timeout)
    at.session_state["_wf_acknowledged"] = True
    at.run()
    return at


def _click(at, label: str) -> None:
    for button in at.button:
        if button.label == label:
            button.click()
            return
    raise AssertionError(
        f"button {label!r} not found; have {[b.label for b in at.button]}"
    )


def _download_labels(at) -> list[str]:
    return [b.label for b in at.download_button]


@pytest.fixture(scope="module")
def app_after_run():
    at = _fresh_app()
    _click(at, _RUN_BUTTON)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


class TestExportTab:
    def test_before_a_run_it_says_how_to_enable_export(self):
        at = _fresh_app()
        assert not at.exception, [str(e.value) for e in at.exception]
        assert "Run an analysis to enable export." in [
            i.value for i in at.info
        ]
        labels = _download_labels(at)
        assert not set(labels) & set(_RESULT_DOWNLOADS + _SUMMARY_DOWNLOADS)

    def test_a_run_offers_the_result_downloads(self, app_after_run):
        labels = _download_labels(app_after_run)
        for label in _RESULT_DOWNLOADS:
            assert label in labels
        assert any(
            label.startswith("Download full result archive (.wfr, ")
            for label in labels
        )
        assert "Run an analysis to enable export." not in [
            i.value for i in app_after_run.info
        ]

    def test_an_analytical_run_has_no_retention_csv(self, app_after_run):
        """Retention factors come from the FE solve."""
        assert "Download retention factors as CSV" not in _download_labels(
            app_after_run
        )

    def test_the_summary_waits_to_be_asked_for(self, app_after_run):
        assert "Analysis validation summary (NCR attachment)" in [
            s.value for s in app_after_run.subheader
        ]
        assert not set(_download_labels(app_after_run)) & set(
            _SUMMARY_DOWNLOADS
        )

    def test_generating_the_summary_offers_it_in_three_formats(self):
        at = _fresh_app()
        _click(at, _RUN_BUTTON)
        at.run()
        _click(at, _SUMMARY_BUTTON)
        at.run()
        assert not at.exception, [str(e.value) for e in at.exception]
        labels = _download_labels(at)
        for label in _SUMMARY_DOWNLOADS:
            assert label in labels
        assert any(s.value.startswith("Severity: **") for s in at.success)


# ----------------------------------------------------------------------
# 3. The page script only calls the tab
# ----------------------------------------------------------------------

def test_the_export_tab_block_is_a_single_call():
    """Code under ``with tab_export:`` can only be reached by a full app
    run.  Keep it to the one call, and put new export code in a function."""
    tree = ast.parse(Path(_app_path()).read_text())
    blocks = [
        node for node in tree.body
        if isinstance(node, ast.With)
        and any(
            isinstance(item.context_expr, ast.Name)
            and item.context_expr.id == "tab_export"
            for item in node.items
        )
    ]
    assert len(blocks) == 1
    (statement,) = blocks[0].body
    assert isinstance(statement, ast.Expr)
    assert isinstance(statement.value, ast.Call)
    assert isinstance(statement.value.func, ast.Name)
    assert statement.value.func.id == "_render_export_tab"
    assert not statement.value.args and not statement.value.keywords
