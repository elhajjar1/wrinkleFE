"""The app's per-ply CSV download.

The rows were built inline in the page script and wrote ``min_RF`` as
``1 / max_FI``.  That is the reserve factor only for a failure index linear
in the load, which LaRC05 fibre kinking (the analysis default) is not.  The
rows now come from ``_per_ply_csv``, which reads the ply's reserve factor
from the failure report.
"""

from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

import pytest

# ``app.py`` lives at the repo root, not under ``src/``.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

pytest.importorskip("streamlit", reason="Streamlit not installed.")

pytestmark = pytest.mark.viz

HEADER = ["ply_index", "angle_deg", "max_FI", "min_RF", "critical_mode",
          "critical_criterion"]


@pytest.fixture(scope="module")
def app_module():
    import app as app_module  # noqa: WPS433 — test-time import.

    return app_module


def _rows(text: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(text)))


def test_min_rf_is_the_reports_reserve_factor(app_module):
    fe = {
        "ply_failure_indices": {"larc05": [0.0043, 0.0021, 0.0043]},
        "ply_reserve_factors": {"larc05": [198.3, 476.2, 198.3]},
        "critical_criterion": "larc05",
        "critical_mode": "fiber_kinking",
        "critical_ply": 0,
    }
    text = app_module._per_ply_csv([0.0, 90.0, 0.0], fe)
    assert text.splitlines()[0].split(",") == HEADER
    rows = _rows(text)
    assert [float(r["min_RF"]) for r in rows] == [198.3, 476.2, 198.3]
    # 1 / max_FI would have been 232.6.
    assert float(rows[0]["min_RF"]) * float(rows[0]["max_FI"]) < 0.9
    assert rows[0]["critical_mode"] == "fiber_kinking"
    assert rows[1]["critical_mode"] == ""
    assert {r["critical_criterion"] for r in rows} == {"larc05"}


def test_falls_back_to_one_over_fi_without_reserve_factors(app_module):
    """A cached result from before the field existed has none."""
    fe = {"ply_failure_indices": {"larc05": [0.5, 0.25]}}
    rows = _rows(app_module._per_ply_csv([0.0, 90.0], fe))
    assert [float(r["min_RF"]) for r in rows] == [2.0, 4.0]


@pytest.mark.parametrize("unloaded", [float("inf"), None])
def test_unloaded_ply_has_an_empty_reserve_factor(app_module, unloaded):
    """The cached payload stores an infinite reserve factor as None, so
    that the JSON download stays valid JSON."""
    fe = {
        "ply_failure_indices": {"larc05": [0.0, 0.4]},
        "ply_reserve_factors": {"larc05": [unloaded, 2.1]},
    }
    rows = _rows(app_module._per_ply_csv([0.0, 90.0], fe))
    assert rows[0]["max_FI"] == "0" and rows[0]["min_RF"] == ""
    assert float(rows[1]["min_RF"]) == 2.1


@pytest.mark.parametrize("fe", [None, {}, {"ply_failure_indices": {}}])
def test_analytical_run_gives_one_empty_row_per_ply(app_module, fe):
    rows = _rows(app_module._per_ply_csv([0.0, 45.0, -45.0], fe))
    assert [r["ply_index"] for r in rows] == ["0", "1", "2"]
    assert [r["angle_deg"] for r in rows] == ["0.0", "45.0", "-45.0"]
    assert all(r["max_FI"] == r["min_RF"] == r["critical_criterion"] == ""
               for r in rows)
