"""``AnalysisResults.summary()`` states the first-ply-failure results.

The text summary, which ``wrinklefe analyze`` prints, showed an FE run's
displacement and modulus retention but no strength result at all.  It now
names the first ply failure of the wrinkled laminate and of its flat
baseline, both from the FE field, and of the pristine laminate by
lamination theory, each as a factor on the applied load.
"""

from __future__ import annotations

import warnings

import pytest

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis

QI = [0, 45, -45, 90, 90, -45, 45, 0]


def _run(**kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return WrinkleAnalysis(AnalysisConfig(angles=QI, **kwargs)).run()


@pytest.fixture(scope="module")
def fe_result():
    return _run(nx=24, ny=4)


def _block(summary: str) -> list[str]:
    lines = summary.splitlines()
    start = lines.index("  First ply failure (factor on the applied load):")
    block = []
    for line in lines[start + 1:]:
        if not line.startswith("    "):
            break
        block.append(line)
    return block


def test_fe_run_lists_all_three_reports(fe_result):
    block = _block(fe_result.summary())
    labels = [line[4:29].rstrip() for line in block[:4]]
    assert labels == [
        "Wrinkled laminate (FE):", "Flat baseline (FE):",
        "Pristine laminate (CLT):", "FE strength retention:",
    ]
    for line, report in zip(
        block[:3],
        (fe_result.fe_failure_report, fe_result.fe_failure_report_pristine,
         fe_result.failure_report),
        strict=True,
    ):
        fpf = report.fpf["larc05"]
        assert f"{fpf['load_factor']:.3f}" in line
        assert f"(larc05, ply {fpf['ply']}, {fpf['mode']})" in line


def test_wrinkled_factor_is_below_the_baseline(fe_result):
    """The numbers the block prints, in the order it prints them."""
    wrinkled, flat, clt = (
        float(line[29:].split()[0]) for line in _block(fe_result.summary())[:3]
    )
    assert wrinkled < flat
    assert flat == pytest.approx(clt, rel=0.06)


def test_fe_run_states_the_retention_and_the_caveat(fe_result):
    block = _block(fe_result.summary())
    assert f"larc05 {fe_result.retention_factors['larc05']:.4f}" in block[3]
    assert "FE strength is indicative, not an allowable" in block[4]


def test_analytical_run_has_no_block():
    assert "First ply failure" not in _run(analytical_only=True).summary()


def test_thermal_analytical_run_lists_only_lamination_theory():
    """There the laminate-level report exists without an FE solve."""
    block = _block(_run(analytical_only=True, delta_T=-155.0).summary())
    assert len(block) == 1
    assert block[0].startswith("    Pristine laminate (CLT):")
    assert "fiber_kinking" in block[0]
