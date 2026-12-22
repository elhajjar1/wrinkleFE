"""FE strength is read clear of the loaded ends.

Where a loaded end meets a free edge the stress in a multidirectional
laminate grows without limit as the mesh is refined. The flat reference
failed there, earlier with every refinement, so the reported retention
rose from 0.88 to 0.97 without converging.
"""

from __future__ import annotations

import numpy as np
import pytest

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis

QI8 = [0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]


def _run(**fields):
    return WrinkleAnalysis(AnalysisConfig(
        **{"angles": QI8, "amplitude": 0.2, "ny": 2, **fields})).run()


def test_the_gauge_section_leaves_out_one_thickness_at_each_end():
    mesh = _run(nx=24).mesh
    x = mesh.nodes[mesh.elements, 0]
    gauge = mesh.gauge_elements()
    thickness = 8 * 0.183
    assert 0 < gauge.sum() < mesh.n_elements
    assert x[gauge].min() >= thickness
    assert x[gauge].max() <= mesh.nodes[:, 0].max() - thickness
    # The column of elements at each end is always outside it.
    assert not gauge[(x.min(axis=1) == 0.0)].any()


def test_a_mesh_too_short_for_one_is_used_whole():
    mesh = _run(nx=2, domain_length=2.0).mesh
    assert mesh.gauge_elements().all()


def test_a_flat_laminate_loses_nothing():
    result = _run(amplitude=0.0, nx=12)
    for ratio in result.retention_factors.values():
        assert ratio == pytest.approx(1.0, abs=1e-6)


def test_the_flat_reference_does_not_depend_on_the_mesh():
    """It fell from 0.68 to 0.62 of the applied load."""
    factors = [
        _run(amplitude=0.0, nx=nx).fe_failure_report_pristine.fpf["larc05"][
            "load_factor"]
        for nx in (12, 24, 48)
    ]
    assert np.ptp(factors) < 0.01 * factors[0]


@pytest.mark.parametrize("fields", [
    dict(morphology="stack"), dict(morphology="uniform"),
    dict(angles=[0.0] * 8, morphology="graded"),
])
def test_the_retention_has_converged_at_the_default_length_mesh(fields):
    """Within 2 % of twice the elements along the length."""
    default = AnalysisConfig().nx
    coarse, fine = (
        _run(nx=nx, **fields).retention_factors["larc05"]
        for nx in (default, 2 * default)
    )
    assert coarse == pytest.approx(fine, rel=0.02)
