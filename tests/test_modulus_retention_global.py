"""Regression tests for issue #328: reaction-based (global) FE modulus
retention.

``AnalysisResults.modulus_retention`` is the FE axial-modulus knockdown
from a *local* fibre-direction-stress proxy (``<sigma_11> / strain``).
Issue #328 adds ``modulus_retention_global``: a true
coupon-level ``E_x / E_x0`` from the global reaction response,
``E_eff = sigma_nominal / strain`` with ``sigma_nominal = R / A`` (total
axial reaction on the loaded ``x_max`` face over the cross-section area),
wrinkled vs pristine — reusing the progressive-damage solver's
``reaction = sum((K @ u)[xmax_dofs])`` pattern.

These tests pin:

* the new field is populated and physically bounded ``(0, 1]``;
* it equals ~1.0 for a flat / pristine (zero-amplitude) coupon;
* it equals the volume mean of the axial stress, as equilibrium requires
  (it was compared with the local proxy, and expected to be lower, while
  the reaction was divided by the mesh's bounding box);
* the original ``modulus_retention`` proxy is unchanged (backward
  compatibility — existing pins keep working).
"""

from __future__ import annotations

import numpy as np
import pytest

from wrinklefe.analysis import AnalysisConfig, AnalysisResults, WrinkleAnalysis
from wrinklefe.core.material import MaterialLibrary

pytestmark = pytest.mark.slow

ML = MaterialLibrary()

# A through-thickness ("uniform") UD wrinkle: the wrinkle penetrates the
# full laminate so the coupon's global axial stiffness genuinely drops,
# making the local-vs-global gap robust and sign-stable.  Carbon/epoxy
# IM6G/3501-6 (dataset G) at a single localized wavelength.
_MAT = "IM6G_3501_6"
_NX, _NY, _NZ = 24, 2, 2


def _run(amplitude: float, *, morphology: str = "uniform") -> AnalysisResults:
    wavelength = 8.1
    cfg = AnalysisConfig(
        amplitude=amplitude,
        wavelength=wavelength,
        width=wavelength / 2.0,
        morphology=morphology,
        loading="compression",
        material=ML.get(_MAT),
        angles=[0.0] * 14,
        ply_thickness=0.44,
        nx=_NX,
        ny=_NY,
        nz_per_ply=_NZ,
        domain_length=wavelength,
        domain_width=10.0,
        applied_strain=-0.01,
        wrinkle_z_position=0.5,
    )
    return WrinkleAnalysis(cfg).run()


@pytest.fixture(scope="module")
def flat_result() -> AnalysisResults:
    return _run(amplitude=0.0)


@pytest.fixture(scope="module")
def wrinkled_result() -> AnalysisResults:
    return _run(amplitude=0.75)


def test_global_field_default_is_one() -> None:
    """A freshly constructed ``AnalysisResults`` defaults the new global
    modulus retention to 1.0 (no knockdown), so analytical-only / un-run
    results stay backward compatible."""
    res = AnalysisResults(config=AnalysisConfig(material=ML.get(_MAT)))
    assert res.modulus_retention_global == 1.0


def test_global_modulus_populated_and_bounded(
    wrinkled_result: AnalysisResults,
) -> None:
    """The global reaction-based modulus retention is populated and lies
    in the physical range ``(0, 1]`` for a wrinkled coupon."""
    mr = wrinkled_result.modulus_retention_global
    assert mr is not None
    assert 0.0 < mr <= 1.0


def test_global_modulus_flat_is_unity(flat_result: AnalysisResults) -> None:
    """For a flat (zero-amplitude / pristine) coupon the wrinkled and
    pristine reaction-based moduli are the same mesh, so the global
    retention is ~1.0."""
    assert flat_result.modulus_retention_global == pytest.approx(1.0, abs=1e-3)
    # The local proxy is likewise ~1.0 on a flat coupon.
    assert flat_result.modulus_retention == pytest.approx(1.0, abs=1e-3)


def test_global_modulus_is_the_mean_axial_stress(
    wrinkled_result: AnalysisResults,
) -> None:
    """The faces are free, so every section carries the end reaction and
    the volume integral of the axial stress is reaction x length. A
    vertical shift of the nodes keeps the volume at area x length."""
    result = wrinkled_result
    mesh = result.mesh
    corners = mesh.nodes[mesh.elements]
    tets = [(0, 1, 3, 4), (1, 2, 3, 6), (1, 3, 4, 6), (1, 4, 5, 6),
            (3, 4, 6, 7)]
    volume = sum(
        np.abs(np.linalg.det(corners[:, t[1:]] - corners[:, t[:1]])) / 6.0
        for t in tets
    )
    axial = result.field_results.stress_global[:, :, 0].mean(axis=1)
    mean_stress = float((axial * volume).sum() / volume.sum())
    modulus = mean_stress / result.config.applied_strain
    assert modulus / result.laminate.Ex == pytest.approx(
        result.modulus_retention_global, rel=1e-3)


def test_the_local_proxy_misses_load_carried_across_inclined_fibres(
    wrinkled_result: AnalysisResults,
) -> None:
    """By 9 % on this wave of 30 degrees through the whole laminate."""
    ratio = (wrinkled_result.modulus_retention
             / wrinkled_result.modulus_retention_global)
    assert ratio == pytest.approx(0.913, abs=0.01)


def test_local_proxy_backward_compatible(
    wrinkled_result: AnalysisResults,
) -> None:
    """Adding the global field must not disturb the existing local
    ``modulus_retention`` proxy: it stays populated and bounded."""
    local = wrinkled_result.modulus_retention
    assert 0.0 < local <= 1.0
