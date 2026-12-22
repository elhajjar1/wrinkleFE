"""Elements that fail the same way share one degraded material.

``ProgressiveDamageSolver`` gave every failed element a degraded material
of its own.  The values were the same for every element that failed in the
same mode from the same material, but the failure evaluation groups
elements by material *object*, so it made one LaRC05 call per failed
element.  On a multidirectional laminate, where hundreds of elements fail,
one evaluation came to take twenty times longer than the FE solve it
followed, and the README's progressive-damage snippet (which ran the
default quasi-isotropic laminate) did not finish in twenty minutes.

The degraded material is now shared.  The numbers do not change.
"""

from __future__ import annotations

import numpy as np
import pytest

from wrinklefe.core.laminate import Laminate
from wrinklefe.core.material import MaterialLibrary, OrthotropicMaterial
from wrinklefe.core.mesh import WrinkleMesh
from wrinklefe.core.morphology import WrinkleConfiguration
from wrinklefe.core.wrinkle import GaussianSinusoidal
from wrinklefe.failure.base import FailureResult
from wrinklefe.solver.progressive_damage import ProgressiveDamageSolver

QI8 = [0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]


def _model(angles, *, wrinkled: bool = True):
    material = MaterialLibrary().get("IM7_8552")
    laminate = Laminate.from_angles(angles, material, 0.183)
    config = None
    if wrinkled:
        n = len(angles)
        profile = GaussianSinusoidal(
            amplitude=0.3, wavelength=12.0, width=8.0, center=12.0
        )
        config = WrinkleConfiguration.from_morphology_name(
            "graded", profile, interface1=n // 2 - 1, interface2=n // 2,
            decay_floor=0.0,
        )
    mesh = WrinkleMesh(
        laminate=laminate, wrinkle_config=config,
        Lx=24.0, Ly=4.0, nx=8, ny=1, nz_per_ply=1,
    ).generate()
    return mesh, laminate


def _solver(mesh, laminate, **kwargs):
    settings = {"applied_strain": -0.02, "n_increments": 4}
    settings.update(kwargs)
    return ProgressiveDamageSolver(mesh, laminate, **settings)


def _unshared(self, current, family, index):
    """The behaviour before the change: a new object every time."""
    return self._discount.degrade(
        current,
        FailureResult(
            index=index, mode=family,
            reserve_factor=1.0 / max(index, 1e-12),
            criterion_name="progressive",
        ),
    )


@pytest.mark.parametrize("angles", [[0.0] * 4, QI8], ids=["ud", "qi"])
def test_failed_elements_share_their_degraded_material(angles):
    mesh, laminate = _model(angles)
    result = _solver(mesh, laminate).solve()
    degraded = result.degraded_materials
    assert len(degraded) >= 8, "the case has to fail enough elements to mean anything"
    distinct = {id(material) for material in degraded.values()}
    # One base material and a handful of mode-family histories: nowhere
    # near one object per failed element.
    assert len(distinct) <= 8
    assert len(distinct) < len(degraded)


@pytest.mark.parametrize("angles", [[0.0] * 4, QI8], ids=["ud", "qi"])
def test_sharing_does_not_change_a_single_number(angles, monkeypatch):
    mesh, laminate = _model(angles)
    shared = _solver(mesh, laminate).solve()

    monkeypatch.setattr(ProgressiveDamageSolver, "_discounted", _unshared)
    mesh, laminate = _model(angles)
    separate = _solver(mesh, laminate).solve()

    assert shared.history == separate.history
    assert shared.peak_stress == separate.peak_stress
    assert shared.n_failed_elements == separate.n_failed_elements
    assert shared.failed_at_increment == separate.failed_at_increment
    assert sorted(shared.degraded_materials) == sorted(separate.degraded_materials)
    for element, material in shared.degraded_materials.items():
        assert material == separate.degraded_materials[element]


def test_the_failure_evaluation_sees_few_materials(monkeypatch):
    """What the sharing is for: the evaluator makes one call per material
    object it is handed."""
    counts: list[int] = []
    original = ProgressiveDamageSolver._effective_materials

    def spy(self):
        materials, ids, angles = original(self)
        counts.append(len(materials))
        return materials, ids, angles

    monkeypatch.setattr(ProgressiveDamageSolver, "_effective_materials", spy)
    mesh, laminate = _model(QI8)
    result = _solver(mesh, laminate).solve()
    assert result.n_failed_elements >= 8
    # Seven differently constrained ply blocks, whole and degraded.
    assert max(counts) <= 14

    counts.clear()
    monkeypatch.setattr(ProgressiveDamageSolver, "_discounted", _unshared)
    mesh, laminate = _model(QI8)
    _solver(mesh, laminate).solve()
    assert max(counts) > 9, "without sharing the count grows with the damage"


def test_the_same_failure_returns_the_same_object():
    mesh, laminate = _model([0.0] * 4, wrinkled=False)
    solver = _solver(mesh, laminate)
    solver._discount_cache = {}
    material = laminate.plies[0].material

    first = solver._discounted(material, "fiber_compression", 1.2)
    assert first is not material
    assert first.E1 == pytest.approx(material.E1 * 0.1)
    assert solver._discounted(material, "fiber_compression", 3.4) is first
    # another mode, or another starting material, is another object
    matrix = solver._discounted(material, "matrix_tension", 1.2)
    assert matrix is not first
    assert matrix.E2 == pytest.approx(material.E2 * 0.1)
    assert solver._discounted(first, "matrix_tension", 1.2) is not matrix


def test_an_index_below_one_is_kept_apart():
    """``PlyDiscount`` leaves a material alone below an index of 1, which a
    lowered ``fi_threshold`` can reach.  That outcome must not be handed to
    an element that did fail."""
    mesh, laminate = _model([0.0] * 4, wrinkled=False)
    solver = _solver(mesh, laminate, fi_threshold=0.5)
    solver._discount_cache = {}
    material = laminate.plies[0].material

    assert solver._discounted(material, "fiber_compression", 0.7) is material
    failed = solver._discounted(material, "fiber_compression", 1.0)
    assert failed is not material
    assert solver._discounted(material, "fiber_compression", 0.9) is material


def test_two_solves_do_not_share_a_cache():
    """The cache is keyed by object identity, so it must not outlive the
    solve whose materials it holds."""
    mesh, laminate = _model([0.0] * 4)
    solver = _solver(mesh, laminate)
    first = solver.solve()
    cache_after_first = solver._discount_cache
    second = solver.solve()
    assert solver._discount_cache is not cache_after_first
    assert second.history == first.history
    assert np.isfinite(second.peak_stress)


def test_a_degraded_material_is_still_a_material():
    mesh, laminate = _model(QI8)
    result = _solver(mesh, laminate).solve()
    for material in result.degraded_materials.values():
        assert isinstance(material, OrthotropicMaterial)
        assert material.E1 > 0.0 and material.E2 > 0.0
