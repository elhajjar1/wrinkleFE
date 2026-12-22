"""The cohesive energy reported is the energy the traction law dissipates.

It was ``GIc x area x damage``. Damage measures lost stiffness, and a stiff
interface loses nearly all of it long before it has dissipated much: at the
first damage the report was hundreds of times too high, and in shear it
used the wrong toughness.
"""

from __future__ import annotations

import numpy as np
import pytest

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis
from wrinklefe.elements.cohesive8 import (
    Cohesive8Element,
    CohesiveProperties,
    CohesiveState,
    make_initial_state,
)

LAW = CohesiveProperties(K=1.0e5, sigma_max=50.0, tau_max=80.0,
                         GIc=0.3, GIIc=0.9, eta_BK=1.45)
UNIT = np.array([[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0]] * 2, dtype=float)


def _element() -> Cohesive8Element:
    return Cohesive8Element(UNIT, LAW, node_ids=np.arange(8))


def _work(direction: np.ndarray, peak: float) -> tuple[float, CohesiveState]:
    """Work per unit area of opening to *peak* and back to zero."""
    element = _element()
    direction = direction / np.linalg.norm(direction)
    path = np.concatenate([
        np.linspace(0.0, peak, 40001), np.linspace(peak, 0.0, 11)])
    state = make_initial_state(1)[0]
    traction = np.empty(path.size)
    for i, opening in enumerate(path):
        t, _d, state = element._law_local(opening * direction, state)
        traction[i] = t @ direction
    return float(np.trapezoid(traction, path)), state


@pytest.mark.parametrize("direction", [
    (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0), (1.0, 0.3, 0.4),
])
@pytest.mark.parametrize("fraction", [0.05, 0.4, 1.2])
def test_it_is_the_work_of_a_closed_cycle(direction, fraction):
    """Opened part way and closed again, the elastic part comes back."""
    direction = np.array(direction)
    shear = direction[1] ** 2 + direction[2] ** 2
    toughness, _strength, onset, final = LAW.envelope(
        shear / (direction @ direction))
    work, state = _work(direction, onset + fraction * (final - onset))
    assert LAW.dissipated_energy(state) == pytest.approx(work, rel=2e-3)
    if fraction > 1.0:
        assert work == pytest.approx(toughness, rel=2e-3)


def test_most_of_the_stiffness_goes_before_most_of_the_energy():
    state = CohesiveState(d=0.9, mode_ratio_init=0.0)
    assert LAW.dissipated_energy(state) < 0.35 * LAW.GIc
    assert LAW.dissipated_energy(CohesiveState()) == 0.0


def test_an_element_integrates_over_its_area():
    failed = [CohesiveState(d=1.0, mode_ratio_init=1.0)] * 4
    assert _element().dissipated_energy(failed) == pytest.approx(
        LAW.GIIc * 2.0)


def test_a_run_reports_it():
    """Against the damage it reports: far below GIc x area x damage."""
    result = WrinkleAnalysis(AnalysisConfig(
        angles=[0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0],
        amplitude=0.3, wavelength=8.0, width=2.0, morphology="graded",
        loading="tension", applied_strain=0.026, nx=32, ny=2,
        domain_length=28.0, enable_czm=True, czm_n_load_increments=4,
        czm_interfaces=[3])).run()
    assert result.czm_damage.max() > 0.05
    area = 28.0 * result.config.domain_width / result.czm_damage.shape[0]
    toughness = result.laminate.plies[0].material.GIc
    old = toughness * area * result.czm_damage.mean(axis=1).sum()
    assert 0.0 < result.czm_energy_dissipated < 0.2 * old
    assert result.czm_energy_dissipated == pytest.approx(
        sum(result.czm_energy_per_interface.values()))
