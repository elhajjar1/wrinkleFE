"""Failure-criterion constructors reject parameters that give wrong results.

Most of these parameters were stored unchecked, and the two that were
checked (the kink-band angle and damage index) were checked only for
sign, which NaN passes.  Before this:

* a NaN kink-band angle or damage index reported failure at zero load
  (infinite index, zero reserve factor);
* a NaN Puck compression inclination parameter gave a NaN index, and a
  negative one changed the index;
* a NaN LaRC05 ply thickness silently used the thick-ply strengths, and a
  zero or negative one the thin-ply strengths;
* ``n_theta=0``, ``n_psi=0`` or a non-integer count crashed at the first
  evaluation, and ``n_theta=1`` "searched" a single fracture plane.
"""

from __future__ import annotations

import numpy as np
import pytest

from wrinklefe.failure.kinkband import BudianskyFleckKinkBand, InterlaminarDamage
from wrinklefe.failure.larc05 import LaRC05Criterion
from wrinklefe.failure.puck import PuckCriterion

NON_FINITE = [np.nan, np.inf, -np.inf]


class TestKinkBand:
    @pytest.mark.parametrize("theta", [*NON_FINITE, -0.01])
    def test_bad_angle_is_rejected(self, theta):
        with pytest.raises(ValueError, match="theta_eff must be finite and non-negative"):
            BudianskyFleckKinkBand(theta_eff=theta)

    @pytest.mark.parametrize("damage", [*NON_FINITE, -0.1, 1.0])
    def test_bad_damage_index_is_rejected(self, damage):
        with pytest.raises(ValueError, match=r"damage_index must be in \[0, 1\)"):
            BudianskyFleckKinkBand(damage_index=damage)

    @pytest.mark.parametrize("name", ["D0", "beta_angle", "theta_crit"])
    @pytest.mark.parametrize("value", [*NON_FINITE, -0.1])
    def test_bad_damage_model_parameter_is_rejected(self, name, value):
        with pytest.raises(ValueError, match=f"{name} must be finite and non-negative"):
            InterlaminarDamage(**{name: value})

    def test_boundary_values_are_accepted(self):
        BudianskyFleckKinkBand(theta_eff=0.0, damage_index=0.0)
        BudianskyFleckKinkBand(theta_eff=10.0, damage_index=0.999)
        InterlaminarDamage(D0=0.0, beta_angle=0.0, theta_crit=0.0)


PUCK_P = ["p_perp_par_t", "p_perp_par_c", "p_perp_psi_t", "p_perp_psi_c"]


class TestPuck:
    @pytest.mark.parametrize("name", PUCK_P)
    @pytest.mark.parametrize("value", [*NON_FINITE, -0.3])
    def test_bad_inclination_parameter_is_rejected(self, name, value):
        with pytest.raises(ValueError, match=f"{name} must be finite and non-negative"):
            PuckCriterion(**{name: value})

    @pytest.mark.parametrize("name", PUCK_P)
    def test_zero_inclination_parameter_is_accepted(self, name):
        assert getattr(PuckCriterion(**{name: 0.0}), name) == 0.0

    @pytest.mark.parametrize("n", [1, 0, -5])
    def test_too_few_fracture_planes_is_rejected(self, n):
        with pytest.raises(ValueError, match="n_theta must be >= 2"):
            PuckCriterion(n_theta=n)

    @pytest.mark.parametrize("n", [2.5, 181.0, True, "181"])
    def test_non_integer_count_is_rejected(self, n):
        with pytest.raises(TypeError, match="n_theta must be an integer"):
            PuckCriterion(n_theta=n)

    def test_numpy_integer_count_is_accepted(self):
        assert PuckCriterion(n_theta=np.int64(91)).n_theta == 91


class TestLaRC05:
    @pytest.mark.parametrize("name", ["ply_thickness", "t_ref"])
    @pytest.mark.parametrize("value", [*NON_FINITE, 0.0, -0.1])
    def test_bad_thickness_is_rejected(self, name, value):
        with pytest.raises(ValueError, match=f"{name} must be finite and positive"):
            LaRC05Criterion(**{name: value})

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"n_theta": 1}, "n_theta must be >= 2"),
            ({"n_theta": 0}, "n_theta must be >= 2"),
            ({"n_psi": 0}, "n_psi must be >= 1"),
        ],
    )
    def test_too_few_search_angles_is_rejected(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            LaRC05Criterion(**kwargs)

    @pytest.mark.parametrize("name", ["n_theta", "n_psi"])
    def test_non_integer_count_is_rejected(self, name):
        with pytest.raises(TypeError, match=f"{name} must be an integer"):
            LaRC05Criterion(**{name: 36.0})

    @pytest.mark.parametrize("name", ["max_phi_c_iter", "phi_c_tol"])
    def test_the_two_parameters_that_did_nothing_are_gone(self, name):
        """They were accepted, stored and never read: the kinking
        misalignment is a closed-form evaluation with nothing to iterate.
        Passing one now fails, where it used to look like a setting that
        had taken effect (issue #512)."""
        with pytest.raises(TypeError, match=name):
            LaRC05Criterion(**{name: 1})
        assert not hasattr(LaRC05Criterion(), name)

    def test_smallest_valid_search_still_evaluates(self):
        from wrinklefe.core.material import OrthotropicMaterial

        crit = LaRC05Criterion(n_theta=2, n_psi=1)
        stress = np.array([-800.0, -40.0, 0.0, 0.0, 0.0, 30.0])
        assert np.isfinite(crit.evaluate(stress, OrthotropicMaterial()).index)
