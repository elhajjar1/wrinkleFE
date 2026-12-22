"""Load states, cohesive laws, wrinkle placements and boundary conditions
refuse values they cannot hold.

A sweep of every dataclass a model is built from, after the ply turned out
to check nothing, found four more that took NaN or an impossible value and
passed it on:

- ``LoadState(Nx=nan)`` gave NaN strains;
- ``CohesiveProperties`` took a negative toughness, and a penalty
  stiffness too low for the law to soften at all;
- ``WrinklePlacement`` took a negative or fractional interface and a
  profile that was not a profile;
- ``BoundaryCondition(dofs=[7])`` loaded another node's DOF;
- ``LinearBucklingSolver`` took a zero, NaN or tensile reference strain.

``AnalysisConfig`` checks its own fields, so the pipeline was covered;
these are the types used directly with the solvers and the laminate.
"""

from __future__ import annotations

import numpy as np
import pytest

from wrinklefe.core.laminate import Laminate, LoadState
from wrinklefe.core.material import MaterialLibrary
from wrinklefe.core.morphology import WrinklePlacement
from wrinklefe.core.resin_pocket import ResinPocketSpec
from wrinklefe.core.wrinkle import GaussianSinusoidal, WrinkleSurface3D
from wrinklefe.elements.cohesive8 import CohesiveProperties
from wrinklefe.solver.boundary import BoundaryCondition

NAN = float("nan")
INF = float("inf")

_LOAD_FIELDS = [
    "Nx", "Ny", "Nxy", "Mx", "My", "Mxy", "Qx", "Qy", "delta_T", "delta_C",
]
_COHESIVE_FIELDS = ["K", "sigma_max", "tau_max", "GIc", "GIIc", "eta_BK", "beta"]


@pytest.fixture(scope="module")
def profile():
    return GaussianSinusoidal(amplitude=0.3, wavelength=16.0, width=12.0)


# ----------------------------------------------------------------------
# LoadState
# ----------------------------------------------------------------------

class TestLoadState:
    @pytest.mark.parametrize("name", _LOAD_FIELDS)
    @pytest.mark.parametrize("value", [NAN, INF, -INF])
    def test_a_non_finite_value_is_refused(self, name, value):
        with pytest.raises(ValueError, match=f"LoadState.{name} must be finite"):
            LoadState(**{name: value})

    @pytest.mark.parametrize("name", _LOAD_FIELDS)
    @pytest.mark.parametrize("value", ["100", None, True, [1.0]])
    def test_a_value_that_is_not_a_number_is_a_type_error(self, name, value):
        with pytest.raises(TypeError, match=f"LoadState.{name} must be a real number"):
            LoadState(**{name: value})

    def test_ints_and_numpy_scalars_are_numbers(self):
        load = LoadState(Nx=-100, My=np.float64(2.5), delta_T=np.int64(-155))
        np.testing.assert_array_equal(
            load.to_vector(), [-100.0, 0.0, 0.0, 0.0, 2.5, 0.0]
        )
        assert load.delta_T == -155

    def test_from_vector_goes_through_the_same_check(self):
        assert LoadState.from_vector([1, 2, 3, 4, 5, 6]).Mxy == 6.0
        with pytest.raises(ValueError, match="LoadState.Ny must be finite"):
            LoadState.from_vector([1.0, NAN, 0.0, 0.0, 0.0, 0.0])

    def test_a_nan_load_no_longer_gives_nan_strains(self):
        mat = MaterialLibrary().get("IM7_8552")
        laminate = Laminate.from_angles([0.0, 90.0, 90.0, 0.0], mat, 0.183)
        strains = laminate.midplane_strains(LoadState(Nx=-100.0))
        assert np.all(np.isfinite(strains))
        with pytest.raises(ValueError):
            laminate.midplane_strains(LoadState(Nx=NAN))


# ----------------------------------------------------------------------
# CohesiveProperties
# ----------------------------------------------------------------------

class TestCohesiveProperties:
    def test_the_defaults_are_a_valid_law(self):
        p = CohesiveProperties()
        assert p.sigma_max / p.K < 2.0 * p.GIc / p.sigma_max
        assert p.tau_max / p.K < 2.0 * p.GIIc / p.tau_max

    @pytest.mark.parametrize("name", _COHESIVE_FIELDS)
    @pytest.mark.parametrize("value", [NAN, INF])
    def test_a_non_finite_value_is_refused(self, name, value):
        with pytest.raises(
            ValueError, match=f"CohesiveProperties.{name} must be finite"
        ):
            CohesiveProperties(**{name: value})

    @pytest.mark.parametrize("name", _COHESIVE_FIELDS)
    @pytest.mark.parametrize("value", ["1.0", None, True])
    def test_a_value_that_is_not_a_number_is_a_type_error(self, name, value):
        with pytest.raises(
            TypeError, match=f"CohesiveProperties.{name} must be a real number"
        ):
            CohesiveProperties(**{name: value})

    @pytest.mark.parametrize(
        "name", ["K", "sigma_max", "tau_max", "GIc", "GIIc", "eta_BK"]
    )
    @pytest.mark.parametrize("value", [0.0, -1.0])
    def test_what_has_to_be_positive_is(self, name, value):
        with pytest.raises(ValueError, match=f"CohesiveProperties.{name} must be > 0"):
            CohesiveProperties(**{name: value})

    @pytest.mark.parametrize("beta", [-0.5, 0.0, 0.5, 2.0])
    def test_only_a_unit_shear_weight_is_supported(self, beta):
        """With beta = 2 the law's shear strength was not tau_max."""
        with pytest.raises(ValueError, match="CohesiveProperties.beta must be 1"):
            CohesiveProperties(beta=beta)

    def test_a_penalty_too_low_for_the_law_to_soften_is_refused(self):
        """delta_0 = sigma / K has to come before delta_f = 2 G / sigma."""
        sigma, tau, g1, g2 = 60.0, 90.0, 0.3, 0.8
        k_min = max(sigma**2 / (2 * g1), tau**2 / (2 * g2))
        assert k_min == pytest.approx(6000.0)
        kwargs = {"sigma_max": sigma, "tau_max": tau, "GIc": g1, "GIIc": g2}
        with pytest.raises(ValueError, match="too low for a bilinear law") as exc:
            CohesiveProperties(K=0.5 * k_min, **kwargs)
        assert "6000" in str(exc.value)
        with pytest.raises(ValueError, match="too low for a bilinear law"):
            CohesiveProperties(K=k_min, **kwargs)
        p = CohesiveProperties(K=1.01 * k_min, **kwargs)
        assert p.sigma_max / p.K < 2.0 * p.GIc / p.sigma_max

    def test_either_mode_can_be_the_one_that_sets_the_limit(self):
        # shear governs: 80**2 / (2 * 0.2) = 16000 > 50**2 / (2 * 0.5) = 2500
        with pytest.raises(ValueError, match="16000"):
            CohesiveProperties(K=1.0e4, GIIc=0.2)
        # opening governs: 50**2 / (2 * 0.05) = 25000 > 80**2 / (2 * 1.5)
        with pytest.raises(ValueError, match="25000"):
            CohesiveProperties(K=2.0e4, GIc=0.05)

    @pytest.mark.parametrize("ratio", np.linspace(0.0, 1.0, 11))
    def test_the_pure_mode_limit_covers_every_mixed_mode(self, ratio):
        """The Benzeggagh-Kenane interpolation of sigma**2 / (2 G) is
        monotonic in the mode ratio, so no mixed mode needs more stiffness
        than the worse pure mode."""
        p = CohesiveProperties(
            K=1.0e5, sigma_max=40.0, tau_max=95.0, GIc=0.25, GIIc=0.9, eta_BK=2.1
        )
        s = ratio**p.eta_BK
        g_mixed = p.GIc + (p.GIIc - p.GIc) * s
        sigma_sq = p.sigma_max**2 + (p.tau_max**2 - p.sigma_max**2) * s
        k_min = max(p.sigma_max**2 / (2 * p.GIc), p.tau_max**2 / (2 * p.GIIc))
        assert sigma_sq / (2 * g_mixed) <= k_min * (1 + 1e-12)

    def test_library_cards_make_a_valid_law_at_the_default_penalty(self):
        library = MaterialLibrary()
        checked = 0
        for name in library.list_names():
            mat = library.get(name)
            values = (mat.sigma_max, mat.tau_max, mat.GIc, mat.GIIc)
            if any(v is None for v in values):
                continue
            CohesiveProperties(
                K=1.0e5, sigma_max=mat.sigma_max, tau_max=mat.tau_max,
                GIc=mat.GIc, GIIc=mat.GIIc,
            )
            checked += 1
        assert checked >= 1


class TestConfigCohesiveStiffness:
    """The same rule, applied when the config is built, in its own field
    names: a sweep fails at construction and not inside its first solve."""

    def test_the_default_config_passes_with_czm_on(self):
        from wrinklefe.analysis import AnalysisConfig

        config = AnalysisConfig(enable_czm=True)
        mat = config.material
        k_min = max(
            mat.sigma_max**2 / (2 * mat.GIc), mat.tau_max**2 / (2 * mat.GIIc)
        )
        assert config.czm_penalty > 10 * k_min

    def test_a_penalty_below_the_limit_is_refused(self):
        from wrinklefe.analysis import AnalysisConfig

        with pytest.raises(ValueError, match="AnalysisConfig.czm_penalty") as exc:
            AnalysisConfig(enable_czm=True, czm_penalty=1.0e3)
        message = str(exc.value)
        assert "too low for a bilinear cohesive law" in message
        assert "czm_penalty must exceed" in message

    def test_the_overrides_are_what_is_checked(self):
        from wrinklefe.analysis import AnalysisConfig

        # 60**2 / (2 * 0.05) = 36000 from the overrides, whatever the card says
        kwargs = {
            "enable_czm": True, "czm_sigma_max": 60.0, "czm_tau_max": 60.0,
            "czm_GIc": 0.05, "czm_GIIc": 0.5,
        }
        with pytest.raises(ValueError, match="36000"):
            AnalysisConfig(czm_penalty=3.0e4, **kwargs)
        assert AnalysisConfig(czm_penalty=4.0e4, **kwargs).czm_penalty == 4.0e4

    def test_it_is_not_applied_while_czm_is_off(self):
        from wrinklefe.analysis import AnalysisConfig

        assert AnalysisConfig(enable_czm=False, czm_penalty=1.0e3).czm_penalty == 1.0e3

    def test_the_config_and_the_law_agree_on_the_limit(self):
        """What the config accepts, the run can build."""
        from wrinklefe.analysis import AnalysisConfig

        config = AnalysisConfig(enable_czm=True, czm_penalty=2.5e4)
        mat = config.material
        CohesiveProperties(
            K=config.czm_penalty, sigma_max=mat.sigma_max, tau_max=mat.tau_max,
            GIc=mat.GIc, GIIc=mat.GIIc, eta_BK=config.czm_BK_eta,
        )


# ----------------------------------------------------------------------
# WrinklePlacement
# ----------------------------------------------------------------------

class TestWrinklePlacement:
    def test_a_profile_or_a_surface_is_accepted(self, profile):
        assert WrinklePlacement(profile, 3).phase_offset == 0.0
        surface = WrinkleSurface3D(profile)
        assert WrinklePlacement(surface, np.int64(0), np.pi / 2).ply_interface == 0

    @pytest.mark.parametrize("bad", ["gaussian", None, 0.3, {"amplitude": 0.3}])
    def test_something_that_is_not_a_profile_is_a_type_error(self, bad):
        with pytest.raises(TypeError, match="WrinklePlacement.profile"):
            WrinklePlacement(bad, 3)

    @pytest.mark.parametrize("bad", [2.5, 3.0, "3", None, True])
    def test_the_interface_has_to_be_an_integer(self, profile, bad):
        with pytest.raises(TypeError, match="ply_interface must be an int"):
            WrinklePlacement(profile, bad)

    @pytest.mark.parametrize("bad", [-1, -12])
    def test_a_negative_interface_is_refused(self, profile, bad):
        with pytest.raises(ValueError, match="ply_interface must be >= 0"):
            WrinklePlacement(profile, bad)

    @pytest.mark.parametrize("bad", [NAN, INF, -INF])
    def test_a_non_finite_phase_is_refused(self, profile, bad):
        with pytest.raises(ValueError, match="phase_offset must be finite"):
            WrinklePlacement(profile, 3, bad)

    @pytest.mark.parametrize("bad", ["0", None, False])
    def test_a_phase_that_is_not_a_number_is_a_type_error(self, profile, bad):
        with pytest.raises(TypeError, match="phase_offset must be a real number"):
            WrinklePlacement(profile, 3, bad)


# ----------------------------------------------------------------------
# BoundaryCondition
# ----------------------------------------------------------------------

class TestBoundaryCondition:
    def test_the_documented_examples_still_build(self):
        BoundaryCondition(bc_type="fixed", face="x_min", dofs=[0])
        bc = BoundaryCondition(
            bc_type="displacement", face="x_max", dofs=[0], value=-0.5
        )
        assert bc.value == -0.5
        BoundaryCondition(bc_type="force", node_ids=np.array([0, 4, 9]), value=10)
        BoundaryCondition(bc_type="symmetry_y", face="y_min")
        BoundaryCondition(bc_type="fixed", node_ids=[3, 5])

    @pytest.mark.parametrize("dofs", [[7], [-1], [3], [0, 3], [1.0], ["x"], [True]])
    def test_a_dof_outside_ux_uy_uz_is_refused(self, dofs):
        """``3 * node + dof`` does not refuse it: it lands on another
        node's DOF."""
        with pytest.raises(ValueError, match="'dofs' entries must be 0, 1 or 2"):
            BoundaryCondition(bc_type="force", face="x_max", dofs=dofs, value=1.0)

    def test_an_empty_or_repeated_dof_list_is_refused(self):
        with pytest.raises(ValueError, match="at least one"):
            BoundaryCondition(bc_type="fixed", face="x_min", dofs=[])
        with pytest.raises(ValueError, match="repeats a DOF"):
            BoundaryCondition(bc_type="force", face="x_max", dofs=[0, 0], value=1.0)

    @pytest.mark.parametrize("value", [NAN, INF, -INF])
    def test_a_non_finite_value_is_refused(self, value):
        with pytest.raises(ValueError, match="'value' must be finite"):
            BoundaryCondition(
                bc_type="displacement", face="x_max", dofs=[0], value=value
            )

    @pytest.mark.parametrize("value", ["0.5", None, True])
    def test_a_value_that_is_not_a_number_is_a_type_error(self, value):
        with pytest.raises(TypeError, match="'value' must be a real number"):
            BoundaryCondition(
                bc_type="displacement", face="x_max", dofs=[0], value=value
            )

    @pytest.mark.parametrize("face", ["top", "xmax", "X_MAX", ""])
    def test_an_unknown_face_is_refused_when_the_condition_is_built(self, face):
        with pytest.raises(ValueError, match="Unknown face"):
            BoundaryCondition(bc_type="fixed", face=face)

    def test_a_face_and_a_node_list_together_are_refused(self):
        """The face was used and the node list silently dropped."""
        with pytest.raises(ValueError, match="not both"):
            BoundaryCondition(
                bc_type="fixed", face="x_min", node_ids=np.array([1, 2])
            )

    def test_neither_is_still_refused(self):
        with pytest.raises(ValueError, match="must be specified"):
            BoundaryCondition(bc_type="fixed")

    @pytest.mark.parametrize(
        "node_ids, error, match",
        [
            (np.array([], dtype=int), ValueError, "at least one node"),
            (np.array([0, -1]), ValueError, "must be >= 0"),
            (np.array([0.0, 1.0]), TypeError, "array of integers"),
            (np.array([True, False]), TypeError, "array of integers"),
        ],
    )
    def test_a_bad_node_list_is_refused(self, node_ids, error, match):
        with pytest.raises(error, match=match):
            BoundaryCondition(bc_type="fixed", node_ids=node_ids)

    def test_an_unknown_type_is_still_refused(self):
        with pytest.raises(ValueError, match="Unknown bc_type"):
            BoundaryCondition(bc_type="clamped", face="x_min")


# ----------------------------------------------------------------------
# LinearBucklingSolver
# ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def model():
    """A small flat cross-ply mesh and its laminate."""
    from wrinklefe.core.mesh import WrinkleMesh

    mat = MaterialLibrary().get("IM7_8552")
    laminate = Laminate.from_angles([0.0, 90.0, 90.0, 0.0], mat, 0.183)
    mesh = WrinkleMesh(
        laminate=laminate, wrinkle_config=None,
        Lx=10.0, Ly=2.0, nx=6, ny=2, nz_per_ply=1,
    ).generate()
    return mesh, laminate


class TestBucklingSolverSettings:
    """The settings are checked when the solver is built, before the
    reference solve: a zero or NaN strain used to fail inside ARPACK, a
    tensile one returned a load factor in the hundreds, and a fractional
    mode count was truncated."""

    @pytest.mark.parametrize("strain", [0.0, 0.01, NAN, INF, -INF])
    def test_the_reference_strain_has_to_be_compressive(self, model, strain):
        from wrinklefe.solver.buckling import LinearBucklingSolver

        with pytest.raises(ValueError, match="finite negative"):
            LinearBucklingSolver(*model, applied_strain=strain)

    @pytest.mark.parametrize("strain", ["-0.01", None, True])
    def test_a_strain_that_is_not_a_number_is_a_type_error(self, model, strain):
        from wrinklefe.solver.buckling import LinearBucklingSolver

        with pytest.raises(TypeError, match="applied_strain must be a real number"):
            LinearBucklingSolver(*model, applied_strain=strain)

    @pytest.mark.parametrize("n_modes", [0, -1, 2.7, "6", None, True])
    def test_the_mode_count_has_to_be_a_positive_int(self, model, n_modes):
        from wrinklefe.solver.buckling import LinearBucklingSolver

        with pytest.raises(ValueError, match="n_modes must be an int >= 1"):
            LinearBucklingSolver(*model, n_modes=n_modes)

    def test_an_unknown_backend_is_refused_before_the_solve(self, model):
        from wrinklefe.solver.buckling import LinearBucklingSolver

        with pytest.raises(ValueError, match="Unknown solver 'bogus'"):
            LinearBucklingSolver(*model, solver="bogus")

    def test_valid_settings_still_solve(self, model):
        from wrinklefe.solver.buckling import LinearBucklingSolver

        result = LinearBucklingSolver(
            *model, applied_strain=-0.01, n_modes=np.int64(4)
        ).solve()
        assert np.isfinite(result.critical_load_factor)
        assert result.critical_load_factor > 0.0


# ----------------------------------------------------------------------
# ResinPocketSpec
# ----------------------------------------------------------------------

class TestResinPocketSpec:
    def test_a_valid_pocket_builds(self):
        spec = ResinPocketSpec(center_x=0.0, z_center=1.2, half_length=3.0, h_center=0.2)
        assert spec.half_length == 3.0

    @pytest.mark.parametrize("name", ["center_x", "z_center"])
    @pytest.mark.parametrize("value", [NAN, INF])
    def test_a_non_finite_centre_is_refused(self, name, value):
        kwargs = {"center_x": 0.0, "z_center": 1.2, "half_length": 3.0, "h_center": 0.2}
        kwargs[name] = value
        with pytest.raises(ValueError, match=f"ResinPocketSpec.{name} must be finite"):
            ResinPocketSpec(**kwargs)
