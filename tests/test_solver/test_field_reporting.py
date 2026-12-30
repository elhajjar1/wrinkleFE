"""Independent checks on the ``FieldResults`` reporting surface.

``equivalent_resultants`` and ``interlaminar_stresses`` are both public,
both documented as the bridge to CLT and the delamination driver
respectively — and both had **zero tests**.  A mutation audit confirmed
what that costs: swapping the Voigt slots that feed ``tau_13``/``tau_23``,
and dropping the lever arm from the moment integrand (turning a moment
resultant into a force resultant), each left all 2167 tests green.

Both were also wrong, and the tests below are written against independent
facts rather than against the implementations:

* a membrane load state applied to a flat laminate must come back out of
  the through-thickness integral — equilibrium, not a property of how the
  integral is coded;
* the reported interlaminar peak must equal the actual peak in the
  adjoining elements, which is a statement about the field, not the
  reduction.
"""

from __future__ import annotations

import numpy as np
import pytest

from wrinklefe.core.laminate import Laminate, LoadState
from wrinklefe.core.material import MaterialLibrary
from wrinklefe.core.mesh import WrinkleMesh
from wrinklefe.core.morphology import WrinkleConfiguration
from wrinklefe.core.wrinkle import GaussianSinusoidal
from wrinklefe.solver.boundary import BoundaryHandler
from wrinklefe.solver.static import StaticSolver

PLY_T = 0.183
QI = [0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]
CROSS = [0.0, 90.0, 90.0, 0.0]


def _material():
    return MaterialLibrary().get("IM7_8552")


def _flat(angles, nz_per_ply):
    lam = Laminate.from_angles(angles, _material(), ply_thickness=PLY_T)
    mesh = WrinkleMesh(
        laminate=lam, wrinkle_config=None,
        Lx=20.0, Ly=10.0, nx=10, ny=4, nz_per_ply=nz_per_ply,
    ).generate()
    return mesh, lam


def _solve_load_state(mesh, lam, load):
    return StaticSolver(mesh, lam).solve(
        BoundaryHandler.load_state_to_bcs(load, mesh), solver="direct",
    )


# --------------------------------------------------------------------------- #
# equivalent_resultants
# --------------------------------------------------------------------------- #


class TestEquivalentResultants:
    """What goes in as a resultant must come back out of the integral.

    The previous implementation ran a trapezoid over element *centroids*,
    so it integrated over ``h - t`` instead of ``h`` and dropped the outer
    half-element at each surface — and it smoothed across the stress jump
    at every ply boundary.  For ``[0, 90, 90, 0]`` the exact sum
    ``s1+s2+s3+s4`` became ``s1/2+s2+s3+s4/2``, losing half of each stiff
    surface ply.  Measured recovery of an applied ``Nx = -100``:

    ======  ===========  ==========
    nz      old          new
    ======  ===========  ==========
    1       -52.5        -99.97
    2       -76.2        -99.97
    4       -92.4        -100.1
    ======  ===========  ==========

    The point of parametrising over ``nz_per_ply`` is that the old form
    converged only as ``O(1/nz)``; a mesh-independent result is the
    signature of a correct quadrature.
    """

    TOL = 0.03   # 3 % — FE/CLT discretisation, not integration error

    @pytest.mark.parametrize("nz", [1, 2, 4])
    @pytest.mark.parametrize("angles", [CROSS, QI], ids=["cross", "qi"])
    def test_membrane_resultant_is_recovered_at_any_mesh_density(
        self, nz, angles
    ):
        mesh, lam = _flat(angles, nz)
        load = LoadState(Nx=-100.0)
        res = _solve_load_state(mesh, lam, load)
        N, _M = res.equivalent_resultants()
        assert N[0] == pytest.approx(load.Nx, rel=self.TOL)

    def test_biaxial_state_recovers_both_components(self):
        mesh, lam = _flat(CROSS, 2)
        load = LoadState(Nx=-100.0, Ny=-40.0)
        res = _solve_load_state(mesh, lam, load)
        N, _M = res.equivalent_resultants()
        assert N[0] == pytest.approx(load.Nx, rel=self.TOL)
        assert N[1] == pytest.approx(load.Ny, rel=self.TOL)

    def test_symmetric_laminate_under_membrane_load_has_no_moment(self):
        """The lever-arm guard.

        Dropping ``z`` from the moment integrand turns ``M`` into a second
        copy of ``N`` — dimensionally wrong and silently plausible.  A
        symmetric laminate under pure membrane load has zero moment, so a
        moment that has quietly become a force is glaring.
        """
        mesh, lam = _flat(CROSS, 2)
        load = LoadState(Nx=-100.0)
        res = _solve_load_state(mesh, lam, load)
        N, M = res.equivalent_resultants()
        h = len(CROSS) * PLY_T
        # |M| must be far below the |N|*h/2 it would reach if the lever arm
        # were missing or mis-scaled.
        assert abs(M[0]) < 0.02 * abs(N[0]) * h

    def test_scales_linearly_with_the_applied_load(self):
        mesh, lam = _flat(CROSS, 2)
        one = _solve_load_state(mesh, lam, LoadState(Nx=-100.0))
        two = _solve_load_state(mesh, lam, LoadState(Nx=-200.0))
        assert two.equivalent_resultants()[0][0] == pytest.approx(
            2.0 * one.equivalent_resultants()[0][0], rel=1e-6
        )


# --------------------------------------------------------------------------- #
# interlaminar_stresses
# --------------------------------------------------------------------------- #


class TestInterlaminarStresses:
    """The reported value must be the peak that is actually in the field.

    The previous implementation averaged over *all* Gauss points of *all*
    elements in the two adjoining plies — a domain average of a field
    whose mean is ~0 by equilibrium.  It reported exactly 0.0000 MPa on a
    flat laminate whose free-edge peak is ~25 MPa, and under-reported by
    26x on a wrinkled one.
    """

    @staticmethod
    def _case(wrinkled):
        lam = Laminate.from_angles(QI, _material(), ply_thickness=PLY_T)
        wc = None
        if wrinkled:
            wc = WrinkleConfiguration.from_morphology_name(
                "graded",
                GaussianSinusoidal(
                    amplitude=0.366, wavelength=10.0, width=8.0, center=24.0,
                ),
                interface1=3, interface2=4,
            )
        mesh = WrinkleMesh(
            laminate=lam, wrinkle_config=wc,
            Lx=48.0, Ly=6.0, nx=48, ny=3, nz_per_ply=1,
        ).generate()
        res = StaticSolver(mesh, lam).solve(
            BoundaryHandler.compression_bcs(mesh, applied_strain=-0.01),
            solver="direct",
        )
        return mesh, res

    @staticmethod
    def _field_values(mesh, res, interface, component):
        """Every value of one component in the two adjoining ply layers."""
        below = mesh.elements_in_ply(interface)
        above = mesh.elements_in_ply(interface + 1)
        return np.concatenate([
            res.stress_global[below][:, :, component].ravel(),
            res.stress_global[above][:, :, component].ravel(),
        ])

    # The next tests compare with ``stress_global``, so they ask for the
    # global components; the ply-surface ones have their own class below.

    @pytest.mark.parametrize("wrinkled", [False, True],
                             ids=["flat", "wrinkled"])
    def test_reported_value_is_peak_scale_and_real(self, wrinkled):
        """Two independent facts, neither restating the reduction.

        The reported number must (a) actually occur in the field — not be
        an artefact of averaging — and (b) be of peak magnitude, not of
        plane-average magnitude.  The old implementation failed (b) by
        26x on the wrinkled case and by infinity on the flat one, where
        it returned exactly zero.
        """
        mesh, res = self._case(wrinkled)
        s33, _t13, _t23 = res.interlaminar_stresses(frame="global")
        k = 3
        field = self._field_values(mesh, res, k, 2)
        peak = np.abs(field).max()
        assert peak > 1.0, "case must develop a real interlaminar stress"

        # (a) it is a value the field actually takes
        assert np.isclose(np.abs(field - s33[k]).min(), 0.0, atol=1e-9)
        # (b) peak-scale, not plane-average-scale
        assert abs(s33[k]) > 0.5 * peak
        assert abs(s33[k]) > 10.0 * abs(field.mean())

    def test_flat_laminate_is_not_reported_as_zero(self):
        """The specific symptom of averaging a self-equilibrating field."""
        _mesh, res = self._case(wrinkled=False)
        s33, _t13, _t23 = res.interlaminar_stresses()
        assert np.abs(s33).max() > 1.0

    def test_shear_components_read_their_own_voigt_slots(self):
        """Swapping the ``tau_13``/``tau_23`` slots was undetectable.

        Rather than recompute the reduction, this asserts that each
        reported value is drawn from *its own* component's field.  Under a
        swap the reported ``tau_13`` would be a ``tau_23`` value, which
        generically does not occur in the ``tau_13`` field at all.
        """
        mesh, res = self._case(wrinkled=True)
        _s33, t13, t23 = res.interlaminar_stresses(frame="global")
        k = 3
        f13 = self._field_values(mesh, res, k, 4)   # Voigt slot 4 = tau_13
        f23 = self._field_values(mesh, res, k, 3)   # Voigt slot 3 = tau_23
        assert abs(t13[k] - t23[k]) > 1e-6, "components must be distinct here"
        assert np.abs(f13 - t13[k]).min() < 1e-9
        assert np.abs(f23 - t23[k]).min() < 1e-9
        # ...and each is peak-scale within its own component.
        assert abs(t13[k]) > 0.5 * np.abs(f13).max()
        assert abs(t23[k]) > 0.5 * np.abs(f23).max()

    def test_shapes_are_per_interface(self):
        _mesh, res = self._case(wrinkled=True)
        n_interfaces = len(QI) - 1
        for arr in res.interlaminar_stresses():
            assert arr.shape == (n_interfaces,)
            assert np.all(np.isfinite(arr))


class TestInterlaminarFrame:
    """Issue #596: on a sloping interface the global components are not the
    stresses between the plies."""

    @pytest.fixture(scope="class")
    @classmethod
    def ud_wave(cls):
        """The case of the issue: a unidirectional whole-thickness wave."""
        from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis

        return WrinkleAnalysis(AnalysisConfig(
            angles=[0.0] * 8, morphology="uniform", amplitude=0.3,
            nx=48, ny=2)).run().field_results

    def test_the_default_is_the_ply_normal_stress(self, ud_wave):
        """In a unidirectional part the ply axes are the fibre axes, so the
        solver's own ``stress_local`` is an independent answer."""
        k_layer = np.arange(ud_wave.mesh.n_elements) // (48 * 2)
        reported = ud_wave.interlaminar_stresses()
        for values, component in zip(reported, (2, 4, 3), strict=True):
            for k in range(7):
                at_interface = np.concatenate([
                    ud_wave.stress_local[k_layer == k][:, 1::2, component].ravel(),
                    ud_wave.stress_local[k_layer == k + 1][:, 0::2, component].ravel(),
                ])
                peak = at_interface[np.argmax(np.abs(at_interface))]
                assert values[k] == pytest.approx(peak, rel=1e-9, abs=1e-6)

    def test_the_shear_was_three_times_too_low(self, ud_wave):
        ply = np.abs(ud_wave.interlaminar_stresses()[1])
        fixed = np.abs(ud_wave.interlaminar_stresses(frame="global")[1])
        assert ply[2] == pytest.approx(225.0, rel=0.02)
        assert fixed[2] == pytest.approx(63.0, rel=0.02)

    def test_a_multidirectional_ply_agrees_with_its_fibre_frame(self):
        """Turning ``stress_local`` back by the ply angle gives the stress on
        the ply surface; the interface report must have the same numbers."""
        from wrinklefe.core.transforms import stress_transformation_3d

        _mesh, res = TestInterlaminarStresses._case(wrinkled=True)
        components = res._interface_components()
        for angle in (0.0, 45.0, -45.0, 90.0):
            ply = res.mesh.ply_angles == angle
            back = stress_transformation_3d(-np.radians(angle), axis="z")
            surface = res.stress_local[ply] @ back.T
            np.testing.assert_allclose(
                components[ply], surface[..., 2:5], atol=1e-6)

    def test_tension_along_the_plies_puts_nothing_on_the_interface(
        self, ud_wave
    ):
        """The slope is taken from the element edges here, not from the
        mesh's fibre angles."""
        from dataclasses import replace

        mesh = ud_wave.mesh
        corners = mesh.nodes[mesh.elements]
        edge = (corners[:, [1, 2, 5, 6]] - corners[:, [0, 3, 4, 7]]).mean(axis=1)
        tangent = edge / np.linalg.norm(edge, axis=1)[:, None]
        stress = np.zeros_like(ud_wave.stress_global)
        for slot, (i, j) in enumerate(
            [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
        ):
            stress[..., slot] = 100.0 * (tangent[:, i] * tangent[:, j])[:, None]
        res = replace(ud_wave, stress_global=stress)
        # Up to the turn of the slope inside one element.
        assert max(np.abs(v).max() for v in res.interlaminar_stresses()) < 2.0
        assert np.abs(res.interlaminar_stresses(frame="global")[1]).max() > 10.0

    def test_a_flat_laminate_gives_the_same_in_both_frames(self):
        _mesh, res = TestInterlaminarStresses._case(wrinkled=False)
        for ply, fixed in zip(
            res.interlaminar_stresses(),
            res.interlaminar_stresses(frame="global"), strict=True,
        ):
            np.testing.assert_array_equal(ply, fixed)

    def test_an_unknown_frame_is_refused(self, ud_wave):
        with pytest.raises(ValueError, match="'ply' or 'global'"):
            ud_wave.interlaminar_stresses(frame="fibre")


# --------------------------------------------------------------------------- #
# Wrinkled and cured parts
# --------------------------------------------------------------------------- #


class TestWrinkledAndCured:
    """Both helpers used the box around each element, which in a wrinkled
    mesh is taller than the element: the energy came out 52 % and the
    section force 68 % too high in this case. The energy also counted the
    free thermal strain of a cured part."""

    @pytest.fixture(scope="class", params=[0.0, -150.0], ids=["dry", "cured"])
    @classmethod
    def run(cls, request):
        from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis

        return WrinkleAnalysis(AnalysisConfig(
            angles=QI, amplitude=0.4, morphology="uniform", nx=24, ny=2,
            delta_T=request.param)).run()

    @staticmethod
    def _volumes(mesh):
        """Element volumes from five tetrahedra each."""
        corners = mesh.nodes[mesh.elements]
        tets = [(0, 1, 3, 4), (1, 2, 3, 6), (1, 3, 4, 6), (1, 4, 5, 6),
                (3, 4, 6, 7)]
        return sum(
            np.abs(np.linalg.det(corners[:, t[1:]] - corners[:, t[:1]])) / 6.0
            for t in tets)

    def test_the_section_force_is_the_stress_over_the_section(self, run):
        mesh, field = run.mesh, run.field_results
        x = mesh.nodes[mesh.elements][:, :, 0].mean(axis=1)
        length = mesh.domain_size[0]
        slab = np.isclose(x, x[np.argmin(np.abs(x - length / 2.0))])
        stress = field.stress_global[slab][:, :, 0].mean(axis=1)
        expected = (stress * self._volumes(mesh)[slab]).sum() / (
            length / 24 * mesh.domain_size[1])
        force, _moment = field.equivalent_resultants()
        assert force[0] == pytest.approx(expected, rel=2e-3)

    def test_the_energy_is_the_elastic_energy(self, run):
        mesh, field = run.mesh, run.field_results
        compliance = run.laminate.plies[0].material.compliance_matrix
        density = 0.5 * np.einsum(
            "egi,ij,egj->eg", field.stress_local, compliance,
            field.stress_local).mean(axis=1)
        assert field.strain_energy() == pytest.approx(
            float((density * self._volumes(mesh)).sum()), rel=1e-3)

    def test_the_reactions_leave_out_the_thermal_load(self):
        """A coupon that cools freely pushes on nothing."""
        from wrinklefe.solver.boundary import BoundaryHandler
        from wrinklefe.solver.static import StaticSolver

        mesh, laminate = _flat(QI, 1)
        solver = StaticSolver(mesh, laminate, delta_T=-100.0)
        anchors = BoundaryHandler._rigid_body_bcs(mesh)
        field = solver.solve(anchors, keep_stiffness=True)
        fixed = BoundaryHandler(mesh).get_constrained_dofs(anchors)
        thermal = solver.assembler.assemble_thermal_force()
        free = field.reaction_forces(solver._K, fixed, applied_force=thermal)
        assert np.abs(free[:, 1:]).max() < 1e-4 * np.abs(thermal).max()
