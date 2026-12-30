"""Three-point bending: the fixture, and the elements to read it in."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from wrinklefe.core.laminate import Laminate
from wrinklefe.core.material import MaterialLibrary
from wrinklefe.core.mesh import WrinkleMesh
from wrinklefe.core.morphology import WrinkleConfiguration
from wrinklefe.core.wrinkle import GaussianSinusoidal
from wrinklefe.solver.boundary import BoundaryHandler
from wrinklefe.solver.static import StaticSolver

LENGTH, SPAN, WIDTH, PLY = 24.0, 16.0, 4.0, 0.42


def _mesh(morphology=None, *, nx=48, ny=2, nz_per_ply=1, n_plies=10):
    laminate = Laminate.from_angles(
        [0.0] * n_plies, MaterialLibrary().get("AC318_S6C10"),
        ply_thickness=PLY)
    wrinkle = None
    if morphology is not None:
        # Off centre, so nothing cancels by symmetry.
        wrinkle = WrinkleConfiguration.from_morphology_name(
            morphology,
            GaussianSinusoidal(
                amplitude=0.4, wavelength=8.0, width=4.0, center=10.0),
            interface1=n_plies // 2 - 1, interface2=n_plies // 2)
    return WrinkleMesh(
        laminate=laminate, wrinkle_config=wrinkle, Lx=LENGTH, Ly=WIDTH,
        nx=nx, ny=ny, nz_per_ply=nz_per_ply).generate(), laminate


def _uneven(mesh):
    """The same mesh with element lengths and widths that vary; the lines at
    the supports and at the middle stay."""
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    x += 0.15 * np.sin(2.0 * np.pi * x / 4.0) * (x / LENGTH)
    y -= 0.2 * y * (1.0 - y / WIDTH)
    return mesh


def _force(mesh, bcs):
    return BoundaryHandler(mesh).get_force_dofs(bcs).reshape(-1, 3)


class TestLoadAndSupports:
    @pytest.mark.parametrize("morphology", [None, "uniform"])
    @pytest.mark.parametrize("profile", ["uniform", "hertz"])
    @pytest.mark.parametrize("patch", [0.2, 2.0, 2.7])
    def test_total_and_line_of_action_are_exact(
        self, morphology, profile, patch
    ):
        """On an uneven mesh, on a wavy face, and for a patch that ends
        inside an element or is shorter than one."""
        mesh = _uneven(_mesh(morphology)[0])
        force = _force(mesh, BoundaryHandler.three_point_bend_bcs(
            mesh, SPAN, 1000.0, patch_length=patch, load_profile=profile,
            centre=12.1))
        assert force[:, 2].sum() == pytest.approx(-1000.0, rel=1e-12)
        assert not force[:, :2].any()
        assert (force[:, 2] <= 0.0).all()
        for axis, middle in ((0, 12.1), (1, 0.5 * WIDTH)):
            centroid = -(force[:, 2] * mesh.nodes[:, axis]).sum() / 1000.0
            assert centroid == pytest.approx(middle, rel=1e-12)

    def test_the_shares_follow_the_pressure(self):
        """Against a fine numerical integral of the same pressure."""
        mesh = _uneven(_mesh()[0])
        x = mesh.nodes[: mesh.nx + 1, 0]
        s = np.linspace(-1.0, 1.0, 200_001)
        for profile, pressure in (
            ("uniform", np.ones_like(s)), ("hertz", np.sqrt(1.0 - s**2)),
        ):
            force = _force(mesh, BoundaryHandler.three_point_bend_bcs(
                mesh, SPAN, 1.0, patch_length=2.7, load_profile=profile))
            per_line = np.zeros(mesh.nx + 1)
            np.add.at(per_line, np.arange(mesh.n_nodes) % (mesh.nx + 1),
                      -force[:, 2])
            for i, share in enumerate(per_line):
                hat = np.interp(12.0 + 1.35 * s, x, np.eye(len(x))[i])
                expected = np.trapezoid(hat * pressure, s) / np.trapezoid(
                    pressure, s)
                assert share == pytest.approx(expected, abs=1e-6)

    @pytest.mark.parametrize("half_width", [False, True])
    def test_each_support_carries_half_and_nothing_else_is_held(
        self, half_width
    ):
        """On a wavy, uneven mesh. A constraint that carries load would show
        as a reaction in x or y."""
        mesh, laminate = _mesh("uniform")
        mesh = _uneven(mesh)
        bcs = BoundaryHandler.three_point_bend_bcs(
            mesh, SPAN, 1000.0, patch_length=2.0, half_width=half_width)
        solver = StaticSolver(mesh, laminate)
        field = solver.solve(bcs, keep_stiffness=True)
        handler = BoundaryHandler(mesh)
        rows = field.reaction_forces(
            solver._K, handler.get_constrained_dofs(bcs))
        reaction = np.zeros((mesh.n_nodes, 3))
        reaction[rows[:, 0].astype(int)] = rows[:, 1:]
        left = mesh.nodes[:, 0] < 12.0
        assert reaction[left, 2].sum() == pytest.approx(500.0, rel=1e-6)
        assert reaction[~left, 2].sum() == pytest.approx(500.0, rel=1e-6)
        assert np.abs(reaction[:, 0]).max() < 1e-3
        if not half_width:
            assert np.abs(reaction[:, 1]).max() < 1e-3
        else:
            assert np.abs(field.displacement[
                mesh.nodes_on_face("y_min"), 1]).max() < 1e-9

    def test_the_supports_are_lines_across_the_width_of_the_bottom_face(self):
        mesh, _ = _mesh("uniform")
        left, right = BoundaryHandler.three_point_bend_bcs(
            mesh, SPAN, 1.0, patch_length=1.0)[:2]
        bottom = set(mesh.nodes_on_face("z_min"))
        for support, x in ((left, 4.0), (right, 20.0)):
            assert support.dofs == [2]
            assert set(support.node_ids) <= bottom
            assert len(support.node_ids) == mesh.ny + 1
            np.testing.assert_allclose(mesh.nodes[support.node_ids, 0], x)


class TestInputs:
    @pytest.fixture(scope="class")
    @classmethod
    def mesh(cls):
        return _mesh()[0]

    @pytest.mark.parametrize(("change", "message"), [
        (dict(span=25.0), "outside the mesh"),
        (dict(centre=6.0), "outside the mesh"),
        (dict(span=0.0), "span"),
        (dict(span=float("nan")), "span"),
        (dict(patch_length=0.0), "patch_length"),
        (dict(patch_length=16.0), "shorter than the span"),
        (dict(centre=float("inf")), "centre"),
        (dict(total_force=float("nan")), "total_force"),
        (dict(load_profile="point"), "load_profile"),
    ])
    def test_a_fixture_that_does_not_fit_is_refused(
        self, mesh, change, message
    ):
        given = {"span": SPAN, "total_force": 1.0, "patch_length": 2.0, **change}
        with pytest.raises(ValueError, match=message):
            BoundaryHandler.three_point_bend_bcs(mesh, **given)

    def test_a_support_between_mesh_lines_is_refused(self, mesh):
        with pytest.raises(ValueError, match="no line of nodes"):
            BoundaryHandler.three_point_bend_bcs(
                mesh, 15.5, 1.0, patch_length=2.0)

    def test_a_support_near_a_mesh_line_moves_to_it_with_a_message(
        self, mesh, caplog
    ):
        with caplog.at_level(logging.WARNING, logger="wrinklefe"):
            bcs = BoundaryHandler.three_point_bend_bcs(
                mesh, 15.9, 1.0, patch_length=2.0)
        assert "Support moved" in caplog.text
        np.testing.assert_allclose(mesh.nodes[bcs[0].node_ids, 0], 4.0)


class TestGauge:
    @pytest.mark.parametrize("morphology", [None, "graded", "uniform"])
    def test_it_is_in_the_shear_spans_and_clear_of_the_contacts(
        self, morphology
    ):
        mesh, _ = _mesh(morphology, nx=96, nz_per_ply=2)
        gauge = mesh.bending_gauge_elements(SPAN, 2.0, clearance=1.0)
        corners = mesh.nodes[mesh.elements[gauge]].reshape(-1, 3)
        x, z = corners[:, 0], corners[:, 2]
        assert ((x >= 4.0) & (x <= 11.0) | (x >= 13.0) & (x <= 20.0)).all()
        assert (x < 12.0).any()
        assert (x > 12.0).any()
        per_layer = 97 * 3
        bottom = mesh.nodes[:97], mesh.nodes[-per_layer:][:97]
        z_bottom, z_top = (
            np.interp(x, line[:, 0], line[:, 2]) for line in bottom)
        slack = 1e-9
        for contact in (4.0, 20.0):
            assert np.hypot(x - contact, z - z_bottom).min() >= 1.0 - slack
        beside = np.maximum(np.abs(x - 12.0) - 1.0, 0.0)
        assert np.hypot(beside, z_top - z).min() >= 1.0 - slack

    def test_the_band_keeps_the_middle_layers(self):
        mesh, _ = _mesh("graded", nx=96, nz_per_ply=2)
        layer = np.arange(mesh.n_elements) // (mesh.nx * mesh.ny)
        whole = mesh.bending_gauge_elements(SPAN, 2.0, clearance=0.5)
        half = mesh.bending_gauge_elements(
            SPAN, 2.0, clearance=0.5, band=0.5)
        np.testing.assert_array_equal(
            half, whole & (layer >= 5) & (layer < 15))
        thin = mesh.bending_gauge_elements(
            SPAN, 2.0, clearance=0.5, band=0.01)
        assert set(layer[thin]) == {9, 10}

    def test_the_default_clearance_is_a_quarter_of_the_thickness(self):
        mesh, _ = _mesh(nx=96)
        np.testing.assert_array_equal(
            mesh.bending_gauge_elements(SPAN, 2.0),
            mesh.bending_gauge_elements(SPAN, 2.0, clearance=0.25 * 4.2))

    @pytest.mark.parametrize(("change", "message"), [
        (dict(clearance=8.0), "no element"),
        (dict(clearance=-1.0), "clearance"),
        (dict(band=0.0), "band"),
        (dict(band=1.5), "band"),
        (dict(span=30.0), "outside the mesh"),
    ])
    def test_bad_input_or_an_empty_gauge_is_refused(self, change, message):
        mesh, _ = _mesh()
        given = {"span": SPAN, "patch_length": 2.0, **change}
        with pytest.raises(ValueError, match=message):
            mesh.bending_gauge_elements(**given)

    def test_the_peak_there_does_not_grow_with_the_mesh(self):
        """In a flat beam. Over the whole model it more than doubles."""
        inside, anywhere = [], []
        for nx, nz_per_ply in ((48, 1), (96, 2)):
            mesh, laminate = _mesh(nx=nx, ny=1, nz_per_ply=nz_per_ply)
            field = StaticSolver(mesh, laminate).solve(
                BoundaryHandler.three_point_bend_bcs(
                    mesh, SPAN, 1000.0, patch_length=2.7,
                    load_profile="hertz"))
            shear = np.abs(field.stress_local[..., 4])
            gauge = mesh.bending_gauge_elements(SPAN, 2.7, band=0.5)
            inside.append(shear[gauge].max())
            anywhere.append(shear.max())
        assert inside[1] == pytest.approx(inside[0], rel=0.03)
        assert anywhere[1] > 1.5 * anywhere[0]


def test_the_shear_force_in_a_section_is_half_the_load():
    """Equilibrium, on a wrinkled mesh: the shear stress integrated over an
    upright section of the shear span."""
    mesh, laminate = _mesh("graded", nx=96, nz_per_ply=2, ny=1)
    field = StaticSolver(mesh, laminate).solve(
        BoundaryHandler.three_point_bend_bcs(
            mesh, SPAN, 1000.0, patch_length=2.7))
    column = np.arange(mesh.n_elements) % mesh.nx
    for x in (6.0, 8.0, 16.0, 18.0):
        elements = np.flatnonzero(column == int(x / LENGTH * mesh.nx))
        z = mesh.nodes[mesh.elements[elements], 2]
        height = z[:, 4:].mean(axis=1) - z[:, :4].mean(axis=1)
        force = WIDTH * (
            field.stress_global[elements][..., 4].mean(axis=1) * height).sum()
        assert abs(force) == pytest.approx(500.0, rel=0.03)
