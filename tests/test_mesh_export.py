"""``WrinkleMesh.to_vtk`` / ``to_abaqus_inp`` write the mesh they were given.

The two methods were an untested copy of
:func:`wrinklefe.io.export.export_vtk` and
:func:`wrinklefe.io.export.export_abaqus_inp` whose header and comment
text had drifted from the originals.  They now call those functions.  These
tests check that the outputs are identical, and they parse the files back
so a wrong node, connectivity or set fails here rather than in ParaView or
Abaqus.
"""

from __future__ import annotations

import numpy as np
import pytest

from wrinklefe.core.laminate import Laminate
from wrinklefe.core.material import MaterialLibrary
from wrinklefe.core.mesh import MeshData, WrinkleMesh
from wrinklefe.core.morphology import WrinkleConfiguration
from wrinklefe.core.wrinkle import GaussianSinusoidal
from wrinklefe.io.export import export_abaqus_inp, export_vtk

ANGLES = [0, 45, -45, 90, 90, -45, 45, 0]
FACES = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")


@pytest.fixture(scope="module")
def mesher() -> WrinkleMesh:
    lx = 24.0
    profile = GaussianSinusoidal(
        amplitude=0.3, wavelength=12.0, width=6.0, center=lx / 2.0
    )
    wc = WrinkleConfiguration.from_morphology_name(
        "stack", profile, interface1=3, interface2=4, decay_floor=0.0
    )
    lam = Laminate.from_angles(ANGLES, MaterialLibrary().get("IM7_8552"), 0.183)
    return WrinkleMesh(lam, wc, Lx=lx, Ly=4.0, nx=12, ny=2, nz_per_ply=1)


@pytest.fixture(scope="module")
def mesh(mesher) -> MeshData:
    m = mesher.generate()
    # A wrinkle, so the fibre angles are not all zero.
    assert np.max(np.abs(m.fiber_angles)) > 0.05
    return m


def _vtk_blocks(text: str) -> dict[str, list[str]]:
    """Split a legacy-VTK file into its keyword blocks of data lines."""
    keywords = ("POINTS", "CELLS", "CELL_TYPES", "POINT_DATA", "CELL_DATA",
                "SCALARS", "VECTORS")
    blocks: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines()[4:]:  # skip the 4-line header
        if not line.strip() or line.startswith("LOOKUP_TABLE"):
            continue
        word = line.split()[0]
        if word in keywords:
            current = line if word == "SCALARS" else word
            blocks.setdefault(current, [])
            continue
        blocks[current].append(line)
    return blocks


class TestVtk:
    def test_same_file_as_io_export(self, mesher, mesh, tmp_path):
        mesher.to_vtk(mesh, str(tmp_path / "a.vtk"))
        export_vtk(mesh, None, tmp_path / "b.vtk")
        assert (tmp_path / "a.vtk").read_text() == (tmp_path / "b.vtk").read_text()

    def test_parses_back_to_the_mesh(self, mesher, mesh, tmp_path):
        path = tmp_path / "mesh.vtk"
        mesher.to_vtk(mesh, str(path))
        blocks = _vtk_blocks(path.read_text())

        points = np.loadtxt(blocks["POINTS"])
        np.testing.assert_allclose(points, mesh.nodes, rtol=1e-8, atol=1e-12)

        cells = np.array([list(map(int, ln.split())) for ln in blocks["CELLS"]])
        assert np.all(cells[:, 0] == 8)
        np.testing.assert_array_equal(cells[:, 1:], mesh.elements)
        assert set(blocks["CELL_TYPES"]) == {"12"}  # VTK_HEXAHEDRON
        assert len(blocks["CELL_TYPES"]) == mesh.n_elements

        angle = np.loadtxt(blocks["SCALARS fiber_angle double 1"])
        np.testing.assert_allclose(angle, mesh.fiber_angles, rtol=1e-8, atol=1e-14)
        ply = np.array(blocks["SCALARS ply_id int 1"], dtype=int)
        np.testing.assert_array_equal(ply, mesh.ply_ids)
        ply_angle = np.loadtxt(blocks["SCALARS ply_angle double 1"])
        np.testing.assert_allclose(ply_angle, mesh.ply_angles, atol=1e-4)

    def test_creates_the_parent_directory(self, mesher, mesh, tmp_path):
        path = tmp_path / "out" / "nested" / "mesh.vtk"
        mesher.to_vtk(mesh, str(path))
        assert path.exists()


def _inp_sections(text: str) -> list[tuple[str, list[str]]]:
    """Split an Abaqus ``.inp`` into (keyword line, data lines), no comments."""
    sections: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        if line.startswith("**"):
            continue
        if line.startswith("*"):
            sections.append((line, []))
        elif sections:
            sections[-1][1].append(line)
    return sections


def _ints(lines: list[str]) -> np.ndarray:
    return np.array([int(v) for ln in lines for v in ln.split(",")])


class TestAbaqus:
    def test_same_file_as_io_export(self, mesher, mesh, tmp_path):
        mesher.to_abaqus_inp(mesh, str(tmp_path / "a.inp"))
        export_abaqus_inp(mesh, mesher.laminate, tmp_path / "b.inp")
        assert (tmp_path / "a.inp").read_text() == (tmp_path / "b.inp").read_text()

    def test_parses_back_to_the_mesh(self, mesher, mesh, tmp_path):
        path = tmp_path / "mesh.inp"
        mesher.to_abaqus_inp(mesh, str(path))
        sections = _inp_sections(path.read_text())

        nodes = [s for s in sections if s[0] == "*NODE"]
        assert len(nodes) == 1
        rows = np.array([[float(v) for v in ln.split(",")] for ln in nodes[0][1]])
        np.testing.assert_array_equal(rows[:, 0], np.arange(1, mesh.n_nodes + 1))
        np.testing.assert_allclose(rows[:, 1:], mesh.nodes, rtol=1e-6, atol=1e-9)

        # Every element appears once, in the set of its own ply, with
        # 1-based ids and connectivity in the C3D8 node order.
        seen = np.zeros(mesh.n_elements, dtype=int)
        for keyword, lines in sections:
            if not keyword.startswith("*ELEMENT"):
                continue
            assert "TYPE=C3D8" in keyword
            ply = int(keyword.split("ELSET=PLY_")[1])
            rows_e = np.array([[int(v) for v in ln.split(",")] for ln in lines])
            eids = rows_e[:, 0] - 1
            seen[eids] += 1
            np.testing.assert_array_equal(mesh.ply_ids[eids], ply)
            np.testing.assert_array_equal(rows_e[:, 1:], mesh.elements[eids] + 1)
        np.testing.assert_array_equal(seen, 1)

        nsets = {k.split("NSET=")[1]: _ints(v) for k, v in sections
                 if k.startswith("*NSET")}
        assert sorted(nsets) == sorted(f.upper() for f in FACES)
        for face in FACES:
            np.testing.assert_array_equal(
                nsets[face.upper()], mesh.nodes_on_face(face) + 1
            )

    def test_creates_the_parent_directory(self, mesher, mesh, tmp_path):
        path = tmp_path / "out" / "mesh.inp"
        mesher.to_abaqus_inp(mesh, str(path))
        assert path.exists()
