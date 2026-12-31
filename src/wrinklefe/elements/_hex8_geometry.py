"""Hex8 geometry that needs nothing but NumPy.

The natural node coordinates and the Jacobian determinant of the 8-node
hexahedron live here, apart from :mod:`wrinklefe.elements.hex8`, because
both the element and the mesh need them:

- :mod:`wrinklefe.elements.hex8` builds element matrices from them, and
  imports :mod:`wrinklefe.core` for materials and transforms;
- :mod:`wrinklefe.core.mesh` uses the Jacobian to reject inverted
  elements, and is imported by ``wrinklefe.core`` itself.

With the helpers in ``hex8`` the two modules imported each other, and
``import wrinklefe.elements.hex8`` failed whenever it was the first
wrinklefe import.  This module imports no other part of the package, so
either side can load it first.
"""

from __future__ import annotations

import numpy as np

# Natural coordinates of the 8 hex nodes in (xi, eta, zeta)
_NODE_COORDS = np.array([
    [-1.0, -1.0, -1.0],  # node 0
    [+1.0, -1.0, -1.0],  # node 1
    [+1.0, +1.0, -1.0],  # node 2
    [-1.0, +1.0, -1.0],  # node 3
    [-1.0, -1.0, +1.0],  # node 4
    [+1.0, -1.0, +1.0],  # node 5
    [+1.0, +1.0, +1.0],  # node 6
    [-1.0, +1.0, +1.0],  # node 7
], dtype=float)


# Shape-function derivatives at the element centroid (xi=eta=zeta=0).
# For trilinear shape functions, every (1 + xi_i * 0) factor reduces to 1,
# so dN_j/d(xi_i) at the centroid simplifies to 0.125 * xi_i_j, where
# xi_i_j is the i-th natural coordinate of node j.  Pre-computed here as a
# (3, 8) array so the centroid Jacobian can be evaluated with a single
# matmul ``_DN_CENTROID @ coords`` — used by :func:`_detJ_at_centroid` and
# by :func:`_detJ_at_centroid_batch`.
_DN_CENTROID = 0.125 * _NODE_COORDS.T  # (3, 8)


def _detJ_at_centroid(coords: np.ndarray) -> float:
    """Determinant of the hex8 Jacobian evaluated at the element centroid.

    The centroid is ``(xi, eta, zeta) = (0, 0, 0)`` in natural coordinates.
    A non-positive value indicates an inverted or degenerate element. A
    positive one does not rule it out: ``MeshData.validate()`` checks the
    Gauss points (:func:`_detJ_at_gauss_points_batch`).

    Parameters
    ----------
    coords : np.ndarray
        Shape ``(8, 3)`` — physical (x, y, z) coordinates of the 8 nodes
        in the standard VTK / Abaqus ordering.

    Returns
    -------
    float
        Determinant of the 3x3 Jacobian ``dx/d(xi)`` at the centroid.
    """
    coords = np.asarray(coords, dtype=float)
    if coords.shape != (8, 3):
        raise ValueError(
            f"coords must have shape (8, 3), got {coords.shape}."
        )
    J = _DN_CENTROID @ coords  # (3, 3)
    return float(np.linalg.det(J))


def _detJ_at_centroid_batch(elem_coords: np.ndarray) -> np.ndarray:
    """Vectorised centroid det(J) for an array of hex8 elements.

    Parameters
    ----------
    elem_coords : np.ndarray
        Shape ``(n_elem, 8, 3)`` — node coordinates for each element in
        the standard VTK / Abaqus ordering.

    Returns
    -------
    np.ndarray
        Shape ``(n_elem,)`` array of Jacobian determinants at each
        element's centroid.
    """
    elem_coords = np.asarray(elem_coords, dtype=float)
    if elem_coords.ndim != 3 or elem_coords.shape[1:] != (8, 3):
        raise ValueError(
            "elem_coords must have shape (n_elem, 8, 3), got "
            f"{elem_coords.shape}."
        )
    # J has shape (n_elem, 3, 3); broadcast _DN_CENTROID across n_elem.
    J = np.einsum("ij,njk->nik", _DN_CENTROID, elem_coords)
    return np.asarray(np.linalg.det(J))


#: Coordinate of the 2-point Gauss rule, ``1 / sqrt(3)``.
_GP = 3.0 ** -0.5


def _shape_derivatives(point: np.ndarray) -> np.ndarray:
    """``(3, 8)`` derivatives of the trilinear shape functions at *point*."""
    factors = 1.0 + _NODE_COORDS * point  # (8, 3)
    derivatives: np.ndarray = 0.125 * np.array([
        _NODE_COORDS[:, 0] * factors[:, 1] * factors[:, 2],
        _NODE_COORDS[:, 1] * factors[:, 0] * factors[:, 2],
        _NODE_COORDS[:, 2] * factors[:, 0] * factors[:, 1],
    ])
    return derivatives


# (8, 3, 8): the derivatives at the 2x2x2 Gauss points, which lie towards
# the nodes and are numbered like them.
_DN_GAUSS = np.array([_shape_derivatives(_GP * node) for node in _NODE_COORDS])


def _detJ_at_gauss_points_batch(elem_coords: np.ndarray) -> np.ndarray:
    """``(n_elem, 8)`` det(J) at the 2x2x2 Gauss points of hex8 elements.

    *elem_coords* is as for :func:`_detJ_at_centroid_batch`.
    """
    J = np.einsum("gij,njk->ngik", _DN_GAUSS, elem_coords)
    return np.asarray(np.linalg.det(J))
