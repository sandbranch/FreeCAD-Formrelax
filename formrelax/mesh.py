"""Host-free helpers for triangle meshes given as (points, faces) arrays.

Host adapters (FreeCAD, Blender) read a mesh into plain arrays and use
these to build a :class:`~formrelax.core.ParticleSystem`; nothing here
knows about any CAD type.
"""

from __future__ import annotations

import numpy as np


def _all_edges(faces):
    f = np.asarray(faces, dtype=np.intp).reshape(-1, 3)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    return np.sort(e, axis=1)


def edges_from_faces(faces) -> np.ndarray:
    """Unique undirected edges of a triangle mesh, shape (E, 2), each row sorted."""
    e = _all_edges(faces)
    return np.unique(e, axis=0) if len(e) else e.reshape(0, 2)


def boundary_edges(faces) -> np.ndarray:
    """Edges used by exactly one triangle."""
    e = _all_edges(faces)
    if not len(e):
        return e.reshape(0, 2)
    uniq, counts = np.unique(e, axis=0, return_counts=True)
    return uniq[counts == 1]


def boundary_vertices(faces) -> np.ndarray:
    """Sorted indices of vertices on the mesh boundary (empty for a closed mesh)."""
    return np.unique(boundary_edges(faces))


def nearest_vertices(points, queries) -> np.ndarray:
    """Index of the nearest point in ``points`` for each query point."""
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    q = np.asarray(queries, dtype=float).reshape(-1, 3)
    d2 = ((q[:, None, :] - p[None, :, :]) ** 2).sum(axis=2)
    return d2.argmin(axis=1)


def merge_duplicate_points(points, faces, tol: float = 1e-9):
    """Weld points closer than ``tol`` (grid hashing), remapping faces.

    Returns ``(points, faces)``. Faces that become degenerate are dropped.
    Useful for triangle soups (tessellations, STL).
    """
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    f = np.asarray(faces, dtype=np.intp).reshape(-1, 3)
    keys = np.round(p / tol).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    order = np.argsort(first)  # keep the original order of first appearance
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    new_p = p[first[order]]
    new_f = rank[inverse][f]
    ok = (new_f[:, 0] != new_f[:, 1]) & (new_f[:, 1] != new_f[:, 2]) & (new_f[:, 2] != new_f[:, 0])
    return new_p, new_f[ok]


def grid_faces(nx: int, ny: int) -> np.ndarray:
    """Triangles of the regular grid made by :func:`formrelax.core.grid`.

    Each quad is split along the same diagonal as ``grid(triangles=True)``
    uses, wound counter clockwise seen from +z (normals point up).
    """
    idx = np.arange(nx * ny).reshape(ny, nx)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    return np.vstack([np.column_stack([a, b, d]), np.column_stack([a, d, c])])
