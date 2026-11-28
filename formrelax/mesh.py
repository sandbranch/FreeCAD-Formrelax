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


def icosphere(levels: int = 2, radius: float = 1.0, center=(0.0, 0.0, 0.0)):
    """Geodesic sphere: an icosahedron with each triangle split in four ``levels`` times.

    Returns ``(points, faces)``, faces wound outwards. Vertex counts are
    12, 42, 162, 642, 2562, ... (``10 * 4**levels + 2``).
    """
    t = (1.0 + 5.0**0.5) / 2.0
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                  [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    v /= np.linalg.norm(v, axis=1)[:, None]
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
                  [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
                  [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]], dtype=np.intp)
    for _ in range(int(levels)):
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        uniq, inv = np.unique(e, axis=0, return_inverse=True)
        inv = inv.reshape(3, -1)
        mid = v[uniq[:, 0]] + v[uniq[:, 1]]
        mid /= np.linalg.norm(mid, axis=1)[:, None]
        ab, bc, ca = (len(v) + inv[k] for k in range(3))
        v = np.vstack([v, mid])
        a, b, c = f[:, 0], f[:, 1], f[:, 2]
        f = np.vstack([np.column_stack([a, ab, ca]), np.column_stack([b, bc, ab]),
                       np.column_stack([c, ca, bc]), np.column_stack([ab, bc, ca])])
    return radius * v + np.asarray(center, dtype=float), f
