"""Host-free mesh helpers used by the adapters."""

import numpy as np

import formrelax as fr


def test_grid_faces_edges_and_boundary():
    n = 4
    pts, edges = fr.grid(n, n, triangles=True)
    faces = fr.mesh.grid_faces(n, n)
    assert len(faces) == 2 * (n - 1) ** 2
    # Same edge set as grid(triangles=True), and normals point up.
    assert np.array_equal(fr.mesh.edges_from_faces(faces), np.unique(np.sort(edges, axis=1), axis=0))
    assert np.all(fr.PressureGoal(faces).area_vectors(pts)[:, 2] > 0)
    ij = np.arange(n * n).reshape(n, n)
    ring = np.unique(np.concatenate([ij[0], ij[-1], ij[:, 0], ij[:, -1]]))
    assert np.array_equal(fr.mesh.boundary_vertices(faces), ring)
    assert len(fr.mesh.boundary_edges(faces)) == 4 * (n - 1)


def test_closed_mesh_has_no_boundary():
    tet = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    assert fr.mesh.boundary_vertices(tet).size == 0
    assert len(fr.mesh.edges_from_faces(tet)) == 6


def test_merge_duplicate_points_welds_a_triangle_soup():
    pts, _ = fr.grid(3, 3)
    faces = fr.mesh.grid_faces(3, 3)
    soup = pts[faces.ravel()] + 1e-12  # every triangle has its own copies
    welded, wf = fr.mesh.merge_duplicate_points(soup, np.arange(len(soup)).reshape(-1, 3), tol=1e-9)
    assert len(welded) == 9
    assert np.allclose(welded[wf], pts[faces], atol=1e-9)


def test_nearest_vertices():
    pts, _ = fr.grid(3, 3)
    assert list(fr.mesh.nearest_vertices(pts, [[0.01, 0.0, 0.3], [1.0, 1.0, -0.2]])) == [0, 8]
