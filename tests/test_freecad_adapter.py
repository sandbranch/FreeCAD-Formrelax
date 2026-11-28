"""The FreeCAD adapter's array-level part works without FreeCAD.

The FreeCAD-side check is hosts/freecad/run_freecad_tests.sh (headless
FreeCAD, not run by pytest).
"""

import os
import sys

import numpy as np
import pytest

import formrelax as fr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "hosts", "freecad"))
import formrelax_freecad as frc  # noqa: E402


def _grid(n=7):
    pts, _ = fr.grid(n, n)
    return pts, fr.mesh.grid_faces(n, n)


def test_adapter_does_not_import_freecad():
    assert "FreeCAD" not in sys.modules and "Mesh" not in sys.modules


def test_boundary_anchors_and_edges():
    pts, faces = _grid()
    system, info = frc.build_system(pts, faces)
    assert np.array_equal(info["anchor_indices"], fr.mesh.boundary_vertices(faces))
    assert len(info["edges"]) == len(fr.mesh.edges_from_faces(faces))
    x = fr.relax(system, tol=1e-12).positions
    assert np.allclose(x, pts, atol=1e-10)  # a flat net with a flat boundary stays put


def test_anchor_points_lift_corners_into_a_saddle():
    n = 7
    pts, faces = _grid(n)
    targets = [(0, 0, 0.5), (1, 0, 0), (0, 1, 0), (1, 1, 0.5)]
    x, result, info = frc.relax_arrays(pts, faces, anchors=None, anchor_points=targets, tol=1e-11)
    assert result.converged
    assert sorted(info["anchor_indices"]) == [0, n - 1, n * (n - 1), n * n - 1]
    assert np.allclose(x[[0, n * n - 1], 2], 0.5) and np.allclose(x[[n - 1, n * (n - 1)], 2], 0.0)
    # Same thing built by hand.
    start = pts.copy()
    start[[0, n * n - 1], 2] = 0.5
    s = fr.ParticleSystem(start)
    s.add(fr.LengthGoal(fr.mesh.edges_from_faces(faces), 0.0, 1.0), fr.AnchorGoal(info["anchor_indices"],
                                                                                   info["anchor_targets"]))
    assert np.abs(fr.relax(s, tol=1e-11).positions - x).max() < 1e-9


def test_spring_model_and_pressure():
    pts, faces = _grid()
    x, result, _ = frc.relax_arrays(pts, faces, edge_model="spring", rest_factor=0.9, pressure=0.05, tol=1e-10)
    assert result.converged and x[len(pts) // 2, 2] > 0.0


def test_unanchored_force_density_refused():
    pts, faces = _grid()
    with pytest.raises(ValueError):
        frc.relax_arrays(pts, faces, anchors=None)
