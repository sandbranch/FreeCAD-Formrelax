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


def test_auto_model_picks_membrane_only_when_the_boundary_is_held():
    pts, faces = _grid()
    _, info = frc.build_system(pts, faces)
    assert info["model"] == "membrane"
    _, info = frc.build_system(pts, faces, anchors=None, anchor_points=[(0, 0, 0.5), (1, 1, 0.5)])
    assert info["model"] == "force_density"
    n = 7
    side = np.flatnonzero(np.isclose(pts[:, 1], 0.0))
    rest = np.setdiff1d(fr.mesh.boundary_vertices(faces), side)
    _, info = frc.build_system(pts, faces, anchors=rest,
                               extra_goals=[fr.SlidingAnchorGoal(side, "plane", (0.0, 0.0, 1.0))])
    assert info["model"] == "membrane" and len(side) == n
    _, info = frc.build_system(pts, faces, edge_model="spring")
    assert info["model"] == "spring"


def test_membrane_pillow_does_not_depend_on_the_diagonals():
    """Same grid, two triangulations (one diagonal everywhere / alternating):
    the edge net's pillow is about half as high and changes with the pattern,
    the membrane's matches the Poisson value either way."""
    n, p = 21, 0.2
    pts, _ = fr.grid(n, n)
    faces = fr.mesh.grid_faces(n, n)
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    alt = ((np.arange(n - 1)[:, None] + np.arange(n - 1)[None, :]) % 2 == 1).ravel()
    a, b, c, d = a.ravel(), b.ravel(), c.ravel(), d.ravel()
    faces2 = np.vstack([np.where(alt[:, None], np.column_stack([a, b, c]), np.column_stack([a, b, d])),
                        np.where(alt[:, None], np.column_stack([b, d, c]), np.column_stack([a, d, c]))])
    centre = (n * n) // 2
    h = {}
    for model in ("membrane", "force_density"):
        for name, f in (("one", faces), ("alt", faces2)):
            x, r, info = frc.relax_arrays(pts, f, model=model, pressure=p, tol=1e-12)
            assert r.converged and info["model"] == model
            h[model, name] = x[centre, 2]
    series = 0.0737 * p  # 0.0737 p a^2 / T, small deflection
    print(f"\npillow centre: membrane {h['membrane', 'one']:.5f} / {h['membrane', 'alt']:.5f}, "
          f"force density {h['force_density', 'one']:.5f} / {h['force_density', 'alt']:.5f}, series {series:.5f}")
    assert abs(h["membrane", "one"] - h["membrane", "alt"]) < 2e-3 * series
    assert abs(h["membrane", "one"] - series) < 5e-3 * series
    # The edge net with diagonals is about twice as taut (half the height), by an amount that
    # depends on the diagonal pattern.
    assert abs(h["force_density", "one"] - h["force_density", "alt"]) > 0.02 * series
    assert h["force_density", "one"] < 0.6 * series


def test_closed_mesh_with_volume_becomes_a_bubble():
    p, f = fr.mesh.icosphere(2)
    box = p / np.abs(p).max(axis=1)[:, None]
    inward = f[:, [0, 2, 1]]  # wound inwards: the adapter flips it
    x, r, info = frc.relax_arrays(box, inward, anchors="boundary", volume_mode="constant", tol=1e-10)
    assert r.converged and info["model"] == "membrane" and info["flipped"]
    g = info["volume_goal"]
    R = (3 * g.volume_target / (4 * np.pi)) ** (1 / 3)
    rad = np.linalg.norm(x - x.mean(axis=0), axis=1)
    assert 7.0 < g.volume_target < 8.0 and np.abs(rad / R - 1).max() < 1.5e-2
    assert abs(g.pressure * R / 2 - 1) < 1e-2
    x2, r2, info2 = frc.relax_arrays(p, f, volume_mode="gas", gas_pressure=1.0, volume=4 / 3 * np.pi, tol=1e-10)
    assert r2.converged and not info2["flipped"]
    R2 = np.sqrt(3 * 4 / 3 * np.pi / (8 * np.pi))
    assert abs(np.linalg.norm(x2, axis=1).mean() / R2 - 1) < 1.2e-2
    with pytest.raises(ValueError):
        frc.build_system(p, f, volume_mode="gas")  # gas_pressure missing


def test_open_mesh_with_corner_anchors_and_edge_cables():
    n = 9
    pts, _ = fr.grid(n, n, size=(2, 2), origin=(-1, -1, 0))
    faces = fr.mesh.grid_faces(n, n)
    corners = [0, n - 1, n * (n - 1), n * n - 1]
    _, info = frc.build_system(pts, faces, anchors=corners)
    assert info["model"] == "force_density"  # no cables: a film could not hold a free edge
    x, r, info = frc.relax_arrays(pts, faces, anchors=corners, cable_tension=2.0, tol=1e-10)
    assert r.converged and info["model"] == "membrane"
    centre = np.array([0.0, -1.0 - np.sqrt(3.0)])  # R = T / sigma = 2 through (+-1, -1)
    dev = np.abs(np.linalg.norm(x[:n, :2] - centre, axis=1) - 2.0).max()
    assert dev < 1e-3
    x2, r2, info2 = frc.relax_arrays(pts, faces, anchors=corners, cable_stiffness=50.0, cable_rest_factor=0.9,
                                     tol=1e-10)
    assert r2.converged and info2["cables"].tension_only
    with pytest.raises(ValueError):
        frc.build_system(pts, faces, cable_tension=1.0, cable_stiffness=1.0)


def _unstable_balloon(p=1.05):
    """A spring icosahedron under pressure p (limit 1.088), started just outside its unstable state.

    Returns the start points, faces, rest factor and the stable and unstable edge lengths.
    """
    v, f = fr.mesh.icosphere(0)
    e = fr.mesh.edges_from_faces(f)
    L0 = np.linalg.norm(v[e[:, 1]] - v[e[:, 0]], axis=1).mean()
    c = p * 1.25 * (3.0 + 5.0**0.5)
    disc = np.sqrt(30.0**2 - 4 * c * 30.0 * L0)
    a_s, a_u = (30.0 - disc) / (2 * c), (30.0 + disc) / (2 * c)
    scale = 1.02 * a_u / L0
    return v * scale, f, 1.0 / scale, a_s, a_u


def test_result_info_reports_stability():
    """relax_arrays puts Result.stable / stability_eig / escapes into info, with a message and warnings."""
    pts, faces, rest, a_s, a_u = _unstable_balloon()
    kw = dict(model="spring", rest_factor=rest, pressure=1.05, anchors=None, tol=1e-10, method="auto")
    edge = lambda x: np.linalg.norm(x[info["edges"][:, 1]] - x[info["edges"][:, 0]], axis=1).mean()  # noqa: E731
    # Default: Newton lands on the unstable branch, the check leaves it.
    x, r, info = frc.relax_arrays(pts, faces, **kw)
    assert info["stable"] is True and info["escapes"] == 1 and info["stability_eig"] < 0
    assert abs(edge(x) - a_s) < 1e-8
    assert "stable (rightmost eigenvalue" in info["message"]
    assert len(info["warnings"]) == 1 and "1 unstable equilibrium" in info["warnings"][0]
    # No escapes allowed: the unstable state is reported as such.
    x, r, info = frc.relax_arrays(pts, faces, max_escapes=0, **kw)
    assert info["stable"] is False and info["escapes"] == 0 and info["stability_eig"] > 1e-3
    assert abs(edge(x) - a_u) < 1e-8
    assert "UNSTABLE (eigenvalue +4.47e-02)" in info["message"]
    assert len(info["warnings"]) == 1 and info["warnings"][0].startswith("the equilibrium found is unstable:")
    # A plain stable problem: no warning. Unchecked (stability off): said so.
    pts, faces = _grid()
    x, r, info = frc.relax_arrays(pts, faces, pressure=0.1, tol=1e-10, method="auto")
    assert info["warnings"] == [] and "stable (rightmost" in info["message"]
    x, r, info = frc.relax_arrays(pts, faces, pressure=0.1, tol=1e-10, stability=False)
    assert info["stable"] is None and info["warnings"] == [] and "stability not checked" in info["message"]
