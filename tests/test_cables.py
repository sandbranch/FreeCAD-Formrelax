"""Free membrane edges held by edge cables.

Ground truth: a plane soap film (surface tension sigma) whose free edge is
a cable of tension T: the film pulls the cable sideways with ``sigma`` per
unit length, so the cable is a circular arc of radius ``R = T / sigma``
between its supports (the 2D Young-Laplace equation for a string). The
discrete version (nodes evenly spaced, each segment subtending angle
``alpha``) balances at ``R = T / (sigma cos(alpha / 2))``, an O(h^2)
offset, which the refinement check sees.

Test case: square film ``|x|, |y| <= 1`` held at its four corners only,
all four sides free with cables. Each side becomes an arc through two
corners, centre on the outside at distance ``sqrt(R^2 - 1)`` from the side.
"""

import numpy as np
import pytest

import formrelax as fr


def _square_film(n, cable):
    pts, _ = fr.grid(n, n, size=(2, 2), origin=(-1, -1, 0))
    f = fr.mesh.grid_faces(n, n)
    corners = [0, n - 1, n * (n - 1), n * n - 1]
    if cable == "constant":
        cab = fr.edge_cables(f, tension=2.0)
    else:  # elastic: EA = 20, rest length 0.9 of the start length
        L0 = 0.9 * 2.0 / (n - 1)
        cab = fr.edge_cables(f, stiffness=20.0 / L0, points=pts, rest_factor=0.9)
    s = fr.ParticleSystem(pts)
    s.add(fr.MembraneGoal(f, 1.0), cab, fr.AnchorGoal(corners))
    r = fr.relax(s, tol=1e-10, max_iter=50_000)
    assert r.converged
    x = r.positions
    bottom = np.arange(n)
    on_bottom = np.all(np.isin(cab.edges, bottom), axis=1)
    T = cab.tension[on_bottom] if cable == "constant" else cab.axial_forces(x)[on_bottom]
    R = T.mean()  # sigma = 1
    centre = np.array([0.0, -1.0 - np.sqrt(R * R - 1.0)])
    P = x[bottom, :2]
    dev = np.abs(np.linalg.norm(P - centre, axis=1) - R).max() / R
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    return dict(dev=dev, spread=(T.max() - T.min()) / R, R=R, z=np.abs(x[:, 2]).max(),
                seg=seg.max() / seg.min(), its=r.iterations)


@pytest.mark.parametrize("cable", ["constant", "elastic"])
def test_free_edge_cable_forms_arcs_of_radius_T_over_sigma(cable):
    res = {n: _square_film(n, cable) for n in (9, 17)}
    for n, d in res.items():
        print(f"\n{cable} cable, {n}x{n}: T = {d['R']:.5f}, max distance from the arc R = T/sigma, / R "
              f"{d['dev']:.2e}, tension spread {d['spread']:.0e}, segment ratio {d['seg']:.6f}, "
              f"{d['its']} iterations", end="")
        assert d["z"] == 0.0  # stays plane
        assert d["spread"] < 1e-8  # mesh control puts no load along the cable
        assert d["seg"] < 1.0 + 1e-6  # evenly spaced edge nodes
    assert res[17]["dev"] < 1e-4
    assert 3.5 < res[9]["dev"] / res[17]["dev"] < 4.5


@pytest.mark.slow
def test_edge_cable_refinement():
    devs = [_square_film(n, "constant")["dev"] for n in (9, 17, 33)]
    print("\nconstant tension arc errors", ", ".join(f"{d:.2e}" for d in devs))
    assert devs[2] < 3e-5 and 3.5 < devs[1] / devs[2] < 4.5


def test_tent_with_free_edges_converges():
    """Four corners at alternating heights, free cabled edges: a saddle tent."""
    n = 13
    pts, _ = fr.grid(n, n, size=(2, 2), origin=(-1, -1, 0))
    f = fr.mesh.grid_faces(n, n)
    corners = np.array([0, n - 1, n * (n - 1), n * n - 1])
    targets = pts[corners].copy()
    targets[:, 2] = [0.6, 0.0, 0.0, 0.6]
    s = fr.ParticleSystem(pts)
    s.add(fr.MembraneGoal(f, 1.0), fr.edge_cables(f, tension=3.0), fr.AnchorGoal(corners, targets))
    r = fr.relax(s, tol=1e-10, max_iter=50_000)
    assert r.converged
    x = r.positions
    c = (n * n) // 2
    # Half turn symmetry about the vertical axis (the grid diagonals break the mirror ones).
    rot = x[::-1] * np.array([-1.0, -1.0, 1.0])
    assert np.abs(rot - x).max() < 1e-8 and np.hypot(*x[c, :2]) < 1e-8
    assert abs(x[c, 2] - 0.3) < 2e-3  # mesh asymmetry only
    print(f"\ntent: {r.iterations} iterations; edge midpoint pulled in by {1 - abs(x[n // 2, 1]):.4f}")


def test_cable_goal_gradient_and_bound():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(5, 3))
    e = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]])
    g = fr.CableGoal(e, rng.uniform(0.5, 2.0, 5))
    n, h = len(x), 1e-6
    force, s = np.zeros_like(x), np.zeros(n)
    g.accumulate(x, force, s)
    J = np.zeros((n, 3, n, 3))
    for j in range(n):
        for c in range(3):
            xp, xm = x.copy(), x.copy()
            xp[j, c] += h
            xm[j, c] -= h
            fp, fm = np.zeros_like(x), np.zeros_like(x)
            g.accumulate(xp, fp, np.zeros(n))
            g.accumulate(xm, fm, np.zeros(n))
            J[:, :, j, c] = (fp - fm) / (2 * h)
            assert abs(force[j, c] + (g.energy(xp) - g.energy(xm)) / (2 * h)) < 1e-7
    rows = np.array([sum(np.linalg.norm(J[i, :, j, :], 2) for j in range(n)) for i in range(n)])
    assert np.all(rows <= 2.0 * s + 1e-9)  # solver's Gershgorin margin, as for LengthGoal


def test_edge_cables_helper():
    n = 4
    pts, _ = fr.grid(n, n)
    f = fr.mesh.grid_faces(n, n)
    c = fr.edge_cables(f, tension=1.5)
    assert isinstance(c, fr.CableGoal) and len(c.edges) == 4 * (n - 1) and np.all(c.tension == 1.5)
    e = fr.edge_cables(f, stiffness=10.0, points=pts, rest_factor=0.8)
    assert isinstance(e, fr.LengthGoal) and e.tension_only
    assert np.allclose(e.rest_lengths, 0.8 / (n - 1))
    bottom = np.arange(n)
    assert len(fr.edge_cables(f, tension=1.0, exclude=bottom).edges) == 3 * (n - 1)
    with pytest.raises(ValueError):
        fr.edge_cables(f)
    with pytest.raises(ValueError):
        fr.edge_cables(f, stiffness=1.0)
    s = fr.ParticleSystem(pts)
    s.add(c)
    assert isinstance(fr.ParticleSystem.from_dict(s.to_dict()).goals[0], fr.CableGoal)
