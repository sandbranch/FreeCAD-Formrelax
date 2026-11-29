"""VolumeGoal: gas law and constant volume bubbles.

Ground truths (surface tension sigma, a single film, so Laplace
``p = 2 sigma / R`` for a sphere):

* Gas law bubble, ``p(V) = p0 (V0 / V)^gamma - p_a``: the sphere radius
  solves ``p0 (V0 / (4/3 pi R^3))^gamma - p_a = 2 sigma / R``; for
  ``gamma = 1, p_a = 0`` in closed form ``R^2 = 3 p0 V0 / (8 pi sigma)``.
* Constant volume bubble: the only closed constant mean curvature
  embedded surface is the sphere (Alexandrov), so any start (an ellipsoid,
  a cube) must end as the sphere of the same volume, with the multiplier
  equal to ``2 sigma / R``.
* Film on a ring of radius ``a`` holding volume ``V``: a spherical cap,
  ``V = pi h (3 a^2 + h^2) / 6``, ``R = (a^2 + h^2) / (2 h)`` (the cone
  volume from the ring's centre is exactly the volume between film and
  ring plane).
* Bubble on a plane (edge sliding on the plane, so the film meets it at
  90 degrees): a hemisphere, ``V = 2/3 pi R^3``.

Discrete spheres are inscribed polyhedra, so radii and pressures carry an
O(h^2) discretisation error; the tests check the size and the rate.
"""

import os

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.spatial import Delaunay

import formrelax as fr
from formrelax.newton import have_scipy

SIG = 1.0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _jacobian(goal, x, h=1e-6):
    n = len(x)
    J = np.zeros((n, 3, n, 3))
    for j in range(n):
        for c in range(3):
            xp, xm = x.copy(), x.copy()
            xp[j, c] += h
            xm[j, c] -= h
            fp, fm = np.zeros_like(x), np.zeros_like(x)
            goal.accumulate(xp, fp, np.zeros(n))
            goal.accumulate(xm, fm, np.zeros(n))
            J[:, :, j, c] = (fp - fm) / (2 * h)
    return J


def _rowsums(J):
    n = J.shape[0]
    return np.array([sum(np.linalg.norm(J[i, :, j, :], 2) for j in range(n)) for i in range(n)])


def _jittered_sphere(levels=1, seed=0):
    p, f = fr.mesh.icosphere(levels)
    rng = np.random.default_rng(seed)
    return p * np.array([1.3, 1.0, 0.8]) + 0.05 * rng.normal(size=p.shape), f


def disk(n, a=1.0):
    """Concentric rings (6k points on ring k) triangulated; boundary on the circle of radius a."""
    pts = [[0.0, 0.0]]
    for k in range(1, n + 1):
        th = 2 * np.pi * np.arange(6 * k) / (6 * k)
        pts += list(np.column_stack([k / n * a * np.cos(th), k / n * a * np.sin(th)]))
    pts = np.array(pts)
    f = Delaunay(pts).simplices
    a_, b_, c_ = pts[f[:, 0]], pts[f[:, 1]], pts[f[:, 2]]
    cr = (b_ - a_)[:, 0] * (c_ - a_)[:, 1] - (b_ - a_)[:, 1] * (c_ - a_)[:, 0]
    f[cr < 0] = f[cr < 0][:, [0, 2, 1]]  # normals up
    return np.column_stack([pts, np.zeros(len(pts))]), f


def _sphere_fit(x):
    """Least squares sphere centre (not the vertex mean: vertices need not be spread evenly)."""
    A = np.column_stack([2 * x, np.ones(len(x))])
    c = np.linalg.lstsq(A, (x * x).sum(axis=1), rcond=None)[0][:3]
    return c, np.linalg.norm(x - c, axis=1)


# ---------------------------------------------------------------------------
# derivatives and stiffness bounds
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("gamma, ambient", [(1.0, 0.0), (1.4, 0.3)])
def test_gas_force_is_minus_energy_gradient_and_bound_holds(gamma, ambient):
    x, f = _jittered_sphere()
    goal = fr.VolumeGoal(f, "gas", volume=3.0, pressure=2.0, gamma=gamma, ambient=ambient,
                         origin=(0.4, -0.3, 0.2))
    goal.bind(fr.ParticleSystem(x))
    force, s = np.zeros_like(x), np.zeros(len(x))
    goal.accumulate(x, force, s)
    h = 1e-6
    num = np.zeros_like(x)
    for j in range(len(x)):
        for c in range(3):
            xp, xm = x.copy(), x.copy()
            xp[j, c] += h
            xm[j, c] -= h
            num[j, c] = -(goal.energy(xp) - goal.energy(xm)) / (2 * h)
    assert np.abs(force - num).max() < 1e-7 * np.abs(force).max()
    ratio = _rowsums(_jacobian(goal, x)) / s
    assert np.all(ratio <= 1.0)


def test_volume_gradient_and_hessian_bound_on_an_open_mesh():
    # Open mesh, origin away from it: the boundary terms keep the origin.
    rng = np.random.default_rng(3)
    x, f = disk(2)
    x[:, 2] = 0.3 * rng.normal(size=len(x))
    goal = fr.VolumeGoal(f, "constant", volume=0.7, origin=(0.5, 0.2, -1.0))
    goal.bind(fr.ParticleSystem(x))
    c, G = goal.constraint(x)
    h = 1e-6
    num = np.zeros_like(x)
    for j in range(len(x)):
        for k in range(3):
            xp, xm = x.copy(), x.copy()
            xp[j, k] += h
            xm[j, k] -= h
            num[j, k] = (goal.constraint(xp)[0][0] - goal.constraint(xm)[0][0]) / (2 * h)
    assert np.abs(G[0] - num).max() < 1e-9
    # The reaction stiffness |p| H_a bounds the Jacobian of p dV/dx (p fixed).
    p = 1.7

    class Fixed:
        def accumulate(self, xx, force, stiffness):
            force += p * goal.volume_gradient(xx)

    s = np.zeros(len(x))
    goal.constraint_reaction(x, np.array([p * goal._scale]), s)
    assert abs(goal.pressure - p) < 1e-12
    ratio = _rowsums(_jacobian(Fixed(), x)) / s
    assert np.all(ratio <= 1.0 + 1e-9) and ratio.max() > 0.99  # exact row sums


def test_volume_matches_pressure_goal_and_round_trips():
    x, f = _jittered_sphere()
    g = fr.VolumeGoal(f, "gas", pressure=1.5, gamma=1.2, ambient=0.1, origin=(1, 2, 3))
    s = fr.ParticleSystem(x)
    s.add(g)
    g.bind(s)
    assert abs(g.volume(x) - fr.PressureGoal(f).volume(x)) < 1e-12
    back = fr.ParticleSystem.from_dict(s.to_dict()).goals[0]
    assert isinstance(back, fr.VolumeGoal)
    assert (back.mode, back.p0, back.gamma, back.ambient, back.volume_target) == ("gas", 1.5, 1.2, 0.1, g.volume_target)
    with pytest.raises(ValueError):
        fr.VolumeGoal(f, "isochoric")


# ---------------------------------------------------------------------------
# bubbles
# ---------------------------------------------------------------------------

def _gas_bubble(levels, p0=1.0, V0=4 / 3 * np.pi, gamma=1.0, ambient=0.0):
    p, f = fr.mesh.icosphere(levels)
    s = fr.ParticleSystem(p * np.array([1.3, 1.0, 0.8]))  # start as an ellipsoid
    g = fr.VolumeGoal(f, "gas", volume=V0, pressure=p0, gamma=gamma, ambient=ambient)
    s.add(fr.MembraneGoal(f, SIG), g)
    r = fr.relax(s, tol=1e-10, max_iter=50_000)
    assert r.converged
    _, rad = _sphere_fit(r.positions)
    return r, g, rad


def _gas_radius(p0, V0, gamma, ambient):
    return brentq(lambda R: p0 * (V0 / (4 / 3 * np.pi * R**3)) ** gamma - ambient - 2 * SIG / R, 1e-3, 1e3)


def _gas_errors(levels_list, **kw):
    R = _gas_radius(kw.get("p0", 1.0), kw.get("V0", 4 / 3 * np.pi), kw.get("gamma", 1.0), kw.get("ambient", 0.0))
    out = []
    for L in levels_list:
        r, g, rad = _gas_bubble(L, **kw)
        out.append((L, len(rad), abs(rad.mean() / R - 1), (rad.max() - rad.min()) / R,
                    abs(g.pressure * rad.mean() / (2 * SIG) - 1), r.iterations))
    return R, out


def test_gas_law_bubble_is_a_sphere_with_laplace_pressure():
    R, out = _gas_errors([2, 3])
    assert abs(R - np.sqrt(3 * 4 / 3 * np.pi / (8 * np.pi))) < 1e-12  # closed form, gamma 1
    for L, nv, err, spread, lap, its in out:
        print(f"\ngas bubble {nv} vertices: radius error {err:.2e}, spread {spread:.1e}, "
              f"p R / 2 sigma - 1 {lap:.1e}, {its} iterations", end="")
    assert out[0][2] < 1.2e-2 and out[1][2] < 3e-3
    assert 3.5 < out[0][2] / out[1][2] < 4.5  # O(h^2)
    assert out[1][3] < 2e-3 and out[1][4] < 5e-3


def test_adiabatic_bubble_with_ambient_pressure():
    R, out = _gas_errors([3], p0=5.0, V0=2.0, gamma=1.4, ambient=3.0)
    L, nv, err, spread, lap, its = out[0]
    print(f"\nadiabatic bubble with ambient, R = {R:.5f}: radius error {err:.2e}, p R / 2 sigma - 1 {lap:.1e}")
    assert err < 3e-3 and lap < 5e-3


@pytest.mark.slow
def test_gas_law_bubble_refinement():
    _, out = _gas_errors([2, 3, 4])
    errs = [o[2] for o in out]
    print("\ngas bubble radius errors", ", ".join(f"{e:.2e}" for e in errs))
    assert errs[2] < 8e-4 and 3.5 < errs[1] / errs[2] < 4.5


def _constant_bubble(levels, start):
    p, f = fr.mesh.icosphere(levels)
    if start == "cube":
        p = p / np.abs(p).max(axis=1)[:, None]  # radial projection onto the cube [-1, 1]^3
    else:
        p = p * np.array([1.5, 1.0, 0.6])
    s = fr.ParticleSystem(p)
    g = fr.VolumeGoal(f, "constant")
    s.add(fr.MembraneGoal(f, SIG), g)
    r = fr.relax(s, tol=1e-10, max_iter=50_000)
    assert r.converged
    _, rad = _sphere_fit(r.positions)
    R = (3 * g.volume_target / (4 * np.pi)) ** (1 / 3)
    return dict(n=len(p), vol=abs(g.volume(r.positions) / g.volume_target - 1), err=abs(rad.mean() / R - 1),
                spread=(rad.max() - rad.min()) / R, lap=abs(g.pressure * R / (2 * SIG) - 1), its=r.iterations)


@pytest.mark.parametrize("start", ["cube", "ellipsoid"])
def test_constant_volume_bubble_relaxes_to_the_sphere(start):
    res = [_constant_bubble(L, start) for L in (2, 3)]
    for d in res:
        print(f"\n{start} -> sphere, {d['n']} vertices: volume {d['vol']:.0e}, radius error {d['err']:.2e}, "
              f"spread {d['spread']:.1e}, multiplier vs 2 sigma / R {d['lap']:.1e}, {d['its']} iterations", end="")
        assert d["vol"] < 1e-13
    assert res[1]["err"] < 3e-3 and 3.5 < res[0]["err"] / res[1]["err"] < 4.5
    assert res[1]["spread"] < 2e-3 and res[1]["lap"] < 2e-3


@pytest.mark.slow
def test_constant_volume_bubble_refinement():
    errs = [_constant_bubble(L, "cube")["err"] for L in (2, 3, 4)]
    print("\ncube -> sphere radius errors", ", ".join(f"{e:.2e}" for e in errs))
    assert errs[2] < 8e-4 and 3.5 < errs[1] / errs[2] < 4.5


# ---------------------------------------------------------------------------
# films on a ring, and on a plane
# ---------------------------------------------------------------------------

def _cap(n, h, mode="constant", a=1.0, flat=False):
    """Film on a ring holding a cap volume. Constant mode starts from a paraboloid of
    that volume, or (``flat=True``) from the flat disk, which the solver first moves onto
    the volume. Along the raw volume gradient that made a plateau with a vertical wall at
    the rim, from which Newton steps crept (h = 1, n = 12: 46 iterations, 2.6 s; n = 24:
    904 iterations, 10 s); the smoothed start makes a bulge instead (4 and 5 steps, the
    same as from the paraboloid, same results to 2e-12)."""
    x0, f = disk(n, a)
    bnd = fr.mesh.boundary_vertices(f)
    V = np.pi * h * (3 * a * a + h * h) / 6
    if mode == "constant":
        if not flat:
            x0[:, 2] = 2 * V / (np.pi * a**4) * (a * a - x0[:, 0] ** 2 - x0[:, 1] ** 2)
        g = fr.VolumeGoal(f, "constant", volume=V)
    else:  # gas law with p0 V0 = 2 sigma / R * V, so that the cap of height h is the answer
        x0[:, 2] = 0.1 * (a * a - x0[:, 0] ** 2 - x0[:, 1] ** 2)  # V = 0 flat: infinite gas pressure
        R = (a * a + h * h) / (2 * h)
        g = fr.VolumeGoal(f, "gas", volume=1.0, pressure=2 * SIG / R * V)
    s = fr.ParticleSystem(x0)
    s.add(fr.MembraneGoal(f, SIG), g, fr.AnchorGoal(bnd))
    r = fr.relax(s, tol=1e-10, max_iter=50_000)
    assert r.converged
    R = (a * a + h * h) / (2 * h)
    d = np.abs(np.linalg.norm(r.positions - np.array([0, 0, h - R]), axis=1) - R)
    return len(x0), d.max() / R, abs(g.pressure * R / (2 * SIG) - 1), r.iterations


@pytest.mark.parametrize("h", [1.0, 0.5])
def test_film_on_ring_holding_a_volume_is_a_spherical_cap(h):
    res = [_cap(6, h, flat=True), _cap(12, h, flat=True)]
    for nv, dev, lap, its in res:
        print(f"\ncap h = {h}, {nv} vertices: max distance from the sphere / R {dev:.2e}, "
              f"multiplier vs 2 sigma / R {lap:.1e}, {its} iterations", end="")
        if have_scipy() and os.environ.get("FORMRELAX_TEST_METHOD", "auto") != "dr":
            assert its < 10  # from flat: the smooth start (was 46 at n = 12, h = 1)
    assert res[1][1] < (5.5e-3 if h == 1.0 else 2e-3)
    assert 3.5 < res[0][1] / res[1][1] < 4.5
    assert res[1][2] < 4e-3


def test_film_on_ring_with_gas_law():
    p0V0 = 1.0
    h = brentq(lambda h: p0V0 / (np.pi * h * (3 + h * h) / 6) - 2 * SIG / ((1 + h * h) / (2 * h)), 1e-3, 1.0)
    res = [_cap(n, h, mode="gas") for n in (6, 12)]
    print(f"\ngas cap h = {h:.5f}: max distance / R " + ", ".join(f"{r[1]:.2e}" for r in res))
    assert res[1][1] < 1e-3 and 3.5 < res[0][1] / res[1][1] < 4.5


@pytest.mark.slow
def test_cap_refinement():
    devs = [_cap(n, 1.0)[1] for n in (6, 12, 24)]
    print("\nhemisphere cap errors", ", ".join(f"{d:.2e}" for d in devs))
    assert devs[2] < 1.5e-3 and 3.5 < devs[1] / devs[2] < 4.5


def test_bubble_on_a_plane_is_a_hemisphere():
    """Edge sliding on z = 0 (exact projection) together with the exact volume constraint."""
    Rt = 1.2
    res = []
    for n in (6, 12):
        x0, f = disk(n)
        bnd = fr.mesh.boundary_vertices(f)
        g = fr.VolumeGoal(f, "constant", volume=2 / 3 * np.pi * Rt**3)
        s = fr.ParticleSystem(x0)
        s.add(fr.MembraneGoal(f, SIG), g, fr.SlidingAnchorGoal(bnd, "plane", (0, 0, 1)))
        r = fr.relax(s, tol=1e-10, max_iter=50_000)
        assert r.converged
        x = r.positions
        assert np.abs(x[bnd, 2]).max() < 1e-14
        assert abs(g.volume(x) / g.volume_target - 1) < 1e-13
        res.append(np.abs(np.linalg.norm(x, axis=1) - Rt).max() / Rt)
    print(f"\nbubble on a plane: max distance from the hemisphere / R {res[0]:.2e}, {res[1]:.2e}")
    assert res[1] < 4e-3 and 3.5 < res[0] / res[1] < 4.5


def test_free_floating_bubble_on_an_irregular_mesh_needs_the_rigid_modes_removed():
    """A closed MeshPart (Mefisto) box mesh from FreeCAD 1.1.4, max length 0.15.

    The membrane force (normal part of the film force plus a tangent-plane
    net) is not an energy gradient, so on an irregular closed mesh it has a
    net force until equilibrium. With nothing holding the bubble that force
    accelerates it rigidly: kinetic damping hardly ever resets and the
    shape never relaxes. relax(rigid="auto") removes the six rigid modes
    when nothing supports the system.
    """
    import os
    d = np.load(os.path.join(os.path.dirname(__file__), "data", "meshpart_box_0p15.npz"))
    p, f = d["points"], d["faces"]

    def run(rigid, max_iter, method="auto"):
        s = fr.ParticleSystem(p)
        g = fr.VolumeGoal(f, "constant")
        s.add(fr.MembraneGoal(f, SIG), g)
        return fr.relax(s, tol=1e-10, max_iter=max_iter, rigid=rigid, method=method), g

    r0, _ = run(False, 1000, "dr")  # Newton steps on an ungauged free body only fail (1.1 s of them)
    drift = np.linalg.norm(r0.positions.mean(axis=0) - p.mean(axis=0))
    assert not r0.converged and drift > 1.0
    r, g = run("auto", 5000)
    assert r.converged
    _, rad = _sphere_fit(r.positions)
    R = (3 * g.volume_target / (4 * np.pi)) ** (1 / 3)
    err = np.abs(rad / R - 1).max()
    print(f"\nMeshPart box, 356 vertices: rigid modes kept: drifted {drift:.1f} in 1000 iterations, "
          f"residual {r0.residual:.1e}; removed: {r.iterations} iterations, max radius error {err:.2e}, "
          f"multiplier vs 2 sigma / R {abs(g.pressure * R / 2 - 1):.1e}")
    assert err < 1.5e-2 and abs(g.pressure * R / 2 - 1) < 1e-2
