"""Triangle based membranes: MembraneGoal (surface tension) and CSTMembraneGoal.

Ground truths:

* Scherk's surface ``z = ln(cos y / cos x)`` is minimal; with its values
  held on the boundary of the square ``|x|, |y| <= 1`` the soap film must
  converge to it (unique solution of the minimal surface Dirichlet problem
  on a convex domain).
* Catenoid between two coaxial rings of radius R at ``z = +-H``:
  ``r = c cosh(z / c)`` with ``R = c cosh(H / c)``, the larger root (the
  smaller one is the unstable catenoid). No catenoid exists for
  ``H / R`` above about 0.6627; the film then pinches off.
* Square membrane with surface tension T under small pressure p: the
  Poisson series ``w = 16 p a^2 / (pi^4 T) sum_{m,n odd} sin sin / (m n (m^2 + n^2))``.
* CST, uniaxial stress of a St. Venant-Kirchhoff strip: nominal traction
  ``E t lam (lam^2 - 1) / 2`` and lateral stretch ``sqrt(1 - nu (lam^2 - 1))``,
  exact for any triangulation (homogeneous strain).
* CST, Hencky's inflated clamped disc (Foeppl-von Karman membrane): the
  centre deflection ``w0 = b0 a (p a / E t)^(1/3)``; ``b0`` is computed here
  by shooting on the axisymmetric membrane equations (0.6534 for nu = 0.3).

Irregular meshes are random: jittered grids with random diagonals, and
Delaunay triangulations of random points (scipy, test only). Accuracy is
measured as distance to the exact surface (vertices may slide along the
surface while relaxing; see MembraneGoal's docstring).
"""

import json

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.spatial import Delaunay

import formrelax as fr


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _jacobian_check(goal, x):
    """(max |force + grad energy|, per-particle Jacobian row sum / reported stiffness)."""
    n, h = len(x), 1e-6
    J, num = np.zeros((n, 3, n, 3)), np.zeros_like(x)
    for j in range(n):
        for c in range(3):
            xp, xm = x.copy(), x.copy()
            xp[j, c] += h
            xm[j, c] -= h
            fp, fm = np.zeros_like(x), np.zeros_like(x)
            goal.accumulate(xp, fp, np.zeros(n))
            goal.accumulate(xm, fm, np.zeros(n))
            J[:, :, j, c] = (fp - fm) / (2 * h)
            num[j, c] = -(goal.energy(xp) - goal.energy(xm)) / (2 * h)
    force, s = np.zeros_like(x), np.zeros(n)
    goal.accumulate(x, force, s)
    rows = np.array([sum(np.linalg.norm(J[i, :, j, :], 2) for j in range(n)) for i in range(n)])
    return np.abs(force - num).max(), rows / s


def _fan():
    rng = np.random.default_rng(1)
    th = np.linspace(0, 2 * np.pi, 7)[:-1]
    x = np.vstack([[0, 0, 0.3], np.column_stack([np.cos(th), np.sin(th), 0.2 * rng.normal(size=6)])])
    x += 0.1 * rng.normal(size=x.shape)
    f = np.array([[0, 1 + i, 1 + (i + 1) % 6] for i in range(6)])
    return x, f, rng


def _orient_up(P, f):
    a, b, c = P[f[:, 0]], P[f[:, 1]], P[f[:, 2]]
    cr = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    f = f.copy()
    f[cr < 0] = f[cr < 0][:, [0, 2, 1]]
    return f


def _quads_to_tris(idx_a, idx_b, idx_c, idx_d, flip):
    """Split quads (a b / c d, a-b along u, a-c along v) along a random diagonal."""
    f1 = np.where(flip[:, None], np.column_stack([idx_a, idx_b, idx_c]), np.column_stack([idx_a, idx_b, idx_d]))
    f2 = np.where(flip[:, None], np.column_stack([idx_b, idx_d, idx_c]), np.column_stack([idx_a, idx_d, idx_c]))
    return np.vstack([f1, f2])


def _square(n, a=1.0, origin=(0.0, 0.0), jitter=0.0, seed=0):
    """n x n grid on a square of side a; jitter > 0 moves interior nodes and randomises diagonals."""
    pts, _ = fr.grid(n, n, size=(a, a), origin=(origin[0], origin[1], 0.0))
    faces = fr.mesh.grid_faces(n, n)
    bnd = fr.mesh.boundary_vertices(faces)
    if jitter:
        rng = np.random.default_rng(seed)
        inner = np.setdiff1d(np.arange(n * n), bnd)
        pts[inner, :2] += jitter * a / (n - 1) * rng.uniform(-1, 1, (len(inner), 2))
        idx = np.arange(n * n).reshape(n, n)
        faces = _quads_to_tris(idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(),
                               idx[1:, 1:].ravel(), rng.random((n - 1) ** 2) < 0.5)
    return pts, faces, bnd


def _delaunay_square(n, seed=0):
    """Unit square: n regular points per side, (n-2)^2 uniformly random interior points."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)[:-1]
    z, o = np.zeros_like(t), np.ones_like(t)
    b = np.vstack([np.column_stack([t, z]), np.column_stack([o, t]), np.column_stack([1 - t, o]),
                   np.column_stack([z, 1 - t])])
    P = np.vstack([b, rng.uniform(0.5 / n, 1 - 0.5 / n, ((n - 2) ** 2, 2))])
    f = _orient_up(P, Delaunay(P).simplices)
    return np.column_stack([P, np.zeros(len(P))]), f


def _min_quality(x, f):
    """Smallest triangle quality 4 sqrt(3) A / sum(l^2) (1 = equilateral)."""
    a, b, c = x[f[:, 0]], x[f[:, 1]], x[f[:, 2]]
    L2 = ((b - c) ** 2).sum(1) + ((c - a) ** 2).sum(1) + ((a - b) ** 2).sum(1)
    A = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return float((4 * np.sqrt(3) * A / L2).min())


# ---------------------------------------------------------------------------
# derivatives and stiffness bounds
# ---------------------------------------------------------------------------

def test_membrane_force_is_minus_area_gradient_and_bound_holds():
    x, f, rng = _fan()
    goal = fr.MembraneGoal(f, rng.uniform(0.5, 2.0, 6), tangential=None)
    goal.bind(fr.ParticleSystem(x))
    grad_err, ratio = _jacobian_check(goal, x)
    assert grad_err < 1e-8
    assert np.all(ratio <= 1.0)  # a true bound (the solver only needs <= 2)


def test_projected_membrane_bound_holds():
    x, f, rng = _fan()
    goal = fr.MembraneGoal(f, rng.uniform(0.5, 2.0, 6))  # default: normal part + tangential net
    goal.bind(fr.ParticleSystem(x))
    _, ratio = _jacobian_check(goal, x)
    assert np.all(ratio <= 1.0)
    # The normal component equals the normal component of the area gradient.
    force, plain = np.zeros_like(x), np.zeros_like(x)
    goal.accumulate(x, force, np.zeros(len(x)))
    ref = fr.MembraneGoal(f, goal.tension, tangential=None)
    ref.accumulate(x, plain, np.zeros(len(x)))
    N = np.zeros_like(x)
    m = np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]])
    for k in range(3):
        np.add.at(N, f[:, k], m)
    N /= np.linalg.norm(N, axis=1)[:, None]
    assert np.abs(np.einsum("ij,ij->i", force - plain, N)).max() < 1e-12


def test_cst_force_is_minus_energy_gradient_and_bound_holds():
    x, f, rng = _fan()
    ref = x.copy()
    ref[:, 2] *= 0.3
    goal = fr.CSTMembraneGoal(f, young=rng.uniform(1, 3, 6), poisson=0.3, thickness=0.1, prestress=0.05,
                              reference=ref)
    goal.bind(fr.ParticleSystem(x))
    grad_err, ratio = _jacobian_check(goal, x)
    assert grad_err < 1e-9
    assert np.all(ratio <= 1.0)
    # Rigid motion of the reference: no force.
    Q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    force = np.zeros_like(x)
    g0 = fr.CSTMembraneGoal(f, 2.0, 0.3, 0.1, reference=ref)
    g0.bind(fr.ParticleSystem(ref))
    g0.accumulate(ref @ Q.T + 0.7, force, np.zeros(len(x)))
    assert np.abs(force).max() < 1e-13


def test_membrane_goals_round_trip():
    x, f, _ = _fan()
    s = fr.ParticleSystem(x)
    s.add(fr.MembraneGoal(f, 2.0, tangential=0.5), fr.CSTMembraneGoal(f, 3.0, 0.25, 0.1, 0.01, reference=x))
    r = fr.ParticleSystem.from_dict(json.loads(json.dumps(s.to_dict())))
    m, c = r.goals
    assert isinstance(m, fr.MembraneGoal) and m.tangential == 0.5 and np.all(m.tension == 2.0)
    assert isinstance(c, fr.CSTMembraneGoal) and np.allclose(c.reference, x) and np.all(c.poisson == 0.25)


# ---------------------------------------------------------------------------
# minimal surfaces
# ---------------------------------------------------------------------------

def _scherk_error(n, jitter=0.0, model="membrane", a=1.0):
    pts, faces, bnd = _square(n, 2 * a, (-a, -a), jitter=jitter)
    z = lambda X, Y: np.log(np.cos(Y) / np.cos(X))  # noqa: E731
    pts[bnd, 2] = z(pts[bnd, 0], pts[bnd, 1])
    s = fr.ParticleSystem(pts)
    if model == "membrane":
        s.add(fr.MembraneGoal(faces, 1.0))
    else:
        s.add(fr.LengthGoal(fr.mesh.edges_from_faces(faces), 0.0, 1.0))
    s.add(fr.AnchorGoal(bnd))
    r = fr.relax(s, tol=1e-10, max_iter=20000)
    assert r.converged
    X = r.positions
    slope2 = np.tan(X[:, 0]) ** 2 + np.tan(X[:, 1]) ** 2
    return float((np.abs(X[:, 2] - z(X[:, 0], X[:, 1])) / np.sqrt(1 + slope2)).max()), r


def test_soap_film_converges_to_scherk_surface():
    errs = [_scherk_error(n)[0] for n in (9, 17, 33)]
    jit = [_scherk_error(n, jitter=0.3)[0] for n in (17, 33)]
    fd = _scherk_error(17, model="force_density")[0]
    print(f"\nScherk, normal distance to exact surface: regular grid {errs[0]:.2e}, {errs[1]:.2e}, "
          f"{errs[2]:.2e} (ratios {errs[0] / errs[1]:.2f}, {errs[1] / errs[2]:.2f}); random mesh "
          f"{jit[0]:.2e}, {jit[1]:.2e} (ratio {jit[0] / jit[1]:.2f}); force density net 17x17 {fd:.2e}")
    assert errs[2] < 7e-5 and 3.5 < errs[1] / errs[2] < 4.3  # O(h^2)
    assert jit[1] < 8e-4 and jit[0] / jit[1] > 3.0
    assert fd > 50 * errs[1]  # an edge net is not a minimal surface


def _cylinder(nt, nz, R, H, jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    T, Z = np.meshgrid(2 * np.pi * np.arange(nt) / nt, np.linspace(-H, H, nz))
    if jitter:
        T[1:-1] += jitter * (2 * np.pi / nt) * rng.uniform(-1, 1, T[1:-1].shape)
        Z[1:-1] += jitter * (2 * H / (nz - 1)) * rng.uniform(-1, 1, Z[1:-1].shape)
    pts = np.column_stack([R * np.cos(T).ravel(), R * np.sin(T).ravel(), Z.ravel()])
    idx = np.arange(nt * nz).reshape(nz, nt)
    nxt = np.roll(idx, -1, axis=1)
    flip = rng.random(nt * (nz - 1)) < 0.5 if jitter else np.zeros(nt * (nz - 1), bool)
    faces = _quads_to_tris(idx[:-1].ravel(), nxt[:-1].ravel(), idx[1:].ravel(), nxt[1:].ravel(), flip)
    return pts, faces, np.concatenate([idx[0], idx[-1]])


def _catenoid_c(R, H):
    """Larger root of R = c cosh(H / c) (the stable catenoid)."""
    g = lambda c: c * np.cosh(H / c) - R  # noqa: E731
    cs = np.linspace(H / 5, R, 4000)
    return brentq(g, cs[np.argmin(g(cs))], R, xtol=1e-15)


def _catenoid(k, H, jitter=0.0, max_iter=20000):
    pts, faces, rings = _cylinder(16 * k, 8 * k + 1, 1.0, H, jitter)
    s = fr.ParticleSystem(pts).add(fr.MembraneGoal(faces, 1.0), fr.AnchorGoal(rings))
    r = fr.relax(s, tol=1e-10, max_iter=max_iter)
    return r, np.hypot(r.positions[:, 0], r.positions[:, 1])


def test_soap_film_between_rings_is_a_catenoid():
    H = 0.5
    c = _catenoid_c(1.0, H)
    reg, irr = [], []
    for k in (1, 2):  # k = 4 in the slow refinement test below
        r, rad = _catenoid(k, H)
        assert r.converged
        reg.append(np.abs(rad - c * np.cosh(r.positions[:, 2] / c)).max())
    for k in (1, 2):
        r, rad = _catenoid(k, H, jitter=0.3)
        assert r.converged
        irr.append(np.abs(rad - c * np.cosh(r.positions[:, 2] / c)).max())
    print(f"\ncatenoid H/R = {H}, c = {c:.6f}: radial error regular {reg[0]:.2e}, {reg[1]:.2e} "
          f"(ratio {reg[0] / reg[1]:.2f}); random mesh {irr[0]:.2e}, {irr[1]:.2e} (ratio {irr[0] / irr[1]:.2f})")
    assert reg[1] < 2.5e-3 and 3.6 < reg[0] / reg[1] < 4.5
    assert irr[1] < 1e-2 and irr[0] / irr[1] > 2.8


@pytest.mark.slow
def test_catenoid_refinement():
    H = 0.5
    c = _catenoid_c(1.0, H)
    reg = []
    for k in (1, 2, 4):
        r, rad = _catenoid(k, H)
        assert r.converged
        reg.append(np.abs(rad - c * np.cosh(r.positions[:, 2] / c)).max())
    print(f"\ncatenoid refinement: {reg[0]:.2e}, {reg[1]:.2e}, {reg[2]:.2e} "
          f"(ratios {reg[0] / reg[1]:.2f}, {reg[1] / reg[2]:.2f})")
    assert reg[2] < 6e-4 and 3.6 < reg[0] / reg[1] < 4.5 and 3.6 < reg[1] / reg[2] < 4.5


def test_catenoid_near_critical_separation_takes_the_stable_branch():
    H = 0.62  # critical H/R is 0.6627; both catenoids exist here
    c = _catenoid_c(1.0, H)
    r, rad = _catenoid(2, H)
    assert r.converged
    err = np.abs(rad - c * np.cosh(r.positions[:, 2] / c)).max()
    print(f"\ncatenoid H/R = {H}: neck {rad.min():.4f} vs stable c = {c:.4f}, radial error {err:.1e}")
    assert err < 8e-3


def test_film_beyond_critical_separation_pinches_off():
    H = 0.70
    with pytest.raises(ValueError):
        _catenoid_c(1.0, H)  # no catenoid exists
    r, rad = _catenoid(2, H, max_iter=300)  # pinched (neck 1e-4) by then
    print(f"\nrings at H/R = {H}: converged {r.converged}, neck radius after {r.iterations} iterations {rad.min():.3f}")
    assert not r.converged and rad.min() < 0.2


# ---------------------------------------------------------------------------
# pressure: independent of the triangulation
# ---------------------------------------------------------------------------

def _poisson_series(x, y, p, a=1.0, T=1.0, terms=81):
    m = np.arange(1, terms, 2)
    sx = np.sin(np.pi * np.outer(x, m) / a) / m  # (N, M)
    sy = np.sin(np.pi * np.outer(y, m) / a) / m
    K = 1.0 / (m[:, None] ** 2 + m[None, :] ** 2)
    return 16 * p * a * a / (np.pi**4 * T) * np.einsum("im,mn,in->i", sx, K, sy)


def _pressurised(pts, faces, p, model="membrane"):
    bnd = fr.mesh.boundary_vertices(faces)
    s = fr.ParticleSystem(pts)
    if model == "membrane":
        s.add(fr.MembraneGoal(faces, 1.0))
    else:
        s.add(fr.LengthGoal(fr.mesh.edges_from_faces(faces), 0.0, 1.0))
    s.add(fr.PressureGoal(faces, p), fr.AnchorGoal(bnd))
    r = fr.relax(s, tol=1e-14, max_iter=50000)
    assert r.converged
    X = r.positions
    w = _poisson_series(X[:, 0], X[:, 1], p)
    return float(np.abs(X[:, 2] - w).max() / w.max()), X


def test_pressurised_membrane_matches_poisson_on_any_triangulation():
    p = 0.01
    grid = [_pressurised(*_square(n)[:2], p)[0] for n in (11, 21)]
    dl, quality = [], []
    for n in (11, 21, 41):
        pts, faces = _delaunay_square(n)
        e, X = _pressurised(pts, faces, p)
        dl.append(e)
        quality.append((_min_quality(pts, faces), _min_quality(X, faces)))
    fd = _pressurised(*_delaunay_square(21), p, model="force_density")[0]
    print(f"\npressurised square vs Poisson series (max error / max w): grid {grid[0]:.2e}, {grid[1]:.2e} "
          f"(ratio {grid[0] / grid[1]:.2f}); random Delaunay {dl[0]:.2e}, {dl[1]:.2e}, {dl[2]:.2e} "
          f"(ratios {dl[0] / dl[1]:.2f}, {dl[1] / dl[2]:.2f}); min triangle quality before/after "
          f"{quality[2][0]:.2f}/{quality[2][1]:.2f}; edge force density net on the 21 Delaunay mesh {fd:.2e}")
    assert grid[1] < 2.5e-3 and 3.5 < grid[0] / grid[1] < 4.5
    assert dl[2] < 3e-3 and dl[0] / dl[1] > 2.8 and dl[1] / dl[2] > 2.8
    assert fd > 0.2  # the edge net's tension depends on the mesh: wrong by tens of percent


# ---------------------------------------------------------------------------
# CST elastic membrane
# ---------------------------------------------------------------------------

def test_cst_uniaxial_stretch_is_exact_on_a_random_mesh():
    E, nu, t, lam = 2.0, 0.3, 0.1, 1.2
    rng = np.random.default_rng(3)
    Lx, Ly, n = 2.0, 1.0, 9
    s_ = np.linspace(0, 1, n)
    b = np.vstack([np.column_stack([Lx * s_, 0 * s_]), np.column_stack([Lx * s_, Ly + 0 * s_]),
                   np.column_stack([0 * s_[1:-1], Ly * s_[1:-1]]), np.column_stack([Lx + 0 * s_[1:-1], Ly * s_[1:-1]])])
    P = np.vstack([b, rng.uniform([0.05, 0.05], [Lx - 0.05, Ly - 0.05], (60, 2))])
    faces = _orient_up(P, Delaunay(P).simplices)
    X = np.column_stack([P, np.zeros(len(P))])
    left = np.flatnonzero(np.isclose(P[:, 0], 0.0))
    right = np.flatnonzero(np.isclose(P[:, 0], Lx))
    corner = np.flatnonzero(np.isclose(P[:, 0], 0.0) & np.isclose(P[:, 1], 0.0))
    # Consistent nodal loads for a uniform nominal traction on the right edge.
    T = E * t * lam * (lam * lam - 1) / 2
    ys = P[right, 1]
    order = np.argsort(ys)
    trib = np.zeros(len(right))
    seg = np.diff(ys[order])
    trib[order[:-1]] += seg / 2
    trib[order[1:]] += seg / 2
    s = fr.ParticleSystem(X)
    s.add(fr.CSTMembraneGoal(faces, E, nu, t), fr.AnchorGoal(corner),
          fr.SlidingAnchorGoal(np.setdiff1d(left, corner), "plane", (1.0, 0.0, 0.0)),
          fr.LoadGoal(right, np.column_stack([T * trib, 0 * trib, 0 * trib])))
    r = fr.relax(s, tol=1e-12, max_iter=50000)
    assert r.converged
    lam2 = np.sqrt(1 - nu * (lam * lam - 1))
    exact = X * np.array([lam, lam2, 0.0])
    err = np.abs(r.positions - exact).max()
    print(f"\nCST uniaxial stretch lam = {lam}: max position error {err:.1e} ({r.iterations} iterations)")
    assert err < 1e-10


def _hencky_b0(nu):
    """Foeppl-von Karman clamped disc, p = a = E t = 1: centre deflection (shooting)."""
    def rhs(r, y):  # y = (F = r N_r, F', integral of r^2 / (2 F))
        F, dF, _ = y
        return [dF, -dF / r + F / r**2 - r**3 / (8 * F**2), r**2 / (2 * F)]

    def end(S0):
        r0, k = 1e-3, -1.0 / (64 * S0**2)  # series F = S0 r + k r^3 near the centre
        sol = solve_ivp(rhs, (r0, 1.0), [S0 * r0 + k * r0**3, S0 + 3 * k * r0**2, 0.0], rtol=1e-12, atol=1e-14)
        return sol.y[:, -1]

    S0 = brentq(lambda s: end(s)[1] - nu * end(s)[0], 0.1, 2.0, xtol=1e-14)  # u(a) = 0
    return end(S0)[2]


def _disc(K):
    P = [[0.0, 0.0]]
    for k in range(1, K + 1):
        th = 2 * np.pi * np.arange(6 * k) / (6 * k) + 0.3 * k
        P += list(np.column_stack([k / K * np.cos(th), k / K * np.sin(th)]))
    P = np.array(P)
    return np.column_stack([P, np.zeros(len(P))]), _orient_up(P, Delaunay(P).simplices), np.arange(len(P) - 6 * K, len(P))


def _hencky_disc(levels):
    nu, p = 0.3, 1e-4  # p a / (E t) = 1e-4: strains about 1e-3, so FvK theory applies
    b0 = _hencky_b0(nu)
    assert abs(b0 - 0.6534) < 1e-4
    exact = b0 * p ** (1 / 3)
    errs = []
    for K in levels:
        x, f, bnd = _disc(K)
        A0 = 0.5 * np.abs(np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]])[:, 2])
        load = sum(np.bincount(f[:, k], weights=p * A0 / 3, minlength=len(x)) for k in range(3))
        s = fr.ParticleSystem(x)
        s.add(fr.CSTMembraneGoal(f, 1.0, nu, 1.0), fr.AnchorGoal(bnd),
              fr.LoadGoal(np.arange(len(x)), np.column_stack([0 * load, 0 * load, load])))  # dead vertical load
        r = fr.relax(s, tol=1e-14, max_iter=50000)
        assert r.converged
        errs.append(abs(r.positions[0, 2] - exact) / exact)
    print(f"\nCST inflated disc vs Hencky (b0 = {b0:.5f}): centre deflection rel error "
          + ", ".join(f"{e:.2e}" for e in errs))
    return errs


def test_cst_inflated_disc_matches_hencky():
    errs = _hencky_disc((4,))
    assert errs[0] < 1e-2


@pytest.mark.slow
def test_cst_inflated_disc_refinement():
    # From the flat, unstressed sheet (no out of plane stiffness). Newton steps
    # accepted on the residual alone crept here (about 120 iterations, 4 s);
    # accepted on a lower energy too, the finer disc takes 0.9 s.
    errs = _hencky_disc((4, 8))
    assert errs[1] < 3e-3 and errs[0] / errs[1] > 3.0
