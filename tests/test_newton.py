"""Newton (pseudo-transient) steps and block masses.

The equilibrium must not depend on the method: every path stops on the
same residual test. What changes is the cost, measured in bench/run.py
and recorded in CLAUDE.md.
"""

import numpy as np
import pytest

import formrelax as fr
from formrelax import newton as nw


def _fd_jacobian(goal, x, h=1e-6):
    n = len(x)
    J = np.zeros((3 * n, 3 * n))
    for k in range(3 * n):
        xp, xm = x.copy(), x.copy()
        xp.reshape(-1)[k] += h
        xm.reshape(-1)[k] -= h
        fp, fm = np.zeros_like(x), np.zeros_like(x)
        goal.accumulate(xp, fp, np.zeros(n))
        goal.accumulate(xm, fm, np.zeros(n))
        J[:, k] = (fp - fm).reshape(-1) / (2 * h)
    return J


def _dense(coo, n):
    J = np.zeros((3 * n, 3 * n))
    np.add.at(J, (coo[0], coo[1]), coo[2])
    for u, w in (coo[3] if len(coo) > 3 else []):
        J += np.outer(u, w)
    return J


def _sphere(levels=1, seed=0):
    p, f = fr.mesh.icosphere(levels)
    rng = np.random.default_rng(seed)
    return p * (1 + 0.1 * rng.uniform(-1, 1, (len(p), 1))), f


@pytest.mark.parametrize("make", [
    lambda x, f, e: fr.LengthGoal(e, rest_lengths=0.8 * np.linalg.norm(x[e[:, 1]] - x[e[:, 0]], axis=1),
                                  stiffness=np.linspace(1, 3, len(e))),
    lambda x, f, e: fr.LengthGoal(e, rest_lengths=1.0, stiffness=2.0, tension_only=True),
    lambda x, f, e: fr.CableGoal(e, tension=np.linspace(0.5, 2, len(e))),
    lambda x, f, e: fr.AnchorGoal([0, 3], x[[0, 3]] + 0.1, strength=[2.0, 5.0]),
    lambda x, f, e: fr.SlidingAnchorGoal([1, 2], "plane", (0, 0, 1), strength=3.0),
    lambda x, f, e: fr.VolumeGoal(f, "gas", volume=5.0, pressure=1.5, gamma=1.4, ambient=0.2),
])
def test_analytic_jacobians_match_finite_differences(make):
    x, f = _sphere()
    e = fr.mesh.edges_from_faces(f)
    goal = make(x, f, e)
    goal.bind(fr.ParticleSystem(x))
    Ja = _dense(goal.jacobian(x), len(x))
    Jf = _fd_jacobian(goal, x)
    assert np.abs(Ja - Jf).max() < 1e-7 * max(1.0, np.abs(Jf).max())


def _cs_jacobian(goal, x, h=1e-30):
    """Complex step Jacobian (Squire and Trapp 1998): no subtraction, so exact to rounding."""
    n = len(x)
    J = np.zeros((3 * n, 3 * n))
    for k in range(3 * n):
        xc = x.astype(complex)
        xc.reshape(-1)[k] += 1j * h
        f = np.zeros_like(xc)
        goal.accumulate(xc, f, np.zeros(n, complex))
        J[:, k] = f.imag.reshape(-1) / h
    return J


def _surface_mesh(kind):
    """Test surfaces: closed, regular grid and random Delaunay with free edges, two boundary loops, flat."""
    rng = np.random.default_rng(3)
    if kind == "closed":
        return _sphere()
    if kind == "closed_fine":
        return _sphere(2, seed=4)
    if kind in ("grid", "flat"):
        p = fr.grid(7, 7, size=(1.0, 1.2))[0]
        if kind == "grid":
            p[:, 2] = 0.2 * rng.normal(size=len(p))
        return p, fr.mesh.grid_faces(7, 7)
    if kind == "delaunay":
        spatial = pytest.importorskip("scipy.spatial")
        P = np.vstack([[[0, 0], [1, 0], [1, 1], [0, 1]], rng.uniform(0, 1, (60, 2))])
        f = spatial.Delaunay(P).simplices
        u, v = P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]]
        f[u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0] < 0] = f[u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0] < 0][:, [0, 2, 1]]
        z = 0.1 * np.sin(3 * P[:, 0]) * np.cos(2 * P[:, 1]) + 0.02 * rng.normal(size=len(P))
        return np.column_stack([P, z]), f
    if kind == "tube":  # open cylinder: two free boundary loops
        nt, nz = 10, 5
        th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
        p = np.array([[np.cos(t), np.sin(t), z] for z in np.linspace(-0.6, 0.6, nz) for t in th])
        p += 0.05 * rng.normal(size=p.shape)
        idx = np.arange(nt * nz).reshape(nz, nt)
        a, b = idx[:-1], np.roll(idx[:-1], -1, axis=1)
        c, d = idx[1:], np.roll(idx[1:], -1, axis=1)
        f = np.vstack([np.column_stack([a.ravel(), b.ravel(), d.ravel()]),
                       np.column_stack([a.ravel(), d.ravel(), c.ravel()])])
        return p, f
    raise ValueError(kind)


_SURFACE_GOALS = {
    "membrane": lambda x, f: fr.MembraneGoal(f, np.linspace(0.8, 1.5, len(f))),
    "membrane_q03": lambda x, f: fr.MembraneGoal(f, np.linspace(0.8, 1.5, len(f)), tangential=0.3),
    "membrane_plain": lambda x, f: fr.MembraneGoal(f, np.linspace(0.8, 1.5, len(f)), tangential=None),
    "cst": lambda x, f: fr.CSTMembraneGoal(f, np.linspace(1, 2, len(f)), 0.3, 1.0, prestress=0.1,
                                           reference=x * np.array([0.9, 1.05, 0.95])),
    "pressure": lambda x, f: fr.PressureGoal(f, np.linspace(-1, 2, len(f))),
}


@pytest.mark.parametrize("kind", ["closed", "closed_fine", "grid", "flat", "delaunay", "tube"])
@pytest.mark.parametrize("goal_name", list(_SURFACE_GOALS))
def test_surface_goal_jacobians_are_exact(goal_name, kind):
    """Analytic membrane, CST and pressure Jacobians: rounding level against complex steps,
    and within the finite difference error of the coloured Jacobian Newton used before."""
    x, f = _surface_mesh(kind)
    goal = _SURFACE_GOALS[goal_name](x, f)
    goal.bind(fr.ParticleSystem(x))
    Ja = _dense(goal.jacobian(x), len(x))
    Jc = _cs_jacobian(goal, x)
    scale = np.abs(Jc).max()
    assert np.abs(Ja - Jc).max() < 5e-15 * scale
    span = float(np.ptp(x, axis=0).max())
    plan = nw._FDPlan([goal], len(x))
    Jf = _dense(plan.coo(x, 6e-6 * span), len(x))  # the step NewtonSolver used
    # Finite differences themselves: 1e-10 relative on smooth meshes, 3e-6 near
    # the random Delaunay mesh's slivers (curvature ~ 1/A).
    assert np.abs(Ja - Jf).max() < (1e-5 if kind == "delaunay" else 1e-8) * scale


def test_volume_constraint_hessian_matches_finite_differences():
    x, f = _sphere()
    g = fr.VolumeGoal(f, "constant")
    g.bind(fr.ParticleSystem(x))
    lam = np.array([0.7])
    H = _dense(g.constraint_hessian(x, lam), len(x))
    h = 1e-6
    Hf = np.zeros_like(H)
    for k in range(H.shape[0]):
        xp, xm = x.copy(), x.copy()
        xp.reshape(-1)[k] += h
        xm.reshape(-1)[k] -= h
        Hf[:, k] = 0.7 * (g.constraint(xp)[1][0] - g.constraint(xm)[1][0]).reshape(-1) / (2 * h)
    assert np.abs(H - Hf).max() < 1e-8


def test_colored_finite_difference_jacobian_matches_dense():
    x, f = _sphere()
    goals = [fr.MembraneGoal(f, 1.3), fr.PressureGoal(f, 0.4)]
    for g in goals:
        g.bind(fr.ParticleSystem(x))
    plan = nw._FDPlan(goals, len(x))
    assert plan.ncolours < len(x) // 2  # the colouring actually groups particles
    J = _dense(plan.coo(x, 1e-6), len(x))
    Jf = sum(_fd_jacobian(g, x) for g in goals)
    assert np.abs(J - Jf).max() < 1e-6


def _chain(n, ea_ratio):
    s, L0 = 3.0, 3.0 / n
    t = np.linspace(0.0, 1.0, n + 1)
    pts = np.column_stack([-1 + 2 * t, np.zeros(n + 1), -0.5 * np.sin(np.pi * t)])
    edges = np.column_stack([np.arange(n), np.arange(1, n + 1)])
    sys_ = fr.ParticleSystem(pts)
    sys_.add(fr.LengthGoal(edges, L0, ea_ratio * s / L0), fr.AnchorGoal([0, n]),
             fr.LoadGoal(np.arange(1, n), (0, 0, -L0)))
    return sys_


def test_stiff_chain_newton_matches_dynamic_relaxation():
    """50 links at EA = 1e4 x weight: 31k DR iterations against about 50 Newton ones."""
    dr = fr.relax(_chain(50, 1e4), tol=3e-8, max_iter=100_000, method="dr")
    nt = fr.relax(_chain(50, 1e4), tol=3e-8, method="newton")
    print(f"\nchain 50 links EA 1e4: DR {dr.iterations} iterations, Newton {nt.iterations} "
          f"({nt.newton_steps} steps), max difference {np.abs(dr.positions - nt.positions).max():.1e}")
    assert dr.converged and nt.converged
    assert nt.iterations * 50 < dr.iterations
    # Both are equilibria to tol = 3e-8; the chain's softest mode makes that
    # a position difference of order 1e-8 (measured 1.4e-8). Against a tight
    # Newton reference, each is within that.
    # (2e-10: the residual of this chain stalls at 4e-11 to 9e-11 from roundoff, so
    # a 1e-12 reference never converged and ran into max_iter, 11 s.)
    ref = fr.relax(_chain(50, 1e4), tol=2e-10, method="newton").positions
    assert np.abs(dr.positions - ref).max() < 5e-8 and np.abs(nt.positions - ref).max() < 5e-8


def test_dense_and_sparse_newton_agree():
    pytest.importorskip("scipy")
    x, f = _sphere()
    out = []
    for solver in ("dense", "scipy"):
        s = fr.ParticleSystem(x)
        s.add(fr.MembraneGoal(f, 1.0), fr.VolumeGoal(f, "constant"))
        r = fr.relax(s, tol=1e-12, method="newton", linear_solver=solver)
        assert r.converged and r.newton_steps > 0
        out.append(r)
    assert np.abs(out[0].positions - out[1].positions).max() < 1e-9


def test_auto_without_scipy_uses_dense_newton_for_small_problems(monkeypatch):
    monkeypatch.setattr(nw, "_sp", None)
    monkeypatch.setattr(nw, "_spla", None)
    assert not nw.have_scipy()
    r = fr.relax(_chain(30, 1e3), tol=1e-8, method="auto")
    assert r.converged and r.newton_steps > 0
    # a problem whose dense solve would be over budget falls back to dynamic relaxation
    monkeypatch.setattr(nw, "DENSE_SOLVE_BUDGET", 1e-12)
    pts, _ = fr.grid(25, 25)
    f = fr.mesh.grid_faces(25, 25)
    s = fr.ParticleSystem(pts)
    s.add(fr.MembraneGoal(f, 1.0), fr.PressureGoal(f, 0.1), fr.AnchorGoal(fr.mesh.boundary_vertices(f)))
    r2 = fr.relax(s, tol=1e-9, method="auto")
    assert r2.converged and r2.newton_steps == 0


def test_dense_newton_pays_follows_the_probed_solve_time(monkeypatch):
    """The auto limit comes from this host's solve speed, probed at few sizes."""
    probed = []

    def fake(k, rate=1e-9):  # seconds for a size k solve: rate k^3
        probed.append(k)
        return rate * k ** 3

    monkeypatch.setattr(nw, "dense_solve_seconds", fake)
    # 1e-9 k^3 <= 0.025 s up to k = 292
    assert nw.dense_newton_pays(200, budget=0.025)
    assert probed == [200]  # target rounded up to 100, probed once
    probed.clear()
    assert not nw.dense_newton_pays(1000, budget=0.025)
    assert probed == [250, 500]  # stops at the first probe over budget
    assert not nw.dense_newton_pays(nw.DENSE_LIMIT + 1, budget=1e9)
    # a fast host: one small probe whose cubic extrapolation fits is enough
    probed.clear()
    monkeypatch.setattr(nw, "dense_solve_seconds", lambda k: fake(k, 1e-13))
    assert nw.dense_newton_pays(2000, budget=0.025) and probed == [250]


def test_blas_threads_is_scoped():
    tp = pytest.importorskip("threadpoolctl")
    before = [i["num_threads"] for i in tp.threadpool_info() if i["user_api"] == "blas"]
    with nw.blas_threads(1):
        inside = [i["num_threads"] for i in tp.threadpool_info() if i["user_api"] == "blas"]
        assert all(t == 1 for t in inside)
    assert [i["num_threads"] for i in tp.threadpool_info() if i["user_api"] == "blas"] == before


def test_free_rigid_motions_of_a_supported_body_are_gauged():
    """A film whose edge slides on a plane can still slide and turn in it."""
    p, f = fr.mesh.icosphere(2)
    keep = p[:, 2] > -1e-9
    idx = -np.ones(len(p), int)
    idx[keep] = np.arange(keep.sum())
    f2 = idx[f[np.all(keep[f], axis=1)]]
    x0 = p[keep].copy()
    bnd = fr.mesh.boundary_vertices(f2)
    x0[bnd, 2] = 0.0
    s = fr.ParticleSystem(x0)
    g = fr.VolumeGoal(f2, "constant")
    s.add(fr.MembraneGoal(f2, 1.0), g, fr.SlidingAnchorGoal(bnd, "plane", (0, 0, 1)))
    r = fr.relax(s, tol=1e-10, method="newton")
    assert r.converged and r.newton_steps < 30
    # no drift of the free in-plane motions: centred where it started
    assert np.abs(r.positions[:, :2].mean(axis=0) - x0[:, :2].mean(axis=0)).max() < 1e-6


def test_block_masses_reach_the_same_equilibrium_faster():
    n = 15
    pts, edges = fr.grid(n, n)
    ij = np.arange(n * n).reshape(n, n)
    bnd = np.unique(np.concatenate([ij[0], ij[-1], ij[:, 0], ij[:, -1]]))
    h = 1.0 / (n - 1)
    out = {}
    for mode in ("scalar", "block"):
        s = fr.ParticleSystem(pts)
        s.add(fr.LengthGoal(edges, 0.98 * h, 1e4 / h, tension_only=True), fr.AnchorGoal(bnd),
              fr.LoadGoal(np.setdiff1d(np.arange(n * n), bnd), (0, 0, -h * h)))
        out[mode] = fr.relax(s, tol=1e-10, method="dr", masses=mode)
        assert out[mode].converged
    print(f"\nstiff net 15x15: scalar masses {out['scalar'].iterations}, block {out['block'].iterations} iterations")
    assert out["block"].iterations * 3 < out["scalar"].iterations
    assert np.abs(out["block"].positions - out["scalar"].positions).max() < 1e-9


# ---------------------------------------------------------------------------
# flat starts: energy acceptance and the smooth volume start
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("make", [
    lambda x, f, e: fr.LengthGoal(e, rest_lengths=1.0, stiffness=2.0, tension_only=True),
    lambda x, f, e: fr.CableGoal(e, tension=np.linspace(0.5, 2, len(e))),
    lambda x, f, e: fr.AnchorGoal([0, 3], x[[0, 3]] + 0.1, strength=[2.0, 5.0]),
    lambda x, f, e: fr.SlidingAnchorGoal([1, 2], "plane", (0, 0, 1), strength=3.0),
    lambda x, f, e: fr.LoadGoal([1, 4], (0.3, -0.2, 0.5)),
    lambda x, f, e: fr.GravityGoal((0.1, 0.0, -2.0)),
    lambda x, f, e: fr.CSTMembraneGoal(f, 1.0, 0.3, 1.0, prestress=0.1, reference=0.9 * x),
    lambda x, f, e: fr.PressureGoal(f, 0.7),
    lambda x, f, e: fr.VolumeGoal(f, "gas", volume=5.0, pressure=1.5, gamma=1.4, ambient=0.2),
    lambda x, f, e: fr.MembraneGoal(f, 1.3, tangential=None),
])
def test_variational_goals_force_is_minus_energy_gradient(make):
    """Newton steps accept a lower energy only when every goal says ``variational``: check the claim."""
    x, f = _sphere()
    e = fr.mesh.edges_from_faces(f)
    goal = make(x, f, e)
    goal.bind(fr.ParticleSystem(x))
    assert goal.variational
    force = np.zeros_like(x)
    goal.accumulate(x, force, np.zeros(len(x)))
    h = 1e-6
    num = np.zeros_like(x)
    for k in range(x.size):
        xp, xm = x.copy(), x.copy()
        xp.reshape(-1)[k] += h
        xm.reshape(-1)[k] -= h
        num.reshape(-1)[k] = -(goal.energy(xp) - goal.energy(xm)) / (2 * h)
    assert np.abs(force - num).max() < 1e-6 * max(1.0, np.abs(force).max())


def test_projected_membrane_is_not_variational():
    _, f = _sphere()
    assert not fr.MembraneGoal(f, 1.0).variational


def _flat_cst_disc(rings=6, p=1e-4):
    """Hencky's disc from the flat, unstressed sheet (no out of plane stiffness at the start)."""
    pts = [[0.0, 0.0]]
    for k in range(1, rings + 1):
        th = 2 * np.pi * np.arange(6 * k) / (6 * k) + 0.3 * k
        pts += list(np.column_stack([k / rings * np.cos(th), k / rings * np.sin(th)]))
    P = np.array(pts)
    from scipy.spatial import Delaunay
    f = Delaunay(P).simplices
    u, v = P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]]
    cr = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    f[cr < 0] = f[cr < 0][:, [0, 2, 1]]
    x = np.column_stack([P, np.zeros(len(P))])
    A0 = 0.5 * np.abs(cr)
    load = sum(np.bincount(f[:, k], weights=p * A0 / 3, minlength=len(x)) for k in range(3))
    s = fr.ParticleSystem(x)
    s.add(fr.CSTMembraneGoal(f, 1.0, 0.3, 1.0), fr.AnchorGoal(np.arange(len(x) - 6 * rings, len(x))),
          fr.LoadGoal(np.arange(len(x)), np.column_stack([0 * load, 0 * load, load])))
    return s


def test_flat_unstressed_sheet_takes_few_newton_steps():
    """Residual-only acceptance crept here (6 rings: 99 iterations, 56 Newton steps); energy acceptance: 9."""
    nt = fr.relax(_flat_cst_disc(), tol=1e-14, method="newton")
    print(f"\nflat CST disc: {nt.iterations} iterations ({nt.newton_steps} Newton steps)")
    assert nt.converged and nt.iterations < 25 and nt.newton_steps == nt.iterations
    dr = fr.relax(_flat_cst_disc(), tol=1e-14, max_iter=100_000, method="dr")
    assert dr.converged and np.abs(dr.positions - nt.positions).max() < 1e-9


def test_flattened_gas_bubble_inflates_in_few_newton_steps():
    """A step cut short by the line search must not grow the pseudo time step.

    Free floating, default (non-variational) membrane, so no energy acceptance:
    with tau growing 4x after every accepted step, also those cut to 1/8, this
    took 38 Newton steps and then 1079 DR iterations.
    """
    p, f = fr.mesh.icosphere(2)
    out = {}
    for method in ("newton", "dr"):
        s = fr.ParticleSystem(p * np.array([1.0, 1.0, 0.1]))
        s.add(fr.MembraneGoal(f, 1.0), fr.VolumeGoal(f, "gas", volume=4 / 3 * np.pi, pressure=1.0))
        out[method] = fr.relax(s, tol=1e-10, method=method)
        assert out[method].converged
    assert out["newton"].iterations < 25 and out["newton"].newton_steps > 0
    # same bubble up to a rigid motion (a free body's placement is a gauge)
    P, Q = out["newton"].positions, out["dr"].positions
    pc, qc = P.mean(axis=0), Q.mean(axis=0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    placed = (Vt.T @ D @ U.T @ (P - pc).T).T + qc
    assert np.abs(placed - Q).max() < 1e-8
