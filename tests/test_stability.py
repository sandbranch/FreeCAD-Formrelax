"""Stability of the equilibrium a solve ends at (relax(stability=...)).

Newton steps converge to whichever equilibrium is near, stable or not, so
relax() checks the eigenvalues of J v = lambda M v (J the force Jacobian on
the allowed motions, M the fictitious masses) nearest zero after Newton
converged, and leaves an unstable state along its unstable modes with
dynamic relaxation. Ground truths here:

* Spring icosahedron under pressure p below its limit: two equilibria, the
  edge a solving 30 k (a - L0) = c p a^2 (c = 5/4 (3 + sqrt 5)). The
  smaller is stable, the larger unstable. Its only unstable motion is the
  uniform breathing mode (circumradius r, a = r L0), with
  E''(r) = 30 k L0^2 - 6 p Vc L0^3 r (Vc = 5/12 (3 + sqrt 5)); with 12
  equal masses m that eigenvalue is lambda = -E'' / (12 m).
* Soap film between two rings of radius 1 at z = +-H, H < 0.6627: two
  catenoids r = c cosh(z / c); the one with the larger c is stable.
* The OCC sphere (MeshPart, 869 points) gas bubble, where Newton once
  ended at a tangentially unstable vertex arrangement (see CLAUDE.md).

The calls name method="auto" so that FORMRELAX_TEST_METHOD=dr leaves them be.
"""

import os

import numpy as np
import pytest
from scipy.optimize import brentq

import formrelax as fr
from formrelax import newton as nw
from formrelax.model import build_system
from formrelax.solver import _evaluate

from test_membrane import _catenoid_c, _cylinder
from test_pressure import icosahedron

C = 1.25 * (3.0 + 5.0**0.5)
VC = 5.0 / 12.0 * (3.0 + 5.0**0.5)


def _balloon(p, scale):
    v, f = icosahedron()
    e = fr.mesh.edges_from_faces(f)
    L0 = np.linalg.norm(v[e[0, 1]] - v[e[0, 0]])
    s = fr.ParticleSystem(v * scale)
    s.add(fr.LengthGoal(e, L0, 1.0), fr.PressureGoal(f, p))
    return s, e, L0


def _roots(p, L0, k=1.0):
    c = p * C
    disc = np.sqrt((30 * k) ** 2 - 4 * c * 30 * k * L0)
    return (30 * k - disc) / (2 * c), (30 * k + disc) / (2 * c)


def _breathing(system, x, p, L0, k=1.0):
    """Exact breathing mode eigenvalue at the regular icosahedron x (scalar DR masses)."""
    _, S = _evaluate(system.goals, x, system.n)
    assert np.ptp(S) < 1e-12 * S.max()  # all twelve masses equal by symmetry
    r = np.linalg.norm(x - x.mean(axis=0), axis=1).mean()
    return -(30 * k * L0**2 - 6 * p * VC * L0**3 * r) / (12 * S[0])


def _edge(x, e):
    return np.linalg.norm(x[e[:, 1]] - x[e[:, 0]], axis=1).mean()


def test_balloon_unstable_branch_is_detected_and_left():
    p = 1.05  # limit 1.088
    _, L0 = _balloon(p, 1.0)[1:]
    a_s, a_u = _roots(p, L0)
    # Started just outside the unstable state, Newton converges to it.
    s, e, _ = _balloon(p, 1.02 * a_u / L0)
    r0 = fr.relax(s, tol=1e-12, stability=False, method="auto")
    assert r0.converged and abs(_edge(r0.positions, e) - a_u) < 1e-10 and r0.stable is None
    s, e, _ = _balloon(p, 1.02 * a_u / L0)
    r1 = fr.relax(s, tol=1e-12, max_escapes=0, method="auto")
    lam_u = _breathing(s, r1.positions, p, L0)
    assert r1.stable is False and r1.escapes == 0
    assert abs(r1.stability_eig / lam_u - 1) < 1e-6
    # Default: leaves along the breathing mode and ends on the stable branch.
    s, e, _ = _balloon(p, 1.02 * a_u / L0)
    r = fr.relax(s, tol=1e-12, method="auto")
    lam_s = _breathing(s, r.positions, p, L0)
    print(f"\nballoon p = {p}: unstable edge {a_u:.6f}, eigenvalue {r1.stability_eig:.6e} (exact {lam_u:.6e}); "
          f"after {r.escapes} escape: edge {_edge(r.positions, e):.6f} (stable root {a_s:.6f}), "
          f"eigenvalue {r.stability_eig:.6e} (breathing {lam_s:.6e}), {r.iterations} iterations")
    assert r.converged and r.stable and r.escapes == 1
    assert abs(_edge(r.positions, e) - a_s) < 1e-10
    assert r.stability_eig < 0 and lam_s < 0


def test_restart_escape_falls_back_to_the_push():
    """escape="restart": dynamic relaxation from the start, 1.02 x the unstable
    edge, blows the balloon up (no equilibrium outwards); the runaway test stops
    it and the usual push along the breathing mode leads to the stable root."""
    p = 1.05
    _, L0 = _balloon(p, 1.0)[1:]
    a_s, a_u = _roots(p, L0)
    s, e, _ = _balloon(p, 1.02 * a_u / L0)
    r = fr.relax(s, tol=1e-12, method="auto", escape="restart")
    assert r.converged and r.stable and r.escapes == 1 and abs(_edge(r.positions, e) - a_s) < 1e-10
    with pytest.raises(ValueError):
        fr.relax(_balloon(p, 1.0)[0], escape="flow")


def test_balloon_stable_root_softens_towards_the_limit_pressure():
    eigs = []
    for p in (0.5, 1.0, 1.08):
        s, e, L0 = _balloon(p, 1.0)
        r = fr.relax(s, tol=1e-12, method="auto")
        a_s, _ = _roots(p, L0)
        lam_b = _breathing(s, r.positions, p, L0)
        assert r.converged and r.stable and r.escapes == 0 and abs(_edge(r.positions, e) - a_s) < 1e-10
        eigs.append((r.stability_eig, lam_b))
    print("\nballoon stable root, rightmost eigenvalue vs breathing mode: "
          + ", ".join(f"{a:.4e} / {b:.4e}" for a, b in eigs))
    # Near the limit the breathing mode is the softest motion and goes to zero.
    assert abs(eigs[2][0] / eigs[2][1] - 1) < 1e-6
    assert 0 > eigs[2][0] > eigs[1][0] > eigs[0][0]


def test_balloon_stability_without_scipy(monkeypatch):
    monkeypatch.setattr(nw, "_sp", None)
    monkeypatch.setattr(nw, "_spla", None)
    p = 1.05
    _, L0 = _balloon(p, 1.0)[1:]
    a_s, a_u = _roots(p, L0)
    s, e, _ = _balloon(p, 1.02 * a_u / L0)
    r1 = fr.relax(s, tol=1e-12, max_escapes=0, method="auto")
    assert r1.stable is False and abs(r1.stability_eig / _breathing(s, r1.positions, p, L0) - 1) < 1e-6
    s, e, _ = _balloon(p, 1.02 * a_u / L0)
    r = fr.relax(s, tol=1e-12, method="auto")
    assert r.converged and r.stable and abs(_edge(r.positions, e) - a_s) < 1e-10


def _catenoid_system(H, k, c_start=None):
    pts, faces, rings = _cylinder(16 * k, 8 * k + 1, 1.0, H)
    if c_start is not None:
        rr = c_start * np.cosh(pts[:, 2] / c_start)
        pts[:, :2] *= (rr / np.hypot(pts[:, 0], pts[:, 1]))[:, None]
    return fr.ParticleSystem(pts).add(fr.MembraneGoal(faces, 1.0), fr.AnchorGoal(rings))


def _neck(r):
    return np.hypot(r.positions[:, 0], r.positions[:, 1]).min()


def test_catenoid_unstable_branch_is_detected_and_left():
    H = 0.62  # critical 0.6627
    c_s = _catenoid_c(1.0, H)
    g = lambda c: c * np.cosh(H / c) - 1.0  # noqa: E731
    cs = np.linspace(H / 5, 1.0, 4000)
    c_u = brentq(g, H / 5, cs[np.argmin(g(cs))], xtol=1e-15)
    # Pure Newton (huge first pseudo time step) from the unstable catenoid stays on it.
    r0 = fr.relax(_catenoid_system(H, 2, c_u), tol=1e-10, tau0=1e12, max_escapes=0, method="auto")
    assert r0.converged and abs(_neck(r0) - c_u) < 1e-2 and r0.stable is False and r0.stability_eig > 0
    r = fr.relax(_catenoid_system(H, 2, c_u), tol=1e-10, tau0=1e12, max_iter=6000, method="auto")
    ref = fr.relax(_catenoid_system(H, 2), tol=1e-10, method="dr", stability=True)
    print(f"\ncatenoid H/R = {H}: unstable c {c_u:.4f}, Newton neck {_neck(r0):.4f}, eigenvalue "
          f"{r0.stability_eig:.3e}; after {r.escapes} escape neck {_neck(r):.4f} (stable c {c_s:.4f}), "
          f"eigenvalue {r.stability_eig:.3e}, {r.iterations} iterations; vs dynamic relaxation "
          f"{np.abs(r.positions - ref.positions).max():.1e}")
    assert r.converged and r.stable and r.escapes >= 1 and ref.stable
    assert np.abs(r.positions - ref.positions).max() < 1e-7


@pytest.mark.parametrize("flip", [1.0, -1.0])
def test_escape_side_does_not_depend_on_the_eigenvector_sign(monkeypatch, flip):
    """The unstable eigenvector's sign is arbitrary (it differs between BLAS
    builds and CPUs; GitHub's runners got the other one). Pushed inwards the
    unstable catenoid pinches off, which neither converges nor runs away, so
    the side must come from the geometry: the fold rule picks the side where
    the instability weakens, whichever sign the eigen solver returns."""
    H = 0.62
    g = lambda c: c * np.cosh(H / c) - 1.0  # noqa: E731
    cs = np.linspace(H / 5, 1.0, 4000)
    c_u = brentq(g, H / 5, cs[np.argmin(g(cs))], xtol=1e-15)
    orig = nw.NewtonSolver.stability

    def flipped(self, *a, **k):
        out = orig(self, *a, **k)
        return out if out is None else (out[0], flip * out[1])

    monkeypatch.setattr(nw.NewtonSolver, "stability", flipped)
    r = fr.relax(_catenoid_system(H, 2, c_u), tol=1e-10, tau0=1e12, max_iter=6000, method="auto")
    print(f"\neigenvector sign {flip:+.0f}: neck {_neck(r):.4f} (stable c {_catenoid_c(1.0, H):.4f}), "
          f"{r.escapes} escape, {r.iterations} iterations")
    assert r.converged and r.stable and r.escapes == 1 and r.iterations < 1500
    assert abs(_neck(r) - _catenoid_c(1.0, H)) < 1.5e-2
    # The balloon: outwards it blows up (caught as a runaway), inwards is its
    # stable root; the rule goes inwards first either way.
    p = 1.05
    _, L0 = _balloon(p, 1.0)[1:]
    a_s, a_u = _roots(p, L0)
    s, e, _ = _balloon(p, 1.02 * a_u / L0)
    r = fr.relax(s, tol=1e-12, method="auto")
    assert r.converged and r.stable and r.escapes == 1 and r.iterations < 200
    assert abs(_edge(r.positions, e) - a_s) < 1e-10


def test_catenoid_softens_towards_the_critical_separation():
    eigs = []
    for H in (0.5, 0.62, 0.65):
        r = fr.relax(_catenoid_system(H, 2), tol=1e-10, method="auto")
        assert r.converged and r.stable and r.escapes == 0
        assert abs(_neck(r) - _catenoid_c(1.0, H)) < 1.5e-2
        eigs.append(r.stability_eig)
    print("\ncatenoid rightmost eigenvalue at H/R 0.5, 0.62, 0.65: " + ", ".join(f"{a:.3e}" for a in eigs))
    assert 0 > eigs[2] > eigs[1] > eigs[0]


# ---------------------------------------------------------------------------
# the OCC sphere (MeshPart of a Part sphere, FreeCAD 1.1.4, max length 0.15)
# ---------------------------------------------------------------------------

def _occ_sphere():
    d = np.load(os.path.join(os.path.dirname(__file__), "data", "meshpart_sphere_0p15.npz"))
    s, _ = build_system(d["points"], d["faces"], volume_mode="gas", gas_pressure=1.0, volume=4 / 3 * np.pi,
                        anchors=None)
    return s


def _sphere_radius(x):
    A = np.column_stack([2 * x, np.ones(len(x))])
    c = np.linalg.lstsq(A, (x * x).sum(axis=1), rcond=None)[0][:3]
    return np.linalg.norm(x - c, axis=1).mean()


def _aligned(a, b):
    """Largest distance after the best rigid placement of ``a`` on ``b`` (a free body's placement is a gauge)."""
    a0, b0 = a - a.mean(axis=0), b - b.mean(axis=0)
    U, _, Vt = np.linalg.svd(a0.T @ b0)
    return np.abs(a0 @ (U @ Vt) - b0).max()


def test_occ_sphere_newton_state_is_flagged_unstable():
    r = fr.relax(_occ_sphere(), tol=1e-10, method="newton", max_escapes=0)
    rad = _sphere_radius(r.positions)
    print(f"\nOCC sphere, Newton: radius {rad:.5f}, stable {r.stable}, rightmost eigenvalue {r.stability_eig:.3e}")
    assert r.converged and abs(rad - 0.70881) < 1e-4
    assert r.stable is False and 1e-4 < r.stability_eig < 1e-3


@pytest.mark.slow
def test_occ_sphere_auto_ends_where_dynamic_relaxation_does():
    ref = fr.relax(_occ_sphere(), tol=1e-10, max_iter=20_000, method="dr", stability=True)
    r = fr.relax(_occ_sphere(), tol=1e-10, max_iter=20_000, method="auto")
    d = _aligned(r.positions, ref.positions)
    print(f"\nOCC sphere: dr radius {_sphere_radius(ref.positions):.5f} ({ref.iterations} iterations, stable "
          f"{ref.stable}, eigenvalue {ref.stability_eig:.3e}); auto radius {_sphere_radius(r.positions):.5f} "
          f"({r.newton_steps} Newton steps, {r.escapes} escape, {r.iterations} iterations, eigenvalue "
          f"{r.stability_eig:.3e}); distance after placement {d:.1e}")
    assert ref.converged and ref.stable and r.converged and r.stable and r.escapes == 1
    assert d < 1e-5


_DENSE_EIGS = """
import sys
import numpy as np
A = np.load(sys.argv[1])
print(np.linalg.eigvals(A).real.max(), np.linalg.eigvalsh(0.5 * (A + A.T)).max())
"""


def _dense_eigs(A):
    """Largest real part of the eigenvalues of A and largest eigenvalue of its symmetric part.

    In a child process with OPENBLAS_NUM_THREADS=8: a system numpy's OpenBLAS
    segfaulted in this dense eig (2607 square) with its default thread count
    (24 here), and the thread count can only be set before numpy loads it.
    """
    import subprocess
    import sys
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "A.npy")
        np.save(path, A)
        env = dict(os.environ, OPENBLAS_NUM_THREADS="8", OMP_NUM_THREADS="8")
        out = subprocess.run([sys.executable, "-c", _DENSE_EIGS, path], env=env, capture_output=True, text=True,
                             check=True, timeout=600)
    ev, es = map(float, out.stdout.split())
    return ev, es


@pytest.mark.slow
def test_occ_sphere_restart_escape():
    """escape="restart" on the OCC sphere: dynamic relaxation from the start
    instead of from the pushed unstable state, 6.9 s instead of 27 s here."""
    ref = fr.relax(_occ_sphere(), tol=1e-10, max_iter=20_000, method="dr")
    r = fr.relax(_occ_sphere(), tol=1e-10, max_iter=20_000, method="auto", escape="restart")
    d = _aligned(r.positions, ref.positions)
    print(f"\nOCC sphere, restart escape: {r.iterations} iterations, stable {r.stable}, eigenvalue "
          f"{r.stability_eig:.3e}, vs dynamic relaxation {d:.1e}")
    assert r.converged and r.stable and r.escapes == 1 and r.iterations < 3000 and d < 1e-6


@pytest.mark.slow
def test_occ_sphere_symmetric_part_would_give_a_false_alarm():
    """Why the check uses the eigenvalues of J, not of its symmetric part.

    The membrane mesh control is not an energy gradient, so J is not
    symmetric. At the stable state dynamic relaxation finds, every
    eigenvalue of M^-1 J has a negative real part, but the symmetric part
    of M^-1/2 J M^-1/2 has a positive eigenvalue: it would call a stable
    state unstable. (Hence the threshold is on the real parts.)
    """
    s = _occ_sphere()
    r = fr.relax(s, tol=1e-10, max_iter=20_000, method="dr")
    x = r.positions
    n = s.n
    solver = nw.NewtonSolver(s.goals, n, x, np.zeros(n, bool), [], None, [])
    rows, cols, vals, low = solver.jacobian(x, np.zeros(0))
    J = np.zeros((3 * n, 3 * n))
    np.add.at(J, (rows, cols), vals)
    for u, w in low:
        J += np.outer(np.ravel(u), np.ravel(w))
    _, S = _evaluate(s.goals, x, n)
    m = np.repeat(S, 3)
    G = np.array([g.reshape(-1) for g in nw._rigid_modes(x - x.mean(axis=0))]).T * np.sqrt(m)[:, None]
    Q, _ = np.linalg.qr(G)
    P = np.eye(3 * n) - Q @ Q.T
    A = P @ (J / np.sqrt(np.outer(m, m))) @ P
    ev, es = _dense_eigs(A)
    lam, _ = solver.stability(x, None, np.zeros(0), S, S)
    print(f"\nOCC sphere, DR state: largest real eigenvalue {ev:.2e} (Arnoldi {lam.real[0]:.2e}), "
          f"symmetric part {es:.2e}")
    assert ev < 1e-9 and lam.real[0] < 0 and es > 1e-6


# ---------------------------------------------------------------------------
# an unstable eigenvalue far from zero, behind very soft stable modes
# ---------------------------------------------------------------------------

class _Repeller(fr.goals.base.Goal):
    """Pushes particle ``i`` away from where it starts with force ``k (x - x0)``: a negative stiffness."""

    def __init__(self, i, k):
        self.i, self.k = int(i), float(k)

    def bind(self, system):
        self.x0 = system.positions[self.i].copy()

    def accumulate(self, x, force, stiffness):
        force[self.i] += self.k * (x[self.i] - self.x0)
        stiffness[self.i] += self.k

    def jacobian(self, x):
        r = 3 * self.i + np.arange(3)
        return r, r, np.full(3, self.k)


def _repelled_chain(N, k=4.0):
    x = np.zeros((N, 3))
    x[:, 0] = np.linspace(0.0, 1.0, N)
    e = np.column_stack([np.arange(N - 1), np.arange(1, N)])
    s = fr.ParticleSystem(x)
    s.add(fr.LengthGoal(e, 0.0, 1.0), fr.AnchorGoal([0, N - 1]), _Repeller(N // 2, k))
    return s, x


def test_unstable_eigenvalue_far_from_zero_is_found():
    """A straight force density chain between two anchors (an equilibrium) whose
    middle node is repelled from its place with k = 4 (twice the chain's pull).

    The middle node's motion is unstable with lambda = +0.4648 (triple; dense
    eig on the 101 node chain: 0.46481624), while the chain has many soft
    stable modes, the softest -(pi / N)^2 / 2-ish (-2.2e-4 at N = 301). Shift
    and invert at zero then converges to the soft modes only and the +0.46
    stays hidden behind them; the second run at sigma = PROBE_SIGMA finds it.
    The chain is straight, which also checks that the rotation about the
    anchor axis (which moves nothing) is not used as a gauge row: it made the
    bordered system singular and the check silently returned nothing.
    """
    s, x = _repelled_chain(101)
    for g in s.goals:
        g.bind(s)
    n = s.n
    fixed = np.zeros(n, bool)
    fixed[[0, n - 1]] = True
    solver = nw.NewtonSolver(s.goals, n, x, fixed, [], None, [])
    rows, cols, vals, _ = solver.jacobian(x, np.zeros(0))
    J = np.zeros((3 * n, 3 * n))
    np.add.at(J, (rows, cols), vals)
    _, S = _evaluate(s.goals, x, n)
    keep = np.repeat(~fixed, 3)
    ev = np.linalg.eigvals((J / np.repeat(S, 3)[:, None])[np.ix_(keep, keep)]).real
    assert abs(ev.max() - 0.46481624) < 1e-7 and np.sum((ev > -0.3) & (ev < 0)) > 40

    s, x = _repelled_chain(301)
    for g in s.goals:
        g.bind(s)
    n = s.n
    fixed = np.zeros(n, bool)
    fixed[[0, n - 1]] = True
    solver = nw.NewtonSolver(s.goals, n, x, fixed, [], None, [])
    _, S = _evaluate(s.goals, x, n)
    near, _ = solver.stability(x, None, np.zeros(0), None, S, nev=None)
    far, _ = solver.stability(x, None, np.zeros(0), None, S, nev=None, sigma=nw.PROBE_SIGMA)
    s, _ = _repelled_chain(301)
    r = fr.relax(s, tol=1e-10, stability=True, max_escapes=0, method="auto")
    print(f"\nrepelled chain, 301 nodes: shift 0 finds rightmost {near.real.max():.3e}, shift "
          f"{nw.PROBE_SIGMA} finds {far.real.max():.6f}; relax: stable {r.stable}, eigenvalue {r.stability_eig:.6f}")
    assert near.real.max() < 0  # the near zero run alone misses it
    assert abs(far.real.max() - 0.46481624) < 1e-6
    assert r.converged and r.stable is False and abs(r.stability_eig - 0.46481624) < 1e-6
