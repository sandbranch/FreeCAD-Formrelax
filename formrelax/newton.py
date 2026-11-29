"""Newton steps for :func:`formrelax.relax` (``method="newton"``).

Dynamic relaxation needs about ``sqrt(stiffest / softest)`` iterations,
which is slow when a structure is much stiffer along its members than
across them (a nearly inextensible chain: 100 links at ``EA = 1e5``
times the weight took 232 000 iterations). A Newton step solves the
linearised equilibrium ``R + J dx = 0`` directly, so its convergence does
not depend on that ratio.

The solver still stops only when the largest residual force is below
``tol``, and every Newton step must lower the residual norm (backtracking
line search), or it is rejected and dynamic relaxation carries on. Where
several equilibria exist Newton can converge to an unstable one, which
dynamic relaxation would leave; :meth:`NewtonSolver.stability` detects
that and :func:`formrelax.relax` then moves on to a stable one.

Jacobian ``J = dF/dx`` (forces, so it is minus the stiffness):

* goals with a :meth:`~formrelax.goals.base.Goal.jacobian` give it
  analytically (springs, cables, anchors, volume, both membranes, pressure);
* goals with only a :meth:`~formrelax.goals.base.Goal.stencil` (which
  particles each element couples) get central finite differences, with
  particles grouped by a distance-2 colouring so that one force
  evaluation per colour and coordinate gives many columns at once;
* exact constraints add their multipliers times their Hessians.

Hard anchors drop out, exact sliding particles keep only their allowed
directions, held volumes become Lagrange multiplier rows, and a free
floating system gets six rigid body rows (the same gauge as the dynamic
relaxation's rigid mode removal), all in one bordered linear system.

Solving: scipy's sparse LU when scipy is installed (it stays optional);
otherwise a dense numpy solve up to ``DENSE_LIMIT`` unknowns. Larger
problems without scipy report "no Newton step" and dynamic relaxation
carries on alone. ``relax(method="auto")`` without scipy takes dense steps
only where they pay on this host (:func:`dense_newton_pays`).
"""

from __future__ import annotations

import numpy as np

DENSE_LIMIT = 3000
#: ``relax(method="auto")`` without scipy takes dense Newton steps only while
#: one dense solve of the problem's size takes at most this long (seconds),
#: measured once per process by :func:`dense_newton_pays` with this host's
#: numpy. Measured (bench/host_bench.py): with a solve up to about 25 ms the
#: easy problems, where dynamic relaxation needs only a few hundred
#: iterations, got at most about 0.3 s slower with Newton, while the stiff and
#: flat start ones got 2 to 300 times faster. That is about 2000 unknowns in
#: FreeCAD 1.1.4's flatpak (27 ms at 2000) and about 750 in Blender 5.2's snap
#: (32 ms at 800; its numpy solves 3000 x 3000 in 1.8 s, FreeCAD's in 0.1 s).
#: Re-measured with the analytic membrane Jacobians (2026-11-29): the easy
#: cases now break even near a 20 ms solve in both hosts (FreeCAD: Newton wins
#: on every case up to 1317 unknowns; Blender: 0.3 s behind at 867), so 25 ms
#: stays. 100 ms would turn Blender's hencky12 / CST sheet 21 (12 s / 5.5 s) into
#: 1.4 s / 1.1 s but cost up to 0.5 s on easy cases there and up to 4.6 s on
#: FreeCAD's 1926 unknown bubbles.
DENSE_SOLVE_BUDGET = 0.025
#: BLAS threads for dense solves (when threadpoolctl is installed): a 24 thread
#: OpenBLAS on a loaded machine took 0.8 s for a 1000 x 1000 solve, 8 threads 5 ms.
DENSE_THREADS = 8
#: An eigenvalue of ``J v = lambda M v`` (fictitious masses) with real part above
#: this counts as unstable; see :meth:`NewtonSolver.stability`.
STABILITY_TOL = 1e-8
#: Shift of the second stability run (a growth rate per explicit step; the
#: Gershgorin masses keep the eigenvalues within about 2 of zero).
PROBE_SIGMA = 1.0

try:  # optional
    import scipy.sparse as _sp
    import scipy.sparse.linalg as _spla
except Exception:  # pragma: no cover - exercised only without scipy
    _sp = None
    _spla = None


def have_scipy() -> bool:
    return _sp is not None


_solve_seconds: dict = {}


def dense_solve_seconds(k: int) -> float:
    """Time of one ``numpy.linalg.solve`` of size ``k`` here (best of two, cached)."""
    k = int(k)
    if k not in _solve_seconds:
        import time
        rng = np.random.default_rng(0)
        A = rng.standard_normal((k, k)) + k * np.eye(k)
        b = rng.standard_normal(k)
        best = float("inf")
        for _ in range(2):
            t0 = time.perf_counter()
            np.linalg.solve(A, b)
            best = min(best, time.perf_counter() - t0)
            if best > 4 * DENSE_SOLVE_BUDGET:
                break  # clearly over budget: no second, equally slow try
        _solve_seconds[k] = best
    return _solve_seconds[k]


def dense_newton_pays(size: int, budget: float | None = None) -> bool:
    """Whether a dense solve of ``size`` unknowns fits :data:`DENSE_SOLVE_BUDGET` here.

    Probes this host's numpy at growing sizes (250, doubling, then ``size``
    rounded up to 100) and stops as soon as one probe is over budget or a
    cubic extrapolation from a probe already fits (cubic is pessimistic:
    larger solves use more threads). The probes cost at most a few times the
    budget, once per process; an oversubscribed BLAS shows up here as slow
    solves, and then ``auto`` uses dynamic relaxation.
    """
    budget = DENSE_SOLVE_BUDGET if budget is None else budget
    if size > DENSE_LIMIT:
        return False
    target = max(100, -(-int(size) // 100) * 100)
    p = min(250, target)
    while True:
        t = dense_solve_seconds(p)
        if t > budget:
            return False
        if p >= target or t * (target / p) ** 3 <= budget:
            return True
        p = target if 2 * p >= target else 2 * p


def blas_threads(limit: int | None = None):
    """Context manager capping BLAS threads (threadpoolctl, if installed; else no-op).

    Scoped, not global: nothing is set at import and the previous limits come
    back on exit, so code around :func:`formrelax.relax` keeps its own setting.
    """
    import contextlib
    limit = DENSE_THREADS if limit is None else limit
    ctl = _controller()
    if ctl is None:
        return contextlib.nullcontext()
    blas = [lib for lib in ctl.lib_controllers if lib.user_api == "blas"]
    if not blas or max(lib.num_threads for lib in blas) <= limit:
        return contextlib.nullcontext()
    return ctl.limit(limits=limit, user_api="blas")


_ctl = []


def _controller():
    if not _ctl:
        try:
            from threadpoolctl import ThreadpoolController
            _ctl.append(ThreadpoolController())
        except Exception:  # threadpoolctl missing or too old
            _ctl.append(None)
    return _ctl[0]


def skew(v: np.ndarray) -> np.ndarray:
    """Cross product matrices ``[v]_x`` (``[v]_x w = v x w``), shape (k, 3, 3)."""
    k = len(v)
    out = np.zeros((k, 3, 3))
    out[:, 0, 1], out[:, 0, 2] = -v[:, 2], v[:, 1]
    out[:, 1, 0], out[:, 1, 2] = v[:, 2], -v[:, 0]
    out[:, 2, 0], out[:, 2, 1] = -v[:, 1], v[:, 0]
    return out


def block_coo(ri: np.ndarray, ci: np.ndarray, blocks: np.ndarray):
    """COO triplets for 3x3 ``blocks`` at particle rows ``ri`` and columns ``ci``."""
    a = np.arange(3)
    rows = (3 * ri[:, None, None] + a[None, :, None]).repeat(3, axis=2)
    cols = (3 * ci[:, None, None] + a[None, None, :]).repeat(3, axis=1)
    return rows.reshape(-1), cols.reshape(-1), blocks.reshape(-1)


def pair_blocks(i: np.ndarray, j: np.ndarray, B: np.ndarray):
    """Jacobian of a two-particle element whose force on ``i`` is ``f(x_j - x_i)``: [[-B, B], [B, -B]]."""
    return block_coo(np.concatenate([i, i, j, j]), np.concatenate([i, j, i, j]),
                     np.concatenate([-B, B, B, -B]))


# ---------------------------------------------------------------------------
# finite differences with a colouring
# ---------------------------------------------------------------------------

class _FDPlan:
    """Sparsity pattern and colouring for the goals without an analytic Jacobian."""

    def __init__(self, goals, n):
        self.goals = goals
        pairs = []
        for g in goals:
            st = np.asarray(g.stencil(), dtype=np.intp)
            if st.size == 0:
                continue
            st = st.reshape(len(st), -1)
            k = st.shape[1]
            for a in range(k):
                for b in range(k):
                    pairs.append(np.column_stack([st[:, a], st[:, b]]))
        if pairs:
            p = np.unique(np.concatenate(pairs), axis=0)
        else:
            p = np.zeros((0, 2), dtype=np.intp)
        self.rows, self.cols = p[:, 0], p[:, 1]  # force on rows depends on cols
        # adjacency (symmetric for every stencil above)
        order = np.argsort(self.cols, kind="stable")
        cs, rs = self.cols[order], self.rows[order]
        indptr = np.searchsorted(cs, np.arange(n + 1))
        colour = -np.ones(n, dtype=np.intp)
        involved = np.unique(cs)
        nbr = [rs[indptr[v]:indptr[v + 1]] for v in range(n)]
        for v in involved:
            first = nbr[v]
            second = np.concatenate([nbr[u] for u in first]) if len(first) else first
            used = colour[second]
            used = set(used[used >= 0].tolist())
            c = 0
            while c in used:
                c += 1
            colour[v] = c
        self.colour = colour
        self.ncolours = int(colour.max()) + 1 if len(involved) else 0
        self.by_colour = [np.nonzero(colour == c)[0] for c in range(self.ncolours)]
        self.pair_colour = colour[self.cols]

    def forces(self, x):
        f = np.zeros_like(x)
        s = np.zeros(len(x))
        for g in self.goals:
            g.accumulate(x, f, s)
        return f

    def coo(self, x, h):
        rows, cols, vals = [], [], []
        for c in range(self.ncolours):
            verts = self.by_colour[c]
            sel = self.pair_colour == c
            pr, pc = self.rows[sel], self.cols[sel]
            for d in range(3):
                xp = x.copy()
                xp[verts, d] += h
                xm = x.copy()
                xm[verts, d] -= h
                df = (self.forces(xp) - self.forces(xm)) / (2.0 * h)
                for e in range(3):
                    rows.append(3 * pr + e)
                    cols.append(3 * pc + d)
                    vals.append(df[pr, e])
        if not rows:
            return np.zeros(0, np.intp), np.zeros(0, np.intp), np.zeros(0)
        return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)


class NewtonSolver:
    """Builds and solves the bordered Newton system for one :func:`relax` call."""

    def __init__(self, goals, n, x, fixed, slide_idx, slide_P, con_goals, linear_solver="auto"):
        self.n = n
        self.goals = goals
        self.con_goals = con_goals
        analytic, fd = [], []
        self.available = True
        for g in goals:
            if type(g).jacobian is not _base_jacobian:
                analytic.append(g)
            elif g.stencil() is not None:
                fd.append(g)
            else:
                self.available = False
                self.reason = f"{type(g).__name__} has neither jacobian() nor stencil()"
        self.analytic = analytic
        self.fd = _FDPlan(fd, n) if fd else None
        span = float(np.ptp(x, axis=0).max()) if n else 1.0
        self.h = 6e-6 * (span if span > 0.0 else 1.0)
        self.linear_solver = linear_solver
        if linear_solver not in ("auto", "scipy", "dense"):
            raise ValueError("linear_solver must be 'auto', 'scipy' or 'dense'")
        if linear_solver == "scipy" and _sp is None:
            raise ImportError("linear_solver='scipy' needs scipy")

        # Degrees of freedom: 3 per free particle, the allowed directions of a
        # sliding one, none for a fixed one. T maps reduced to full (3N, ndof).
        trow, tcol, tval = [], [], []
        k = 0
        sliding = np.zeros(n, dtype=bool)
        if len(slide_idx):
            sliding[slide_idx] = True
        free = np.nonzero(~fixed & ~sliding)[0]
        nf = len(free)
        trow.append((3 * free[:, None] + np.arange(3)).reshape(-1))
        tcol.append(np.arange(3 * nf))
        tval.append(np.ones(3 * nf))
        k = 3 * nf
        for p, P in zip(slide_idx, slide_P) if len(slide_idx) else []:
            w, V = np.linalg.eigh(P)
            basis = V[:, w > 0.5]
            for b in basis.T:
                trow.append(3 * p + np.arange(3))
                tcol.append(np.full(3, k))
                tval.append(b)
                k += 1
        self.ndof = k
        self.fixed_idx = np.nonzero(fixed)[0]
        self.slide_idx = np.asarray(slide_idx, dtype=np.intp) if len(slide_idx) else np.zeros(0, np.intp)
        self.slide_P = slide_P if len(slide_idx) else np.zeros((0, 3, 3))
        # Goals that hold particles with springs (soft anchors) make every
        # rigid motion stiff, so no gauge is needed (or allowed).
        self.soft_support = any(getattr(g, "supports", False) and getattr(g, "strength", None) is not None
                                for g in goals)
        self.T = (np.concatenate(trow), np.concatenate(tcol), np.concatenate(tval))
        if not _have_any(self.T):
            self.available = False
            self.reason = "nothing can move"
        size = self.ndof + 6 + 4 * len(con_goals)
        if self.available and _sp is None and size > DENSE_LIMIT:
            self.available = False
            self.reason = f"{self.ndof} unknowns without scipy (dense limit {DENSE_LIMIT})"
        if not hasattr(self, "reason"):
            self.reason = ""

    # -- Jacobian -------------------------------------------------------------

    def jacobian(self, x, multipliers):
        rows, cols, vals, low = [], [], [], []
        for g in self.analytic:
            out = g.jacobian(x)
            if out is None:
                continue
            r, c, v = out[:3]
            rows.append(r)
            cols.append(c)
            vals.append(v)
            if len(out) > 3:
                low.extend(out[3])
        if self.fd is not None:
            r, c, v = self.fd.coo(x, self.h)
            rows.append(r)
            cols.append(c)
            vals.append(v)
        k = 0
        for g in self.con_goals:
            kk = len(np.asarray(g.constraint(x)[0]).reshape(-1))
            out = g.constraint_hessian(x, multipliers[k:k + kk])
            k += kk
            if out is not None:
                rows.append(out[0])
                cols.append(out[1])
                vals.append(out[2])
        if rows:
            rows, cols, vals = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
        else:
            rows, cols, vals = np.zeros(0, np.intp), np.zeros(0, np.intp), np.zeros(0)
        return rows, cols, vals, low

    def _free_rigid_modes(self, x, rows, cols, vals, low):
        """Rigid motions that the supports allow and no goal resists, (k, N, 3).

        A candidate must keep every hard anchor still and every exact sliding
        particle on its line or plane. Goals whose forces do not turn with
        the body (``Goal.turns_with_body = False``: loads, gravity) resist
        rotations: a chain hanging from two anchors can swing about the
        anchor axis, but gravity makes that a real, stiff motion, which must
        not be gauged away. Translations stay free for them (constant forces).
        """
        modes = self._allowed_rigid_modes(x)
        fixed_dir = any(not getattr(g, "turns_with_body", True) for g in self.goals)
        return [g for g, w in modes if not (fixed_dir and np.abs(w).max() > 1e-12)]

    def _allowed_rigid_modes(self, x):
        """Rigid motions that every hard anchor and exact sliding support allows, [(g, w)]."""
        G = np.array(_rigid_modes(x - x.mean(axis=0)))  # (6, N, 3)
        W = np.vstack([np.zeros((3, 3)), np.eye(3)])  # angular velocity of each basis mode
        rows = [G[:, self.fixed_idx, :].reshape(6, -1)]
        if len(self.slide_idx):
            off = G[:, self.slide_idx, :] - np.einsum("kij,mkj->mki", self.slide_P, G[:, self.slide_idx, :])
            rows.append(off.reshape(6, -1))
        C = np.concatenate(rows, axis=1).T  # (constraints, 6)
        if C.shape[0] == 0:
            return [(G[k], W[k]) for k in range(6)]
        scale = np.abs(G).max()
        _, sv, Vt = np.linalg.svd(C, full_matrices=True)
        sv = np.concatenate([sv, np.zeros(6 - len(sv))])
        null = Vt[sv <= 1e-10 * max(scale, 1.0)]
        out = [(np.tensordot(c, G, axes=1), c @ W) for c in null]
        # A rotation about an axis every particle lies on (a straight cable between
        # two anchors) moves nothing: as a gauge row it would be zero and make the
        # bordered system singular (the stability check then silently failed).
        return [(g, w) for g, w in out if np.abs(g).max() > 1e-9 * max(scale, 1.0)]

    # -- step -------------------------------------------------------------------

    def direction(self, x, R, A, multipliers, rigid_weights=None, shift=None):
        """Newton step ``dx`` (N, 3) for residual ``R``, or None if the solve fails.

        ``A``: constraint gradients restricted to the allowed motions, (K, 3N), or None.
        ``rigid_weights``: per particle weights of the rigid mode force (free floating systems).
        """
        solve = self.factor(x, A, multipliers, rigid_weights, shift)
        return None if solve is None else solve(R)

    def factor(self, x, A, multipliers, rigid_weights=None, shift=None, many=False, regularize=True, jac=None):
        """Factorise the bordered system at ``x``; returns ``solve(R) -> dx`` (or None on failure).

        ``solve(R)`` returns the ``dx`` (N, 3) with ``(J - shift) dx + borders = -R`` on the
        allowed motions (``None`` if that solve fails). ``many``: several right hand sides
        will follow (the dense path then inverts once instead of solving each time).
        ``regularize=False``: no ``eps I`` for a singular gauge (the caller's
        ``shift`` already makes the matrix regular), so no refinement either.
        ``jac``: :meth:`jacobian` at ``x``, if the caller has it already.
        """
        n, N3 = self.n, 3 * self.n
        rows, cols, vals, low = self.jacobian(x, multipliers) if jac is None else jac
        if shift is not None:
            # J - M: the implicit (pseudo-transient) step's mass term, one
            # number or one 3x3 block per particle.
            shift = np.asarray(shift, float)
            if shift.ndim == 1:
                d3 = np.arange(N3)
                rows = np.concatenate([rows, d3])
                cols = np.concatenate([cols, d3])
                vals = np.concatenate([vals, -np.repeat(shift, 3)])
            else:
                ii = np.arange(n)
                r2, c2, v2 = block_coo(ii, ii, -shift)
                rows = np.concatenate([rows, r2])
                cols = np.concatenate([cols, c2])
                vals = np.concatenate([vals, v2])
        tr, tc, tv = self.T
        ndof = self.ndof
        borders_c, borders_r = [], []  # columns added to J (force side), rows (motion side), full length
        for u, w in low:
            borders_c.append(np.asarray(u, float).reshape(-1))
            borders_r.append(np.asarray(w, float).reshape(-1))
        nlow = len(low)
        if A is not None and len(A):
            for a in A:
                borders_c.append(a)
                borders_r.append(a)
        gauge = False
        if rigid_weights is not None:
            # Free body: the six rigid motions; their forces m g are what the
            # dynamic relaxation's rigid mode removal takes out, and the step
            # carries no momentum or angular momentum (sum m dx = 0,
            # sum m d x dx = 0), like dynamic relaxation's own motion.
            m = rigid_weights
            cm = (m[:, None] * x).sum(axis=0) / m.sum()
            for g in _rigid_modes(x - cm):
                borders_c.append((m[:, None] * g).reshape(-1))
                borders_r.append((m[:, None] * g).reshape(-1))
            gauge = True
        elif not self.soft_support:
            # Held, but maybe not in every direction: a half balloon whose cut
            # slides on its mirror plane can still move within that plane.
            # Those rigid motions leave the equations singular; fix the gauge
            # (no step along them) like for a free body.
            for g in self._free_rigid_modes(x, rows, cols, vals, low):
                borders_c.append(g.reshape(-1))
                borders_r.append(g.reshape(-1))
                gauge = True
        nb = len(borders_c)
        size = ndof + nb
        if _sp is not None and self.linear_solver != "dense":
            J = _sp.csr_matrix((vals, (rows, cols)), shape=(N3, N3))
            T = _sp.csr_matrix((tv, (tr, tc)), shape=(N3, ndof))
            Jr = (T.T @ J @ T).tocsr()
            Bc = T.T @ np.array(borders_c).T if nb else np.zeros((ndof, 0))
            Br = (T.T @ np.array(borders_r).T).T if nb else np.zeros((0, ndof))
            D = np.zeros((nb, nb))
            D[np.arange(nlow), np.arange(nlow)] = -1.0
            # The borders are dense (a volume gradient, rigid motions), so they go
            # into a Schur complement instead of the sparse factorisation. A free
            # body's Jr is singular along its rigid motions (which the borders
            # remove): factorise Jr + eps I and refine against the exact system.
            eps = 0.0
            if gauge and regularize:
                eps = 1e-8 * float(np.abs(Jr.diagonal()).mean() or 1.0)
            Jc = (Jr + eps * _sp.identity(ndof, format="csr")).tocsc()

            def apply_K(z):
                return np.concatenate([Jr @ z[:ndof] + Bc @ z[ndof:], Br @ z[:ndof] + D @ z[ndof:]])

            try:
                with np.errstate(all="ignore"):
                    lu = _spla.splu(Jc, permc_spec="MMD_AT_PLUS_A")
                    if nb:
                        Y = lu.solve(np.ascontiguousarray(Bc))
                        Sinv = np.linalg.inv(D - Br @ Y)
            except Exception:
                return None

            def approx(b):
                y = lu.solve(b[:ndof])
                if not nb:
                    return y
                sv = Sinv @ (b[ndof:] - Br @ y)
                return np.concatenate([y - Y @ sv, sv])

            def solve(R):
                b = np.concatenate([-(T.T @ np.asarray(R, float).reshape(-1)), np.zeros(nb)])
                try:
                    with np.errstate(all="ignore"):
                        sol = approx(b)
                        if eps:
                            bn = np.linalg.norm(b)
                            for _ in range(20):
                                res = b - apply_K(sol)
                                if np.linalg.norm(res) <= 1e-13 * bn:
                                    break
                                sol = sol + approx(res)
                except Exception:
                    return None
                if not np.all(np.isfinite(sol)):
                    return None
                return (T @ sol[:ndof]).reshape(n, 3)

            return solve
        if size > DENSE_LIMIT:
            return None
        # Reduce the triplets through T directly (each full coordinate maps to at
        # most three reduced ones) instead of forming T.T @ J @ T with dense
        # matrices: that product cost 2 to 3 times the solve itself.
        tcol, tval = self._tmap()
        K = np.zeros((size, size))
        if len(rows):
            rr, cr = tcol[rows], tcol[cols]  # (nnz, 3)
            vr = vals[:, None, None] * tval[rows][:, :, None] * tval[cols][:, None, :]
            keep = vr != 0.0
            flat = (rr[:, :, None] * size + cr[:, None, :])[keep]
            K.reshape(-1)[:] += np.bincount(flat, weights=vr[keep], minlength=size * size)
        if nb:
            K[:ndof, ndof:] = self._reduce(np.array(borders_c)).T
            K[ndof:, :ndof] = self._reduce(np.array(borders_r))
            if nlow:
                K[ndof + np.arange(nlow), ndof + np.arange(nlow)] = -1.0
        Kinv = None
        if many:
            try:
                Kinv = np.linalg.inv(K)
            except np.linalg.LinAlgError:
                return None
        T = _sp_free_T(tr, tc, tv, N3, ndof)

        def solve(R):
            rhs = np.zeros(size)
            rhs[:ndof] = -self._reduce(np.asarray(R, float).reshape(1, -1))[0]
            try:
                sol = Kinv @ rhs if Kinv is not None else np.linalg.solve(K, rhs)
            except np.linalg.LinAlgError:
                return None
            if not np.all(np.isfinite(sol)):
                return None
            return T(sol[:ndof]).reshape(n, 3)

        return solve

    def _tmap(self):
        """T as padded per-row lists: reduced columns (3N, 3) and values (zero padding)."""
        if getattr(self, "_tm", None) is None:
            tr, tc, tv = self.T
            N3 = 3 * self.n
            order = np.argsort(tr, kind="stable")
            tr, tc, tv = tr[order], tc[order], tv[order]
            start = np.searchsorted(tr, tr)
            slot = np.arange(len(tr)) - start
            col = np.zeros((N3, 3), dtype=np.intp)
            val = np.zeros((N3, 3))
            col[tr, slot] = tc
            val[tr, slot] = tv
            self._tm = (col, val)
        return self._tm

    def _reduce(self, B):
        """``(T.T @ B.T).T`` for full length rows ``B`` (k, 3N) -> (k, ndof)."""
        col, val = self._tmap()
        out = np.zeros((len(B), self.ndof))
        for a in range(3):
            np.add.at(out, (slice(None), col[:, a]), B * val[:, a])
        return out

    # -- stability ----------------------------------------------------------------

    def stability(self, x, A, multipliers, rigid_weights, mass, nev=6, krylov=40, seed=0, sigma=-1e-9, jac=None):
        """Eigenvalues of ``J v = lambda M v`` on the allowed motions nearest zero.

        ``mass``: one fictitious mass per particle (``M``), which makes ``lambda``
        a growth rate per explicit step, independent of the force units. The
        motions are those of a Newton step: free directions, tangent to every
        held constraint, and (free floating) without rigid motion in the mass
        metric, i.e. the same motions dynamic relaxation makes.

        Shift and invert at (just left of) zero plus an Arnoldi iteration: the
        Ritz values of ``(J - sigma M)^-1 M`` with the largest magnitude are the
        eigenvalues nearest zero. For a stable equilibrium these are its
        rightmost ones (the softest modes), and an equilibrium that lost
        stability the generic way (a limit point or a bifurcation: a real
        eigenvalue through zero) has its unstable eigenvalues there too.
        The Jacobian is not symmetric (the membrane mesh control is not an
        energy gradient), so the eigenvalues can be complex and the real
        parts count, not the symmetric part (which is positive at stable
        states too; see :func:`formrelax.relax`).

        ``sigma``: the shift (default just left of zero). ``nev``: how many of
        the converged Ritz pairs with the largest magnitude to return (None:
        all converged ones). ``jac``: :meth:`jacobian` at ``x`` (computed if None).

        Returns ``(lam, modes)``: converged eigenvalues (complex, sorted by
        decreasing real part) and their modes ``(k, N, 3)`` (real parts), or
        ``None`` if the factorisation fails.
        """
        n = self.n
        mass = np.asarray(mass, float)
        # J - sigma M with sigma < 0 is regular along the rigid motions too, so
        # the gauge needs no eps regularisation (whose refinement converged
        # slowly here: 20 sweeps per solve on a soft 2562 vertex bubble).
        solve = self.factor(x, A, multipliers, rigid_weights, shift=sigma * mass, many=True, regularize=False,
                            jac=jac)
        if solve is None:
            return None
        Mv = np.repeat(mass, 3)

        def op(v):
            dx = solve(-(Mv * v).reshape(n, 3))
            if dx is None:
                raise np.linalg.LinAlgError("stability solve failed")
            return dx.reshape(-1)

        rng = np.random.default_rng(seed)
        try:
            q = op(rng.standard_normal(3 * n))
        except np.linalg.LinAlgError:
            return None
        dim = int(np.count_nonzero(np.abs(q) > 0))
        m = max(1, min(krylov, self.ndof - 1, dim))
        V = np.zeros((m + 1, 3 * n))
        H = np.zeros((m + 1, m))
        nq = np.linalg.norm(q)
        if not np.isfinite(nq) or nq == 0.0:
            return None
        V[0] = q / nq
        k = m
        for j in range(m):
            try:
                w = op(V[j])
            except np.linalg.LinAlgError:
                return None
            for _ in range(2):  # full reorthogonalisation, twice
                h = V[:j + 1] @ w
                w -= h @ V[:j + 1]
                H[:j + 1, j] += h
            H[j + 1, j] = np.linalg.norm(w)
            if H[j + 1, j] <= 1e-14 * np.abs(H[:j + 2, j]).max():
                k = j + 1  # invariant subspace: the Ritz values are exact
                break
            V[j + 1] = w / H[j + 1, j]
        theta, Y = np.linalg.eig(H[:k, :k])
        Y /= np.linalg.norm(Y, axis=0)
        resid = np.abs(H[k, k - 1] * Y[k - 1]) if k == m else np.zeros(k)
        # Ritz values at roundoff size (an invariant subspace marks every
        # residual zero) would map to eigenvalues of 1e16: not eigenvalues.
        good = (resid <= 1e-6 * np.abs(theta)) & (np.abs(theta) > 1e-10 * np.abs(theta).max())
        order = np.argsort(-np.abs(theta))
        order = [i for i in order if good[i]][:nev]
        lam = sigma + 1.0 / theta[order]
        modes = np.real(np.einsum("ji,jk->ik", Y[:, order], V[:k])).reshape(-1, n, 3)
        by = np.argsort(-lam.real)
        return lam[by], modes[by]


def _rigid_modes(d):
    """The six rigid motions (3 translations, 3 rotations about the origin of ``d``), shape (6, N, 3)."""
    n = len(d)
    out = [np.tile(e, (n, 1)) for e in np.eye(3)]
    out += [np.cross(e, d) for e in np.eye(3)]
    return out


def _sp_free_T(tr, tc, tv, N3, ndof):
    """``z -> T @ z`` without a dense T."""
    def apply(z):
        return np.bincount(tr, weights=tv * z[tc], minlength=N3)
    return apply


def _have_any(T):
    return len(T[0]) > 0


from .goals.base import Goal as _Goal  # noqa: E402

_base_jacobian = _Goal.jacobian
