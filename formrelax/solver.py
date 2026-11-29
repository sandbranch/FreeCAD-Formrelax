"""Dynamic relaxation with kinetic damping.

Why this method (and not position-based dynamics)
-------------------------------------------------
FormRelax is for form finding, where the answer we want is the *static
equilibrium*: the shape at which every free particle's residual force is
zero. Dynamic relaxation (DR) works directly on those residual forces. It
treats the structure as a fictitious mass-spring system, steps it forward
in time, and stops when the residual is below a tolerance, so the
convergence test is literally "forces balance to within ``tol``". The
result is therefore the equilibrium of the stated goals, independent of
the time step, the fictitious masses or the damping, which only affect
how fast we get there.

Position-based dynamics (Mueller et al.) projects constraints one at a
time. It is fast and very stable for interactive animation, but its
converged state depends on the iteration count and constraint ordering;
stiffness is implicit in the iteration count rather than a physical
parameter, and mixing hard constraints with external loads (gravity on a
chain) does not converge to the true force equilibrium unless extended
(XPBD). For "does this match the analytical catenary" accuracy, DR is the
better fit, which is why the plan recommends it.

Kinetic damping (Cundall; Barnes, "Form finding and analysis of tension
structures by dynamic relaxation", 1999) is chosen over viscous damping
because it needs no damping coefficient to tune: the undamped system
oscillates, and whenever the total kinetic energy passes a peak (the
system is near an energy minimum along its current path) all velocities
are zeroed and the particles are moved back to the estimated peak
position. Viscous damping (as used by COMPAS's ``dr_numpy``) needs a
problem-dependent coefficient to converge quickly.

Algorithm (per iteration, everything vectorised over particles)
---------------------------------------------------------------
1. Residual ``R = sum of goal forces`` and stiffness bound ``S_i``.
2. Fictitious mass ``m_i = mass_factor * dt^2 * S_i``. ``S_i`` sums the
   largest eigenvalue of each element stiffness touching particle ``i``,
   so by Gershgorin the global stiffness eigenvalues seen by particle
   ``i`` are below ``2 S_i``, and the leapfrog stability limit
   ``dt <= sqrt(2 m / lambda_max)`` holds for ``mass_factor >= 1``.
3. Leapfrog: ``v += dt * R / m``; ``x += dt * v`` (free particles only).
   Exactly fixed particles get zero force and velocity; particles on a
   sliding line or plane keep only the components along it, so they never
   leave it (the discarded component is the support reaction).
4. Exact global constraints (``Goal.constraint``, e.g. a held volume):
   after every move the free particles are pulled back onto ``c(x) = 0``
   by Newton steps along the constraint gradients, and the residual and
   velocities lose their components along those gradients (the removed
   force is the Lagrange multiplier, such as the pressure holding a
   volume). The multipliers go back to the goal, which adds their
   geometric stiffness to the mass estimate.
5. A system nothing holds (``rigid="auto"``): the residual loses the
   part that would accelerate it as a rigid body, so a net force or
   torque before equilibrium cannot set it drifting.
6. If the new velocities carry less kinetic energy than the previous
   ones: kinetic-damping reset. Move back to Barnes' estimated peak
   (with our step indexing this is the midpoint of the last move,
   ``x - 0.5 dt v``), zero the velocities and restart there with a half
   step.

Newton steps (``method="newton"``, the default ``"auto"`` when it pays)
------------------------------------------------------------------------
Dynamic relaxation needs about ``sqrt(stiffest / softest)`` iterations;
a near-inextensible chain (100 links, EA = 1e5 x weight) took 232 000.
The Newton path replaces the explicit steps by implicit ones, ``(M / tau
- J) dx = R`` (pseudo-transient continuation, Kelley and Keyes 1998) with
the fictitious masses as ``M``: small ``tau`` is a short step along the
overdamped fictitious motion (so it heads for the same stable equilibrium
dynamic relaxation finds), and ``tau`` grows as the residual falls, which
turns the step into Newton's. Each step must lower the mass weighted
residual norm, or, when every goal is variational (its force is minus the
gradient of its energy) and the system is held, the total energy (short
backtracking, then a smaller ``tau``); after a run of failures dynamic
relaxation finishes the job. A held volume far from its target is first
reached by a smooth bulge (the volume gradient smoothed by a graph
Laplacian), not a plateau. Constraints, sliding
supports, held volumes and free floating bodies enter as in the steps
above (see :mod:`formrelax.newton`). The stopping test is unchanged.

Stability (``stability="auto"``)
--------------------------------
Newton steps converge to the equilibrium nearby, stable or not; dynamic
relaxation leaves unstable ones, since it follows the fictitious motion.
So after Newton converges the solver checks the eigenvalues of
``J v = lambda M v`` nearest zero and, shifted to the right, any with a
positive real part further out; if one has a positive real part it
pushes the state along the unstable modes and lets dynamic relaxation
find a stable equilibrium (see the ``stability`` parameter).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import functools
import inspect

import numpy as np


@dataclass
class Result:
    """Outcome of :func:`relax`."""

    positions: np.ndarray
    converged: bool
    iterations: int
    residual: float  #: max residual force magnitude over free particles (allowed directions only for sliding ones)
    resets: int  #: number of kinetic-damping resets
    history: list = field(default_factory=list)  #: residual per iteration if requested
    newton_steps: int = 0  #: accepted Newton steps; each also counts as an iteration
    #: Stability of the final state (see ``relax(stability=...)``): True, False, or None when not checked.
    stable: bool | None = None
    #: Largest real part of the computed eigenvalues of ``J v = lambda M v`` on the allowed motions
    #: (fictitious masses ``M``): a growth rate per explicit step, negative when stable. None when not checked.
    stability_eig: float | None = None
    escapes: int = 0  #: times an unstable equilibrium was left along its unstable modes


def _evaluate(goals, x, n, block=None):
    force = np.zeros((n, 3))
    stiffness = np.zeros(n)
    for g in goals:
        if block is not None and g.block_stiffness:
            g.accumulate_block(x, force, stiffness, block)
        else:
            g.accumulate(x, force, stiffness)
    return force, stiffness


class _Masses:
    """Fictitious masses: one scalar per particle, or a 3x3 block per particle.

    ``inv(R)`` is ``M^-1 R`` restricted to the allowed motions,
    ``energy(v)`` the kinetic energy and ``scalar`` a positive weight per
    particle for the rigid mode removal.
    """

    def __init__(self, scalar, block_inv=None, block=None):
        self.scalar = scalar
        self.block_inv = block_inv
        self.block = block

    def inv(self, R):
        if self.block_inv is None:
            return R / self.scalar[:, None]
        return np.einsum("kij,kj->ki", self.block_inv, R)

    def energy(self, v):
        if self.block is None:
            return 0.5 * float(np.sum(self.scalar * np.sum(v * v, axis=1)))
        return 0.5 * float(np.einsum("ki,kij,kj->", v, self.block, v))


def _relax(
    system,
    tol: float = 1e-8,
    max_iter: int = 100_000,
    dt: float = 1.0,
    mass_factor: float = 1.0,
    record_history: bool = False,
    callback=None,
    inplace: bool = False,
    rigid="auto",
    masses="scalar",
    block_floor=1e-3,
    method="auto",
    tau0=1e3,
    linear_solver="auto",
    stability="auto",
    max_escapes=3,
    escape_size=1e-3,
    escape="push",
) -> Result:
    """Relax ``system`` to static equilibrium.

    Parameters
    ----------
    system : formrelax.core.ParticleSystem
    tol : float
        Stop when the largest residual force on any free particle is below
        this (absolute, in the same force units as the goals).
    max_iter : int
    dt : float
        Fictitious time step. With masses scaled from stiffness it only
        sets the scale of the fictitious masses; 1.0 is conventional.
    mass_factor : float
        Safety factor on the fictitious masses (>= 1 is stable in theory;
        raise it if a strongly nonlinear problem diverges).
    record_history : bool
        Store the residual at every iteration in ``Result.history``.
    callback : callable, optional
        ``callback(iteration, positions, residual)``; return True to stop.
    inplace : bool
        Write the final positions back into ``system.positions``.
    rigid : ``"auto"``, bool
        Remove the force that would accelerate the system as a rigid body
        (its net force and torque) from the residual. ``"auto"``: only when nothing holds
        the system (no fixed or sliding particle, no goal with
        ``supports = True`` such as an anchor), e.g. a free floating
        bubble. A body with unbalanced loads (gravity and no support) then
        relaxes in its accelerating frame instead of falling away.
    masses : ``"block"`` or ``"scalar"``
        ``"block"``: goals that can (``LengthGoal``, ``CableGoal``) report
        a 3x3 stiffness block per particle instead of one number, and the
        fictitious mass of a particle becomes a 3x3 matrix. A stiff spring
        then makes a particle heavy only along the spring, not across it,
        so a nearly inextensible chain or net moves at the speed of its
        soft (tension) stiffness sideways. ``"scalar"``: one mass per
        particle from the largest eigenvalue (the default for dynamic
        relaxation). Block masses cut a 21x21 stiff cable net from 997 to
        118 iterations, but overshoot near a limit point (a spring balloon
        just below its limit pressure ran away), so they are opt-in for
        dynamic relaxation; Newton steps always use them for their mass term.
    block_floor : float
        Block mode: every block gets at least ``block_floor * trace`` in
        each direction, so a direction nothing resists (a slack spring
        sideways) still has some mass.
    method : ``"auto"``, ``"newton"`` or ``"dr"``
        ``"dr"``: dynamic relaxation only. ``"newton"``: implicit
        (pseudo-transient continuation) Newton steps, see
        :mod:`formrelax.newton`; if they stall, dynamic relaxation finishes.
        ``"auto"`` (default): Newton when scipy is installed (sparse
        solves) or the problem is small enough for dense numpy solves (one
        solve within ``newton.DENSE_SOLVE_BUDGET``, probed once on this
        host, see :func:`formrelax.newton.dense_newton_pays`), otherwise
        dynamic relaxation. Every
        method stops on the same test (largest residual force below
        ``tol``), so each result is an equilibrium of the goals; where that
        equilibrium is unique they agree (a free floating body's placement,
        a rigid motion nothing fixes, can still differ). Where several
        exist, Newton converges to whichever is near, stable or not (on an
        uneven closed mesh with the default membrane mesh control it once
        ended at a tangentially unstable vertex arrangement); the stability
        check below catches that and moves on to a stable one.
    tau0 : float
        Newton: first pseudo time step (in units of the explicit step).
    linear_solver : ``"auto"``, ``"scipy"`` or ``"dense"``
        Newton: sparse LU from scipy, or dense numpy.
    stability : ``"auto"``, True or False
        Check that the converged state is stable: the eigenvalues of
        ``J v = lambda M v`` (``J`` the force Jacobian on the allowed
        motions, ``M`` the dynamic relaxation masses) by shift and invert
        Arnoldi (:meth:`formrelax.newton.NewtonSolver.stability`), once
        shifted just left of zero (the softest modes) and, if that finds
        nothing unstable, once at ``PROBE_SIGMA`` = 1 (an unstable
        eigenvalue far from zero, which very soft stable modes can keep
        from converging in the first run).
        ``J`` is not symmetric (the membrane mesh control is not an energy
        gradient), so the test is on the real parts of its eigenvalues, not
        on its symmetric part, which is indefinite at stable states too (the
        OCC sphere test shows one). A real part above ``STABILITY_TOL``
        (1e-8, a growth rate per explicit step) is unstable: the state is
        pushed along the unstable modes (largest displacement ``escape_size``
        times the model's extent; first to the side where the instability
        weakens, judged from the energy's third derivative along the push,
        the other side if that runs away or comes back) and dynamic
        relaxation, which follows the fictitious motion and so leaves
        unstable states, carries on to a new equilibrium, which is checked
        again (at most ``max_escapes`` times). If no way out is found the
        unstable equilibrium is returned: ``converged`` True (it is an
        equilibrium), ``stable`` False. ``"auto"``
        (default): after Newton steps converged. True: also after dynamic
        relaxation. Reported in ``Result.stable``, ``Result.stability_eig``
        and ``Result.escapes``. Costs about one Jacobian plus two
        factorisations with 40 triangular solves each.
    max_escapes : int
        Unstable states to leave before reporting one as it is.
    escape_size : float
        Size of the push along the unstable modes, relative to the extent.
    escape : ``"push"`` or ``"restart"``
        How to leave the first unstable state. ``"push"`` (default): along
        its unstable modes, as above. ``"restart"``: dynamic relaxation from
        the starting shape, falling back to the push if that does not
        converge. Faster when Newton found a merely unstable mesh arrangement
        that dynamic relaxation from the start avoids (the OCC sphere bubble:
        6.9 s instead of 27 s), but where the start itself leads nowhere (a
        catenoid started on its unstable branch pinches off, a balloon beyond
        its unstable branch blows up) it costs a whole failed run first, so
        it is not the default.

    Notes
    -----
    Goals are bound to the system first, which resolves defaults such as
    ``LengthGoal(rest_lengths=None)`` from the starting geometry.
    """
    n = system.n
    goals = system.goals
    for g in goals:
        g.bind(system)

    x = system.positions.copy()
    fixed = system.fixed.copy()
    for g in goals:
        hf = g.hard_fixed()
        if hf is not None:
            idx, targets = hf
            fixed[idx] = True
            x[idx] = targets
    # Sliding (line/plane) constraints: put the particles on them now, then
    # keep only the allowed part of every force and velocity update.
    slide_idx, slide_P = [], []
    for g in goals:
        hp = g.hard_projection()
        if hp is None:
            continue
        idx, origins, P = hp
        keep = ~fixed[idx]
        idx, origins, P = idx[keep], origins[keep], P[keep]
        x[idx] = origins + np.einsum("kij,kj->ki", P, x[idx] - origins)
        slide_idx.append(idx)
        slide_P.append(P)
    if slide_idx:
        slide_idx = np.concatenate(slide_idx)
        slide_P = np.concatenate(slide_P)
        if len(np.unique(slide_idx)) != len(slide_idx):
            raise ValueError("a particle has more than one exact sliding constraint")
    free = ~fixed

    # Exact global equality constraints (VolumeGoal "constant").
    con_goals = [g for g in goals if g.constraint(x) is not None]
    con_counts = [len(np.asarray(g.constraint(x)[0]).reshape(-1)) for g in con_goals]

    def constrain_local(a):
        """Zero fixed rows and project sliding rows onto their allowed directions (in place)."""
        a[fixed] = 0.0
        if len(slide_idx):
            a[slide_idx] = np.einsum("kij,kj->ki", slide_P, a[slide_idx])
        return a

    def gather(xc):
        """Constraint values and their gradients restricted to the allowed motions, (K,), (K, 3N)."""
        cs, Gs = [], []
        for g in con_goals:
            c, G = g.constraint(xc)
            cs.append(np.asarray(c, dtype=float).reshape(-1))
            for Gk in np.asarray(G, dtype=float).reshape(-1, n, 3):
                Gs.append(constrain_local(Gk.copy()).reshape(-1))
        return np.concatenate(cs), np.array(Gs)

    def correct(xc):
        """Newton steps along the (allowed) constraint gradients back onto c = 0."""
        for _ in range(8):
            c, A = gather(xc)
            if np.abs(c).max() < 1e-13:
                break
            lam = np.linalg.solve(A @ A.T, -c)
            xc += (A.T @ lam).reshape(n, 3)

    def smooth_correct(xc):
        """Start far from a held constraint: move onto it smoothly, not along its raw gradient.

        A flat disk projected onto a hemisphere's volume along the volume gradient
        (area weighted vertex normals, all vertical) rises as a plateau with a
        vertical wall at the held rim. Here the gradient is first smoothed by
        ``(L + mu I)^-1`` (``L`` the graph Laplacian of the goals' stencils, held
        particles as zero boundary values), which turns the same lift into a
        smooth bulge (a paraboloid on a disk); :func:`correct` then finishes
        exactly. Skipped when the plain projection would move nothing by more
        than 1e-3 of the model's extent.
        """
        c, A = gather(xc)
        lam = np.linalg.solve(A @ A.T, -c)
        plain = (A.T @ lam).reshape(n, 3)
        span = float(np.ptp(xc, axis=0).max()) or 1.0
        if not np.sqrt((plain * plain).sum(axis=1)).max() > 1e-3 * span:
            return
        pairs = []
        for g in goals:
            st = g.stencil()
            if st is None:
                continue
            st = np.asarray(st, dtype=np.intp)
            if st.ndim != 2 or st.shape[1] < 2:
                continue
            for a_ in range(st.shape[1]):
                for b_ in range(st.shape[1]):
                    if a_ != b_:
                        pairs.append(st[:, [a_, b_]])
        if not pairs:
            return
        pr = np.unique(np.concatenate(pairs), axis=0)
        deg = np.bincount(pr[:, 0], minlength=n).astype(float)
        diag = deg + 1e-2  # mu: keeps a free floating body's Laplacian regular
        move = ~fixed

        def K(v):  # (L + mu I) v on the movable particles, zero on held ones
            out = diag[:, None] * v
            np.subtract.at(out, pr[:, 0], v[pr[:, 1]])
            out[~move] = 0.0
            return out

        def solve(b):  # Jacobi preconditioned conjugate gradients, (n, 3)
            b = b.copy()
            b[~move] = 0.0
            z = np.zeros_like(b)
            r = b.copy()
            y = r / diag[:, None]
            p_ = y.copy()
            ry = (r * y).sum()
            bn = np.sqrt((b * b).sum())
            for _ in range(5000):
                if np.sqrt((r * r).sum()) <= 1e-10 * bn:
                    break
                q = K(p_)
                al = ry / (p_ * q).sum()
                z += al * p_
                r -= al * q
                y = r / diag[:, None]
                ry, ry_old = (r * y).sum(), ry
                p_ = y + (ry / ry_old) * p_
            return z

        for _ in range(8):
            c, A = gather(xc)
            if np.abs(c).max() < 1e-13:
                break
            Z = np.array([constrain_local(solve(a.reshape(n, 3))).reshape(-1) for a in A])
            lam = np.linalg.solve(A @ Z.T, -c)
            xc += (Z.T @ lam).reshape(n, 3)

    # A system nothing holds (no fixed, sliding or anchoring goal) is relaxed
    # in its own rest frame: a net force or torque before equilibrium (the
    # projected membrane force is not an energy gradient) would otherwise set
    # it drifting or spinning, and kinetic damping would hardly ever reset.
    # The residual loses the force m (a + alpha x d) that would accelerate it
    # rigidly (fictitious masses m, d from the mass centre). Forces with zero
    # net force and torque are left exactly as they are, so self equilibrated
    # problems run exactly as before and equilibria do not change. (Removing
    # rigid modes from the velocities as well was tried: with masses that
    # change every step it lets a free balloon pick up a small rotation.)
    supported = bool(fixed.any()) or len(slide_idx) > 0 or any(getattr(g, "supports", False) for g in goals)
    use_rigid = (not supported) if rigid == "auto" else bool(rigid)

    def _rigid_frame(m, xc):
        M = m.sum()
        cm = (m[:, None] * xc).sum(axis=0) / M
        d = xc - cm
        r2 = (d * d).sum(axis=1)
        inertia = np.eye(3) * (m * r2).sum() - np.einsum("i,ij,ik->jk", m, d, d)
        return M, d, np.linalg.pinv(inertia)

    def derigid_force(R, m, xc):
        M, d, Iinv = _rigid_frame(m, xc)
        acc = R.sum(axis=0) / M
        alpha = Iinv @ np.cross(d, R).sum(axis=0)
        R -= m[:, None] * (acc + np.cross(alpha, d))
        return R

    state = {"A": None, "lam": np.zeros(0)}

    def project(a):
        """Remove the components along the current constraint gradients (in place)."""
        A = state["A"]
        if A is not None:
            flat = a.reshape(-1)
            flat -= A.T @ np.linalg.solve(A @ A.T, A @ flat)
        return a

    def constrain(a):
        return project(constrain_local(a))

    if method not in ("auto", "dr", "newton"):
        raise ValueError("method must be 'auto', 'dr' or 'newton'")
    has_block = any(g.block_stiffness for g in goals)
    use_block = masses == "block" and has_block
    if masses not in ("block", "scalar"):
        raise ValueError("masses must be 'block' or 'scalar'")
    eye = np.eye(3)

    def make_masses(stiffness, block):
        s = stiffness.copy()
        if block is None:
            # A free particle with no stiff goal (only loads, say) would get zero
            # mass; give it the largest mass present so it moves, but slowly.
            floor = s.max() if s.max() > 0.0 else 1.0
            s[s <= 0.0] = floor
            return _Masses(mass_factor * dt * dt * s)
        Mb = block + s[:, None, None] * eye
        tr = np.trace(Mb, axis1=1, axis2=2)
        empty = tr <= 0.0
        if empty.any():
            # As in scalar mode: nothing stiff touches it, give it the largest mass present.
            top = tr.max() if tr.max() > 0.0 else 3.0
            Mb[empty] = (top / 3.0) * eye
            tr[empty] = top
        Mb += (block_floor * tr)[:, None, None] * eye
        Mb *= mass_factor * dt * dt
        Minv = np.linalg.inv(Mb)
        Minv[fixed] = 0.0
        if len(slide_idx):
            P = slide_P
            Minv[slide_idx] = np.linalg.pinv(P @ Mb[slide_idx] @ P, hermitian=True)
        return _Masses(np.trace(Mb, axis1=1, axis2=2) / 3.0, Minv, Mb)

    def evaluate(xc):
        """Constrained residual and fictitious masses at ``xc``."""
        block = np.zeros((n, 3, 3)) if use_block else None
        R, S = _evaluate(goals, xc, n, block)
        constrain_local(R)
        if con_goals:
            _, A = gather(xc)
            state["A"] = A
            lam = -np.linalg.solve(A @ A.T, A @ R.reshape(-1))
            state["lam"] = lam
            k = 0
            for g, kk in zip(con_goals, con_counts):
                g.constraint_reaction(xc, lam[k:k + kk], S)
                k += kk
            project(R)
        m = make_masses(S, block)
        if use_rigid:
            derigid_force(R, m.scalar, xc)
            # The removed force can have a part along the constraint gradients,
            # which no motion relaxes; take it out again. A closed mesh's volume
            # gradient has no net force or torque, so R stays free of rigid parts.
            if con_goals:
                project(R)
        return R, m

    if con_goals:
        smooth_correct(x)
        correct(x)

    resets = 0
    history = []

    R, m = evaluate(x)
    residual = float(np.sqrt((R * R).sum(axis=1)).max()) if n else 0.0
    it = 0
    converged = residual < tol

    newton = None
    if method in ("newton", "auto"):
        from .newton import NewtonSolver, dense_newton_pays, have_scipy
        newton = NewtonSolver(goals, n, x, fixed, slide_idx, slide_P, con_goals, linear_solver)
        if not newton.available:
            newton = None
        elif method == "auto" and not have_scipy() and not dense_newton_pays(newton.ndof):
            newton = None  # dense numpy solves would cost more than they save
    if newton is not None and has_block and not use_block:
        # Newton (pseudo-transient) steps use block masses as their mass term:
        # heavy only along stiff members, so a stiff chain is not held back sideways.
        use_block = True
        R, m = evaluate(x)
    newton_steps = 0
    stopped = False

    def merit(Rc, w):
        # Residual norm weighted by inverse fictitious masses: a stiff member's
        # large force errors do not swamp the soft directions.
        return float(np.sqrt((w * (Rc * Rc).sum(axis=1)).sum()))

    def report():
        """History and callback after an iteration; True if the callback asks to stop."""
        nonlocal stopped
        if record_history:
            history.append(residual)
        if callback is not None and callback(it, x, residual):
            stopped = True
        return stopped

    def newton_phase():
        # Pseudo-transient continuation (Kelley and Keyes 1998): implicit
        # (backward Euler) steps of the overdamped fictitious motion
        # M dx/dt = R, i.e. (M / tau - J) dx = R. A small tau is a short,
        # safe, gradient-flow-like step that heads for the same stable
        # equilibrium dynamic relaxation finds; tau grows as the residual
        # falls (switched evolution relaxation), and for large tau the step
        # is Newton's, with its fast final convergence.
        nonlocal x, R, m, residual, converged, it, newton_steps
        tau = float(tau0)
        fails = 0
        # When every goal's force is minus the gradient of its energy, a step that
        # lowers the total energy is accepted too, even if the residual rose.
        # From a flat, unstressed CST sheet the residual is a poor guide: lifting
        # the sheet lowers the out of plane residual only at third order, while
        # the in-plane forces the lift creates before the next step relaxes them
        # raise it at second order, so residual-only steps crept (Hencky disc,
        # 217 nodes: 127 iterations, 3.7 s); the energy falls along the lift
        # (11 steps, 0.35 s). Same for the stiff chain (758 -> 25 steps).
        # Not for free floating systems (the rigid mode removal takes a
        # non-gradient part out of the forces) or non-variational goals (the
        # membrane with mesh control).
        variational = not use_rigid and all(getattr(g, "variational", False) for g in goals)

        def energy(xc):
            return sum(g.energy(xc) for g in goals)

        E0 = energy(x) if variational else 0.0
        while not converged and it < max_iter:
            it += 1
            A = state["A"] if con_goals else None
            w = 1.0 / m.scalar
            phi0 = merit(R, w)
            d = None
            try:
                with np.errstate(all="ignore"):
                    d = newton.direction(x, R, A, state["lam"], m.scalar if use_rigid else None,
                                         shift=(m.block if m.block is not None else m.scalar) / tau)
            except (np.linalg.LinAlgError, FloatingPointError, ValueError):
                d = None
            ok = False
            if d is not None:
                # Short backtracking along the step first (stiff members make a
                # full step overshoot), then a smaller tau if that fails.
                for alpha in (1.0, 0.5, 0.25, 0.125):
                    xt = x.copy()
                    xt[free] += alpha * d[free]
                    try:
                        with np.errstate(all="ignore"):
                            if con_goals:
                                correct(xt)
                            Rt, mt = evaluate(xt)
                        phi = merit(Rt, w)
                        ok = bool(np.all(np.isfinite(Rt))) and phi < phi0
                        if variational and not ok and np.all(np.isfinite(Rt)):
                            Et = energy(xt)
                            ok = Et < E0
                    except (np.linalg.LinAlgError, FloatingPointError):
                        ok = False
                    if ok:
                        break
            if ok:
                x, R, m = xt, Rt, mt
                if variational:
                    E0 = energy(x)
                newton_steps += 1
                fails = 0
                # Switched evolution relaxation, but at least 4x per full accepted step.
                if alpha < 1.0:
                    # The step had to be cut: the linear model holds only over a
                    # fraction of it, so the pseudo time step shrinks with it
                    # (kept at alpha = 1/2) instead of growing. Growing it anyway
                    # crept: a flattened gas bubble inflating (162 vertices, z
                    # squashed to 0.1) took 38 Newton steps, most cut to 1/8,
                    # then 1079 DR iterations, 4.4 s; now 13 steps, 0.7 s.
                    tau = tau * 2.0 * alpha
                else:
                    tau = min(tau * max(4.0, phi0 / max(phi, 1e-300)), 1e16)
            else:
                fails += 1
                tau *= 0.25
                R, m = evaluate(x)
                if fails > 12:
                    break  # give the rest to dynamic relaxation
            residual = float(np.sqrt((R * R).sum(axis=1)).max())
            if report():
                return
            converged = residual < tol

    def dr_phase(diverge_span=None, limit=None):
        """Dynamic relaxation from rest at ``x``, up to iteration ``limit``
        (default ``max_iter``); stops early (returning ``"diverged"``) when
        the residual is not finite or the model's extent passes ``diverge_span``."""
        nonlocal x, R, m, residual, converged, it, resets
        # First step is a half step (leapfrog start from rest).
        v = 0.5 * dt * m.inv(R)
        v[fixed] = 0.0
        ke_prev = 0.0
        end = max_iter if limit is None else min(limit, max_iter)
        while not converged and it < end:
            it += 1
            x[free] += dt * v[free]
            if con_goals:
                correct(x)
            R_new, m = evaluate(x)
            v_new = v + dt * m.inv(R_new)
            constrain(v_new)
            ke = m.energy(v_new)

            if ke < ke_prev:
                # Kinetic energy peak passed somewhere in the last step: reset.
                # Barnes' peak estimate x* = x(t+2) - 1.5 dt v(t+3/2) + 0.5 dt^2 R(t+1) / m,
                # with x(t+2) not yet taken, reduces exactly to x(t+1) - 0.5 dt v(t+1/2).
                x[free] -= 0.5 * dt * v[free]
                if con_goals:
                    correct(x)
                R, m = evaluate(x)
                v = 0.5 * dt * m.inv(R)
                v[fixed] = 0.0
                ke_prev = 0.0
                resets += 1
            else:
                v, R, ke_prev = v_new, R_new, ke

            residual = float(np.sqrt((R * R).sum(axis=1)).max())
            if report():
                return None
            converged = residual < tol
            if diverge_span is not None and (not np.isfinite(residual)
                                             or not float(np.ptp(x, axis=0).max()) <= diverge_span):
                return "diverged"
        return None

    x_start = x.copy()
    if newton is not None:
        newton_phase()
        if not converged and not stopped:
            # Dynamic relaxation takes over, with its own masses again.
            use_block = masses == "block" and has_block
            R, m = evaluate(x)
    if not stopped:
        dr_phase()

    # Stability: Newton converges to whichever equilibrium is near, stable or
    # not. Check the converged state (eigenvalues of J v = lambda M v nearest
    # zero, see NewtonSolver.stability); if it is unstable, push it along the
    # unstable modes and let dynamic relaxation (which follows the actual
    # fictitious motion and so leaves unstable states) find a stable one.
    # (Handing back to Newton once the residual had dropped 1e3 or 1e5 below
    # its peak was tried: on the OCC sphere it only added time, 25 s -> 32 s,
    # since the stable state there has a very soft mode.)
    stable = None
    stability_eig = None
    escapes = 0
    if escape not in ("push", "restart"):
        raise ValueError("escape must be 'push' or 'restart'")
    if stability not in ("auto", True, False):
        raise ValueError("stability must be 'auto', True or False")
    check = stability is True or (stability == "auto" and newton_steps > 0)
    checker = newton if newton is not None else None
    if check and converged and not stopped and checker is None:
        from .newton import NewtonSolver
        checker = NewtonSolver(goals, n, x, fixed, slide_idx, slide_P, con_goals, linear_solver)
        if not checker.available:
            checker = None
    from .newton import PROBE_SIGMA, STABILITY_TOL
    while check and converged and not stopped and checker is not None:
        # One metric for every path: the dynamic relaxation masses (scalar
        # Gershgorin bounds, or blocks when asked for), whichever method ran last.
        use_block = masses == "block" and has_block
        R, m = evaluate(x)
        args = (x, state["A"] if con_goals else None, state["lam"], m.scalar if use_rigid else None, m.scalar)
        with np.errstate(all="ignore"):
            jac = checker.jacobian(x, state["lam"])  # shared by both runs below
            out = checker.stability(*args, nev=None, jac=jac)
        if out is None or len(out[0]) == 0:
            break
        lam, modes = out
        if not (lam.real > STABILITY_TOL).any():
            # Shift and invert near zero finds the softest modes; an unstable
            # eigenvalue far from zero can stay unconverged behind very soft
            # stable modes (a 301 node chain with a repelled middle node: +0.46
            # missed, softest mode -2.2e-4). A second run shifted to the right,
            # sigma = PROBE_SIGMA, separates every eigenvalue with a positive
            # real part from the stable cluster.
            with np.errstate(all="ignore"):
                far = checker.stability(*args, nev=None, sigma=PROBE_SIGMA, jac=jac)
            if far is not None and (far[0].real > STABILITY_TOL).any():
                keep = far[0].real > STABILITY_TOL
                lam = np.concatenate([far[0][keep], lam])
                modes = np.concatenate([far[1][keep], modes])
                by = np.argsort(-lam.real)
                lam, modes = lam[by], modes[by]
        stability_eig = float(lam.real[0])
        bad = lam.real > STABILITY_TOL
        stable = not bool(bad.any())
        if stable or escapes >= max_escapes:
            break
        escapes += 1
        d = np.zeros((n, 3))
        for mode in modes[bad]:
            d += mode / np.sqrt((mode * mode).sum(axis=1)).max()
        constrain_local(d)
        size = np.sqrt((d * d).sum(axis=1)).max()
        if not size > 0.0:
            break
        span = float(np.ptp(x, axis=0).max()) or 1.0
        d *= escape_size * span / size
        x0, R0, m0, res0 = x.copy(), R, m, residual
        # Which side first. The sign of an eigenvector is arbitrary (it differs
        # between BLAS builds and CPUs), so it must not decide: on the catenoid
        # one side leads to the stable catenoid in 671 iterations, the other
        # pinches off, which neither converges nor runs away, and ate the whole
        # budget on GitHub's runners. An unstable equilibrium with a stable one
        # nearby is a fold pair: along s d the energy is
        # E(s) = E0 - a s^2 / 2 + b s^3 / 3 + ..., with the stable neighbour at
        # s = a / b, on the side where the instability weakens. As R = -grad E,
        # d . R(s d) = a s - b s^2, so b = -(d.R(+d) + d.R(-d) - 2 d.R(0)) / 2.
        # Two force evaluations; go first towards sign(b).
        dRs = []
        for sg in (1.0, -1.0):
            xt = x0.copy()
            xt[free] += sg * d[free]
            if con_goals:
                correct(xt)
            dRs.append(float((d * evaluate(xt)[0]).sum()))
        R, m = R0, m0
        b = -0.5 * (dRs[0] + dRs[1] - 2.0 * float((d * R0).sum()))
        first = -1.0 if b < 0.0 else 1.0
        # Either sign can lead away (to a stable state, or to no equilibrium
        # at all, such as a balloon blowing up from its unstable branch). Try
        # the predicted side with all the iterations left; only if that runs
        # away (the model grows tenfold, or the residual is no longer finite)
        # or comes back to the unstable state, try the other. (Giving the
        # first side only half of them failed the OCC sphere: its slow escape
        # needs about 11 700 dynamic relaxation iterations.)
        span_cap = 10.0 * span
        push = escape_size * span
        # escape="restart": first try dynamic relaxation from the starting shape
        # (once); if that does not converge, push as usual with what is left.
        tries = ((0.0,) if escape == "restart" and escapes == 1 else ()) + (first, -first)
        for sign in tries:
            if sign == 0.0:
                x = x_start.copy()
            else:
                x = x0.copy()
                x[free] += sign * d[free]
                if con_goals:
                    correct(x)
            use_block = masses == "block" and has_block
            R, m = evaluate(x)
            residual = float(np.sqrt((R * R).sum(axis=1)).max())
            converged = residual < tol
            outcome = dr_phase(diverge_span=span_cap)
            if converged and np.sqrt(((x - x0) ** 2).sum(axis=1)).max() < 0.5 * push:
                # Back at the unstable state: no escape, try the other side.
                converged = False
                continue
            if converged or stopped:
                break
            if sign != 0.0 and outcome != "diverged":
                break
        if not converged:
            # No way out found: report the (unstable) equilibrium found first.
            x, R, m, residual, converged = x0, R0, m0, res0, True
            break

    if inplace:
        system.positions[:] = x
    return Result(positions=x, converged=converged, iterations=it, residual=residual, resets=resets, history=history,
                  newton_steps=newton_steps, stable=stable, stability_eig=stability_eig, escapes=escapes)


@functools.wraps(_relax)
def relax(system, *args, **kwargs):
    # Dense Newton solves (no scipy, or linear_solver="dense") run with BLAS
    # threads capped (threadpoolctl, when installed): an OpenBLAS with one thread
    # per core spins badly when the machine is loaded (0.8 s instead of 5 ms for
    # a 1000 x 1000 solve). Scoped to this call; nothing is set at import, since
    # an environment variable set there either comes too late (numpy already
    # loaded its BLAS) or changes the user's other numpy code too.
    from . import newton as _nw
    p = _SIGNATURE.bind(system, *args, **kwargs).arguments
    dense = p.get("linear_solver", "auto") == "dense" or not _nw.have_scipy()
    newton_possible = p.get("method", "auto") != "dr" or p.get("stability", "auto") is True
    if not (dense and newton_possible):
        return _relax(system, *args, **kwargs)
    with _nw.blas_threads():
        return _relax(system, *args, **kwargs)


_SIGNATURE = inspect.signature(_relax)
