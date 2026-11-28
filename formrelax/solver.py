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
"""

from __future__ import annotations

from dataclasses import dataclass, field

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


def _evaluate(goals, x, n):
    force = np.zeros((n, 3))
    stiffness = np.zeros(n)
    for g in goals:
        g.accumulate(x, force, stiffness)
    return force, stiffness


def relax(
    system,
    tol: float = 1e-8,
    max_iter: int = 100_000,
    dt: float = 1.0,
    mass_factor: float = 1.0,
    record_history: bool = False,
    callback=None,
    inplace: bool = False,
    rigid="auto",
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

    state = {"A": None}

    def project(a):
        """Remove the components along the current constraint gradients (in place)."""
        A = state["A"]
        if A is not None:
            flat = a.reshape(-1)
            flat -= A.T @ np.linalg.solve(A @ A.T, A @ flat)
        return a

    def constrain(a):
        return project(constrain_local(a))

    def masses(stiffness):
        s = stiffness.copy()
        # A free particle with no stiff goal (only loads, say) would get zero
        # mass; give it the largest mass present so it moves, but slowly.
        floor = s.max() if s.max() > 0.0 else 1.0
        s[s <= 0.0] = floor
        return mass_factor * dt * dt * s

    def evaluate(xc):
        """Constrained residual and fictitious masses at ``xc``."""
        R, S = _evaluate(goals, xc, n)
        constrain_local(R)
        if con_goals:
            _, A = gather(xc)
            state["A"] = A
            lam = -np.linalg.solve(A @ A.T, A @ R.reshape(-1))
            k = 0
            for g, kk in zip(con_goals, con_counts):
                g.constraint_reaction(xc, lam[k:k + kk], S)
                k += kk
            project(R)
        m = masses(S)
        if use_rigid:
            derigid_force(R, m, xc)
            # The removed force can have a part along the constraint gradients,
            # which no motion relaxes; take it out again. A closed mesh's volume
            # gradient has no net force or torque, so R stays free of rigid parts.
            if con_goals:
                project(R)
        return R, m

    if con_goals:
        correct(x)

    v = np.zeros((n, 3))
    ke_prev = 0.0
    resets = 0
    history = []

    R, m = evaluate(x)
    # First step is a half step (leapfrog start from rest).
    v[free] = 0.5 * dt * R[free] / m[free, None]

    residual = float(np.sqrt((R * R).sum(axis=1)).max()) if n else 0.0
    it = 0
    converged = residual < tol
    while not converged and it < max_iter:
        it += 1
        x[free] += dt * v[free]
        if con_goals:
            correct(x)
        R_new, m = evaluate(x)
        v_new = v + dt * R_new / m[:, None]
        constrain(v_new)
        ke = 0.5 * float(np.sum(m * np.sum(v_new * v_new, axis=1)))

        if ke < ke_prev:
            # Kinetic energy peak passed somewhere in the last step: reset.
            # Barnes' peak estimate x* = x(t+2) - 1.5 dt v(t+3/2) + 0.5 dt^2 R(t+1) / m,
            # with x(t+2) not yet taken, reduces exactly to x(t+1) - 0.5 dt v(t+1/2).
            x[free] -= 0.5 * dt * v[free]
            if con_goals:
                correct(x)
            R, m = evaluate(x)
            v = np.zeros((n, 3))
            v[free] = 0.5 * dt * R[free] / m[free, None]
            ke_prev = 0.0
            resets += 1
        else:
            v, R, ke_prev = v_new, R_new, ke

        residual = float(np.sqrt((R * R).sum(axis=1)).max())
        if record_history:
            history.append(residual)
        if callback is not None and callback(it, x, residual):
            break
        converged = residual < tol

    if inplace:
        system.positions[:] = x
    return Result(positions=x, converged=converged, iterations=it, residual=residual, resets=resets, history=history)
