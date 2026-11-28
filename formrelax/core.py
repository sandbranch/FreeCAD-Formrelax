"""Core data model: particles plus the goals acting on them.

Nothing in this module knows about any CAD host. A :class:`ParticleSystem`
is just arrays (positions, masses, fixed flags) and a list of goal objects;
it round-trips through plain dicts so it can be stored as JSON.
"""

from __future__ import annotations

import numpy as np

from .goals.base import Goal, goal_from_dict


class ParticleSystem:
    """A set of particles and the goals that act on them.

    Parameters
    ----------
    positions : array_like, shape (N, 3)
        Particle coordinates. 2D input (N, 2) is padded with z = 0.
    masses : array_like, shape (N,), optional
        Physical masses, used only by load goals such as
        :class:`~formrelax.goals.GravityGoal`. They do not affect the
        equilibrium shape otherwise (the solver uses its own fictitious
        masses for stability). Defaults to 1 for every particle.
    fixed : array_like of bool, shape (N,), optional
        Particles that never move. Hard :class:`~formrelax.goals.AnchorGoal`
        objects add to this set at solve time.
    goals : list of Goal, optional
    """

    def __init__(self, positions, masses=None, fixed=None, goals=None):
        x = np.array(positions, dtype=float)
        if x.ndim != 2 or x.shape[1] not in (2, 3):
            raise ValueError("positions must have shape (N, 3) or (N, 2)")
        if x.shape[1] == 2:
            x = np.hstack([x, np.zeros((len(x), 1))])
        self.positions = x
        n = len(x)
        self.masses = np.ones(n) if masses is None else np.asarray(masses, dtype=float).reshape(n).copy()
        self.fixed = np.zeros(n, dtype=bool) if fixed is None else np.asarray(fixed, dtype=bool).reshape(n).copy()
        self.goals = list(goals) if goals else []

    @property
    def n(self) -> int:
        return len(self.positions)

    def add(self, *goals: Goal) -> "ParticleSystem":
        """Append goals; returns self so calls can be chained."""
        self.goals.extend(goals)
        return self

    def copy(self) -> "ParticleSystem":
        return ParticleSystem.from_dict(self.to_dict())

    def to_dict(self) -> dict:
        """Plain, JSON-serialisable representation."""
        return {
            "positions": self.positions.tolist(),
            "masses": self.masses.tolist(),
            "fixed": [int(i) for i in np.flatnonzero(self.fixed)],
            "goals": [g.to_dict() for g in self.goals],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ParticleSystem":
        positions = data["positions"]
        fixed = np.zeros(len(positions), dtype=bool)
        fixed[list(data.get("fixed", []))] = True
        return cls(
            positions,
            masses=data.get("masses"),
            fixed=fixed,
            goals=[goal_from_dict(g) for g in data.get("goals", [])],
        )


def grid(nx: int, ny: int, size=(1.0, 1.0), origin=(0.0, 0.0, 0.0), triangles: bool = False):
    """Points and edges of a regular planar grid, as a convenience for tests and examples.

    Returns ``(points, edges)`` where ``points`` has shape (nx*ny, 3) and
    node (i, j) has index ``j * nx + i``. With ``triangles=True`` each quad
    also gets one diagonal (all in the same direction).
    """
    xs = origin[0] + np.linspace(0.0, size[0], nx)
    ys = origin[1] + np.linspace(0.0, size[1], ny)
    X, Y = np.meshgrid(xs, ys)
    pts = np.column_stack([X.ravel(), Y.ravel(), np.full(nx * ny, float(origin[2]))])
    idx = np.arange(nx * ny).reshape(ny, nx)
    parts = [
        np.column_stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()]),
        np.column_stack([idx[:-1, :].ravel(), idx[1:, :].ravel()]),
    ]
    if triangles:
        parts.append(np.column_stack([idx[:-1, :-1].ravel(), idx[1:, 1:].ravel()]))
    return pts, np.vstack(parts)
