"""AnchorGoal: hold particles at target positions, exactly or with a spring."""

from __future__ import annotations

import numpy as np

from .base import Goal, _broadcast, register, scatter_add


@register
class AnchorGoal(Goal):
    """Anchor particles to target points.

    Parameters
    ----------
    indices : array_like of int
    targets : array_like, shape (len(indices), 3), optional
        Where to hold the particles. ``None`` means "where they start".
    strength : float or array_like, optional
        ``None`` (default) makes a hard anchor: the solver places the
        particle on its target and never moves it. A number makes a soft
        anchor: a zero-length spring of that stiffness towards the target.
    """

    variational = True  #: forces are minus the gradient of energy()

    supports = True  #: holds the system in place (see relax(rigid="auto"))

    def __init__(self, indices, targets=None, strength=None):
        self.indices = np.atleast_1d(np.asarray(indices, dtype=np.intp))
        self.targets = None if targets is None else np.asarray(targets, dtype=float).reshape(-1, 3).copy()
        self.strength = None if strength is None else _broadcast(strength, len(self.indices))

    def bind(self, system):
        if self.indices.size and (self.indices.min() < 0 or self.indices.max() >= system.n):
            raise IndexError("AnchorGoal index out of range")
        if self.targets is None:
            self.targets = system.positions[self.indices].copy()

    def hard_fixed(self):
        if self.strength is None:
            return self.indices, self.targets
        return None

    def accumulate(self, x, force, stiffness):
        if self.strength is None:
            return
        scatter_add(force, self.indices, self.strength[:, None] * (self.targets - x[self.indices]))
        scatter_add(stiffness, self.indices, self.strength)

    def jacobian(self, x):
        if self.strength is None:
            return np.zeros(0, np.intp), np.zeros(0, np.intp), np.zeros(0)
        r = (3 * self.indices[:, None] + np.arange(3)).reshape(-1)
        return r, r, -np.repeat(self.strength, 3)

    def stencil(self):
        return self.indices[:, None]

    def energy(self, x):
        if self.strength is None:
            return 0.0
        return float(0.5 * np.sum(self.strength * np.sum((x[self.indices] - self.targets) ** 2, axis=1)))

    def to_dict(self):
        return {
            "type": "AnchorGoal",
            "indices": self.indices.tolist(),
            "targets": None if self.targets is None else self.targets.tolist(),
            "strength": None if self.strength is None else self.strength.tolist(),
        }

    @classmethod
    def from_dict(cls, data):
        return cls(data["indices"], data.get("targets"), data.get("strength"))
