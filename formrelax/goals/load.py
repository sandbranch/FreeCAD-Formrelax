"""Constant external forces: point loads and gravity."""

from __future__ import annotations

import numpy as np

from .base import Goal, register, scatter_add


@register
class LoadGoal(Goal):
    """A constant force on each listed particle.

    Parameters
    ----------
    indices : array_like of int
    forces : array_like, shape (3,) or (len(indices), 3)
        One vector for all particles, or one per particle.
    """

    variational = True  #: forces are minus the gradient of energy()

    turns_with_body = False

    def __init__(self, indices, forces):
        self.indices = np.atleast_1d(np.asarray(indices, dtype=np.intp))
        f = np.asarray(forces, dtype=float)
        self.forces = np.broadcast_to(f, (len(self.indices), 3)).copy()

    def bind(self, system):
        if self.indices.size and (self.indices.min() < 0 or self.indices.max() >= system.n):
            raise IndexError("LoadGoal index out of range")

    def accumulate(self, x, force, stiffness):
        scatter_add(force, self.indices, self.forces)

    def jacobian(self, x):
        return np.zeros(0, np.intp), np.zeros(0, np.intp), np.zeros(0)

    def stencil(self):
        return np.zeros((0, 1), np.intp)

    def energy(self, x):
        return float(-np.sum(self.forces * x[self.indices]))

    def to_dict(self):
        return {"type": "LoadGoal", "indices": self.indices.tolist(), "forces": self.forces.tolist()}

    @classmethod
    def from_dict(cls, data):
        return cls(data["indices"], data["forces"])


@register
class GravityGoal(Goal):
    """Weight ``m_i * g`` on every particle, using the system's masses.

    Parameters
    ----------
    g : array_like, shape (3,)
        Gravitational acceleration. Default (0, 0, -9.81).
    """

    variational = True  #: forces are minus the gradient of energy()

    turns_with_body = False

    def __init__(self, g=(0.0, 0.0, -9.81)):
        self.g = np.asarray(g, dtype=float).reshape(3).copy()
        self._weights = None

    def bind(self, system):
        self._weights = system.masses[:, None] * self.g[None, :]

    def accumulate(self, x, force, stiffness):
        force += self._weights

    def jacobian(self, x):
        return np.zeros(0, np.intp), np.zeros(0, np.intp), np.zeros(0)

    def stencil(self):
        return np.zeros((0, 1), np.intp)

    def energy(self, x):
        return float(-np.sum(self._weights * x))

    def to_dict(self):
        return {"type": "GravityGoal", "g": self.g.tolist()}

    @classmethod
    def from_dict(cls, data):
        return cls(data.get("g", (0.0, 0.0, -9.81)))
