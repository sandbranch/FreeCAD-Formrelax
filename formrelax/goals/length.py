"""LengthGoal: linear axial springs between pairs of particles."""

from __future__ import annotations

import numpy as np

from .base import Goal, _broadcast, _scatter_block, register, scatter_add


@register
class LengthGoal(Goal):
    """Springs pulling each edge towards a rest length.

    The axial force in edge ``e`` is ``k_e * (l_e - L_e)`` (positive means
    tension), acting along the edge on both end particles.

    Parameters
    ----------
    edges : array_like of int, shape (E, 2)
    rest_lengths : float or array_like, optional
        ``None`` means "the lengths in the starting geometry", resolved when
        the solver binds the goal. A rest length of 0 gives a force density
        (Schek) spring: force = k * l, so ``k`` is the force density ``q``.
    stiffness : float or array_like
        Axial stiffness ``k`` in force per unit length change (for a bar,
        ``EA / L0``).
    tension_only : bool
        Cable behaviour: an edge shorter than its rest length carries no
        force. Default False.
    """

    variational = True  #: forces are minus the gradient of energy()

    def __init__(self, edges, rest_lengths=None, stiffness=1.0, tension_only=False):
        self.edges = np.asarray(edges, dtype=np.intp).reshape(-1, 2)
        m = len(self.edges)
        self.rest_lengths = None if rest_lengths is None else _broadcast(rest_lengths, m)
        self.stiffness = _broadcast(stiffness, m)
        self.tension_only = bool(tension_only)

    def bind(self, system) -> None:
        if self.edges.size and (self.edges.min() < 0 or self.edges.max() >= system.n):
            raise IndexError("LengthGoal edge index out of range")
        if self.rest_lengths is None:
            self.rest_lengths = self.lengths(system.positions)

    def lengths(self, x: np.ndarray) -> np.ndarray:
        return np.linalg.norm(x[self.edges[:, 1]] - x[self.edges[:, 0]], axis=1)

    def axial_forces(self, x: np.ndarray) -> np.ndarray:
        f = self.stiffness * (self.lengths(x) - self.rest_lengths)
        return np.maximum(f, 0.0) if self.tension_only else f

    def accumulate(self, x, force, stiffness):
        i, j = self.edges[:, 0], self.edges[:, 1]
        d = x[j] - x[i]
        length = np.linalg.norm(d, axis=1)
        safe = np.where(length > 0.0, length, 1.0)
        f = self.stiffness * (length - self.rest_lengths)
        if self.tension_only:
            f = np.maximum(f, 0.0)
        fv = (f / safe)[:, None] * d  # pulls i towards j when in tension
        scatter_add(force, i, fv)
        scatter_add(force, j, -fv)
        # Largest eigenvalue of the 3x3 element stiffness: max(axial k, geometric |f|/l).
        s = np.maximum(self.stiffness, np.abs(f) / safe)
        scatter_add(stiffness, i, s)
        scatter_add(stiffness, j, s)

    block_stiffness = True

    def accumulate_block(self, x, force, stiffness, block):
        """Forces as :meth:`accumulate`; stiffness as 3x3 blocks.

        The element stiffness of a spring is ``[[B, -B], [-B, B]]`` with
        ``B = k u u^T + f/l (I - u u^T)``. With ``|B|`` (the geometric part
        taken as ``|f|/l``), ``2 diag(|B|, |B|) - K_e`` is positive
        semidefinite, so adding ``|B|`` to both ends is the block version of
        the scalar bound ``max(k, |f|/l)``, and keeps the solver's stability
        argument. Stiff along the spring, soft across it.
        """
        i, j = self.edges[:, 0], self.edges[:, 1]
        d = x[j] - x[i]
        length = np.linalg.norm(d, axis=1)
        safe = np.where(length > 0.0, length, 1.0)
        f = self.stiffness * (length - self.rest_lengths)
        if self.tension_only:
            f = np.maximum(f, 0.0)
        fv = (f / safe)[:, None] * d
        scatter_add(force, i, fv)
        scatter_add(force, j, -fv)
        u = d / safe[:, None]
        g = np.abs(f) / safe
        k = self.stiffness
        if self.tension_only:
            k = np.where(length > self.rest_lengths, k, 0.0)
        B = (k - g)[:, None, None] * np.einsum("ki,kj->kij", u, u)
        B[:, 0, 0] += g
        B[:, 1, 1] += g
        B[:, 2, 2] += g
        _scatter_block(block, i, B)
        _scatter_block(block, j, B)

    def jacobian(self, x):
        from ..newton import pair_blocks
        i, j = self.edges[:, 0], self.edges[:, 1]
        d = x[j] - x[i]
        length = np.linalg.norm(d, axis=1)
        safe = np.where(length > 0.0, length, 1.0)
        f = self.stiffness * (length - self.rest_lengths)
        k = self.stiffness.copy()
        if self.tension_only:
            slack = f <= 0.0
            f = np.where(slack, 0.0, f)
            k = np.where(slack, 0.0, k)
        u = d / safe[:, None]
        g = f / safe
        B = (k - g)[:, None, None] * np.einsum("ki,kj->kij", u, u) + g[:, None, None] * np.eye(3)
        return pair_blocks(i, j, B)

    def stencil(self):
        return self.edges

    def energy(self, x):
        dl = self.lengths(x) - self.rest_lengths
        if self.tension_only:
            dl = np.maximum(dl, 0.0)
        return float(0.5 * np.sum(self.stiffness * dl**2))

    def to_dict(self):
        return {
            "type": "LengthGoal",
            "edges": self.edges.tolist(),
            "rest_lengths": None if self.rest_lengths is None else self.rest_lengths.tolist(),
            "stiffness": self.stiffness.tolist(),
            "tension_only": self.tension_only,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(data["edges"], data.get("rest_lengths"), data.get("stiffness", 1.0), data.get("tension_only", False))
