"""SlidingAnchorGoal: confine particles to a line or a plane."""

from __future__ import annotations

import numpy as np

from .base import Goal, _broadcast, register, scatter_add


def _unit_rows(v, n):
    v = np.broadcast_to(np.asarray(v, dtype=float), (n, 3)).copy()
    norm = np.linalg.norm(v, axis=1)
    if np.any(norm == 0.0):
        raise ValueError("SlidingAnchorGoal direction/normal must be non-zero")
    return v / norm[:, None]


@register
class SlidingAnchorGoal(Goal):
    """Let particles slide along a line or within a plane, but not leave it.

    Typical use: membrane edge nodes running on a straight edge cable or a
    mast track (``kind="line"``), or a skirt that may move freely over the
    ground (``kind="plane"``).

    Parameters
    ----------
    indices : array_like of int
    kind : ``"line"`` or ``"plane"``
    vectors : array_like, shape (3,) or (len(indices), 3)
        Line direction (``"line"``) or plane normal (``"plane"``). Need not
        be unit length.
    origins : array_like, shape (3,) or (len(indices), 3), optional
        A point on each line or plane. ``None`` means "through the
        particle's starting position".
    strength : float or array_like, optional
        ``None`` (default) makes the constraint exact: the solver projects
        the particle onto it and removes the off-constraint part of its
        force and velocity (that removed force is the support reaction).
        A number makes it soft: a zero-length spring of that stiffness to
        the nearest point of the line or plane.

    A particle should carry at most one exact sliding constraint (combine
    two planes into the line they meet in yourself); an exact anchor or
    ``fixed`` flag overrides it.
    """

    variational = True  #: forces are minus the gradient of energy()

    supports = True  #: holds the system in place (see relax(rigid="auto"))

    def __init__(self, indices, kind, vectors, origins=None, strength=None):
        self.indices = np.atleast_1d(np.asarray(indices, dtype=np.intp))
        if kind not in ("line", "plane"):
            raise ValueError("kind must be 'line' or 'plane'")
        self.kind = kind
        k = len(self.indices)
        self.vectors = _unit_rows(vectors, k)
        self.origins = None if origins is None else np.broadcast_to(
            np.asarray(origins, dtype=float), (k, 3)).copy()
        self.strength = None if strength is None else _broadcast(strength, k)

    def bind(self, system):
        if self.indices.size and (self.indices.min() < 0 or self.indices.max() >= system.n):
            raise IndexError("SlidingAnchorGoal index out of range")
        if self.origins is None:
            self.origins = system.positions[self.indices].copy()

    def projectors(self) -> np.ndarray:
        """Projector onto the allowed directions, shape (k, 3, 3)."""
        uu = self.vectors[:, :, None] * self.vectors[:, None, :]
        if self.kind == "line":
            return uu
        return np.eye(3)[None, :, :] - uu

    def hard_projection(self):
        if self.strength is None:
            return self.indices, self.origins, self.projectors()
        return None

    def _offsets(self, x):
        """Vector from each particle to its nearest point on the constraint."""
        d = x[self.indices] - self.origins
        return np.einsum("kij,kj->ki", self.projectors(), d) - d

    def accumulate(self, x, force, stiffness):
        if self.strength is None:
            return
        scatter_add(force, self.indices, self.strength[:, None] * self._offsets(x))
        scatter_add(stiffness, self.indices, self.strength)

    def jacobian(self, x):
        from ..newton import block_coo
        if self.strength is None:
            return np.zeros(0, np.intp), np.zeros(0, np.intp), np.zeros(0)
        B = self.strength[:, None, None] * (self.projectors() - np.eye(3))
        return block_coo(self.indices, self.indices, B)

    def stencil(self):
        return self.indices[:, None]

    def energy(self, x):
        if self.strength is None:
            return 0.0
        return float(0.5 * np.sum(self.strength * np.sum(self._offsets(x) ** 2, axis=1)))

    def to_dict(self):
        return {
            "type": "SlidingAnchorGoal",
            "indices": self.indices.tolist(),
            "kind": self.kind,
            "vectors": self.vectors.tolist(),
            "origins": None if self.origins is None else self.origins.tolist(),
            "strength": None if self.strength is None else self.strength.tolist(),
        }

    @classmethod
    def from_dict(cls, data):
        return cls(data["indices"], data["kind"], data["vectors"], data.get("origins"), data.get("strength"))
