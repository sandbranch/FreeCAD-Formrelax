"""CableGoal (constant tension) and :func:`edge_cables` for free membrane edges."""

from __future__ import annotations

import numpy as np

from .base import Goal, _broadcast, _scatter_block, register, scatter_add
from .length import LengthGoal


@register
class CableGoal(Goal):
    """Cables with a prescribed tension ``T``, whatever their length.

    The cable counterpart of :class:`MembraneGoal`'s constant surface
    tension: the usual form finding idealisation of an edge cable whose
    prestress is a design input. Each edge pulls its two ends together with
    force ``T`` (energy ``T * length``). A free soap film edge held by such
    a cable forms circular arcs of radius ``T / sigma`` between supports.

    For an elastic cable (tension from stretch) use a tension only
    :class:`LengthGoal`; :func:`edge_cables` builds either.

    Stiffness: the 3x3 element stiffness is ``T / l (I - u u^T)`` (purely
    geometric), largest eigenvalue ``T / l``, reported per end like
    :class:`LengthGoal` does.
    """

    variational = True  #: forces are minus the gradient of energy()

    def __init__(self, edges, tension=1.0):
        self.edges = np.asarray(edges, dtype=np.intp).reshape(-1, 2)
        self.tension = _broadcast(tension, len(self.edges))

    def bind(self, system):
        if self.edges.size and (self.edges.min() < 0 or self.edges.max() >= system.n):
            raise IndexError("CableGoal edge index out of range")

    def lengths(self, x):
        return np.linalg.norm(x[self.edges[:, 1]] - x[self.edges[:, 0]], axis=1)

    def accumulate(self, x, force, stiffness):
        i, j = self.edges[:, 0], self.edges[:, 1]
        d = x[j] - x[i]
        length = np.linalg.norm(d, axis=1)
        safe = np.where(length > 0.0, length, 1.0)
        fv = (self.tension / safe)[:, None] * d
        scatter_add(force, i, fv)
        scatter_add(force, j, -fv)
        s = np.abs(self.tension) / safe
        scatter_add(stiffness, i, s)
        scatter_add(stiffness, j, s)

    block_stiffness = True

    def accumulate_block(self, x, force, stiffness, block):
        """Forces as :meth:`accumulate`; stiffness ``|T|/l (I - u u^T)`` per end (none along the cable)."""
        i, j = self.edges[:, 0], self.edges[:, 1]
        d = x[j] - x[i]
        length = np.linalg.norm(d, axis=1)
        safe = np.where(length > 0.0, length, 1.0)
        fv = (self.tension / safe)[:, None] * d
        scatter_add(force, i, fv)
        scatter_add(force, j, -fv)
        u = d / safe[:, None]
        g = np.abs(self.tension) / safe
        B = -g[:, None, None] * np.einsum("ki,kj->kij", u, u)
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
        u = d / safe[:, None]
        g = self.tension / safe
        B = g[:, None, None] * (np.eye(3) - np.einsum("ki,kj->kij", u, u))
        return pair_blocks(i, j, B)

    def stencil(self):
        return self.edges

    def energy(self, x):
        return float(np.sum(self.tension * self.lengths(x)))

    def to_dict(self):
        return {"type": "CableGoal", "edges": self.edges.tolist(), "tension": self.tension.tolist()}

    @classmethod
    def from_dict(cls, data):
        return cls(data["edges"], data.get("tension", 1.0))


def edge_cables(faces, tension=None, stiffness=None, points=None, rest_factor=1.0, exclude=None):
    """Cables along the free (boundary) edges of a triangle mesh.

    Give either ``tension`` (a :class:`CableGoal`, constant tension, the
    form finding choice) or ``stiffness`` (an elastic, tension only
    :class:`LengthGoal` with rest length ``rest_factor`` times the edge
    length in ``points``; ``rest_factor < 1`` prestresses it).

    ``exclude``: vertex indices; boundary edges with *both* ends in it get
    no cable (for example a boundary stretch that is clamped anyway).
    Edges with both ends anchored carry no load into the result either
    way, so leaving them in is harmless.
    """
    from ..mesh import boundary_edges

    e = boundary_edges(faces)
    if exclude is not None and len(e):
        ex = np.isin(e, np.asarray(exclude, dtype=np.intp))
        e = e[~(ex[:, 0] & ex[:, 1])]
    if (tension is None) == (stiffness is None):
        raise ValueError("give exactly one of tension or stiffness")
    if tension is not None:
        return CableGoal(e, tension)
    if points is None:
        raise ValueError("an elastic cable needs points for its rest lengths")
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    rest = rest_factor * np.linalg.norm(p[e[:, 1]] - p[e[:, 0]], axis=1)
    return LengthGoal(e, rest_lengths=rest, stiffness=stiffness, tension_only=True)
