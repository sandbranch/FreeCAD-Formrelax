"""PressureGoal: uniform pressure normal to a triangulated surface (inflatables)."""

from __future__ import annotations

import numpy as np

from .base import Goal, _broadcast, register, scatter_add


@register
class PressureGoal(Goal):
    """Pressure ``p`` on triangles, pushing along each face normal.

    The force on a triangle ``(a, b, c)`` is ``p * area * n``, where
    ``area * n = 0.5 * (b - a) x (c - a)`` (right-hand rule: counter
    clockwise seen from the side the pressure pushes towards). It is split
    equally, one third per vertex. Positive ``p`` inflates a closed mesh
    whose faces are wound outwards.

    The force follows the geometry (it is a follower load), and for a
    closed mesh it is the gradient of ``p * V`` with ``V`` the enclosed
    volume, so the equilibrium found is a stationary point of
    ``spring energy - p V``. For an open membrane with fixed boundary the
    same holds with ``V`` the volume of the cone from the origin to the
    mesh, which differs from the true swept volume only by terms on the
    fixed boundary.

    Parameters
    ----------
    faces : array_like of int, shape (F, 3)
    pressure : float or array_like, shape (F,)
        Force per unit area, one value or one per face.

    Stability
    ---------
    Pressure adds a geometric stiffness that does not depend on any
    material stiffness: the force on vertex ``a`` is
    ``p/6 * (b - a) x (c - a)``, linear in each other vertex, and the
    3x3 Jacobian block with respect to vertex ``b`` has norm
    ``|p|/6 * |c - a|`` (similarly for ``c`` and for ``a`` itself, with
    the opposite edge). The row sum of block norms for a vertex is
    therefore ``|p|/6 * perimeter`` of that triangle. Adding that to the
    vertex's stiffness bound keeps the solver's Gershgorin argument valid
    (with the same factor 2 margin the other goals carry). The pressure
    stiffness is indefinite: it can make a structure genuinely unstable
    (a linear-spring balloon has a limit pressure beyond which it grows
    without bound). That is physics, not a time step problem, and no
    choice of fictitious mass removes it.
    """

    variational = True  #: forces are minus the gradient of energy()

    def __init__(self, faces, pressure=1.0):
        self.faces = np.asarray(faces, dtype=np.intp).reshape(-1, 3)
        self.pressure = _broadcast(pressure, len(self.faces))

    def bind(self, system):
        if self.faces.size and (self.faces.min() < 0 or self.faces.max() >= system.n):
            raise IndexError("PressureGoal face index out of range")

    def area_vectors(self, x: np.ndarray) -> np.ndarray:
        """``area * unit normal`` per face, shape (F, 3)."""
        a, b, c = x[self.faces[:, 0]], x[self.faces[:, 1]], x[self.faces[:, 2]]
        return 0.5 * np.cross(b - a, c - a)

    def volume(self, x: np.ndarray) -> float:
        """Signed volume enclosed (closed mesh) or of the cone to the origin (open)."""
        a, b, c = x[self.faces[:, 0]], x[self.faces[:, 1]], x[self.faces[:, 2]]
        return float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)

    def accumulate(self, x, force, stiffness):
        a, b, c = x[self.faces[:, 0]], x[self.faces[:, 1]], x[self.faces[:, 2]]
        fv = (self.pressure / 6.0)[:, None] * np.cross(b - a, c - a)  # p * area * n / 3
        perim = (np.linalg.norm(b - a, axis=1) + np.linalg.norm(c - b, axis=1)
                 + np.linalg.norm(a - c, axis=1))
        s = np.abs(self.pressure) / 6.0 * perim
        for k in range(3):
            scatter_add(force, self.faces[:, k], fv)
            scatter_add(stiffness, self.faces[:, k], s)

    def jacobian(self, x):
        """Analytic ``dF/dx``: every corner's force is ``p/6 m`` with ``dm/dx_l = [e_l]x``."""
        from ..newton import block_coo, skew

        f = self.faces
        a, b, c = x[f[:, 0]], x[f[:, 1]], x[f[:, 2]]
        E = np.stack([c - b, a - c, b - a], axis=1)  # edge opposite each corner
        SE = (self.pressure / 6.0)[:, None, None, None] * skew(E.reshape(-1, 3)).reshape(-1, 3, 3, 3)
        blocks = np.broadcast_to(SE[:, None], (len(f), 3, 3, 3, 3)).reshape(-1, 3, 3)
        ri = np.repeat(f, 3, axis=1).reshape(-1)
        ci = np.tile(f, (1, 3)).reshape(-1)
        return block_coo(ri, ci, blocks)

    def stencil(self):
        return self.faces

    def energy(self, x):
        a, b, c = x[self.faces[:, 0]], x[self.faces[:, 1]], x[self.faces[:, 2]]
        return float(-np.sum(self.pressure * np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)

    def to_dict(self):
        return {"type": "PressureGoal", "faces": self.faces.tolist(), "pressure": self.pressure.tolist()}

    @classmethod
    def from_dict(cls, data):
        return cls(data["faces"], data.get("pressure", 1.0))
