"""CSTMembraneGoal: elastic membrane of constant strain triangles.

Analytic Jacobian (``CSTMembraneGoal.jacobian``)
------------------------------------------------

Per face, ``F = sum_k x_k g_k^T`` (``g_k`` the reference shape function
gradients, 2-vectors), ``E = (F^T F - I) / 2``, ``S = lam tr(E) I + 2 mu E +
s0 I`` (``lam``, ``mu`` including the thickness) and ``f_k = -A0 F S g_k``.
Moving ``x_l`` by ``d``: ``dF = d g_l^T``, ``dE = (w g_l^T + g_l w^T) / 2``
with ``w = F^T d``, ``tr dE = u_l . d`` with ``u_l = F g_l``. Then

    df_k = -A0 (d (g_k . S g_l) + F dS g_k),
    F dS g_k = lam u_k (u_l . d) + mu ((g_k . g_l) F F^T d + u_l (u_k . d)),

so the block is

    K_kl = -A0 ((g_k . S g_l) I + lam u_k u_l^T + mu (g_k . g_l) F F^T
                + mu u_l u_k^T),

with ``K_lk = K_kl^T`` (the Hessian of minus the energy).
"""

from __future__ import annotations

import numpy as np

from .base import Goal, _broadcast, register, scatter_add


def _sym2_absmax(M):
    """Largest absolute eigenvalue of each symmetric 2x2 matrix in ``M`` (closed form)."""
    m = 0.5 * (M[:, 0, 0] + M[:, 1, 1])
    r = np.sqrt((0.5 * (M[:, 0, 0] - M[:, 1, 1])) ** 2 + M[:, 0, 1] ** 2)
    return np.abs(m) + r


@register
class CSTMembraneGoal(Goal):
    """Linear elastic plane stress membrane on triangles (constant strain).

    Each triangle keeps its reference (unstressed) shape. The deformation
    gradient ``F`` (3x2, from the triangle's own 2D reference frame) gives
    the Green-Lagrange strain ``E = (F^T F - I) / 2``, and the second
    Piola-Kirchhoff membrane force (per unit reference length) is

        S = t * (lam * tr(E) I + 2 mu E) + s0 I,
        lam = E nu / (1 - nu^2),  mu = E / (2 (1 + nu))   (plane stress),

    a St. Venant-Kirchhoff material: exact rigid body motions and large
    rotations, linear elasticity at small strain. ``s0`` is an optional
    isotropic prestress (force per length) in the reference state. The
    energy is ``sum A0 (t/2 E:C:E + s0 tr E)``; the force is minus its
    gradient. A membrane has no bending stiffness, so a flat unstressed
    sheet has no out of plane stiffness until it is stretched (or
    prestressed); loads then find their equilibrium through the
    geometric stiffness, as in Hencky's inflated disc.

    Parameters
    ----------
    faces : array_like of int, shape (F, 3)
    young, poisson, thickness : float or array_like per face
    prestress : float or array_like per face
        Isotropic prestress ``s0`` (force per unit length), default 0.
    reference : array_like, shape (N, 3), optional
        Unstressed positions; default: the positions when the solver binds.

    Stiffness bound
    ---------------
    With ``g_i`` the reference gradient of vertex ``i``'s shape function,
    the 3x3 block of the element stiffness coupling ``i`` and ``j`` is
    ``A0 (g_i . S g_j) I + A0 F (C-part) F^T`` terms, whose norm is at most
    ``A0 |g_i| |g_j| (|S| + t E / (1 - nu) |F|^2)`` (``|S|`` the largest
    absolute principal value, ``E t / (1 - nu)`` the largest eigenvalue of
    the plane stress elasticity, ``|F|`` the largest singular value). The
    reported stiffness is the row sum of that over ``j``.
    """

    variational = True  #: forces are minus the gradient of energy()

    def __init__(self, faces, young=1.0, poisson=0.3, thickness=1.0, prestress=0.0, reference=None):
        self.faces = np.asarray(faces, dtype=np.intp).reshape(-1, 3)
        k = len(self.faces)
        self.young = _broadcast(young, k)
        self.poisson = _broadcast(poisson, k)
        self.thickness = _broadcast(thickness, k)
        self.prestress = _broadcast(prestress, k)
        self.reference = None if reference is None else np.asarray(reference, dtype=float).reshape(-1, 3).copy()
        self._Dinv = None
        self._A0 = None

    def bind(self, system):
        if self.faces.size and (self.faces.min() < 0 or self.faces.max() >= system.n):
            raise IndexError("CSTMembraneGoal face index out of range")
        if self.reference is None:
            self.reference = system.positions.copy()
        X = self.reference
        a, b, c = X[self.faces[:, 0]], X[self.faces[:, 1]], X[self.faces[:, 2]]
        u, w = b - a, c - a
        lu = np.linalg.norm(u, axis=1)
        e1 = u / lu[:, None]
        m = np.cross(u, w)
        A2 = np.linalg.norm(m, axis=1)
        if np.any(A2 <= 0.0):
            raise ValueError("CSTMembraneGoal: degenerate reference triangle")
        e2 = np.cross(m / A2[:, None], e1)
        Dm = np.zeros((len(a), 2, 2))  # columns: reference edges b - a, c - a in 2D
        Dm[:, 0, 0] = lu
        Dm[:, 0, 1] = np.einsum("ij,ij->i", w, e1)
        Dm[:, 1, 1] = np.einsum("ij,ij->i", w, e2)
        self._Dinv = np.linalg.inv(Dm)
        self._A0 = 0.5 * A2
        # Shape function gradients (rows: a, b, c), shape (F, 3, 2).
        G = np.einsum("kj,fji->fki", np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]]), self._Dinv)
        self._G = G
        self._gnorm = np.linalg.norm(G, axis=2)  # (F, 3)

    def _kinematics(self, x):
        a, b, c = x[self.faces[:, 0]], x[self.faces[:, 1]], x[self.faces[:, 2]]
        Ds = np.stack([b - a, c - a], axis=2)  # (F, 3, 2)
        F = np.einsum("fij,fjk->fik", Ds, self._Dinv)
        C = np.einsum("fki,fkj->fij", F, F)
        E = 0.5 * (C - np.eye(2))
        return F, E

    def _stress(self, E):
        nu, t = self.poisson, self.thickness
        lam = self.young * nu / (1.0 - nu * nu) * t
        mu = self.young / (2.0 * (1.0 + nu)) * t
        tr = E[:, 0, 0] + E[:, 1, 1]
        S = 2.0 * mu[:, None, None] * E
        S[:, 0, 0] += lam * tr + self.prestress
        S[:, 1, 1] += lam * tr + self.prestress
        return S

    def accumulate(self, x, force, stiffness):
        F, E = self._kinematics(x)
        S = self._stress(E)
        P = np.einsum("fij,fjk->fik", F, S)  # first Piola-Kirchhoff (3x2)
        # f_k = -A0 P g_k
        fk = -self._A0[:, None, None] * np.einsum("fij,fkj->fki", P, self._G)  # (F, 3 nodes, 3)
        for k in range(3):
            scatter_add(force, self.faces[:, k], fk[:, k])
        smax = _sym2_absmax(S)
        fmax2 = _sym2_absmax(np.einsum("fki,fkj->fij", F, F))  # F^T F is positive semidefinite
        cmax = self.young * self.thickness / (1.0 - self.poisson)
        coef = self._A0 * (smax + cmax * fmax2)
        gsum = self._gnorm.sum(axis=1)
        for k in range(3):
            scatter_add(stiffness, self.faces[:, k], coef * self._gnorm[:, k] * gsum)

    def jacobian(self, x):
        """Analytic ``dF/dx`` as COO triplets (derivation in the class docstring)."""
        from ..newton import block_coo

        F, E = self._kinematics(x)
        S = self._stress(E)
        nu, t = self.poisson, self.thickness
        lam = self.young * nu / (1.0 - nu * nu) * t
        mu = self.young / (2.0 * (1.0 + nu)) * t
        G = self._G  # (F, 3, 2)
        U = np.einsum("fij,fkj->fki", F, G)  # u_k = F g_k, (F, 3, 3)
        gSg = np.einsum("fki,fij,flj->fkl", G, S, G)
        gg = np.einsum("fki,fli->fkl", G, G)
        FFt = np.einsum("fij,fkj->fik", F, F)
        I3 = np.eye(3)
        K = (gSg[:, :, :, None, None] * I3
             + lam[:, None, None, None, None] * np.einsum("fka,flb->fklab", U, U)
             + mu[:, None, None, None, None] * (gg[:, :, :, None, None] * FFt[:, None, None]
                                                + np.einsum("fla,fkb->fklab", U, U)))
        K *= -self._A0[:, None, None, None, None]
        f = self.faces
        ri = np.repeat(f, 3, axis=1).reshape(-1)
        ci = np.tile(f, (1, 3)).reshape(-1)
        return block_coo(ri, ci, K.reshape(-1, 3, 3))

    def stencil(self):
        return self.faces

    def energy(self, x):
        _, E = self._kinematics(x)
        S = self._stress(E)
        s0 = self.prestress
        tr = E[:, 0, 0] + E[:, 1, 1]
        # W = A0 (1/2 E:C:E + s0 tr E) and S = C:E + s0 I, so E:C:E = E:(S - s0 I).
        ece = np.einsum("fij,fij->f", E, S) - s0 * tr
        return float(np.sum(self._A0 * (0.5 * ece + s0 * tr)))

    def to_dict(self):
        return {
            "type": "CSTMembraneGoal",
            "faces": self.faces.tolist(),
            "young": self.young.tolist(),
            "poisson": self.poisson.tolist(),
            "thickness": self.thickness.tolist(),
            "prestress": self.prestress.tolist(),
            "reference": None if self.reference is None else self.reference.tolist(),
        }

    @classmethod
    def from_dict(cls, data):
        return cls(data["faces"], data.get("young", 1.0), data.get("poisson", 0.3), data.get("thickness", 1.0),
                   data.get("prestress", 0.0), data.get("reference"))
