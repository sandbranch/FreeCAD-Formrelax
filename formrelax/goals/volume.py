"""VolumeGoal: enclosed volume of a closed mesh, as a gas law or held exactly."""

from __future__ import annotations

import numpy as np

from .base import Goal, register, scatter_add

MODES = ("gas", "constant")


@register
class VolumeGoal(Goal):
    """Pressure that depends on the enclosed volume, or a volume held exactly.

    The volume is ``V = sum over faces (a - o) . ((b - o) x (c - o)) / 6``,
    the signed volume of the cones from ``origin`` ``o`` to the triangles.
    For a closed mesh wound outwards that is the enclosed volume, whatever
    ``o`` is. For an open mesh with a fixed boundary it is the enclosed
    volume up to a constant, and exactly the volume between the surface and
    the boundary's plane when ``o`` lies in that plane (a film on a flat
    ring, say).

    Modes
    -----
    ``"gas"``: a trapped gas, ``p = pressure * (volume / V) ** gamma``, minus
    ``ambient``. ``gamma = 1`` is isothermal (Boyle), ``1.4`` adiabatic air.
    The force is the same follower load as :class:`PressureGoal` with the
    current net pressure, ``p dV/dx``. It is the gradient of
    ``-integral p dV``, so a soap bubble (a closed
    :class:`MembraneGoal`) gets a stable equilibrium, which it does not have
    under a constant pressure (the larger the bubble, the smaller the
    pressure ``2 sigma / R`` it can hold).

    ``"constant"``: ``V = volume`` exactly (an incompressible fill, or a
    bubble whose gas barely compresses). Implemented as an exact constraint
    through the solver's :meth:`~formrelax.goals.base.Goal.constraint` hook,
    not a stiff penalty: the solver moves the free particles back onto
    ``V = volume`` along ``dV/dx`` after every step and removes the part of
    every force and velocity along ``dV/dx``. The removed force is the
    pressure needed to hold the volume (a Lagrange multiplier); after
    relaxing, it is in :attr:`pressure`. A penalty would need a stiffness
    much larger than everything else, which makes the fictitious masses
    large and dynamic relaxation slow; the gas law with a large ``gamma``
    is that penalty, if wanted.

    Parameters
    ----------
    faces : array_like of int, shape (F, 3)
        Wound outwards (right-hand rule), like :class:`PressureGoal`.
    mode : ``"gas"`` or ``"constant"``
    volume : float, optional
        Reference volume ``V0`` (gas) or the volume to hold (constant).
        ``None``: the volume of the starting geometry.
    pressure : float
        Gas mode: the absolute gas pressure at ``V0``.
    gamma : float
        Gas mode: polytropic exponent.
    ambient : float
        Gas mode: outside pressure subtracted from the gas pressure.
    origin : array_like, shape (3,)

    Stiffness bound
    ---------------
    With ``g_a = dV/dx_a = sum over faces (b - o) x (c - o) / 6`` the
    Hessian block ``d g_a / d x_b`` is a cross product matrix: ``-(c - o)/6``
    from a face ``(a, b, c)`` and ``+(d - o)/6`` from the face ``(a, d, b)``
    on the other side of edge ``ab``. Summed per neighbour first (so the
    origin cancels on interior edges, leaving ``|d - c| / 6``) and then
    over neighbours, that is the exact Gershgorin row sum ``H_a`` of the
    volume Hessian. The pressure term contributes ``|p| H_a``. The gas law
    adds the rank-one ``dp/dV g g^T``, whose row sum is
    ``|dp/dV| |g_a| sum_j |g_j|``. A test checks both against a finite
    difference Jacobian. In constant mode the multiplier takes the place of
    ``p`` (the solver passes it in each step).
    """

    variational = True  #: forces are minus the gradient of energy()

    def __init__(self, faces, mode="gas", volume=None, pressure=1.0, gamma=1.0, ambient=0.0,
                 origin=(0.0, 0.0, 0.0)):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.faces = np.asarray(faces, dtype=np.intp).reshape(-1, 3)
        self.mode = mode
        self.volume_target = None if volume is None else float(volume)
        self.p0 = float(pressure)
        self.gamma = float(gamma)
        self.ambient = float(ambient)
        self.origin = np.asarray(origin, dtype=float).reshape(3)
        self.pressure = 0.0  #: net pressure at the last evaluation (constant mode: the multiplier)
        self._pairs = None
        self._scale = 1.0

    # -- set up ---------------------------------------------------------------

    def bind(self, system):
        n = system.n
        if self.faces.size and (self.faces.min() < 0 or self.faces.max() >= n):
            raise IndexError("VolumeGoal face index out of range")
        if self.volume_target is None:
            self.volume_target = self.volume(system.positions)
        if self.mode == "gas" and self.volume_target <= 0.0:
            raise ValueError("gas mode needs a positive reference volume (faces wound outwards?)")
        span = np.ptp(system.positions, axis=0).max() if n else 1.0
        self._scale = abs(self.volume_target) if self.volume_target != 0.0 else max(span, 1.0) ** 3
        # Directed vertex pairs (a, b) of the Hessian blocks, for the stiffness bound.
        f = self.faces
        rows, cols, src, sign = [], [], [], []
        for k in range(3):
            a, b, c = f[:, k], f[:, (k + 1) % 3], f[:, (k + 2) % 3]
            rows += [a, a]
            cols += [b, c]
            src += [c, b]  # d g_a/d x_b = [-(c - o)]x ; d g_a/d x_c = [+(b - o)]x
            sign += [np.full(len(f), -1.0), np.full(len(f), 1.0)]
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        keys = rows * n + cols
        uniq, inv = np.unique(keys, return_inverse=True)
        self._pairs = (uniq // n, inv.reshape(-1), np.concatenate(src), np.concatenate(sign) / 6.0, len(uniq))
        self._pair_cols = uniq % n

    # -- geometry ---------------------------------------------------------------

    def volume(self, x: np.ndarray) -> float:
        o = self.origin
        a, b, c = x[self.faces[:, 0]] - o, x[self.faces[:, 1]] - o, x[self.faces[:, 2]] - o
        return float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)

    def volume_gradient(self, x: np.ndarray) -> np.ndarray:
        """``dV/dx``, shape (N, 3)."""
        o = self.origin
        a, b, c = x[self.faces[:, 0]] - o, x[self.faces[:, 1]] - o, x[self.faces[:, 2]] - o
        g = np.zeros_like(x)
        scatter_add(g, self.faces[:, 0], np.cross(b, c) / 6.0)
        scatter_add(g, self.faces[:, 1], np.cross(c, a) / 6.0)
        scatter_add(g, self.faces[:, 2], np.cross(a, b) / 6.0)
        return g

    def _hessian_rowsums(self, x):
        owner, inv, src, w, npair = self._pairs
        vec = w[:, None] * (x[src] - self.origin)
        acc = np.zeros((npair, 3))
        scatter_add(acc, inv, vec)
        out = np.zeros(len(x))
        scatter_add(out, owner, np.linalg.norm(acc, axis=1))
        return out

    def gas_pressure(self, V: float) -> float:
        """Net pressure ``p0 (V0 / V)^gamma - ambient`` (gas mode)."""
        if V <= 0.0:
            raise FloatingPointError("VolumeGoal: enclosed volume became non-positive")
        return self.p0 * (self.volume_target / V) ** self.gamma - self.ambient

    # -- goal interface -----------------------------------------------------------

    def accumulate(self, x, force, stiffness):
        if self.mode != "gas":
            return
        V = self.volume(x)
        p = self.gas_pressure(V)
        self.pressure = p
        g = self.volume_gradient(x)
        force += p * g
        dpdv = self.gamma * (p + self.ambient) / V
        gn = np.linalg.norm(g, axis=1)
        stiffness += abs(p) * self._hessian_rowsums(x) + dpdv * gn * gn.sum()

    def constraint(self, x):
        if self.mode != "constant":
            return None
        c = (self.volume(x) - self.volume_target) / self._scale
        return np.array([c]), (self.volume_gradient(x) / self._scale)[None]

    def constraint_reaction(self, x, multipliers, stiffness):
        p = float(multipliers[0]) / self._scale
        self.pressure = p
        stiffness += abs(p) * self._hessian_rowsums(x)

    def hessian_coo(self, x, scale=1.0):
        """``scale * d^2 V / dx^2`` as COO triplets (cross product blocks per vertex pair)."""
        from ..newton import block_coo, skew
        owner, inv, src, w, npair = self._pairs
        vec = w[:, None] * (x[src] - self.origin)
        acc = np.zeros((npair, 3))
        scatter_add(acc, inv, vec)
        # rows of the pairs: owner; columns: recover from the keys
        return block_coo(owner, self._pair_cols, scale * skew(acc))

    def jacobian(self, x):
        if self.mode != "gas":
            return np.zeros(0, np.intp), np.zeros(0, np.intp), np.zeros(0)
        V = self.volume(x)
        p = self.gas_pressure(V)
        g = self.volume_gradient(x).reshape(-1)
        dpdv = -self.gamma * (p + self.ambient) / V
        r, c, v = self.hessian_coo(x, p)
        return r, c, v, [(dpdv * g, g)]

    def stencil(self):
        return self.faces

    def constraint_hessian(self, x, multipliers):
        if self.mode != "constant":
            return None
        return self.hessian_coo(x, float(multipliers[0]) / self._scale)

    def energy(self, x):
        if self.mode != "gas":
            return 0.0
        V, V0 = self.volume(x), self.volume_target
        if abs(self.gamma - 1.0) < 1e-12:
            gas = -self.p0 * V0 * np.log(V / V0)
        else:
            gas = -self.p0 * V0 ** self.gamma * (V ** (1.0 - self.gamma) - V0 ** (1.0 - self.gamma)) / (1.0 - self.gamma)
        return float(gas + self.ambient * V)

    def to_dict(self):
        return {"type": "VolumeGoal", "faces": self.faces.tolist(), "mode": self.mode,
                "volume": self.volume_target, "pressure": self.p0, "gamma": self.gamma,
                "ambient": self.ambient, "origin": self.origin.tolist()}

    @classmethod
    def from_dict(cls, data):
        return cls(data["faces"], data.get("mode", "gas"), data.get("volume"), data.get("pressure", 1.0),
                   data.get("gamma", 1.0), data.get("ambient", 0.0), data.get("origin", (0.0, 0.0, 0.0)))
