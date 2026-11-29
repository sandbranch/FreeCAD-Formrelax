"""MembraneGoal: uniform isotropic surface tension on triangles (soap film).

Unlike a net of edge springs, the force here comes from the triangle
areas, so the surface tension is the same whatever the triangulation: a
mesh with diagonals is not stiffer than one without, and an irregular
mesh carries the same tension as a regular one.
"""

from __future__ import annotations

import numpy as np

from .base import Goal, _broadcast, register, scatter_add


@register
class MembraneGoal(Goal):
    """Constant surface tension ``sigma`` (force per unit length) on triangles.

    Energy ``sigma * sum(area)``; the force is minus its gradient. For a
    triangle ``(a, b, c)`` with unit normal ``n`` (right-hand rule) the
    area gradient with respect to ``a`` is ``0.5 * n x (c - b)``, so the
    force on ``a`` is ``sigma/2 * (c - b) x n``: in the triangle's plane,
    perpendicular to the opposite edge, pointing into the triangle, of size
    ``sigma * |c - b| / 2`` (and similarly for ``b`` and ``c``). Summed over
    the triangles around a vertex this is the cotangent formula for the
    discrete mean curvature normal (Pinkall and Polthier 1993), so a free
    equilibrium is a discrete minimal surface, and with a
    :class:`~formrelax.goals.PressureGoal` it solves the Young-Laplace
    equation ``2 H sigma = p``.

    Parameters
    ----------
    faces : array_like of int, shape (F, 3)
    tension : float or array_like, shape (F,)
        Surface tension ``sigma`` (prestress times thickness for a fabric).

    Stiffness bound (used only for the solver's fictitious masses)
    ---------------------------------------------------------------
    Write ``e_a = c - b``, ``e_b = a - c``, ``e_c = b - a`` (the edge
    opposite each vertex, lengths ``l_a, l_b, l_c``), ``m = 2 A n`` the
    unnormalised normal. Then ``F_a = sigma/2 * e_a x n`` and

        dF_a/dx_j = sigma/2 * (de_a/dx_j x n + e_a x dn/dx_j).

    ``de_a/dx_a = 0`` and ``de_a/dx_b = -I``, ``de_a/dx_c = I``, each
    contributing a block of norm 1 (a cross product with a unit vector).
    ``dm/dx_j = [e_j]x`` has norm ``l_j``, and the normalisation's
    projector has norm 1, so ``|dn/dx_j| <= l_j / (2A)`` and the second
    term has norm at most ``l_a l_j / (2A)``. The row sum of block norms
    for vertex ``a`` is therefore at most

        sigma/2 * (2 + l_a (l_a + l_b + l_c) / (2A)),

    which is what is reported (a test checks it against a finite
    difference Jacobian). The ``1/A`` is real: a vertex near the long edge
    of a sliver triangle is stiff out of plane, like a short cable under
    the same tension.

    Tangential freedom, and the ``tangential`` option
    ------------------------------------------------
    Moving a vertex within a flat region does not change the total area,
    so the pure area gradient has (nearly) zero stiffness for sliding
    vertices along the surface. Measured on a Scherk surface patch: with
    the plain gradient, vertices slid up to a full grid spacing, triangles
    collapsed and a 17x17 grid did not converge in 20 000 iterations.

    So by default (``tangential`` a positive number) the goal splits the
    work, per vertex, between the normal and the tangent plane, with the
    vertex normal ``N_i`` the area weighted mean of its face normals:

    * shape: only the normal component of the area gradient force is
      applied, ``(F_i . N_i) N_i``. Its vanishing is the discrete
      ``H = 0`` (or ``2 H sigma = p`` with pressure) condition, which is
      what decides the surface, independent of how vertices sit on it;
    * mesh: the tangential part of a force density net with force density
      ``tangential * sigma`` on every edge keeps the vertices spread over
      the surface. It acts only in the tangent plane, so it moves vertices
      along the surface without changing its shape (up to discretisation
      error), and it also takes up tangential parts of other loads.

    * free edges: at a boundary vertex the film's pull in the surface,
      perpendicular to the edge (the conormal direction), is real physics,
      not a mesh artefact: it is what bends an edge cable into an arc of
      radius ``T / sigma``. So boundary vertices get the full area gradient
      force minus its component along the boundary tangent ``t`` (the
      boundary direction projected into the tangent plane), and the net
      along ``t``, taken from the boundary edges alone (so it vanishes for
      evenly spaced edge nodes and puts no spurious load along an edge
      cable). On anchored boundary vertices this changes nothing.

    The result is no longer the gradient of an energy (``energy`` still
    reports ``sigma * area``). ``tangential=None`` applies the plain area
    gradient instead (a true discrete minimal surface in the sense of
    Pinkall and Polthier, when it converges).
    """

    def __init__(self, faces, tension=1.0, tangential=1.0):
        self.faces = np.asarray(faces, dtype=np.intp).reshape(-1, 3)
        self.tension = _broadcast(tension, len(self.faces))
        self.tangential = None if tangential is None else float(tangential)
        # The plain area gradient is variational; the projected force with mesh control is not.
        self.variational = self.tangential is None
        self._edges = None
        self._edge_q = None

    def bind(self, system):
        if self.faces.size and (self.faces.min() < 0 or self.faces.max() >= system.n):
            raise IndexError("MembraneGoal face index out of range")
        if self.tangential is not None:
            # Edge force density: tangential * (mean tension of the faces using the edge).
            e = np.sort(np.concatenate([self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]]), axis=1)
            t = np.tile(np.abs(self.tension), 3)
            self._edges, inv = np.unique(e, axis=0, return_inverse=True)
            inv = inv.reshape(-1)
            cnt = np.bincount(inv, minlength=len(self._edges))
            self._edge_q = self.tangential * np.bincount(inv, weights=t, minlength=len(self._edges)) / cnt
            # Boundary edges, directed as in their face (each boundary vertex has two).
            d = np.concatenate([self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]])
            und = np.sort(d, axis=1)
            _, inv2, cnt2 = np.unique(und, axis=0, return_inverse=True, return_counts=True)
            isb = cnt2[inv2.reshape(-1)] == 1
            self._bedges = d[isb]
            self._bedge_q = self.tangential * np.tile(np.abs(self.tension), 3)[isb]

    def areas(self, x: np.ndarray) -> np.ndarray:
        a, b, c = x[self.faces[:, 0]], x[self.faces[:, 1]], x[self.faces[:, 2]]
        return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)

    def accumulate(self, x, force, stiffness):
        f = self.faces
        a, b, c = x[f[:, 0]], x[f[:, 1]], x[f[:, 2]]
        ea, eb, ec = c - b, a - c, b - a
        m = np.cross(ec, -eb)  # (b - a) x (c - a) = 2 A n
        mm = np.linalg.norm(m, axis=1)
        safe = np.where(mm > 0.0, mm, 1.0)
        n = m / safe[:, None]
        half = 0.5 * self.tension
        la, lb, lc = (np.linalg.norm(e, axis=1) for e in (ea, eb, ec))
        perim = la + lb + lc
        per = perim / safe  # perimeter / (2A)
        if self.tangential is None:
            for k, (e, l) in enumerate(((ea, la), (eb, lb), (ec, lc))):
                scatter_add(force, f[:, k], half[:, None] * np.cross(e, n))
                scatter_add(stiffness, f[:, k], np.abs(half) * (2.0 + l * per))
            return

        npt = len(x)
        fm = np.zeros((npt, 3))
        s = np.zeros(npt)
        N = np.zeros((npt, 3))
        P = np.zeros(npt)  # sum of adjacent face perimeters
        for k, (e, l) in enumerate(((ea, la), (eb, lb), (ec, lc))):
            scatter_add(fm, f[:, k], half[:, None] * np.cross(e, n))
            scatter_add(s, f[:, k], np.abs(half) * (2.0 + l * per))
            scatter_add(N, f[:, k], m)
            scatter_add(P, f[:, k], perim)
        Nn = np.linalg.norm(N, axis=1)
        used = Nn > 0.0
        nv = np.zeros_like(N)
        nv[used] = N[used] / Nn[used, None]

        # Tangential mesh control: force density net, tangent part only.
        i, j = self._edges[:, 0], self._edges[:, 1]
        d = (x[j] - x[i]) * self._edge_q[:, None]
        ft = np.zeros((npt, 3))
        scatter_add(ft, i, d)
        scatter_add(ft, j, -d)
        scatter_add(s, i, self._edge_q)
        scatter_add(s, j, self._edge_q)

        fn = np.einsum("ij,ij->i", fm, nv)
        tn = np.einsum("ij,ij->i", ft, nv)
        out = fn[:, None] * nv + (ft - tn[:, None] * nv)
        # The projector turns with the vertex normal: |dP/dx| <= 2 |dN/dx| / |N|,
        # and the rows of dN/dx sum to at most the adjacent perimeters.
        rot = np.zeros(npt)
        rot[used] = 2.0 * P[used] / Nn[used]
        mag = np.linalg.norm(fm, axis=1) + np.linalg.norm(ft, axis=1)
        extra = rot * mag

        if len(self._bedges):
            # Free edge: full film force except along the boundary tangent t,
            # the net only along t.
            bi, bj = self._bedges[:, 0], self._bedges[:, 1]
            de = x[bj] - x[bi]
            traw = np.zeros((npt, 3))
            scatter_add(traw, bi, de)
            scatter_add(traw, bj, de)
            b = np.unique(self._bedges)
            tr = traw[b]
            tp = tr - np.einsum("ij,ij->i", tr, nv[b])[:, None] * nv[b]
            tpn = np.linalg.norm(tp, axis=1)
            ok = tpn > 0.0
            b, tp, tpn, tr = b[ok], tp[ok], tpn[ok], tr[ok]
            t = tp / tpn[:, None]
            fmt = np.einsum("ij,ij->i", fm[b], t)
            # Mesh control along the edge from the boundary edges only: it
            # vanishes when the edge nodes are evenly spaced, so it puts no
            # spurious tangential load on an edge cable.
            fb = np.zeros((npt, 3))
            qd = self._bedge_q[:, None] * de
            scatter_add(fb, bi, qd)
            scatter_add(fb, bj, -qd)
            ftt = np.einsum("ij,ij->i", fb[b], t)
            out[b] = fm[b] + (ftt - fmt)[:, None] * t
            # |d(t t^T)| <= 2 |dt|; the rows of dt/dx sum to at most
            # (2 + 2 |t_raw| P / |N|) / |t_proj| (two neighbours, normal turning).
            dt_rows = (2.0 + np.linalg.norm(tr, axis=1) * rot[b]) / tpn
            extra[b] = 2.0 * dt_rows * (mag[b] + np.linalg.norm(fb[b], axis=1))
        force += out
        stiffness += s + extra

    def stencil(self):
        return self.faces

    def energy(self, x):
        return float(np.sum(self.tension * self.areas(x)))

    def to_dict(self):
        return {"type": "MembraneGoal", "faces": self.faces.tolist(), "tension": self.tension.tolist(),
                "tangential": self.tangential}

    @classmethod
    def from_dict(cls, data):
        return cls(data["faces"], data.get("tension", 1.0), data.get("tangential", 1.0))
