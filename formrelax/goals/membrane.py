"""MembraneGoal: uniform isotropic surface tension on triangles (soap film).

Unlike a net of edge springs, the force here comes from the triangle
areas, so the surface tension is the same whatever the triangulation: a
mesh with diagonals is not stiffer than one without, and an irregular
mesh carries the same tension as a regular one.

Analytic Jacobian (``MembraneGoal.jacobian``, for Newton steps)
--------------------------------------------------------------

Notation per face ``(x_0, x_1, x_2)``: ``e_k = x_{k+2} - x_{k+1}`` (indices
mod 3) the edge opposite corner ``k``, ``m = (x_1 - x_0) x (x_2 - x_0)``
(``|m| = 2A``), ``n = m / |m|``, ``[v]x`` the cross product matrix
(``[v]x w = v x w``), ``h = sigma / 2``. All Jacobians are of forces
(minus the stiffness), in 3x3 blocks "row particle, column particle".

1. Area force. ``F_k = h e_k x n``. Since ``m = x_0 x x_1 + x_1 x x_2 +
   x_2 x x_0``, ``dm/dx_l = [e_l]x``, and ``dn/dx_l = Pn [e_l]x`` with
   ``Pn = (I - n n^T) / |m|``. With ``de_k/dx_l = (delta_{l,k+2} -
   delta_{l,k+1}) I`` and ``d(e x n) = -[n]x de + [e]x dn``:

       K_kl = dF_k/dx_l = h ( [e_k]x Pn [e_l]x
                              - [n]x (delta_{l,k+2} - delta_{l,k+1}) ).

   This is the whole Jacobian for ``tangential=None`` (the Hessian of
   ``-sigma A``, so symmetric). The vertex sum ``f_i = sum_faces F`` gives
   ``dfm_i/dx_j = sum`` of ``K_kl`` over the faces where ``i`` is corner
   ``k`` and ``j`` is corner ``l``.

2. Vertex normal. ``N_i = sum_{faces at i} m``, ``nu_i = N_i / |N_i|``, so
   ``dnu_i/dx_j = Q_i sum_{faces at i and j} [e_l]x`` (``l`` the corner of
   ``j`` in that face), ``Q_i = (I - nu_i nu_i^T) / |N_i|``.

3. Interior vertex. With the net force ``ft_i = sum_edges q_ij (x_j - x_i)``
   (``dft_i/dx_j = L_ij``: ``q_ij I`` off the diagonal, ``-sum q I`` on it),
   the force ``out_i = nu nu^T fm_i + (I - nu nu^T) ft_i = ft_i + nu (nu .
   g_i)`` with ``g_i = fm_i - ft_i``. Differentiating the product:

       d out_i/dx_j = nu nu^T dfm_i/dx_j + (I - nu nu^T) L_ij
                      + W_i dnu_i/dx_j,    W_i = (nu . g_i) I + nu g_i^T.

   So every block is a per row vertex 3x3 matrix times a per element block:
   ``M1_i = nu nu^T`` on the face blocks ``K_kl``, ``M2_i = W_i Q_i`` on the
   face blocks ``[e_l]x``, ``M3_i = I - nu nu^T`` on the net's Laplacian.

4. Free edge vertex ``b``. ``t_raw = sum`` over the boundary edges at ``b``
   of ``x_head - x_tail`` (each boundary edge adds to both its ends),
   ``t_p = (I - nu nu^T) t_raw``, ``t = t_p / |t_p|``, and
   ``out_b = fm_b + t (t . (fb_b - fm_b))`` with ``fb_b`` the boundary net
   (Laplacian ``Lb``). Then, with ``r = t . (fb_b - fm_b)``, ``R = r I +
   t (fb_b - fm_b)^T`` and ``U = (I - t t^T) / |t_p|``:

       d out_b = (I - t t^T) dfm_b + t t^T Lb + R dt,
       dt      = U d t_p,
       d t_p   = (I - nu nu^T) d t_raw - ((nu . t_raw) I + nu t_raw^T) dnu_b,

   ``d t_raw/dx_j`` being ``+-I`` for the ends of the boundary edges at
   ``b``. So boundary rows use ``M1 = I - t t^T``, ``M2 = -R U ((nu .
   t_raw) I + nu t_raw^T) Q_b``, ``M3 = 0``, plus ``t t^T`` on the
   boundary net's Laplacian and ``R U (I - nu nu^T)`` on ``d t_raw``.
   Boundary vertices where ``t_p`` vanishes keep the interior formula, as in
   :meth:`MembraneGoal.accumulate`.

Degenerate faces (``m = 0``) and isolated vertices (``N = 0``) get zero
derivative terms where ``1/|m|`` or ``1/|N|`` would appear (the force code
also treats ``n`` and ``nu`` as zero there). The blocks are built for all
faces at once (batched 3x3 products) and returned as COO triplets;
duplicates are summed by the sparse assembly. Checked against complex step
derivatives to rounding level (``tests/test_newton.py``) on closed, regular,
random Delaunay, flat and two-boundary meshes; the force code accepts complex
positions for that (``_norm`` instead of ``np.linalg.norm``).
"""

from __future__ import annotations

import numpy as np

from .base import Goal, _broadcast, _norm, register, scatter_add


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
        mm = _norm(m)
        safe = np.where(mm > 0.0, mm, 1.0)
        n = m / safe[:, None]
        half = 0.5 * self.tension
        la, lb, lc = (_norm(e) for e in (ea, eb, ec))
        perim = la + lb + lc
        per = perim / safe  # perimeter / (2A)
        if self.tangential is None:
            for k, (e, l) in enumerate(((ea, la), (eb, lb), (ec, lc))):
                scatter_add(force, f[:, k], half[:, None] * np.cross(e, n))
                scatter_add(stiffness, f[:, k], np.abs(half) * (2.0 + l * per))
            return

        npt = len(x)
        fm = np.zeros((npt, 3), dtype=x.dtype)
        s = np.zeros(npt, dtype=x.dtype)
        N = np.zeros((npt, 3), dtype=x.dtype)
        P = np.zeros(npt, dtype=x.dtype)  # sum of adjacent face perimeters
        for k, (e, l) in enumerate(((ea, la), (eb, lb), (ec, lc))):
            scatter_add(fm, f[:, k], half[:, None] * np.cross(e, n))
            scatter_add(s, f[:, k], np.abs(half) * (2.0 + l * per))
            scatter_add(N, f[:, k], m)
            scatter_add(P, f[:, k], perim)
        Nn = _norm(N)
        used = Nn > 0.0
        nv = np.zeros_like(N)
        nv[used] = N[used] / Nn[used, None]

        # Tangential mesh control: force density net, tangent part only.
        i, j = self._edges[:, 0], self._edges[:, 1]
        d = (x[j] - x[i]) * self._edge_q[:, None]
        ft = np.zeros((npt, 3), dtype=x.dtype)
        scatter_add(ft, i, d)
        scatter_add(ft, j, -d)
        scatter_add(s, i, self._edge_q)
        scatter_add(s, j, self._edge_q)

        fn = np.einsum("ij,ij->i", fm, nv)
        tn = np.einsum("ij,ij->i", ft, nv)
        out = fn[:, None] * nv + (ft - tn[:, None] * nv)
        # The projector turns with the vertex normal: |dP/dx| <= 2 |dN/dx| / |N|,
        # and the rows of dN/dx sum to at most the adjacent perimeters.
        rot = np.zeros(npt, dtype=x.dtype)
        rot[used] = 2.0 * P[used] / Nn[used]
        mag = _norm(fm) + _norm(ft)
        extra = rot * mag

        if len(self._bedges):
            # Free edge: full film force except along the boundary tangent t,
            # the net only along t.
            bi, bj = self._bedges[:, 0], self._bedges[:, 1]
            de = x[bj] - x[bi]
            traw = np.zeros((npt, 3), dtype=x.dtype)
            scatter_add(traw, bi, de)
            scatter_add(traw, bj, de)
            b = np.unique(self._bedges)
            tr = traw[b]
            tp = tr - np.einsum("ij,ij->i", tr, nv[b])[:, None] * nv[b]
            tpn = _norm(tp)
            ok = tpn > 0.0
            b, tp, tpn, tr = b[ok], tp[ok], tpn[ok], tr[ok]
            t = tp / tpn[:, None]
            fmt = np.einsum("ij,ij->i", fm[b], t)
            # Mesh control along the edge from the boundary edges only: it
            # vanishes when the edge nodes are evenly spaced, so it puts no
            # spurious tangential load on an edge cable.
            fb = np.zeros((npt, 3), dtype=x.dtype)
            qd = self._bedge_q[:, None] * de
            scatter_add(fb, bi, qd)
            scatter_add(fb, bj, -qd)
            ftt = np.einsum("ij,ij->i", fb[b], t)
            out[b] = fm[b] + (ftt - fmt)[:, None] * t
            # |d(t t^T)| <= 2 |dt|; the rows of dt/dx sum to at most
            # (2 + 2 |t_raw| P / |N|) / |t_proj| (two neighbours, normal turning).
            dt_rows = (2.0 + _norm(tr) * rot[b]) / tpn
            extra[b] = 2.0 * dt_rows * (mag[b] + _norm(fb[b]))
        force += out
        stiffness += s + extra

    def jacobian(self, x):
        """Analytic ``dF/dx`` as COO triplets (derivation in the module docstring)."""
        from ..newton import block_coo, skew

        f = self.faces
        npt = len(x)
        I3 = np.eye(3)
        a, b, c = x[f[:, 0]], x[f[:, 1]], x[f[:, 2]]
        E = np.stack([c - b, a - c, b - a], axis=1)  # (F, 3, 3): edge opposite each corner
        m = np.cross(E[:, 2], -E[:, 1])
        mm = np.sqrt(np.einsum("ij,ij->i", m, m))
        ok = mm > 0.0
        inv = np.where(ok, 1.0 / np.where(ok, mm, 1.0), 0.0)
        n = m * inv[:, None]
        half = 0.5 * self.tension
        Sn = skew(n)
        SE = skew(E.reshape(-1, 3)).reshape(-1, 3, 3, 3)  # [e_k]x, (F, corner, 3, 3)
        Pn = (I3 - n[:, :, None] * n[:, None, :]) * inv[:, None, None]  # (I - n n^T) / |m|
        PSE = Pn[:, None] @ SE  # dn/dx_k = Pn [e_k]x
        # Area force block of corner k with respect to corner l (per face).
        K = half[:, None, None, None, None] * (SE[:, :, None] @ PSE[:, None, :])
        for k in range(3):
            K[:, k, (k + 2) % 3] -= half[:, None, None] * Sn
            K[:, k, (k + 1) % 3] += half[:, None, None] * Sn
        ri = np.repeat(f, 3, axis=1).reshape(-1)  # row corner k, col corner l
        ci = np.tile(f, (1, 3)).reshape(-1)
        if self.tangential is None:
            return block_coo(ri, ci, K.reshape(-1, 3, 3))

        # Vertex quantities (as in accumulate).
        fm = np.zeros((npt, 3))
        N = np.zeros((npt, 3))
        for k in range(3):
            scatter_add(fm, f[:, k], half[:, None] * np.cross(E[:, k], n))
            scatter_add(N, f[:, k], m)
        Nn = np.sqrt(np.einsum("ij,ij->i", N, N))
        used = Nn > 0.0
        invN = np.where(used, 1.0 / np.where(used, Nn, 1.0), 0.0)
        nv = N * invN[:, None]
        nnT = nv[:, :, None] * nv[:, None, :]
        P = I3 - nnT
        Q = P * invN[:, None, None]  # dnv_i = Q_i dN_i
        i, j = self._edges[:, 0], self._edges[:, 1]
        d = (x[j] - x[i]) * self._edge_q[:, None]
        ft = np.zeros((npt, 3))
        scatter_add(ft, i, d)
        scatter_add(ft, j, -d)
        g = fm - ft
        sv = np.einsum("ij,ij->i", nv, g)
        W = sv[:, None, None] * I3 + nv[:, :, None] * g[:, None, :]
        # Row multipliers: M1 on the area force blocks, M2 on the [e_l]x blocks
        # of dN, M3 on the net's Laplacian blocks.
        M1 = nnT
        M2 = W @ Q
        M3 = P
        extra = []
        if len(self._bedges):
            bi, bj = self._bedges[:, 0], self._bedges[:, 1]
            de = x[bj] - x[bi]
            traw = np.zeros((npt, 3))
            scatter_add(traw, bi, de)
            scatter_add(traw, bj, de)
            bv = np.unique(self._bedges)
            tr = traw[bv]
            nb = nv[bv]
            ntr = np.einsum("ij,ij->i", tr, nb)
            tp = tr - ntr[:, None] * nb
            tpn = np.sqrt(np.einsum("ij,ij->i", tp, tp))
            keep = tpn > 0.0
            bv, tr, nb, ntr, tp, tpn = bv[keep], tr[keep], nb[keep], ntr[keep], tp[keep], tpn[keep]
            if len(bv):
                t = tp / tpn[:, None]
                ttT = t[:, :, None] * t[:, None, :]
                fb = np.zeros((npt, 3))
                qd = self._bedge_q[:, None] * de
                scatter_add(fb, bi, qd)
                scatter_add(fb, bj, -qd)
                h = fb[bv] - fm[bv]
                r = np.einsum("ij,ij->i", t, h)
                R = r[:, None, None] * I3 + t[:, :, None] * h[:, None, :]
                RU = R @ ((I3 - ttT) / tpn[:, None, None])
                A = RU @ P[bv]  # on dtraw (scalar times I)
                Vb = -RU @ (ntr[:, None, None] * I3 + nb[:, :, None] * tr[:, None, :]) @ Q[bv]
                M1 = M1.copy()
                M2 = M2.copy()
                M3 = M3.copy()
                M1[bv] = I3 - ttT
                M2[bv] = Vb
                M3[bv] = 0.0
                Mb = np.zeros((npt, 3, 3))  # on the boundary net's Laplacian blocks
                Mt = np.zeros((npt, 3, 3))  # on dtraw
                Mb[bv] = ttT
                Mt[bv] = A
                rr = np.concatenate([bi, bi, bj, bj])
                cc = np.concatenate([bi, bj, bi, bj])
                sgn = np.array([-1.0, 1.0, 1.0, -1.0]).repeat(len(bi))
                q4 = np.tile(self._bedge_q, 4) * sgn
                extra.append((rr, cc, q4[:, None, None] * Mb[rr]))
                # traw_i += x_bj - x_bi for both endpoints i of a boundary edge.
                sg2 = np.array([-1.0, 1.0, -1.0, 1.0]).repeat(len(bi))
                extra.append((rr, cc, sg2[:, None, None] * Mt[rr]))
        # Face blocks: M1_i K_kl + M2_i [e_l]x.
        # (F, k, l) blocks: row corner k, so M1, M2 of f[:, k]; [e_l]x of column corner l.
        B = M1[f][:, :, None] @ K + M2[f][:, :, None] @ SE[:, None]
        rr = np.concatenate([i, i, j, j])
        cc = np.concatenate([i, j, i, j])
        sgn = np.array([-1.0, 1.0, 1.0, -1.0]).repeat(len(i))
        q4 = np.tile(self._edge_q, 4) * sgn
        blocks_r = [ri, rr] + [e[0] for e in extra]
        blocks_c = [ci, cc] + [e[1] for e in extra]
        blocks = [B.reshape(-1, 3, 3), q4[:, None, None] * M3[rr]] + [e[2] for e in extra]
        return block_coo(np.concatenate(blocks_r), np.concatenate(blocks_c), np.concatenate(blocks))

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
