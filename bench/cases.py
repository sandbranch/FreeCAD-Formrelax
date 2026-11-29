"""Benchmark problems for the solver (see bench/run.py).

Each builder returns ``(system, tol)``. The stiff chain is the open
question from round 1 (100 links at EA = 1e5 x weight); the bubbles are
the irregular and regular closed meshes; the rest cover membranes and
nets at a few sizes.
"""

from __future__ import annotations

import os

import numpy as np

import formrelax as fr

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "tests", "data")


def chain(n=100, ea_ratio=1e5, a=1.0, s=3.0, w=1.0):
    L0 = s / n
    t = np.linspace(0.0, 1.0, n + 1)
    pts = np.column_stack([-a + 2.0 * a * t, np.zeros(n + 1), -0.5 * np.sin(np.pi * t)])
    edges = np.column_stack([np.arange(n), np.arange(1, n + 1)])
    ea = ea_ratio * w * s
    sys_ = fr.ParticleSystem(pts)
    sys_.add(fr.LengthGoal(edges, rest_lengths=L0, stiffness=ea / L0), fr.AnchorGoal([0, n]),
             fr.LoadGoal(np.arange(1, n), (0.0, 0.0, -w * L0)))
    return sys_, 1e-8 * w * s


def stiff_net(n=21, ea=1e4, sag=0.3):
    """Square cable net (quad edges, elastic) under a point grid of loads, edges anchored."""
    pts, edges = fr.grid(n, n)
    ij = np.arange(n * n).reshape(n, n)
    bnd = np.unique(np.concatenate([ij[0], ij[-1], ij[:, 0], ij[:, -1]]))
    inner = np.setdiff1d(np.arange(n * n), bnd)
    h = 1.0 / (n - 1)
    sys_ = fr.ParticleSystem(pts)
    sys_.add(fr.LengthGoal(edges, rest_lengths=0.98 * h, stiffness=ea / h, tension_only=True),
             fr.AnchorGoal(bnd), fr.LoadGoal(inner, (0.0, 0.0, -h * h)))
    return sys_, 1e-9


def meshpart_bubble():
    d = np.load(os.path.join(DATA, "meshpart_box_0p15.npz"))
    p, f = d["points"], d["faces"]
    sys_ = fr.ParticleSystem(p)
    sys_.add(fr.MembraneGoal(f, 1.0), fr.VolumeGoal(f, "constant"))
    return sys_, 1e-10


def cube_bubble(levels=3):
    p, f = fr.mesh.icosphere(levels)
    p = p / np.abs(p).max(axis=1)[:, None]
    sys_ = fr.ParticleSystem(p)
    sys_.add(fr.MembraneGoal(f, 1.0), fr.VolumeGoal(f, "constant"))
    return sys_, 1e-10


def gas_bubble(levels=3):
    p, f = fr.mesh.icosphere(levels)
    sys_ = fr.ParticleSystem(p * np.array([1.3, 1.0, 0.8]))
    sys_.add(fr.MembraneGoal(f, 1.0), fr.VolumeGoal(f, "gas", volume=4 / 3 * np.pi, pressure=1.0))
    return sys_, 1e-10


def scherk(n=33):
    pts, _ = fr.grid(n, n, size=(2, 2), origin=(-1, -1, 0))
    faces = fr.mesh.grid_faces(n, n)
    bnd = fr.mesh.boundary_vertices(faces)
    pts[bnd, 2] = np.log(np.cos(pts[bnd, 1]) / np.cos(pts[bnd, 0]))
    sys_ = fr.ParticleSystem(pts)
    sys_.add(fr.MembraneGoal(faces, 1.0), fr.AnchorGoal(bnd))
    return sys_, 1e-10


def pillow(n=41, p=0.2):
    pts, edges = fr.grid(n, n)
    faces = fr.mesh.grid_faces(n, n)
    sys_ = fr.ParticleSystem(pts)
    sys_.add(fr.MembraneGoal(faces, 1.0), fr.PressureGoal(faces, p), fr.AnchorGoal(fr.mesh.boundary_vertices(faces)))
    return sys_, 1e-10


def cst_pillow(n=21, p=1e-3):
    pts, _ = fr.grid(n, n)
    faces = fr.mesh.grid_faces(n, n)
    pts[:, 2] = 0.05 * np.sin(np.pi * pts[:, 0]) * np.sin(np.pi * pts[:, 1])
    sys_ = fr.ParticleSystem(pts)
    flat = pts.copy()
    flat[:, 2] = 0.0
    sys_.add(fr.CSTMembraneGoal(faces, young=1.0, poisson=0.3, thickness=1.0, prestress=0.01, reference=flat),
             fr.PressureGoal(faces, p), fr.AnchorGoal(fr.mesh.boundary_vertices(faces)))
    return sys_, 1e-12


def _disk(n, a=1.0):
    """Rings of 6k points (k = 1..n) zipped into triangles, normals up (as examples/_common.py)."""
    rings = [np.array([0])]
    pts = [[0.0, 0.0]]
    for k in range(1, n + 1):
        th = 2 * np.pi * np.arange(6 * k) / (6 * k)
        rings.append(len(pts) + np.arange(6 * k))
        pts += list(np.column_stack([k / n * a * np.cos(th), k / n * a * np.sin(th)]))
    pts = np.array(pts)
    faces = [[0, rings[1][i], rings[1][(i + 1) % 6]] for i in range(6)]
    for k in range(2, n + 1):
        inner, outer = rings[k - 1], rings[k]
        ti = np.arange(len(inner) + 1) / len(inner)
        to = np.arange(len(outer) + 1) / len(outer)
        i = j = 0
        while i < len(inner) or j < len(outer):
            if j < len(outer) and (i == len(inner) or to[j + 1] <= ti[i + 1]):
                faces.append([inner[i % len(inner)], outer[j], outer[(j + 1) % len(outer)]])
                j += 1
            else:
                faces.append([inner[i], outer[j % len(outer)], inner[(i + 1) % len(inner)]])
                i += 1
    return np.column_stack([pts, np.zeros(len(pts))]), np.array(faces)


def _delaunay_disk(n, a=1.0):
    """The rings of :func:`_disk` triangulated by scipy's Delaunay (as tests/test_volume.py)."""
    from scipy.spatial import Delaunay
    x0, _ = _disk(n, a)
    f = Delaunay(x0[:, :2]).simplices
    p = x0[:, :2]
    u, v = p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]
    cr = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    f[cr < 0] = f[cr < 0][:, [0, 2, 1]]
    return x0, f


def cap_flat(n=24, h=1.0, mesh="delaunay"):
    """Flat film on a ring of radius 1 holding the volume of a cap of height h (h = 1: a
    hemisphere). Starts flat: the solver first projects the disk onto that volume.
    ``mesh="delaunay"`` is the test suite's mesh (scipy), ``"rings"`` the zipped rings."""
    x0, f = _delaunay_disk(n) if mesh == "delaunay" else _disk(n)
    V = np.pi * h * (3 + h * h) / 6
    sys_ = fr.ParticleSystem(x0)
    sys_.add(fr.MembraneGoal(f, 1.0), fr.VolumeGoal(f, "constant", volume=V),
             fr.AnchorGoal(fr.mesh.boundary_vertices(f)))
    return sys_, 1e-10


def hencky_flat(n=8, p=1e-4):
    """CST disc (E t = 1, nu = 0.3), clamped, dead vertical load p, from the flat
    unstressed sheet (no out of plane stiffness at the start): Hencky's problem."""
    x0, f = _disk(n)
    e1 = x0[f[:, 1]] - x0[f[:, 0]]
    e2 = x0[f[:, 2]] - x0[f[:, 0]]
    A0 = 0.5 * np.abs(np.cross(e1, e2)[:, 2])
    load = sum(np.bincount(f[:, k], weights=p * A0 / 3, minlength=len(x0)) for k in range(3))
    sys_ = fr.ParticleSystem(x0)
    sys_.add(fr.CSTMembraneGoal(f, 1.0, 0.3, 1.0), fr.AnchorGoal(fr.mesh.boundary_vertices(f)),
             fr.LoadGoal(np.arange(len(x0)), np.column_stack([0 * load, 0 * load, load])))
    return sys_, 1e-14


def cst_sheet_flat(n=21, p=1e-3):
    """Square CST sheet, edges held, no prestress, follower pressure, from flat."""
    pts, _ = fr.grid(n, n)
    faces = fr.mesh.grid_faces(n, n)
    sys_ = fr.ParticleSystem(pts)
    sys_.add(fr.CSTMembraneGoal(faces, young=1.0, poisson=0.3, thickness=1.0),
             fr.PressureGoal(faces, p), fr.AnchorGoal(fr.mesh.boundary_vertices(faces)))
    return sys_, 1e-12


def flat_bubble(levels=2, squash=0.1):
    """Free floating gas bubble (default membrane) from an icosphere squashed flat in z:
    it inflates to a sphere about 1 / squash times its starting volume."""
    p, f = fr.mesh.icosphere(levels)
    sys_ = fr.ParticleSystem(p * np.array([1.0, 1.0, squash]))
    sys_.add(fr.MembraneGoal(f, 1.0), fr.VolumeGoal(f, "gas", volume=4 / 3 * np.pi, pressure=1.0))
    return sys_, 1e-10


def cable_film(n=21, h=0.5, t=5.0):
    """Flat soap film (default membrane, no volume) on edge cables, only the corners
    held, two of them lifted: the film pulls the cables in and twists into a saddle."""
    pts, _ = fr.grid(n, n, size=(2, 2), origin=(-1, -1, 0))
    faces = fr.mesh.grid_faces(n, n)
    ij = np.arange(n * n).reshape(n, n)
    corners = [ij[0, 0], ij[0, -1], ij[-1, 0], ij[-1, -1]]
    pts[corners, 2] = h * pts[corners, 0] * pts[corners, 1]
    sys_ = fr.ParticleSystem(pts)
    sys_.add(fr.MembraneGoal(faces, 1.0), fr.edge_cables(faces, t), fr.AnchorGoal(corners))
    return sys_, 1e-10


CASES = {
    "chain50_1e4": lambda: chain(50, 1e4),
    "chain100_1e5": lambda: chain(100, 1e5),
    "net21_1e4": lambda: stiff_net(21, 1e4),
    "meshpart_bubble": meshpart_bubble,
    "cube_bubble642": lambda: cube_bubble(3),
    "cube_bubble2562": lambda: cube_bubble(4),
    "gas_bubble642": lambda: gas_bubble(3),
    "scherk33": lambda: scherk(33),
    "scherk65": lambda: scherk(65),
    "pillow41": lambda: pillow(41),
    "cst_pillow21": lambda: cst_pillow(21),
    # flat starts
    "cap_flat12": lambda: cap_flat(12),
    "cap_flat24": lambda: cap_flat(24),
    "cap_flat24_h05": lambda: cap_flat(24, 0.5),
    "cap_flat24_rings": lambda: cap_flat(24, mesh="rings"),
    "hencky_flat8": lambda: hencky_flat(8),
    "hencky_flat16": lambda: hencky_flat(16),
    "cst_sheet_flat21": lambda: cst_sheet_flat(21),
    "cable_film21": lambda: cable_film(21),
    "flat_bubble162": lambda: flat_bubble(2, 0.1),
    "flat_bubble642": lambda: flat_bubble(3, 0.05),
}
