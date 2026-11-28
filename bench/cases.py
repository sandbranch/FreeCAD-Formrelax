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
}
