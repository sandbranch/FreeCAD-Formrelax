"""A cable-edged sail: a film held only at four corners at alternating heights.

Constant tension cables (T = 3, film sigma = 1) on the free edges; each
edge is pulled into a curve of radius T / sigma in the film's plane at
that edge, and the film between them is a minimal surface.
"""

import numpy as np
from _common import out_path, render

import formrelax as fr

n = 25
points, _ = fr.grid(n, n, size=(2, 2), origin=(-1, -1, 0))
faces = fr.mesh.grid_faces(n, n)
corners = np.array([0, n - 1, n * (n - 1), n * n - 1])
targets = points[corners].copy()
targets[:, 2] = [0.9, 0.0, 0.0, 0.9]
cables = fr.edge_cables(faces, tension=3.0)
sail = fr.ParticleSystem(points).add(fr.MembraneGoal(faces, 1.0), cables, fr.AnchorGoal(corners, targets))
r = fr.relax(sail, tol=1e-10, max_iter=50_000)
x = r.positions
ij = np.arange(n * n).reshape(n, n)
edges = [ij[0], ij[:, -1], ij[-1][::-1], ij[::-1, 0]]
mid = x[ij[0, n // 2]]
print(f"converged {r.converged}, {r.iterations} iterations ({r.newton_steps} Newton steps), stable {r.stable}; "
      f"edge midpoint pulled in to y = {mid[1]:.4f} (straight edge: -1)")
render(out_path("sail"), x, faces, "Sail: four corners, edge cables", cables=[x[e] for e in edges],
       elev=22, azim=-35)
