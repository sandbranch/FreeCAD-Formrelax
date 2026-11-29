"""A soap film on a hypar boundary.

The boundary of the square [-1, 1]^2 is lifted to z = 0.5 x y and held;
a MembraneGoal (uniform surface tension) finds the minimal surface, which
is close to, but not exactly, the hyperbolic paraboloid z = 0.5 x y.
"""

import numpy as np
from _common import out_path, render

import formrelax as fr

n = 25
points, _ = fr.grid(n, n, size=(2, 2), origin=(-1, -1, 0))
faces = fr.mesh.grid_faces(n, n)
boundary = fr.mesh.boundary_vertices(faces)
targets = points[boundary].copy()
targets[:, 2] = 0.5 * targets[:, 0] * targets[:, 1]
film = fr.ParticleSystem(points).add(fr.MembraneGoal(faces, 1.0), fr.AnchorGoal(boundary, targets))
r = fr.relax(film, tol=1e-10)
x = r.positions
off = np.abs(x[:, 2] - 0.5 * x[:, 0] * x[:, 1]).max()
print(f"converged {r.converged}, {r.iterations} iterations, stable {r.stable}; "
      f"largest height difference from z = 0.5 x y: {off:.2e}")
render(out_path("hypar"), x, faces, "Minimal surface on a hypar boundary", elev=28, azim=-50)
