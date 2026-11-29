"""An inflated cushion: a square membrane with its edge held, under pressure.

Uniform surface tension 1 and pressure 2 on the unit square, a large
deflection (no small-deflection formula applies): a surface of constant
mean curvature, 2 H sigma = p.
"""

import numpy as np
from _common import out_path, render

import formrelax as fr

n = 31
points, _ = fr.grid(n, n)
faces = fr.mesh.grid_faces(n, n)
cushion = fr.ParticleSystem(points).add(fr.MembraneGoal(faces, 1.0), fr.PressureGoal(faces, 2.0),
                                        fr.AnchorGoal(fr.mesh.boundary_vertices(faces)))
r = fr.relax(cushion, tol=1e-10)
x = r.positions
print(f"converged {r.converged}, {r.iterations} iterations ({r.newton_steps} Newton steps), stable {r.stable}; "
      f"centre height {x[:, 2].max():.4f}")
render(out_path("cushion"), x, faces, "Cushion: surface tension 1, pressure 2", elev=30, azim=-55, zoom=1.05)
