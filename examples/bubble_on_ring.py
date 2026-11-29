"""A soap bubble on a ring: a film held at a ring of radius 1, holding a volume.

The volume of a hemisphere (2/3 pi) is held exactly (VolumeGoal
"constant"); the film becomes the hemisphere, and the holding pressure is
the Laplace pressure 2 sigma / R = 2.
"""

import numpy as np
from _common import disk, out_path, render

import formrelax as fr

x0, faces = disk(16)
x0[:, 2] = 0.2 * (1 - x0[:, 0] ** 2 - x0[:, 1] ** 2)  # a slight dome to start from
vol = fr.VolumeGoal(faces, "constant", volume=2 / 3 * np.pi)
film = fr.ParticleSystem(x0).add(fr.MembraneGoal(faces, 1.0), vol, fr.AnchorGoal(fr.mesh.boundary_vertices(faces)))
r = fr.relax(film, tol=1e-10)
x = r.positions
dev = np.abs(np.linalg.norm(x, axis=1) - 1).max()
print(f"{len(x)} vertices: converged {r.converged}, {r.iterations} iterations, stable {r.stable}; "
      f"largest distance from the hemisphere {dev:.1e}; pressure {vol.pressure:.4f} (Laplace 2)")
render(out_path("bubble_on_ring"), x, faces, f"Bubble on a ring: pressure {vol.pressure:.3f}", elev=18, azim=-60)
