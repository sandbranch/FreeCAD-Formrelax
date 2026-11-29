"""A soap film between two rings: the catenoid r = c cosh(z / c).

Rings of radius 1 at z = +-0.5; c solves cosh(0.5 / c) c = 1 (the larger
root, the stable catenoid).
"""

import numpy as np
from _common import out_path, render

import formrelax as fr

nt, nz, H = 48, 25, 0.5
T, Z = np.meshgrid(2 * np.pi * np.arange(nt) / nt, np.linspace(-H, H, nz))
points = np.column_stack([np.cos(T).ravel(), np.sin(T).ravel(), Z.ravel()])
idx = np.arange(nt * nz).reshape(nz, nt)
nxt = np.roll(idx, -1, axis=1)
a, b, c_, d = idx[:-1].ravel(), nxt[:-1].ravel(), idx[1:].ravel(), nxt[1:].ravel()
faces = np.vstack([np.column_stack([a, b, d]), np.column_stack([a, d, c_])])
film = fr.ParticleSystem(points).add(fr.MembraneGoal(faces, 1.0), fr.AnchorGoal(np.r_[idx[0], idx[-1]]))
r = fr.relax(film, tol=1e-10)
x = r.positions

lo, hi = 0.5, 1.0  # larger root of c cosh(H / c) = 1
for _ in range(200):
    c = 0.5 * (lo + hi)
    lo, hi = (lo, c) if c * np.cosh(H / c) > 1 else (c, hi)
rad = np.hypot(x[:, 0], x[:, 1])
err = np.abs(rad - c * np.cosh(x[:, 2] / c)).max()
print(f"converged {r.converged}, {r.iterations} iterations, stable {r.stable}; neck {rad.min():.5f}, "
      f"c = {c:.5f}, largest radial error {err:.1e}")
render(out_path("catenoid"), x, faces, f"Catenoid between two rings (neck {rad.min():.3f})", elev=22, azim=-60)
