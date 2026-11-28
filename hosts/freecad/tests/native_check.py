"""Native (non-FreeCAD) half of run_freecad_tests.sh.

Reads the JSON written by fc_test_adapter.py and checks it with this
machine's Python, numpy and scipy:

1. the saddle relaxed inside FreeCAD equals the same problem solved here;
2. the Part-face hypar results (triangle membrane and the old edge net,
   both on FreeCAD's irregular tessellation) against the minimal surface
   on that boundary. That surface is not the hypar itself; it is computed
   here on fine regular grids with the membrane goal (65x65, checked
   against 33x33 for its own error) and interpolated with scipy.

Usage: native_check.py OUT_JSON REPO
"""

import json
import sys

sys.path.insert(0, sys.argv[2])
import numpy as np  # noqa: E402
from scipy.interpolate import griddata  # noqa: E402

import formrelax as fr  # noqa: E402

d = json.load(open(sys.argv[1]))
s = fr.ParticleSystem(d["saddle_start"])
s.add(fr.LengthGoal(fr.mesh.edges_from_faces(d["faces"]), 0.0, 1.0), fr.AnchorGoal(d["corners"]))
native = fr.relax(s, tol=1e-10).positions
diff = np.abs(native - np.array(d["saddle"])).max()
print(f"native numpy {np.__version__} vs FreeCAD numpy {d['numpy']}: max diff {diff:.2e}")
assert diff < 1e-12, diff

h = d["hypar_h"]


def reference(n):
    pts, _ = fr.grid(n, n)
    faces = fr.mesh.grid_faces(n, n)
    bnd = fr.mesh.boundary_vertices(faces)
    x, y = pts[bnd, 0], pts[bnd, 1]
    pts[bnd, 2] = h * (x + y - 2 * x * y)
    sysm = fr.ParticleSystem(pts).add(fr.MembraneGoal(faces, 1.0), fr.AnchorGoal(bnd))
    r = fr.relax(sysm, tol=1e-12)
    assert r.converged
    return r.positions


ref, coarse = reference(65), reference(33)
ref_err = np.abs(griddata(ref[:, :2], ref[:, 2], coarse[:, :2], method="cubic") - coarse[:, 2]).max()
hyp = h * (ref[:, 0] + ref[:, 1] - 2 * ref[:, 0] * ref[:, 1])
print(f"minimal surface on the hypar boundary: max distance from the hypar {np.abs(ref[:, 2] - hyp).max():.3e}; "
      f"65x65 vs 33x33 reference {ref_err:.1e}")
errs = {}
for model, res in d["hypar"].items():
    p = np.array(res["points"])
    inside = (p[:, 0] > 1e-9) & (p[:, 0] < 1 - 1e-9) & (p[:, 1] > 1e-9) & (p[:, 1] < 1 - 1e-9)
    zr = griddata(ref[:, :2], ref[:, 2], p[inside, :2], method="cubic")
    errs[model] = float(np.abs(p[inside, 2] - zr).max())
    zh = h * (p[:, 0] + p[:, 1] - 2 * p[:, 0] * p[:, 1])
    print(f"Part face hypar ({model}): max |z - minimal surface| {errs[model]:.3e}, "
          f"max |z - hypar| {np.abs(p[:, 2] - zh).max():.3e}")
assert errs["auto/mefisto"] < 0.2 * errs["force_density/mefisto"], errs
print("pillow centre heights:", {k: round(v, 5) for k, v in d["pillow"].items()},
      "Poisson", round(0.0737 * 0.2, 5))
if "irregular_pillow" in d:
    print("irregular pillow:", d["irregular_pillow"])
print("native comparison OK")
