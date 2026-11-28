"""Headless FreeCAD check of the adapter. Run through run_freecad_tests.sh.

FreeCADCmd exits 0 even on an uncaught exception, so the runner looks for
the FORMRELAX_FREECAD_OK marker. Results are written to the JSON file
named by FORMRELAX_OUT (under the home directory: the flatpak has a
private /tmp) so the runner can compare against a native Python run.
"""

import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

try:
    import numpy as np
    import FreeCAD
    import Mesh
    import Part

    import formrelax_freecad as frc
    import formrelax as fr

    out = {"numpy": np.__version__, "python": sys.version.split()[0],
           "freecad": ".".join(FreeCAD.Version()[:3])}
    print("numpy", np.__version__, "python", out["python"], "FreeCAD", out["freecad"])
    # formrelax itself must not have pulled FreeCAD in: check its sources.
    pkg = os.path.dirname(fr.__file__)
    for root, _, files in os.walk(pkg):
        for f in files:
            if f.endswith(".py"):
                src = open(os.path.join(root, f)).read()
                assert "import FreeCAD" not in src and "import bpy" not in src, f

    doc = FreeCAD.newDocument("formrelax_test")

    # 1. Flat 11x11 grid mesh with two opposite corners raised by 0.5.
    n, h = 11, 0.5
    pts, _ = fr.grid(n, n, size=(1.0, 1.0))
    faces = fr.mesh.grid_faces(n, n)
    corners = [0, n - 1, n * (n - 1), n * n - 1]
    start = pts.copy()
    start[[0, n * n - 1], 2] = h
    feat = doc.addObject("Mesh::Feature", "Grid")
    feat.Mesh = frc.arrays_to_mesh(start, faces)
    doc.recompute()

    new, result = frc.relax_object(feat, anchors=corners, tol=1e-10)
    assert result.converged, result
    rp, rf = frc.mesh_to_arrays(new)
    assert np.array_equal(rf, faces)
    print(f"saddle: {result.iterations} iterations, residual {result.residual:.1e}, "
          f"{new.Mesh.CountPoints} points written to {new.Name}")

    # Saddle check: quadric fit around the centre has a negative Hessian determinant.
    c = (n * n) // 2
    near = np.argsort(np.linalg.norm(rp[:, :2] - rp[c, :2], axis=1))[:25]
    X, Y, Z = (rp[near, 0] - rp[c, 0]), (rp[near, 1] - rp[c, 1]), rp[near, 2]
    A = np.column_stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y])
    co = np.linalg.lstsq(A, Z, rcond=None)[0]
    det = 4 * co[3] * co[5] - co[4] ** 2
    print(f"centre Hessian det {det:.3f} (negative = saddle), z centre {rp[c, 2]:.6f}")
    assert det < 0

    # Same problem straight through formrelax (FreeCAD's numpy), no adapter.
    sys_direct = fr.ParticleSystem(start)
    sys_direct.add(fr.LengthGoal(fr.mesh.edges_from_faces(faces), 0.0, 1.0),
                   fr.AnchorGoal(corners))
    direct = fr.relax(sys_direct, tol=1e-10).positions
    diff = float(np.abs(rp - direct).max())
    print(f"adapter (read back from Mesh::Feature) vs direct formrelax: max diff {diff:.2e}")
    assert diff < 1e-6  # FreeCAD stores mesh points as 32-bit floats
    out["saddle"] = direct.tolist()
    out["saddle_start"] = start.tolist()
    out["faces"] = faces.tolist()
    out["corners"] = corners

    # 2. Raised corners given as points (the macro's workflow): flat grid,
    #    the corners pulled to target positions.
    flat = doc.addObject("Mesh::Feature", "Flat")
    flat.Mesh = frc.arrays_to_mesh(pts, faces)
    targets = [(0, 0, h), (1, 0, 0), (0, 1, 0), (1, 1, h)]
    new2, r2 = frc.relax_object(flat, anchors=None, anchor_points=targets, tol=1e-10)
    rp2, _ = frc.mesh_to_arrays(new2)
    d2 = float(np.abs(rp2 - rp).max())
    print(f"anchor_points route vs index route: max diff {d2:.2e}")
    assert r2.converged and d2 < 1e-6

    # 3. A pillow: same flat mesh, boundary held, pressure up.
    new3, r3 = frc.relax_object(flat, name="Pillow", pressure=0.2, tol=1e-10)
    rp3, _ = frc.mesh_to_arrays(new3)
    print(f"pillow: converged {r3.converged}, centre height {rp3[c, 2]:.5f}, "
          f"boundary still flat {np.abs(rp3[fr.mesh.boundary_vertices(faces), 2]).max():.1e}")
    # Every mesh edge (diagonals too) is a force density spring, so the net is
    # stiffer than the quad-only net of the Poisson test in tests/test_pressure.py.
    assert r3.converged and rp3[c, 2] > 0.005

    # 4. A Part face: the ruled surface between two skew lines is a hypar.
    e1 = Part.LineSegment(FreeCAD.Vector(0, 0, 0), FreeCAD.Vector(1, 0, h)).toShape()
    e2 = Part.LineSegment(FreeCAD.Vector(0, 1, h), FreeCAD.Vector(1, 1, 0)).toShape()
    face = Part.makeRuledSurface(e1, e2)
    pobj = doc.addObject("Part::Feature", "Hypar")
    pobj.Shape = face
    doc.recompute()
    new4, r4 = frc.relax_object(pobj, tessellation=0.01, tol=1e-10)
    p4, f4 = frc.mesh_to_arrays(new4)
    # Distance from the exact hypar z(x, y) = h (x + y - 2 x y) (bilinear through the corners)
    zx = h * (p4[:, 0] + p4[:, 1] - 2 * p4[:, 0] * p4[:, 1])
    dev = float(np.abs(p4[:, 2] - zx).max())
    print(f"Part face: {len(p4)} points, {len(f4)} triangles, converged {r4.converged}, "
          f"max |z - hypar| {dev:.3e}")
    assert r4.converged and dev < 0.05

    with open(os.environ.get("FORMRELAX_OUT", os.path.expanduser("~/formrelax_fc_out.json")), "w") as fh:
        json.dump(out, fh)
    print("FORMRELAX_FREECAD_OK")
except Exception:
    traceback.print_exc()
    print("FORMRELAX_FREECAD_FAILED")
