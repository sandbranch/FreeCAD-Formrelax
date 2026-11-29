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

import time  # noqa: E402

# FreeCADCmd buffers stdout until exit, so progress goes to a file as well.
_PROGRESS = open(os.environ.get("FORMRELAX_OUT", os.path.expanduser("~/formrelax_fc_out.json")) + ".progress", "w")
_T0 = time.time()


def step(name):
    _PROGRESS.write(f"{time.time() - _T0:7.1f} s  {name}\n")
    _PROGRESS.flush()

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

    step("1 saddle")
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

    step("2 anchor points")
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

    step("3 pillow")
    # 3. A pillow: same flat mesh, boundary held, pressure up. "auto" picks the
    #    triangle membrane (surface tension 1) because the whole boundary is held;
    #    the old edge model ("force_density", every edge, diagonals too) for comparison.
    series = 0.0737 * 0.2  # small deflection Poisson value 0.0737 p a^2 / T
    pillow = {}
    for model in ("auto", "force_density"):
        new3, r3 = frc.relax_object(flat, name="Pillow_" + model, pressure=0.2, tol=1e-10, model=model)
        rp3, _ = frc.mesh_to_arrays(new3)
        assert r3.converged and rp3[c, 2] > 0.005
        assert np.abs(rp3[fr.mesh.boundary_vertices(faces), 2]).max() < 1e-6
        pillow[model] = float(rp3[c, 2])
        print(f"pillow ({model}): centre height {rp3[c, 2]:.5f} vs Poisson {series:.5f}, "
              f"rel error {(rp3[c, 2] - series) / series:+.3f}")
    out["pillow"] = pillow

    step("3b irregular pillow")
    # 3b. Pillow on an irregular mesh of the same square from MeshPart (Mefisto).
    try:
        import MeshPart
        sq = Part.makePlane(1.0, 1.0)
        m = MeshPart.meshFromShape(Shape=sq, MaxLength=0.07)
        sobj = doc.addObject("Mesh::Feature", "IrregularSquare")
        sobj.Mesh = m
        ip, ifc = frc.mesh_to_arrays(sobj)
        # Normals up (the pressure pushes along the right-hand normal).
        tri = ip[ifc]
        up = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2] > 0
        ifc[~up] = ifc[~up][:, [0, 2, 1]]
        sobj.Mesh = frc.arrays_to_mesh(ip, ifc)
        ic = int(np.argmin(np.linalg.norm(ip[:, :2] - 0.5, axis=1)))
        irr = {"points": len(ip), "triangles": len(ifc), "centre_offset": float(np.linalg.norm(ip[ic, :2] - 0.5))}
        for model in ("auto", "force_density"):
            new3b, r3b = frc.relax_object(sobj, name="IrregularPillow_" + model, pressure=0.2, tol=1e-10,
                                          model=model)
            q3, _ = frc.mesh_to_arrays(new3b)
            assert r3b.converged
            # Height at the square's centre, interpolated over the relaxed triangles.
            tri = q3[ifc]
            v0, v1, v2 = tri[:, 0, :2], tri[:, 1, :2], tri[:, 2, :2]
            d = (v1[:, 1] - v2[:, 1]) * (v0[:, 0] - v2[:, 0]) + (v2[:, 0] - v1[:, 0]) * (v0[:, 1] - v2[:, 1])
            l1 = ((v1[:, 1] - v2[:, 1]) * (0.5 - v2[:, 0]) + (v2[:, 0] - v1[:, 0]) * (0.5 - v2[:, 1])) / d
            l2 = ((v2[:, 1] - v0[:, 1]) * (0.5 - v2[:, 0]) + (v0[:, 0] - v2[:, 0]) * (0.5 - v2[:, 1])) / d
            l3 = 1 - l1 - l2
            k = int(np.flatnonzero((l1 >= -1e-12) & (l2 >= -1e-12) & (l3 >= -1e-12))[0])
            zc = float(l1[k] * tri[k, 0, 2] + l2[k] * tri[k, 1, 2] + l3[k] * tri[k, 2, 2])
            irr[model] = zc
            print(f"irregular pillow ({model}, {len(ip)} points): centre height {zc:.5f} vs Poisson "
                  f"{series:.5f}, rel error {(zc - series) / series:+.3f}")
        out["irregular_pillow"] = irr
    except ImportError:
        print("MeshPart not available; irregular pillow skipped")

    step("4 Part hypar")
    # 4. A Part face: the ruled surface between two skew lines is a hypar.
    e1 = Part.LineSegment(FreeCAD.Vector(0, 0, 0), FreeCAD.Vector(1, 0, h)).toShape()
    e2 = Part.LineSegment(FreeCAD.Vector(0, 1, h), FreeCAD.Vector(1, 1, 0)).toShape()
    face = Part.makeRuledSurface(e1, e2)
    pobj = doc.addObject("Part::Feature", "Hypar")
    pobj.Shape = face
    doc.recompute()
    out["hypar"] = {}
    # OpenCASCADE's display tessellation (the earlier default) keeps each straight
    # edge as one segment: only 4 boundary vertices and long slivers along the
    # edges. MeshPart (max_length) meshes the face evenly.
    cases = [("auto", "occ", dict(max_length=None, tessellation=0.01)),
             ("force_density", "occ", dict(max_length=None, tessellation=0.01)),
             ("auto", "mefisto", dict(max_length=0.05)),
             ("force_density", "mefisto", dict(max_length=0.05))]
    for model, mesher, kw in cases:
        step(f"  hypar {model} {mesher}")
        new4, r4 = frc.relax_object(pobj, name=f"Hypar_{model}_{mesher}", tol=1e-10, model=model, **kw)
        p4, f4 = frc.mesh_to_arrays(new4)
        # Distance from the hypar z(x, y) = h (x + y - 2 x y) (bilinear through the corners)
        zx = h * (p4[:, 0] + p4[:, 1] - 2 * p4[:, 0] * p4[:, 1])
        dev = float(np.abs(p4[:, 2] - zx).max())
        nb = len(fr.mesh.boundary_vertices(f4))
        print(f"Part face ({model}, {mesher}): {len(p4)} points ({nb} on the boundary), {len(f4)} triangles, "
              f"converged {r4.converged}, {r4.iterations} iterations, max |z - hypar| {dev:.3e}")
        assert r4.converged and dev < 0.05
        out["hypar"][f"{model}/{mesher}"] = {"points": p4.tolist(), "faces": f4.tolist()}
    out["hypar_h"] = h

    step("5 bubbles")
    # 5. Closed solids: a Part box held at constant volume becomes the sphere of
    #    the same volume; a Part sphere with an isothermal gas law settles where
    #    p0 V0 / V = 2 sigma / R, R^2 = 3 p0 V0 / (8 pi sigma).
    def sphere_fit(x):
        """Least squares centre; the vertex mean is off when vertices cluster (OCC sphere poles)."""
        A = np.column_stack([2 * x, np.ones(len(x))])
        c = np.linalg.lstsq(A, (x * x).sum(axis=1), rcond=None)[0][:3]
        return np.linalg.norm(x - c, axis=1)

    box = doc.addObject("Part::Box", "Box")
    box.Length = box.Width = box.Height = 1.0  # the default is 10 mm
    doc.recompute()
    new5, r5 = frc.relax_object(box, name="Bubble_constant", volume_mode="constant", max_length=0.15, tol=1e-10,
                                max_iter=20_000)
    g5 = r5.info["volume_goal"]
    p5, f5 = frc.mesh_to_arrays(new5)
    R5 = (3 * g5.volume_target / (4 * np.pi)) ** (1 / 3)
    rad5 = sphere_fit(p5)
    print(f"box -> bubble (constant volume): {len(p5)} points, model {r5.info['model']}, converged {r5.converged}, "
          f"{r5.iterations} iterations; V {g5.volume(r5.positions):.12f} (target {g5.volume_target:.12f}); "
          f"radius error mean {abs(rad5.mean() / R5 - 1):.2e}, max {np.abs(rad5 / R5 - 1).max():.2e}; "
          f"pressure {g5.pressure:.5f} vs 2 sigma / R {2 / R5:.5f}")
    assert r5.converged and r5.info["model"] == "membrane"
    assert abs(g5.volume(r5.positions) / g5.volume_target - 1) < 1e-12
    assert np.abs(rad5 / R5 - 1).max() < 1.5e-2 and abs(g5.pressure * R5 / 2 - 1) < 1e-2
    out["bubble_constant"] = {"points": len(p5), "radius_err": float(np.abs(rad5 / R5 - 1).max()),
                              "pressure_err": float(abs(g5.pressure * R5 / 2 - 1))}

    step("5b gas bubble")
    sph = doc.addObject("Part::Sphere", "Sphere")
    sph.Radius = 1.0
    doc.recompute()
    V0 = 4 / 3 * np.pi
    new6, r6 = frc.relax_object(sph, name="Bubble_gas", volume_mode="gas", gas_pressure=1.0, volume=V0,
                                max_length=0.15, tol=1e-10, max_iter=20_000)
    g6 = r6.info["volume_goal"]
    p6, _ = frc.mesh_to_arrays(new6)
    R6 = np.sqrt(3 * 1.0 * V0 / (8 * np.pi))
    rad6 = sphere_fit(p6)
    print(f"sphere -> gas law bubble: {len(p6)} points, converged {r6.converged}, {r6.iterations} iterations; "
          f"mean radius {rad6.mean():.5f} vs analytic {R6:.5f} (error {abs(rad6.mean() / R6 - 1):.2e}); "
          f"max {np.abs(rad6 / R6 - 1).max():.2e}; gas pressure {g6.pressure:.5f}, 2 sigma / R {2 / rad6.mean():.5f}")
    assert r6.converged and abs(rad6.mean() / R6 - 1) < 3e-2
    out["bubble_gas"] = {"points": len(p6), "radius_err": float(abs(rad6.mean() / R6 - 1))}

    step("6 cables")
    # 6. Open mesh, four corners anchored, cables of tension 2 on the free edges:
    #    each side becomes an arc of radius T / sigma = 2 through its corners.
    n6 = 17
    sq, _ = fr.grid(n6, n6, size=(2.0, 2.0), origin=(-1.0, -1.0, 0.0))
    fsq = fr.mesh.grid_faces(n6, n6)
    film = doc.addObject("Mesh::Feature", "FreeEdgeFilm")
    film.Mesh = frc.arrays_to_mesh(sq, fsq)
    cs = [0, n6 - 1, n6 * (n6 - 1), n6 * n6 - 1]
    new7, r7 = frc.relax_object(film, anchors=cs, cable_tension=2.0, tol=1e-10, max_iter=20_000)
    p7, _ = frc.mesh_to_arrays(new7)
    dev7 = float(np.abs(np.linalg.norm(p7[:n6, :2] - np.array([0.0, -1.0 - np.sqrt(3.0)]), axis=1) - 2.0).max())
    print(f"free edge film with cables: model {r7.info['model']}, converged {r7.converged}, {r7.iterations} "
          f"iterations; edge vs arc R = T / sigma = 2: max distance {dev7:.2e} (sag {p7[n6 // 2, 1] + 1:.4f})")
    assert r7.converged and r7.info["model"] == "membrane" and dev7 < 5e-4
    out["cable_arc_dev"] = dev7

    step("7 stability")
    # 7. Stability in result.info: a spring icosahedron under pressure 1.05
    #    (limit 1.088), started just outside its unstable state. Newton lands
    #    there; by default the solver leaves it for the stable state.
    v8, f8 = fr.mesh.icosphere(0)
    e8 = fr.mesh.edges_from_faces(f8)
    L8 = np.linalg.norm(v8[e8[:, 1]] - v8[e8[:, 0]], axis=1).mean()
    c8 = 1.05 * 1.25 * (3.0 + 5.0**0.5)
    disc8 = np.sqrt(900.0 - 120.0 * c8 * L8)
    a_s8, a_u8 = (30.0 - disc8) / (2 * c8), (30.0 + disc8) / (2 * c8)
    scale8 = 1.02 * a_u8 / L8
    ball = doc.addObject("Mesh::Feature", "Balloon")
    ball.Mesh = frc.arrays_to_mesh(v8 * scale8, f8)
    doc.recompute()
    stab = {}
    for esc in (3, 0):
        new8, r8 = frc.relax_object(ball, name=f"Balloon_esc{esc}", model="spring", rest_factor=1.0 / scale8,
                                    pressure=1.05, tol=1e-10, max_escapes=esc)
        p8, _ = frc.mesh_to_arrays(new8)
        edge8 = np.linalg.norm(p8[e8[:, 1]] - p8[e8[:, 0]], axis=1).mean()
        i8 = r8.info
        print(f"stability, max_escapes {esc}: {i8['message']}; warnings {i8['warnings']}; edge {edge8:.6f} "
              f"(stable {a_s8:.6f}, unstable {a_u8:.6f})")
        assert i8["stable"] == r8.stable and i8["escapes"] == r8.escapes and i8["stability_eig"] == r8.stability_eig
        assert len(i8["warnings"]) == 1
        if esc:
            assert r8.stable and r8.escapes == 1 and abs(edge8 - a_s8) < 1e-5
        else:
            assert r8.stable is False and r8.stability_eig > 1e-3 and abs(edge8 - a_u8) < 1e-5
        stab[f"esc{esc}"] = {"stable": r8.stable, "eig": r8.stability_eig, "escapes": r8.escapes}
    out["stability"] = stab

    step("writing json")
    with open(os.environ.get("FORMRELAX_OUT", os.path.expanduser("~/formrelax_fc_out.json")), "w") as fh:
        json.dump(out, fh)
    print("FORMRELAX_FREECAD_OK")
except Exception:
    traceback.print_exc()
    print("FORMRELAX_FREECAD_FAILED")
