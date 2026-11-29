"""Headless Blender check of the FormRelax add-on. Run through run_blender_tests.sh:

    blender -b --factory-startup --python hosts/blender/tests/bl_check.py

Blender exits 0 even when a --python script raises, so the runner greps
for the FORMRELAX_BLENDER_OK marker, printed only when every check ran.
Each check compares what the operator wrote into Blender (float32 vertex
coordinates) with formrelax run directly on the same arrays, and with
the analytic answer where there is one.
"""

import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

ok = False
try:
    import bpy
    import numpy as np

    import formrelax_blender as frb

    frb.register()
    import formrelax as fr
    from formrelax.model import relax_arrays

    print("Blender", bpy.app.version_string, "Python", sys.version.split()[0], "numpy", np.__version__)
    try:
        import scipy  # noqa: F401
        print("scipy available")
    except ImportError:
        print("no scipy: Newton steps use dense numpy solves (small problems) or dynamic relaxation")
    pkg = os.path.dirname(fr.__file__)
    for fn in os.listdir(pkg):
        if fn.endswith(".py"):
            src = open(os.path.join(pkg, fn)).read()
            assert "import bpy" not in src and "import FreeCAD" not in src, fn

    def obj_points(obj):
        p = np.empty(len(obj.data.vertices) * 3)
        obj.data.vertices.foreach_get("co", p)
        return p.reshape(-1, 3)

    def clear():
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)

    # 1. Saddle: a flat 11x11 grid, corner vertices in an "anchors" group,
    #    two of them lifted 0.5. Force density net (only corners held).
    clear()
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=10, y_subdivisions=10, size=2.0)
    grid = bpy.context.active_object
    pts, tris = frb.mesh_arrays(grid.data)
    corners = [int(i) for i in np.argsort(np.abs(pts[:, 0]) + np.abs(pts[:, 1]))[-4:]]
    for i in corners:
        if pts[i, 0] * pts[i, 1] > 0:
            grid.data.vertices[i].co.z = 0.5
    vg = grid.vertex_groups.new(name="anchors")
    vg.add(corners, 1.0, "REPLACE")
    res = bpy.ops.object.formrelax_relax(model="auto", tol=1e-10)
    assert res == {"FINISHED"}, res
    new = bpy.context.active_object
    assert new is not grid and new.name.startswith(grid.name)
    got = obj_points(new)
    start, tris = frb.mesh_arrays(grid.data)
    ref, r, info = relax_arrays(start, tris, anchors=corners, tol=1e-10)
    diff = np.abs(got - ref).max()
    # quadric fit at the centre: a saddle has a negative Hessian determinant
    c = got[np.argmin(np.hypot(got[:, 0], got[:, 1]))]
    near = got[np.hypot(got[:, 0] - c[0], got[:, 1] - c[1]) < 0.45]
    X, Y = near[:, 0] - c[0], near[:, 1] - c[1]
    A = np.column_stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y])
    co = np.linalg.lstsq(A, near[:, 2], rcond=None)[0]
    det = 4 * co[3] * co[5] - co[4] ** 2
    print(f"saddle ({info['model']}, {r.iterations} iterations, {r.newton_steps} Newton): Blender vs direct "
          f"formrelax {diff:.1e} (float32 storage), centre Hessian det {det:.3f}")
    assert info["model"] == "force_density" and r.converged
    assert diff < 1e-6 and det < -0.1

    # 2. Same grid as a shape key on the original.
    res = bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = grid
    grid.select_set(True)
    res = bpy.ops.object.formrelax_relax(output="SHAPE_KEY", tol=1e-10)
    assert res == {"FINISHED"}
    kb = grid.data.shape_keys.key_blocks
    assert [k.name for k in kb] == ["Basis", "FormRelax"] and kb["FormRelax"].value == 1.0
    sk = np.empty(len(grid.data.vertices) * 3)
    kb["FormRelax"].data.foreach_get("co", sk)
    sk = sk.reshape(-1, 3)
    base = obj_points(grid)
    print(f"shape key: vs direct {np.abs(sk - ref).max():.1e}; base mesh unchanged {np.abs(base - start).max():.1e}")
    assert np.abs(sk - ref).max() < 1e-6 and np.abs(base - start).max() == 0.0

    # 3. Pillow: boundary held (no group), soap film membrane with pressure,
    #    centre deflection against the Poisson series 0.0737 p a^2 / T (small p).
    clear()
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=20, y_subdivisions=20, size=1.0)
    pillow = bpy.context.active_object
    p = 0.02
    res = bpy.ops.object.formrelax_relax(pressure=p, tol=1e-12)
    assert res == {"FINISHED"}
    got = obj_points(bpy.context.active_object)
    w = got[:, 2].max()
    poisson = 0.0736713 * p
    print(f"pillow 21x21 membrane p = {p}: centre {w:.6f}, Poisson series {poisson:.6f}, "
          f"{w / poisson - 1:+.2%}")
    assert abs(w / poisson - 1) < 1e-2

    # 4. Closed mesh, constant volume: a squashed ico sphere relaxes to the
    #    sphere of the same volume (no anchors: free floating).
    clear()
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=1.0)
    ball = bpy.context.active_object
    ball.data.transform(__import__("mathutils").Matrix.Diagonal((1.4, 1.0, 0.7, 1.0)))
    pts0, tris0 = frb.mesh_arrays(ball.data)
    V0 = fr.PressureGoal(tris0).volume(pts0)
    res = bpy.ops.object.formrelax_relax(volume_mode="constant", anchor_group="", tol=1e-10)
    assert res == {"FINISHED"}
    got = obj_points(bpy.context.active_object)
    V = fr.PressureGoal(tris0).volume(got)
    R = (3 * abs(V0) / (4 * np.pi)) ** (1 / 3)
    A = np.column_stack([2 * got, np.ones(len(got))])
    sol = np.linalg.lstsq(A, (got * got).sum(axis=1), rcond=None)[0]
    rad = np.linalg.norm(got - sol[:3], axis=1)
    print(f"ico sphere ({len(got)} vertices) squashed -> constant volume: volume {V / V0 - 1:+.1e}, "
          f"radius error mean {abs(rad.mean() / R - 1):.2e}, spread {np.ptp(rad) / R:.1e}")
    assert abs(V / V0 - 1) < 1e-6 and abs(rad.mean() / R - 1) < 4e-3 and np.ptp(rad) / R < 3e-3

    # 5. Free edges with cables: a square film held at its corners, edge
    #    cable tension 2: each edge an arc of radius T / sigma = 2.
    clear()
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=16, y_subdivisions=16, size=2.0)
    film = bpy.context.active_object
    pts, _ = frb.mesh_arrays(film.data)
    corners = [int(i) for i in np.argsort(np.abs(pts[:, 0]) + np.abs(pts[:, 1]))[-4:]]
    film.vertex_groups.new(name="anchors").add(corners, 1.0, "REPLACE")
    res = bpy.ops.object.formrelax_relax(cable_tension=2.0, tol=1e-10)
    assert res == {"FINISHED"}
    got = obj_points(bpy.context.active_object)
    edge = got[np.abs(pts[:, 1] + 1.0) < 1e-9]
    centre = np.array([0.0, -1.0 - np.sqrt(3.0)])
    dev = np.abs(np.linalg.norm(edge[:, :2] - centre, axis=1) - 2.0).max()
    print(f"film with edge cables T = 2: max distance from the arc of radius 2: {dev:.2e}")
    assert dev < 5e-4

    # 6. Stability in the operator report: a spring icosahedron under pressure
    #    1.05 (limit 1.088), started just outside its unstable state. Newton
    #    lands there; the default leaves it for the stable state and warns,
    #    max escapes 0 keeps it and reports it unstable.
    v, f = fr.mesh.icosphere(0)
    e = fr.mesh.edges_from_faces(f)
    L0 = np.linalg.norm(v[e[:, 1]] - v[e[:, 0]], axis=1).mean()
    c = 1.05 * 1.25 * (3.0 + 5.0**0.5)
    disc = np.sqrt(900.0 - 120.0 * c * L0)
    a_s, a_u = (30.0 - disc) / (2 * c), (30.0 + disc) / (2 * c)
    scale = 1.02 * a_u / L0
    for esc in (3, 0):
        clear()
        me = bpy.data.meshes.new("Balloon")
        me.from_pydata((v * scale).tolist(), [], f.tolist())
        me.update()
        ball = bpy.data.objects.new("Balloon", me)
        bpy.context.scene.collection.objects.link(ball)
        bpy.context.view_layer.objects.active = ball
        ball.select_set(True)
        frb.LAST_REPORT = None
        res = bpy.ops.object.formrelax_relax(model="spring", rest_factor=1.0 / scale, pressure=1.05,
                                             anchor_group="", tol=1e-10, max_escapes=esc)
        assert res == {"FINISHED"}
        got = obj_points(bpy.context.active_object)
        edge = np.linalg.norm(got[e[:, 1]] - got[e[:, 0]], axis=1).mean()
        msg, warns = frb.LAST_REPORT
        print(f"stability, max escapes {esc}: '{msg}'; warnings {warns}; edge {edge:.6f} "
              f"(stable {a_s:.6f}, unstable {a_u:.6f})")
        assert len(warns) == 1
        if esc:
            assert "stable (rightmost eigenvalue" in msg and "1 unstable equilibrium" in warns[0]
            assert abs(edge - a_s) < 1e-5
        else:
            assert "UNSTABLE" in msg and warns[0].startswith("the equilibrium found is unstable")
            assert abs(edge - a_u) < 1e-5

    ok = True
except Exception:
    traceback.print_exc()

if ok:
    print("FORMRELAX_BLENDER_OK")
sys.stdout.flush()
