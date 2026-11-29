"""Offscreen GUI check of FormRelax.FCMacro (selection driven). Writes a log
file next to FORMRELAX_OUT because print goes to the Report view."""
import os, sys, traceback
log = open(os.path.join(os.path.dirname(os.environ["FORMRELAX_OUT"]), "gui.log"), "w")
try:
    HERE = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(HERE))
    import FreeCAD, FreeCADGui, Draft
    import formrelax_freecad as frc, formrelax as fr
    import numpy as np
    doc = FreeCAD.newDocument("macro_test")
    pts, _ = fr.grid(9, 9, size=(1.0, 1.0)); faces = fr.mesh.grid_faces(9, 9)
    m = doc.addObject("Mesh::Feature", "Flat"); m.Mesh = frc.arrays_to_mesh(pts, faces)
    marks = [Draft.make_point(*p) for p in [(0, 0, 0.5), (1, 0, 0), (0, 1, 0), (1, 1, 0.5)]]
    doc.recompute()
    FreeCADGui.Selection.clearSelection()
    for o in [m] + marks:
        FreeCADGui.Selection.addSelection(o)
    macro = os.path.join(os.path.dirname(HERE), "FormRelax.FCMacro")
    FreeCADGui.doCommand(f"exec(open({macro!r}).read(), {{'__file__': {macro!r}, '__name__': '__main__'}})")
    new = doc.getObject("Flat_relaxed")
    p, _ = frc.mesh_to_arrays(new)
    log.write(f"macro created {new.Label}, corner z {p[0,2]:.3f} {p[80,2]:.3f}, centre z {p[40,2]:.4f}\n")
    assert abs(p[0, 2] - 0.5) < 1e-6 and abs(p[80, 2] - 0.5) < 1e-6
    src = open(macro).read()

    def run_variant(sel, **consts):
        code = src
        for k, v in consts.items():
            line = next(l for l in code.splitlines() if l.startswith(k + " = "))
            code = code.replace(line, f"{k} = {v!r}", 1)
        FreeCADGui.Selection.clearSelection()
        for o in sel:
            FreeCADGui.Selection.addSelection(o)
        ns = {"__file__": macro, "__name__": "__main__"}
        exec(code, ns)
        return ns

    # Free edges with cables: four Draft points at the corners of a flat 2x2 film.
    pts2, _ = fr.grid(9, 9, size=(2.0, 2.0), origin=(-1.0, -1.0, 0.0))
    m2 = doc.addObject("Mesh::Feature", "Film"); m2.Mesh = frc.arrays_to_mesh(pts2, faces)
    marks2 = [Draft.make_point(*p) for p in [(-1, -1, 0), (1, -1, 0), (-1, 1, 0), (1, 1, 0)]]
    doc.recompute()
    run_variant([m2] + marks2, CABLE_TENSION=2.0)
    q, _ = frc.mesh_to_arrays(doc.getObject("Film_relaxed"))
    log.write(f"macro cables: bottom edge midpoint y {q[4, 1]:.4f} (arc of radius 2: {-1 + 2 - 3 ** 0.5:.4f})\n")
    assert abs(q[4, 1] - (1 - 3 ** 0.5)) < 5e-3

    # Closed solid with a constant volume.
    box = doc.addObject("Part::Box", "Box")
    box.Length = box.Width = box.Height = 1.0  # the default is 10 mm
    doc.recompute()
    run_variant([box], VOLUME_MODE="constant", MAX_LENGTH=0.15)
    b, _ = frc.mesh_to_arrays(doc.getObject("Box_relaxed"))
    A = np.column_stack([2 * b, np.ones(len(b))])
    cen = np.linalg.lstsq(A, (b * b).sum(axis=1), rcond=None)[0][:3]
    rad = np.linalg.norm(b - cen, axis=1)
    log.write(f"macro box bubble: radius {rad.mean():.4f} +- {rad.std():.1e} (sphere of volume 1: "
              f"{(3 / (4 * 3.141592653589793)) ** (1 / 3):.4f})\n")
    assert rad.std() < 1e-2 * rad.mean()

    # Stability in the report: a spring icosahedron under pressure 1.05
    # (limit 1.088), started just outside its unstable state.
    v, f = fr.mesh.icosphere(0)
    e = fr.mesh.edges_from_faces(f)
    L0 = np.linalg.norm(v[e[:, 1]] - v[e[:, 0]], axis=1).mean()
    c = 1.05 * 1.25 * (3.0 + 5.0**0.5)
    disc = np.sqrt(900.0 - 120.0 * c * L0)
    a_s, a_u = (30.0 - disc) / (2 * c), (30.0 + disc) / (2 * c)
    scale = 1.02 * a_u / L0
    for esc, name in ((3, "BalloonA"), (0, "BalloonB")):
        ball = doc.addObject("Mesh::Feature", name)
        ball.Mesh = frc.arrays_to_mesh(v * scale, f)
        doc.recompute()
        ns = run_variant([ball], MODEL="spring", REST_FACTOR=float(1.0 / scale), PRESSURE=1.05, MAX_ESCAPES=esc)
        info = ns["info"]
        bp, _ = frc.mesh_to_arrays(doc.getObject(name + "_relaxed"))
        edge = np.linalg.norm(bp[e[:, 1]] - bp[e[:, 0]], axis=1).mean()
        log.write(f"macro stability, MAX_ESCAPES = {esc}: '{info['message']}'; warnings {info['warnings']}; "
                  f"edge {edge:.6f} (stable {a_s:.6f}, unstable {a_u:.6f})\n")
        assert len(info["warnings"]) == 1
        if esc:
            assert info["stable"] and info["escapes"] == 1 and abs(edge - a_s) < 1e-5
        else:
            assert info["stable"] is False and "UNSTABLE" in info["message"] and abs(edge - a_u) < 1e-5
    log.write("FORMRELAX_GUI_OK\n")
except Exception:
    log.write(traceback.format_exc())
log.close()
os._exit(0)
