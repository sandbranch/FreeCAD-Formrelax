"""Offscreen GUI check of FormRelax.FCMacro (selection driven). Writes a log
file next to FORMRELAX_OUT because print goes to the Report view."""
import os, sys, traceback
log = open(os.path.join(os.path.dirname(os.environ["FORMRELAX_OUT"]), "gui.log"), "w")
try:
    HERE = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(HERE))
    import FreeCAD, FreeCADGui, Draft
    import formrelax_freecad as frc, formrelax as fr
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
    log.write("FORMRELAX_GUI_OK\n")
except Exception:
    log.write(traceback.format_exc())
log.close()
os._exit(0)
