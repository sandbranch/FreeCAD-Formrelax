"""GUI check of the FormRelax task panel (formrelax_panel.py).

Run in GUI mode under Xvfb (Qt's offscreen platform hangs in
processEvents while a startup script runs). print goes to the
Report view, so results go to panel.log next to FORMRELAX_OUT; the runner
greps FORMRELAX_PANEL_OK. Drives the real widgets: the Relax button, the
spin boxes and sliders, the Live timer, OK and Cancel.
"""
import os
import sys
import time
import traceback

out_dir = os.path.dirname(os.environ["FORMRELAX_OUT"])
log = open(os.path.join(out_dir, "panel.log"), "w")


import faulthandler  # noqa: E402

_fh = open(os.path.join(out_dir, "panel.trace"), "w")
faulthandler.dump_traceback_later(90, exit=False, file=_fh)


def w(msg):
    log.write(msg + "\n")
    log.flush()


try:
    HERE = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(HERE))
    import FreeCAD
    import FreeCADGui
    import numpy as np

    import formrelax_freecad as frc  # puts the repository on sys.path
    import formrelax as fr
    import formrelax_panel
    from formrelax.model import relax_arrays

    def wait_for(cond, seconds=20.0):
        t0 = time.time()
        from PySide import QtCore
        while not cond() and time.time() - t0 < seconds:
            QtCore.QCoreApplication.processEvents()
            time.sleep(0.02)
        return cond()

    def centre_z(obj):
        p, _ = frc.mesh_to_arrays(obj)
        return p[np.argmin(np.hypot(p[:, 0] - 0.5, p[:, 1] - 0.5)), 2]

    doc = FreeCAD.newDocument("panel_test")
    n = 15
    pts, _ = fr.grid(n, n)
    faces = fr.mesh.grid_faces(n, n)
    m = doc.addObject("Mesh::Feature", "Flat")
    m.Mesh = frc.arrays_to_mesh(pts, faces)
    doc.recompute()
    FreeCADGui.Selection.clearSelection()
    FreeCADGui.Selection.addSelection(m)

    # Open through the macro, as a user would.
    macro = os.path.join(os.path.dirname(HERE), "FormRelaxPanel.FCMacro")
    exec(open(macro).read(), {"__file__": macro, "__name__": "__main__"})
    panel = formrelax_panel.ACTIVE
    assert panel is not None and FreeCADGui.Control.activeDialog()
    w(f"panel open: {panel.label_obj.text()}")

    # 1. Relax button with a pressure typed into the spin box: membrane pillow.
    panel.pressure.setValue(0.2)
    assert panel.pressure_slider.value() == 600  # slider follows (0.2 of span 1 -> 500 + 100)
    panel.button.click()
    assert wait_for(lambda: panel.result is not None)
    prev = doc.getObject("Flat_relaxed")
    ref, r, info = relax_arrays(pts, faces, model="auto", stiffness=1.0, anchors="boundary", pressure=0.2, tol=1e-9)
    got, _ = frc.mesh_to_arrays(prev)
    d = np.abs(got - ref).max()
    w(f"relax: status '{panel.status.text()}'; preview vs direct formrelax {d:.1e}; centre z {centre_z(prev):.5f} "
      f"(Poisson series 0.0737 p a^2 / T = {0.0736713 * 0.2:.5f})")
    assert panel.result.converged and "converged" in panel.status.text() and "iterations" in panel.status.text()
    assert "stable (rightmost eigenvalue" in panel.status.text() and not panel.warning.isVisible()
    assert d < 1e-6 and info["model"] == "membrane"

    # 2. Live: tick it, move the tension slider; the timer relaxes again from
    #    the last state. Tension 2 halves a small deflection.
    panel.live.setChecked(True)
    before = panel.updates
    z1 = centre_z(prev)
    target = panel.tension_slider.value() + int(round(1000 * np.log10(2.0) / 6.0))  # log scale, 1e-3..1e3
    panel.tension_slider.setValue(target)
    t2 = panel.tension.value()
    assert abs(t2 - 2.0) < 0.01, t2
    assert wait_for(lambda: panel.updates > before and abs(panel.result and centre_z(prev) - z1) > 1e-4)
    assert wait_for(lambda: not panel._busy)
    ref2, _, _ = relax_arrays(pts, faces, stiffness=t2, anchors="boundary", pressure=0.2, tol=1e-9)
    got2, _ = frc.mesh_to_arrays(prev)
    d2 = np.abs(got2 - ref2).max()
    w(f"live: tension slider -> {t2:.4f}, relaxed again by the timer ({panel.updates - before} preview updates): "
      f"centre z {z1:.5f} -> {centre_z(prev):.5f}; vs direct {d2:.1e}; status '{panel.status.text()}'")
    assert d2 < 1e-6

    # 3. A slow case shows intermediate iteration counts while it runs:
    #    dynamic relaxation forced on a fine grid (Newton would finish in 5 steps).
    seen = []
    orig = formrelax_panel.relax_arrays

    def slow(*a, **k):
        k["method"] = "dr"
        cb = k["callback"]

        def spy(it, x, res):
            out = cb(it, x, res)
            seen.append(panel.status.text())
            return out
        k["callback"] = spy
        return orig(*a, **k)

    formrelax_panel.relax_arrays = slow
    panel.refresh = 0.0  # refresh on every iteration for this check
    panel.live.setChecked(False)
    panel.pressure.setValue(0.3)
    panel.button.click()
    assert wait_for(lambda: not panel._busy)
    formrelax_panel.relax_arrays = orig
    live_texts = sorted({t for t in seen if t.startswith("relaxing")})
    w(f"progress: {len(live_texts)} distinct live status texts during a DR run, e.g. '{live_texts[0] if live_texts else ''}'"
      f"; final '{panel.status.text()}'")
    assert len(live_texts) >= 2

    # 4. OK keeps the preview as "<name> relaxed" and closes the panel.
    view = FreeCADGui.ActiveDocument.ActiveView
    view.viewIsometric()
    view.fitAll()
    shot = os.path.join(out_dir, "panel.png")
    try:
        view.saveImage(shot, 800, 600, "White")
        w(f"screenshot {shot}")
    except Exception as exc:  # offscreen has no GL
        w(f"no screenshot ({exc})")
    try:  # the whole window, task panel included
        FreeCADGui.getMainWindow().grab().save(os.path.join(out_dir, "panel_window.png"))
    except Exception as exc:
        w(f"no window grab ({exc})")
    panel.accept()
    assert not FreeCADGui.Control.activeDialog() and formrelax_panel.ACTIVE is None
    kept = doc.getObject("Flat_relaxed")
    w(f"OK: kept '{kept.Label}', panel closed")
    assert kept.Label == "Flat relaxed"

    # 5. Cancel removes its preview.
    FreeCADGui.Selection.clearSelection()
    FreeCADGui.Selection.addSelection(m)
    p2 = formrelax_panel.show_panel()
    p2.button.click()
    assert wait_for(lambda: p2.result is not None)
    name = p2.preview.Name
    p2.reject()
    assert doc.getObject(name) is None and not FreeCADGui.Control.activeDialog()
    w(f"Cancel: preview {name} removed, panel closed")

    # 6. Stability shown: a spring icosahedron under pressure 1.05 (limit
    #    1.088), started just outside its unstable state. Newton lands there,
    #    the check leaves it for the stable state, and the panel says so.
    v, f = fr.mesh.icosphere(0)
    e = fr.mesh.edges_from_faces(f)
    L0 = np.linalg.norm(v[e[:, 1]] - v[e[:, 0]], axis=1).mean()
    c = 1.05 * 1.25 * (3.0 + 5.0**0.5)
    disc = np.sqrt(900.0 - 120.0 * c * L0)
    a_s, a_u = (30.0 - disc) / (2 * c), (30.0 + disc) / (2 * c)
    scale = 1.02 * a_u / L0
    ball = doc.addObject("Mesh::Feature", "Balloon")
    ball.Mesh = frc.arrays_to_mesh(v * scale, f)
    doc.recompute()
    FreeCADGui.Selection.clearSelection()
    FreeCADGui.Selection.addSelection(ball)
    p3 = formrelax_panel.show_panel()
    p3.model.setCurrentIndex(p3.model.findText("spring"))
    p3.rest.setValue(1.0 / scale)
    p3.pressure.setValue(1.05)
    p3.button.click()
    assert wait_for(lambda: p3.result is not None)
    bp, _ = frc.mesh_to_arrays(p3.preview)
    edge = np.linalg.norm(bp[e[:, 1]] - bp[e[:, 0]], axis=1).mean()
    # The spin box keeps 4 decimals of the rest factor: compare with formrelax
    # run directly on the panel's own value (and the stable edge for it).
    bs, _ = frc.mesh_to_arrays(ball)
    ref3, r3, _ = relax_arrays(bs, f, model="spring", rest_factor=p3.rest.value(), pressure=1.05, anchors=None,
                               tol=1e-9)
    d3 = np.abs(bp - ref3).max()
    w(f"stability: status '{p3.status.text()}'; warning '{p3.warning.text()}'; edge {edge:.6f} "
      f"(stable {a_s:.6f}, unstable {a_u:.6f} at the unrounded rest factor); preview vs direct {d3:.1e}")
    assert p3.result.stable and p3.result.escapes == 1 and r3.stable and r3.escapes == 1
    assert d3 < 1e-5 and abs(edge - a_s) < 1e-3 < abs(edge - a_u)
    assert p3.warning.isVisible() and "1 unstable equilibrium" in p3.warning.text()
    assert "stable (rightmost eigenvalue" in p3.status.text()
    p3.reject()
    w("FORMRELAX_PANEL_OK")
except Exception:
    w(traceback.format_exc())
log.close()
os._exit(0)
