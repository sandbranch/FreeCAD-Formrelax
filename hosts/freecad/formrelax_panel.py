"""FormRelax task panel for FreeCAD: relax a mesh with live preview.

Select a mesh (or a Part object), optionally plus point objects to pull
the nearest vertices to (as in ``FormRelax.FCMacro``), then run
``FormRelaxPanel.FCMacro`` (or ``formrelax_panel.show_panel()``). The
panel has the model, tension and pressure (spin boxes with sliders),
the springs' rest factor, edge cable tension and volume mode. Relax runs
the solver and updates a preview mesh object while it iterates, with the
iteration count and residual below the button, then the result and its
stability; a warning line appears when the solver had to leave an
unstable equilibrium, ended at one, or did not converge. With "Live"
ticked, changing a value relaxes again (from the last result, so small
changes take a few steps). OK
keeps the preview as ``<name> relaxed``; Cancel deletes it.

Lives outside the ``formrelax`` package (which never imports FreeCAD).
"""

from __future__ import annotations

import math
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import formrelax_freecad as frc  # noqa: E402  (puts the repository on sys.path)
from formrelax.model import MODELS, relax_arrays  # noqa: E402

ACTIVE = None  #: the open panel, for scripts and tests


def _qt():
    from PySide import QtCore, QtGui  # FreeCAD's PySide shim (PySide6 in FreeCAD 1.x)

    try:
        from PySide import QtWidgets
    except ImportError:  # older shims keep the widgets in QtGui
        QtWidgets = QtGui
    return QtCore, QtGui, QtWidgets


class FormRelaxPanel:
    """The task panel. ``obj``: a Mesh::Feature or Part object; ``anchor_points``: optional (K, 3)."""

    def __init__(self, obj, anchor_points=None, hold_boundary=False):
        import FreeCAD

        QtCore, QtGui, QtWidgets = _qt()
        self.obj = obj
        self.doc = obj.Document
        if hasattr(obj, "Mesh"):
            self.points, self.faces = frc.mesh_to_arrays(obj.Mesh)
        else:
            self.points, self.faces = frc.shape_to_arrays(
                obj.Shape, max_length=obj.Shape.BoundBox.DiagonalLength / 30.0)
        self.anchor_points = anchor_points or None
        self.anchors = "boundary" if (not anchor_points or hold_boundary) else None
        self.start = self.points.copy()
        self.last = None  # positions of the last relaxed state (live updates start there)
        self.result = None
        self.updates = 0  # preview refreshes (for tests)
        self.preview = None
        self._busy = False
        self._t_last = 0.0
        self.refresh = 0.1  #: seconds between preview refreshes while iterating

        self.form = QtWidgets.QWidget()
        self.form.setWindowTitle("FormRelax")
        lay = QtWidgets.QFormLayout(self.form)
        self.label_obj = QtWidgets.QLabel(f"{obj.Label}: {len(self.points)} points, {len(self.faces)} triangles")
        lay.addRow(self.label_obj)

        self.model = QtWidgets.QComboBox()
        self.model.addItems(list(MODELS))
        lay.addRow("Model", self.model)

        self.tension, self.tension_slider = self._spin_slider(lay, "Tension", 1.0, 0.001, 1000.0, log=True)
        self.pressure, self.pressure_slider = self._spin_slider(lay, "Pressure", 0.0, -100.0, 100.0, log=False,
                                                                slider_span=1.0)
        self.rest = QtWidgets.QDoubleSpinBox()
        self.rest.setRange(0.0, 10.0)
        self.rest.setDecimals(4)
        self.rest.setSingleStep(0.01)
        self.rest.setValue(1.0)
        self.rest.setToolTip("Springs model only: rest length / starting length (< 1 prestresses)")
        lay.addRow("Rest factor", self.rest)
        self.cable = QtWidgets.QDoubleSpinBox()
        self.cable.setRange(0.0, 1e6)
        self.cable.setDecimals(4)
        self.cable.setToolTip("Constant tension edge cables on the free edges (0: none)")
        lay.addRow("Edge cable tension", self.cable)
        self.volume = QtWidgets.QComboBox()
        self.volume.addItems(["none", "constant", "gas"])
        lay.addRow("Volume", self.volume)
        self.gas = QtWidgets.QDoubleSpinBox()
        self.gas.setRange(0.0, 1e6)
        self.gas.setDecimals(4)
        self.gas.setValue(1.0)
        lay.addRow("Gas pressure", self.gas)

        self.live = QtWidgets.QCheckBox("Live: relax again when a value changes")
        lay.addRow(self.live)
        self.button = QtWidgets.QPushButton("Relax")
        lay.addRow(self.button)
        self.status = QtWidgets.QLabel("not relaxed yet")
        self.status.setWordWrap(True)
        lay.addRow(self.status)
        # Shown only when the solve left an unstable equilibrium, ended at
        # one, or did not converge (formrelax.model.describe_result).
        self.warning = QtWidgets.QLabel("")
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet("color: #b85c00; font-weight: bold;")
        self.warning.setVisible(False)
        lay.addRow(self.warning)

        self.timer = QtCore.QTimer()
        self.timer.setSingleShot(True)
        self.timer.setInterval(300)
        self.timer.timeout.connect(self.relax)
        self.button.clicked.connect(self.relax)
        for w in (self.tension, self.pressure, self.rest, self.cable, self.gas):
            w.valueChanged.connect(self._changed)
        for w in (self.model, self.volume):
            w.currentIndexChanged.connect(self._changed)
        FreeCAD.Console.PrintLog("FormRelax panel opened\n")

    # -- widgets -----------------------------------------------------------------

    def _spin_slider(self, lay, name, value, lo, hi, log, slider_span=None):
        QtCore, QtGui, QtWidgets = _qt()
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(lo, hi)
        spin.setDecimals(4)
        spin.setSingleStep(0.01 if not log else 0.1)
        spin.setValue(value)
        slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        slider.setRange(0, 1000)
        if log:  # 1000 steps over lo..hi on a log scale
            a, b = math.log10(lo), math.log10(hi)
            to_s = lambda v: int(round(1000 * (math.log10(max(v, lo)) - a) / (b - a)))  # noqa: E731
            to_v = lambda s: 10 ** (a + (b - a) * s / 1000)  # noqa: E731
        else:  # linear over -span..span (the spin box allows more)
            to_s = lambda v: int(round(500 + 500 * max(-1.0, min(1.0, v / slider_span))))  # noqa: E731
            to_v = lambda s: slider_span * (s - 500) / 500  # noqa: E731
        slider.setValue(to_s(value))
        guard = {"on": False}

        def from_slider(s):
            if not guard["on"]:
                guard["on"] = True
                spin.setValue(to_v(s))
                guard["on"] = False

        def from_spin(v):
            if not guard["on"]:
                guard["on"] = True
                slider.setValue(to_s(v))
                guard["on"] = False

        slider.valueChanged.connect(from_slider)
        spin.valueChanged.connect(from_spin)
        row = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(spin)
        h.addWidget(slider)
        lay.addRow(name, row)
        return spin, slider

    def _changed(self, *args):
        if self.live.isChecked():
            self.timer.start()

    def settings(self):
        """The build_system keyword arguments for the current widget values."""
        kw = dict(model=self.model.currentText(), stiffness=self.tension.value(), rest_factor=self.rest.value(),
                  anchors=self.anchors, anchor_points=self.anchor_points)
        if self.pressure.value():
            kw["pressure"] = self.pressure.value()
        if self.cable.value() > 0.0:
            kw["cable_tension"] = self.cable.value()
        mode = self.volume.currentText()
        if mode != "none":
            kw["volume_mode"] = mode
            kw["volume"] = float(abs(__import__("formrelax").PressureGoal(self.faces).volume(self.start)))
            if mode == "gas":
                kw["gas_pressure"] = self.gas.value()
        return kw

    # -- relaxing ----------------------------------------------------------------

    def _show(self, x, faces, text):
        if self.preview is None or self.doc.getObject(self.preview.Name) is None:
            self.preview = self.doc.addObject("Mesh::Feature", self.obj.Name + "_relaxed")
            self.preview.Label = self.obj.Label + " preview"
        self.preview.Mesh = frc.arrays_to_mesh(x, faces)
        self.doc.recompute()
        self.status.setText(text)
        self.updates += 1
        # Let Qt repaint. (Under Qt's offscreen platform, both this and
        # FreeCADGui.updateGui() hang while a startup script runs; the GUI
        # test therefore runs under Xvfb.)
        _qt()[0].QCoreApplication.processEvents()

    def relax(self):
        if self._busy:
            self.timer.start()  # try again when this run is done
            return None
        self._busy = True
        self.button.setEnabled(False)
        try:
            kw = self.settings()
            # Start from the last result (a small change then takes a few
            # steps), except for springs, whose rest lengths come from the
            # starting geometry.
            warm = self.last is not None and kw["model"] != "spring"
            start = self.last if warm else self.start
            faces_holder = {}  # noqa: F841 (kept simple: preview uses the input faces while iterating)

            def callback(it, x, residual):
                now = time.time()
                if now - self._t_last > self.refresh:  # at most 10 preview refreshes a second
                    self._t_last = now
                    self._show(x, faces_holder.get("faces", self.faces),
                               f"relaxing: {it} iterations, residual {residual:.2e}")
                return False

            pts = start.copy()  # anchored points sit at the same place in both
            try:
                x, result, info = relax_arrays(pts, self.faces, tol=1e-9, max_iter=100_000, callback=callback, **kw)
            except (ValueError, FloatingPointError) as exc:
                self.status.setText(f"error: {exc}")
                self.warning.setVisible(False)
                return None
            self.result, self.info = result, info
            self.warning.setText("\n".join("Warning: " + t for t in info["warnings"]))
            self.warning.setVisible(bool(info["warnings"]))
            self.last = x if result.converged else None
            self._show(x, info["faces"], info["message"])
            return result
        finally:
            self._busy = False
            self.button.setEnabled(True)

    # -- task dialog interface -----------------------------------------------------

    def getStandardButtons(self):
        QtCore, QtGui, QtWidgets = _qt()
        return QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel

    def accept(self):
        import FreeCADGui

        global ACTIVE
        self.timer.stop()
        if self.preview is None:
            self.relax()
        if self.preview is not None:
            self.preview.Label = self.obj.Label + " relaxed"
        FreeCADGui.Control.closeDialog()
        ACTIVE = None
        return True

    def reject(self):
        import FreeCADGui

        global ACTIVE
        self.timer.stop()
        if self.preview is not None and self.doc.getObject(self.preview.Name) is not None:
            self.doc.removeObject(self.preview.Name)
            self.doc.recompute()
        self.preview = None
        FreeCADGui.Control.closeDialog()
        ACTIVE = None
        return True


def show_panel():
    """Open the panel for the current selection (one mesh or Part object, optional points)."""
    import FreeCAD
    import FreeCADGui

    global ACTIVE
    sel = FreeCADGui.Selection.getSelection()
    targets = [o for o in sel if hasattr(o, "Mesh") or (hasattr(o, "Shape") and o.Shape.Faces)]
    points = frc.vertex_targets_from_objects([o for o in sel if o not in targets])
    if len(targets) != 1:
        FreeCAD.Console.PrintError("FormRelax: select exactly one mesh or Part face object\n")
        return None
    if FreeCADGui.Control.activeDialog():
        FreeCADGui.Control.closeDialog()
    ACTIVE = FormRelaxPanel(targets[0], anchor_points=points or None)
    FreeCADGui.Control.showDialog(ACTIVE)
    return ACTIVE
