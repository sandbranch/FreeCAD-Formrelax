"""Blender adapter for FormRelax: relax the active mesh into its equilibrium shape.

Object > FormRelax: Relax Mesh (or F3, "FormRelax"). Reads the active mesh
object (its own vertices, not the modifier result), anchors the vertices
of a vertex group (default ``anchors``; without one, every boundary
vertex), builds a FormRelax system through ``formrelax.model`` (soap
film membrane, force density net or springs; optional pressure, gas law
or constant volume, edge cables) and writes the relaxed vertex positions
back as a new object or as a shape key. The settings are in the
operator's redo panel (F9).

FormRelax itself never imports bpy. This add-on finds the ``formrelax``
package in this order: already importable (pip installed into Blender's
Python), a ``vendor`` folder next to this file (what
``hosts/blender/build_extension.sh`` packs into the extension zip), or
the repository this file sits in (``hosts/blender/formrelax_blender`` ->
the repository root), so it runs straight from a checkout.

Scripting, without the operator::

    import formrelax_blender as frb
    new_obj, result, info = frb.relax_mesh_object(bpy.context.object, pressure=0.1)
"""

from __future__ import annotations

import os
import sys

bl_info = {
    "name": "FormRelax",
    "author": "sandbranch",
    "version": (0, 5, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Object > FormRelax: Relax Mesh",
    "description": "Form finding by dynamic relaxation: soap films, cable nets, cushions, bubbles",
    "category": "Mesh",
}

_HERE = os.path.dirname(os.path.abspath(__file__))
LAST_REPORT = None  #: (message, warnings) of the operator's last run, for scripts and tests


def _ensure_formrelax():
    try:
        import formrelax  # noqa: F401
        return
    except ImportError:
        pass
    for cand in (os.path.join(_HERE, "vendor"), os.path.abspath(os.path.join(_HERE, "..", "..", ".."))):
        if os.path.isdir(os.path.join(cand, "formrelax")) and cand not in sys.path:
            sys.path.insert(0, cand)
            try:
                import formrelax  # noqa: F401
                return
            except ImportError:
                sys.path.remove(cand)
    raise ImportError("FormRelax: the 'formrelax' package was not found (pip install it into Blender's "
                      "Python, or use the extension zip from hosts/blender/build_extension.sh)")


# ---------------------------------------------------------------------------
# bpy <-> arrays (bpy is only touched inside functions)
# ---------------------------------------------------------------------------

def mesh_arrays(mesh):
    """Vertex positions (N, 3) and triangles (F, 3) of a ``bpy.types.Mesh`` (local coordinates)."""
    import numpy as np

    pts = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", pts)
    mesh.calc_loop_triangles()
    tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    return pts.reshape(-1, 3), tris.reshape(-1, 3).astype(np.intp)


def group_vertices(obj, name, threshold=0.5):
    """Indices of the vertices in vertex group ``name`` with weight above ``threshold`` (empty if none)."""
    import numpy as np

    vg = obj.vertex_groups.get(name) if name else None
    if vg is None:
        return np.zeros(0, dtype=np.intp)
    gi = vg.index
    out = [v.index for v in obj.data.vertices for g in v.groups if g.group == gi and g.weight > threshold]
    return np.array(sorted(out), dtype=np.intp)


def relax_mesh_object(obj, anchor_group="anchors", output="NEW_OBJECT", name=None, tol=1e-9,
                      max_iter=100_000, method="auto", callback=None, **build_kwargs):
    """Relax a mesh object; returns ``(new object or shape key, result, info)``.

    ``anchor_group``: vertex group whose vertices stay put; if it is
    missing or empty, the mesh boundary is held (``anchors="boundary"``,
    unless ``anchors`` is given in ``build_kwargs``).
    ``output``: ``"NEW_OBJECT"`` (a relaxed copy next to the original) or
    ``"SHAPE_KEY"`` (a ``FormRelax`` shape key on the object, value 1).
    Other keyword arguments go to :func:`formrelax.model.build_system`
    (``model``, ``stiffness``, ``pressure``, ``volume_mode``, ``volume``,
    ``gas_pressure``, ``gamma``, ``ambient``, ``cable_tension``, ...).
    """
    _ensure_formrelax()
    import bpy
    from formrelax.model import relax_arrays

    if obj is None or obj.type != "MESH":
        raise ValueError("FormRelax needs a mesh object")
    points, faces = mesh_arrays(obj.data)
    if not len(faces):
        raise ValueError("the mesh has no faces")
    if "anchors" not in build_kwargs:
        idx = group_vertices(obj, anchor_group)
        build_kwargs["anchors"] = idx if len(idx) else "boundary"
    relaxed, result, info = relax_arrays(points, faces, tol=tol, max_iter=max_iter, method=method,
                                         callback=callback, **build_kwargs)
    flat = relaxed.reshape(-1)
    if output == "SHAPE_KEY":
        if obj.data.shape_keys is None:
            obj.shape_key_add(name="Basis", from_mix=False)
        key = obj.data.shape_keys.key_blocks.get(name or "FormRelax") or obj.shape_key_add(
            name=name or "FormRelax", from_mix=False)
        key.data.foreach_set("co", flat)
        key.value = 1.0
        obj.data.update()
        return key, result, info
    if output != "NEW_OBJECT":
        raise ValueError("output must be 'NEW_OBJECT' or 'SHAPE_KEY'")
    me = obj.data.copy()
    if me.shape_keys is not None:
        # The relaxed positions replace the base; old shape keys would no longer fit.
        tmp = bpy.data.objects.new("_formrelax_tmp", me)
        tmp.shape_key_clear()
        bpy.data.objects.remove(tmp)
    me.vertices.foreach_set("co", flat)
    me.update()
    new = bpy.data.objects.new(name or (obj.name + "_relaxed"), me)
    new.matrix_world = obj.matrix_world.copy()
    for coll in obj.users_collection:
        coll.objects.link(new)
    return new, result, info


# ---------------------------------------------------------------------------
# Operator
# ---------------------------------------------------------------------------

try:
    import bpy
    from bpy.props import EnumProperty, FloatProperty, IntProperty, StringProperty
except ImportError:  # imported outside Blender (docs, tests of the array part)
    bpy = None

if bpy is not None:

    class OBJECT_OT_formrelax_relax(bpy.types.Operator):
        """Relax the active mesh into its equilibrium shape (FormRelax)"""

        bl_idname = "object.formrelax_relax"
        bl_label = "FormRelax: Relax Mesh"
        bl_options = {"REGISTER", "UNDO"}

        model: EnumProperty(name="Model", default="auto", items=[
            ("auto", "Auto", "Membrane when the boundary is held, edges have cables or a closed mesh has a "
                             "volume; else force density"),
            ("membrane", "Soap film", "Uniform surface tension on the triangles"),
            ("force_density", "Force density net", "Every edge a zero rest length spring"),
            ("spring", "Springs", "Every edge a linear spring with rest length factor times its length"),
        ])
        anchor_group: StringProperty(name="Anchor group", default="anchors",
                                     description="Vertex group held in place (missing or empty: the boundary)")
        stiffness: FloatProperty(name="Tension", default=1.0, min=0.0,
                                 description="Surface tension, force density or spring stiffness")
        rest_factor: FloatProperty(name="Rest factor", default=1.0, min=0.0, description="Springs only")
        pressure: FloatProperty(name="Pressure", default=0.0, description="Along the face normals")
        volume_mode: EnumProperty(name="Volume", default="NONE", items=[
            ("NONE", "None", ""), ("gas", "Gas law", "p = p0 (V0 / V)^gamma"),
            ("constant", "Constant", "Hold the starting volume exactly")])
        gas_pressure: FloatProperty(name="Gas pressure", default=1.0, min=0.0)
        cable_tension: FloatProperty(name="Edge cable tension", default=0.0, min=0.0,
                                     description="Constant tension cables on free edges (0: none)")
        output: EnumProperty(name="Output", default="NEW_OBJECT", items=[
            ("NEW_OBJECT", "New object", "A relaxed copy next to the original"),
            ("SHAPE_KEY", "Shape key", "A 'FormRelax' shape key on this object")])
        method: EnumProperty(name="Solver", default="auto", items=[
            ("auto", "Auto", "Newton steps when they pay, else dynamic relaxation"),
            ("newton", "Newton", ""), ("dr", "Dynamic relaxation", "")])
        tol: FloatProperty(name="Tolerance", default=1e-9, min=0.0, precision=12)
        max_iter: IntProperty(name="Max iterations", default=100_000, min=1)
        max_escapes: IntProperty(name="Max escapes", default=3, min=0,
                                 description="Unstable equilibria to leave before reporting one (0: only report)")

        @classmethod
        def poll(cls, context):
            return context.active_object is not None and context.active_object.type == "MESH"

        def execute(self, context):
            obj = context.active_object
            if obj.mode == "EDIT":
                bpy.ops.object.mode_set(mode="OBJECT")
            kw = dict(model=self.model, stiffness=self.stiffness, rest_factor=self.rest_factor)
            if self.pressure:
                kw["pressure"] = self.pressure
            if self.volume_mode != "NONE":
                kw["volume_mode"] = self.volume_mode
                if self.volume_mode == "gas":
                    kw["gas_pressure"] = self.gas_pressure
            if self.cable_tension > 0.0:
                kw["cable_tension"] = self.cable_tension
            wm = context.window_manager
            wm.progress_begin(0, self.max_iter)

            def progress(it, x, residual):
                if it % 50 == 0:
                    wm.progress_update(it)
                return False

            try:
                out, result, info = relax_mesh_object(obj, anchor_group=self.anchor_group, output=self.output,
                                                      tol=self.tol, max_iter=self.max_iter, method=self.method,
                                                      callback=progress, max_escapes=self.max_escapes, **kw)
            except (ValueError, ImportError, FloatingPointError) as exc:
                self.report({"ERROR"}, f"FormRelax: {exc}")
                return {"CANCELLED"}
            finally:
                wm.progress_end()
            # Summary line (with the result's stability), then one warning per
            # problem: not converged, an unstable equilibrium left or kept.
            self.report({"INFO"}, f"FormRelax ({info['message']})")
            for w in info["warnings"]:
                self.report({"WARNING"}, f"FormRelax: {w}")
            global LAST_REPORT
            LAST_REPORT = (info["message"], list(info["warnings"]))
            if self.output == "NEW_OBJECT":
                obj.select_set(False)
                out.select_set(True)
                context.view_layer.objects.active = out
            return {"FINISHED"}

    def _menu(self, context):
        self.layout.operator(OBJECT_OT_formrelax_relax.bl_idname)


def register():
    _ensure_formrelax()
    bpy.utils.register_class(OBJECT_OT_formrelax_relax)
    bpy.types.VIEW3D_MT_object.append(_menu)


def unregister():
    bpy.types.VIEW3D_MT_object.remove(_menu)
    bpy.utils.unregister_class(OBJECT_OT_formrelax_relax)


if __name__ == "__main__":  # run as a script (blender --python this_file.py)
    register()
