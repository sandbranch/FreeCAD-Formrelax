"""FreeCAD adapter for FormRelax.

Reads a FreeCAD mesh (a ``Mesh::Feature`` or a ``Mesh.Mesh``) or a Part
shape (tessellated) into plain arrays, builds a FormRelax
:class:`~formrelax.core.ParticleSystem` from it (a triangle based
``MembraneGoal`` when the whole boundary is held, the free edges get
cables, or a closed mesh gets a volume; otherwise each unique mesh edge a
``LengthGoal``; boundary or chosen vertices anchored, optional pressure,
gas law or constant volume, edge cables), relaxes it and writes the result back as a new ``Mesh::Feature``.

This file lives outside the ``formrelax`` package on purpose: FormRelax
itself never imports FreeCAD. This adapter puts the repository root on
``sys.path`` so ``import formrelax`` works from FreeCAD's own Python
without installing anything.

Only the functions that create or read FreeCAD objects import FreeCAD,
and only when called, so :func:`build_system` and :func:`relax_arrays`
also work in a plain Python (that is how the adapter is unit tested
without FreeCAD).

Typical use from the FreeCAD Python console::

    import sys; sys.path.insert(0, "/path/to/FreeCAD-Formrelax/hosts/freecad")
    import formrelax_freecad as frc
    new_obj, result = frc.relax_object(App.ActiveDocument.Mesh)          # boundary held
    new_obj, result = frc.relax_object(obj, anchor_points=[(0, 0, 1), (1, 1, 1),
                                                           (1, 0, 0), (0, 1, 0)])
"""

from __future__ import annotations

import os
import sys

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import numpy as np  # noqa: E402

import formrelax as fr  # noqa: E402

# The host independent part lives in the package (shared with the Blender adapter).
from formrelax.model import EDGE_MODELS, MODELS, build_system, relax_arrays  # noqa: E402,F401


# ---------------------------------------------------------------------------
# FreeCAD geometry <-> arrays
# ---------------------------------------------------------------------------

def mesh_to_arrays(mesh):
    """``(points (N, 3) float, faces (F, 3) int)`` from a Mesh.Mesh or Mesh::Feature."""
    if hasattr(mesh, "Mesh"):  # a document object
        mesh = mesh.Mesh
    pts, facets = mesh.Topology
    points = np.array([[p.x, p.y, p.z] for p in pts], dtype=float).reshape(-1, 3)
    faces = np.array(facets, dtype=np.intp).reshape(-1, 3)
    return points, faces


def shape_to_arrays(shape, tolerance=0.1, weld=1e-7, max_length=None):
    """Mesh a Part shape (a face, shell or solid) into welded arrays.

    ``max_length`` (a length) uses MeshPart's Mefisto mesher, which gives
    triangles of roughly that size everywhere, edges included. Without it
    the shape is tessellated face by face with OpenCASCADE's display
    tessellation (``tolerance`` is its deflection), which only refines
    where the surface curves: a straight edge stays a single segment, so a
    ruled surface gets long sliver triangles along its straight edges.
    Points shared between faces are welded with tolerance ``weld``.
    """
    if hasattr(shape, "Shape"):
        shape = shape.Shape
    if max_length is not None:
        import MeshPart

        all_p, all_f, offset = [], [], 0
        for face in shape.Faces:
            m = MeshPart.meshFromShape(Shape=face, MaxLength=float(max_length))
            pts, tris = m.Topology
            if not tris:
                continue
            all_p.append(np.array([[p.x, p.y, p.z] for p in pts], dtype=float))
            all_f.append(np.array(tris, dtype=np.intp) + offset)
            offset += len(pts)
    else:
        all_p, all_f, offset = [], [], 0
        for face in shape.Faces:
            pts, tris = face.tessellate(tolerance)
            if not tris:
                continue
            all_p.append(np.array([[p.x, p.y, p.z] for p in pts], dtype=float))
            all_f.append(np.array(tris, dtype=np.intp) + offset)
            offset += len(pts)
    if not all_p:
        raise ValueError("shape produced no triangles")
    return fr.mesh.merge_duplicate_points(np.vstack(all_p), np.vstack(all_f), tol=weld)


def arrays_to_mesh(points, faces):
    """A new ``Mesh.Mesh`` from arrays (FreeCAD stores points in single precision)."""
    import FreeCAD
    import Mesh

    vecs = [FreeCAD.Vector(*map(float, p)) for p in np.asarray(points, dtype=float)]
    return Mesh.Mesh((vecs, [tuple(int(i) for i in f) for f in np.asarray(faces)]))


# ---------------------------------------------------------------------------
# Arrays -> ParticleSystem -> relaxed arrays (no FreeCAD needed)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# FreeCAD document level
# ---------------------------------------------------------------------------

def relax_object(obj, name=None, doc=None, tol=1e-9, max_iter=100_000, use_shape=False,
                 tessellation=0.1, max_length="auto", **build_kwargs):
    """Relax a ``Mesh::Feature`` (or a Part object with ``use_shape=True``).

    Creates and returns a new ``Mesh::Feature`` (the input is left alone)
    together with the solver :class:`~formrelax.solver.Result`. Part
    shapes are meshed with triangles of about ``max_length`` (default
    ``"auto"``: a thirtieth of the bounding box diagonal; ``None`` uses the
    OpenCASCADE tessellation with deflection ``tessellation``, see
    :func:`shape_to_arrays`). Keyword
    arguments go to :func:`build_system` (``anchors``, ``anchor_points``,
    ``model``, ``stiffness``, ``rest_factor``, ``pressure``,
    ``extra_goals``, ``tangential``, ``volume_mode`` and the gas law
    parameters, ``cable_tension`` / ``cable_stiffness``). The returned
    result carries ``result.info`` (see :func:`build_system`; for a volume,
    ``result.info["volume_goal"].pressure`` is the final net pressure).
    """
    if use_shape or not hasattr(obj, "Mesh"):
        if max_length == "auto":
            max_length = obj.Shape.BoundBox.DiagonalLength / 30.0
        points, faces = shape_to_arrays(obj.Shape, tolerance=tessellation, max_length=max_length)
    else:
        points, faces = mesh_to_arrays(obj.Mesh)
    relaxed, result, info = relax_arrays(points, faces, tol=tol, max_iter=max_iter, **build_kwargs)
    result.info = info
    doc = doc or obj.Document
    new = doc.addObject("Mesh::Feature", name or (obj.Name + "_relaxed"))
    new.Mesh = arrays_to_mesh(relaxed, info["faces"])
    new.Label = (obj.Label + " relaxed") if name is None else name
    doc.recompute()
    return new, result


def vertex_targets_from_objects(objs):
    """Positions of selected point-like objects (Draft points, Part vertices).

    Handy in a macro: place a few points where mesh corners should go and
    pass them as ``anchor_points``.
    """
    pts = []
    for o in objs:
        shape = getattr(o, "Shape", None)
        if shape is not None and len(shape.Vertexes) == 1:
            p = shape.Vertexes[0].Point
            pts.append((p.x, p.y, p.z))
    return pts
