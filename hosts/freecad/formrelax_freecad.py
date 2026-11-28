"""FreeCAD adapter for FormRelax.

Reads a FreeCAD mesh (a ``Mesh::Feature`` or a ``Mesh.Mesh``) or a Part
shape (tessellated) into plain arrays, builds a FormRelax
:class:`~formrelax.core.ParticleSystem` from it (each unique mesh edge a
``LengthGoal``, boundary or chosen vertices anchored, optional pressure),
relaxes it and writes the result back as a new ``Mesh::Feature``.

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

EDGE_MODELS = ("force_density", "spring")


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


def shape_to_arrays(shape, tolerance=0.1, weld=1e-7):
    """Tessellate a Part shape (a face, shell or solid) into welded arrays.

    Faces are tessellated separately by OpenCASCADE, so points on shared
    edges are duplicated; they are welded with tolerance ``weld``.
    """
    if hasattr(shape, "Shape"):
        shape = shape.Shape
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

def build_system(
    points,
    faces,
    anchors="boundary",
    anchor_points=None,
    edge_model="force_density",
    stiffness=1.0,
    rest_factor=1.0,
    pressure=None,
    extra_goals=(),
):
    """Make a ParticleSystem from a triangle mesh.

    Parameters
    ----------
    points, faces : arrays
    anchors : ``"boundary"``, ``None`` or array_like of int
        Vertices held exactly where they are. ``"boundary"`` means every
        vertex on an open edge of the mesh.
    anchor_points : array_like, shape (K, 3), optional
        Extra anchors given by position: the nearest mesh vertex to each
        point is anchored *at that point* (so you can lift a corner by
        giving a point above it). Combined with ``anchors``.
    edge_model : ``"force_density"`` or ``"spring"``
        ``"force_density"``: every edge a zero-rest-length spring with
        force density ``stiffness`` (tension proportional to length; the
        classic form finding net, giving minimal-surface-like shapes).
        ``"spring"``: linear springs with rest length ``rest_factor`` times
        the starting edge length (``rest_factor < 1`` prestresses).
    stiffness : float
    pressure : float, optional
        Adds a :class:`~formrelax.goals.PressureGoal` on all faces
        (positive pushes along the faces' right-hand normals).
    extra_goals : iterable of Goal
        Anything else (loads, sliding anchors, ...).

    Returns
    -------
    system, info
        ``info`` has ``edges``, ``anchor_indices`` and ``anchor_targets``.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    faces = np.asarray(faces, dtype=np.intp).reshape(-1, 3)
    if edge_model not in EDGE_MODELS:
        raise ValueError(f"edge_model must be one of {EDGE_MODELS}")
    edges = fr.mesh.edges_from_faces(faces)

    idx = np.zeros(0, dtype=np.intp)
    if isinstance(anchors, str):
        if anchors != "boundary":
            raise ValueError("anchors must be 'boundary', None or indices")
        idx = fr.mesh.boundary_vertices(faces)
    elif anchors is not None:
        idx = np.unique(np.asarray(anchors, dtype=np.intp))
    targets = points[idx].copy()
    if anchor_points is not None and len(anchor_points):
        q = np.asarray(anchor_points, dtype=float).reshape(-1, 3)
        near = fr.mesh.nearest_vertices(points, q)
        if len(np.unique(near)) != len(near):
            raise ValueError("two anchor points snap to the same mesh vertex")
        keep = ~np.isin(idx, near)  # a point anchor overrides a boundary anchor
        idx = np.concatenate([idx[keep], near])
        targets = np.vstack([targets[keep], q])

    system = fr.ParticleSystem(points)
    if edge_model == "force_density":
        system.add(fr.LengthGoal(edges, rest_lengths=0.0, stiffness=stiffness))
    else:
        rest = rest_factor * np.linalg.norm(points[edges[:, 1]] - points[edges[:, 0]], axis=1)
        system.add(fr.LengthGoal(edges, rest_lengths=rest, stiffness=stiffness))
    if len(idx):
        system.add(fr.AnchorGoal(idx, targets))
    if pressure is not None:
        system.add(fr.PressureGoal(faces, pressure))
    system.add(*extra_goals)
    return system, {"edges": edges, "anchor_indices": idx, "anchor_targets": targets}


def relax_arrays(points, faces, tol=1e-9, max_iter=100_000, **build_kwargs):
    """Build and relax; returns ``(relaxed_points, result, info)``."""
    system, info = build_system(points, faces, **build_kwargs)
    if not len(info["anchor_indices"]) and not any(
        g.hard_fixed() or g.hard_projection() for g in system.goals
    ):
        # Without supports a force density net collapses to a point.
        if build_kwargs.get("edge_model", "force_density") == "force_density":
            raise ValueError("nothing is anchored; a force density net would collapse")
    result = fr.relax(system, tol=tol, max_iter=max_iter)
    return result.positions, result, info


# ---------------------------------------------------------------------------
# FreeCAD document level
# ---------------------------------------------------------------------------

def relax_object(obj, name=None, doc=None, tol=1e-9, max_iter=100_000, use_shape=False,
                 tessellation=0.1, **build_kwargs):
    """Relax a ``Mesh::Feature`` (or a Part object with ``use_shape=True``).

    Creates and returns a new ``Mesh::Feature`` (the input is left alone)
    together with the solver :class:`~formrelax.solver.Result`. Keyword
    arguments go to :func:`build_system` (``anchors``, ``anchor_points``,
    ``edge_model``, ``stiffness``, ``rest_factor``, ``pressure``,
    ``extra_goals``).
    """
    if use_shape or not hasattr(obj, "Mesh"):
        points, faces = shape_to_arrays(obj.Shape, tolerance=tessellation)
    else:
        points, faces = mesh_to_arrays(obj.Mesh)
    relaxed, result, _ = relax_arrays(points, faces, tol=tol, max_iter=max_iter, **build_kwargs)
    doc = doc or obj.Document
    new = doc.addObject("Mesh::Feature", name or (obj.Name + "_relaxed"))
    new.Mesh = arrays_to_mesh(relaxed, faces)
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
