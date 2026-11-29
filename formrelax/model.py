"""Build a FormRelax system from a plain triangle mesh (host independent).

The shared middle of the host adapters (FreeCAD in ``hosts/freecad``,
Blender in ``hosts/blender``): they turn their own mesh objects into
``points`` and ``faces`` arrays, call :func:`build_system` or
:func:`relax_arrays` here, and write the positions back. Nothing here
knows about any host.
"""

from __future__ import annotations

import numpy as np

from . import mesh as _mesh
from .goals import AnchorGoal, LengthGoal, MembraneGoal, PressureGoal, VolumeGoal, edge_cables
from .core import ParticleSystem
from .solver import relax

MODELS = ("auto", "membrane", "force_density", "spring")
EDGE_MODELS = MODELS[2:]  # kept for older callers


def build_system(
    points,
    faces,
    anchors="boundary",
    anchor_points=None,
    model="auto",
    stiffness=1.0,
    rest_factor=1.0,
    pressure=None,
    extra_goals=(),
    edge_model=None,
    tangential=1.0,
    volume_mode=None,
    volume=None,
    gas_pressure=None,
    gamma=1.0,
    ambient=0.0,
    cable_tension=None,
    cable_stiffness=None,
    cable_rest_factor=1.0,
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
    model : ``"auto"``, ``"membrane"``, ``"force_density"`` or ``"spring"``
        ``"membrane"``: a :class:`~formrelax.goals.MembraneGoal`, uniform
        surface tension ``stiffness`` on the triangles (a soap film). The
        shape does not depend on the triangulation. It needs the whole
        boundary held: a soap film with a free edge has no equilibrium (it
        shrinks away).
        ``"force_density"``: every edge a zero-rest-length spring with
        force density ``stiffness`` (the classic form finding cable net;
        with diagonals and irregular meshes the effective tension depends
        on the triangulation).
        ``"spring"``: linear springs with rest length ``rest_factor`` times
        the starting edge length (``rest_factor < 1`` prestresses).
        ``"auto"`` (default): ``"membrane"`` if every boundary vertex is
        held (anchored, or on an exact sliding support from
        ``extra_goals``), or the free edges get cables, or the mesh is
        closed and ``volume_mode`` is set; else ``"force_density"``.
    stiffness : float
        Surface tension (membrane), force density or spring stiffness.
    pressure : float, optional
        Adds a :class:`~formrelax.goals.PressureGoal` on all faces
        (positive pushes along the faces' right-hand normals).
    extra_goals : iterable of Goal
        Anything else (loads, sliding anchors, ...).
    edge_model : str, optional
        Older name for ``model``; overrides it when given.
    tangential : float
        Membrane only: strength of the tangential mesh control (see
        :class:`~formrelax.goals.MembraneGoal`).
    volume_mode : ``None``, ``"gas"`` or ``"constant"``
        Adds a :class:`~formrelax.goals.VolumeGoal` on all faces (meant
        for closed meshes, a bubble or a cushion; an open mesh measures
        the volume of the cones to the origin). A closed mesh wound
        inwards is flipped first (``info["flipped"]``).
        ``"gas"``: pressure ``gas_pressure * (V0 / V) ** gamma - ambient``;
        ``"constant"``: the volume is held exactly (the holding pressure
        is ``goal.pressure`` after relaxing).
    volume : float, optional
        ``V0`` (gas) or the held volume (constant); default: the starting
        volume.
    gas_pressure, gamma, ambient : float
        Gas law parameters (``gas_pressure`` is required for ``"gas"``).
    cable_tension : float, optional
        Cables of this constant tension along every free mesh edge
        (:func:`~formrelax.goals.edge_cables`). With a soap film membrane
        each edge between two anchors becomes an arc of radius
        ``cable_tension / stiffness``.
    cable_stiffness, cable_rest_factor : float, optional
        Elastic tension only edge cables instead (stiffness per edge, rest
        length ``cable_rest_factor`` times the starting edge length).

    Returns
    -------
    system, info
        ``info`` has ``edges``, ``anchor_indices``, ``anchor_targets``,
        ``model`` (the model actually used), ``faces`` (possibly flipped),
        ``flipped``, ``volume_goal`` and ``cables`` (the goals, or None).
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    faces = np.asarray(faces, dtype=np.intp).reshape(-1, 3)
    if edge_model is not None:
        model = edge_model
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    edges = _mesh.edges_from_faces(faces)
    extra_goals = list(extra_goals)
    bnd = _mesh.boundary_vertices(faces)
    if volume_mode not in (None, "gas", "constant"):
        raise ValueError("volume_mode must be None, 'gas' or 'constant'")
    if cable_tension is not None and cable_stiffness is not None:
        raise ValueError("give cable_tension or cable_stiffness, not both")
    want_cables = cable_tension is not None or cable_stiffness is not None
    flipped = False
    if volume_mode is not None and not len(bnd) and PressureGoal(faces).volume(points) < 0.0:
        faces = faces[:, [0, 2, 1]].copy()
        flipped = True

    idx = np.zeros(0, dtype=np.intp)
    if isinstance(anchors, str):
        if anchors != "boundary":
            raise ValueError("anchors must be 'boundary', None or indices")
        idx = _mesh.boundary_vertices(faces)
    elif anchors is not None:
        idx = np.unique(np.asarray(anchors, dtype=np.intp))
    targets = points[idx].copy()
    if anchor_points is not None and len(anchor_points):
        q = np.asarray(anchor_points, dtype=float).reshape(-1, 3)
        near = _mesh.nearest_vertices(points, q)
        if len(np.unique(near)) != len(near):
            raise ValueError("two anchor points snap to the same mesh vertex")
        keep = ~np.isin(idx, near)  # a point anchor overrides a boundary anchor
        idx = np.concatenate([idx[keep], near])
        targets = np.vstack([targets[keep], q])

    if model == "auto":
        held = set(idx.tolist())
        for g in extra_goals:
            for hook in (g.hard_fixed(), g.hard_projection()):
                if hook is not None:
                    held.update(np.asarray(hook[0]).tolist())
        if len(bnd):
            ok = want_cables or set(bnd.tolist()) <= held
        else:
            ok = volume_mode is not None
        model = "membrane" if ok else "force_density"

    system = ParticleSystem(points)
    if model == "membrane":
        system.add(MembraneGoal(faces, tension=stiffness, tangential=tangential))
    elif model == "force_density":
        system.add(LengthGoal(edges, rest_lengths=0.0, stiffness=stiffness))
    else:
        rest = rest_factor * np.linalg.norm(points[edges[:, 1]] - points[edges[:, 0]], axis=1)
        system.add(LengthGoal(edges, rest_lengths=rest, stiffness=stiffness))
    if len(idx):
        system.add(AnchorGoal(idx, targets))
    if pressure is not None:
        system.add(PressureGoal(faces, pressure))
    vgoal = None
    if volume_mode == "gas":
        if gas_pressure is None:
            raise ValueError("volume_mode='gas' needs gas_pressure")
        vgoal = VolumeGoal(faces, "gas", volume=volume, pressure=gas_pressure, gamma=gamma, ambient=ambient)
    elif volume_mode == "constant":
        vgoal = VolumeGoal(faces, "constant", volume=volume)
    if vgoal is not None:
        system.add(vgoal)
    cables = None
    if want_cables:
        if not len(bnd):
            raise ValueError("edge cables need a mesh with free edges")
        cables = edge_cables(faces, tension=cable_tension, stiffness=cable_stiffness, points=points,
                                rest_factor=cable_rest_factor, exclude=idx)
        system.add(cables)
    system.add(*extra_goals)
    return system, {"edges": edges, "anchor_indices": idx, "anchor_targets": targets, "model": model,
                    "faces": faces, "flipped": flipped, "volume_goal": vgoal, "cables": cables}


def stability_report(result):
    """Stability of a :class:`~formrelax.solver.Result` in words, for host reports.

    Returns ``(text, warning)``: a short note for the summary line, and a
    warning sentence (or ``None``) when an unstable equilibrium was left
    (``result.escapes``) or the final state is unstable (``result.stable``
    is False). Shared by the FreeCAD macro and task panel and the Blender
    operator, so every host says the same thing.
    """
    stable, eig, escapes = result.stable, result.stability_eig, result.escapes
    if stable is None:
        return "stability not checked", None
    plural = "um" if escapes == 1 else "a"
    if stable:
        text = f"stable (rightmost eigenvalue {eig:.2e})"
        if not escapes:
            return text, None
        return text, (f"Newton steps first ended at {escapes} unstable equilibri{plural}; the solver left "
                      f"along the unstable modes and this is a different, stable equilibrium")
    text = f"UNSTABLE (eigenvalue {eig:+.2e})"
    tail = f" after {escapes} escape attempt{'s' if escapes != 1 else ''}" if escapes else ""
    return text, (f"the equilibrium found is unstable{tail}: a small disturbance would move it away "
                  f"(try method 'dr', other settings, or a different start)")


def describe_result(result, info):
    """``(message, warnings)``: one summary line and a list of warning lines for a host report."""
    msg = (f"{info['model']}: {'converged' if result.converged else 'NOT converged'} after "
           f"{result.iterations} iterations ({result.newton_steps} Newton), residual {result.residual:.2e}")
    if info.get("volume_goal") is not None:
        msg += f", pressure {info['volume_goal'].pressure:.5g}"
    text, warning = stability_report(result)
    msg += f", {text}"
    warnings = []
    if not result.converged:
        warnings.append("not converged: the shape is not an equilibrium yet (raise the iteration limit)")
    if warning:
        warnings.append(warning)
    return msg, warnings


def relax_arrays(points, faces, tol=1e-9, max_iter=100_000, method="auto", callback=None, stability="auto",
                 max_escapes=3, **build_kwargs):
    """Build and relax; returns ``(relaxed_points, result, info)``.

    ``method``, ``callback``, ``stability`` and ``max_escapes`` go to
    :func:`formrelax.relax`; the rest to :func:`build_system`. ``info``
    also gets ``stable``, ``stability_eig`` and ``escapes`` (copies of the
    result's), and ``message`` and ``warnings`` from :func:`describe_result`.
    """
    system, info = build_system(points, faces, **build_kwargs)
    if not len(info["anchor_indices"]) and info["volume_goal"] is None and not any(
        g.hard_fixed() or g.hard_projection() for g in system.goals
    ):
        # Without supports (or a volume) a force density net or a soap film collapses to a point.
        if info["model"] in ("force_density", "membrane"):
            raise ValueError(f"nothing is anchored; a {info['model']} model would collapse")
    result = relax(system, tol=tol, max_iter=max_iter, method=method, callback=callback, stability=stability,
                   max_escapes=max_escapes)
    info.update(stable=result.stable, stability_eig=result.stability_eig, escapes=result.escapes)
    info["message"], info["warnings"] = describe_result(result, info)
    return result.positions, result, info
