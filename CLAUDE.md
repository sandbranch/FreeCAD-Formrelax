# FormRelax — Project Scope

## What this is

**FormRelax** is a small, CAD-independent Python library implementing
physics-based mesh relaxation (dynamic relaxation / position-based
dynamics) for form-finding tensioned/membrane geometry — the same
mathematical territory as Kangaroo2 (Rhino/Grasshopper), but written as
a standalone module that can be called from FreeCAD's Python console,
Blender's Python console, or a bare script, rather than being locked to
one host application.

It exists because the polished tools in this space (Kangaroo2, K3-Tent,
MPanel-Pro) are either host-locked (Kangaroo needs Rhino/Grasshopper) or
commercial and closed (K3-Tent, MPanel). The underlying method — dynamic
relaxation / mass-spring energy minimization — is published, open
engineering literature, not proprietary math. FormRelax is an original
implementation of that published method, informed by Daniel Piker's
openly published Kangaroo2 "Goals" reference code (constraint/energy
formulations), not a port or reverse-engineering of Kangaroo's actual
(closed) solver engine.

## Why this exists as its own project, not folded into PaperFold

Different geometry regime entirely: PaperFold works with developable
flat patterns (no curvature to lose). FormRelax exists specifically for
the harder problem — compound/double-curved surfaces (tent flies,
tensile membranes, molded pack panels) that must be *found* via physics
simulation before they can even be approximately flattened. Keep these
separate; don't let one absorb the other's concerns.

## Explicitly out of scope

- **Not a CAD kernel.** FormRelax operates on simple mesh data (vertices,
  edges/springs, anchors, goal/constraint definitions) — not FreeCAD
  Part/Sketch objects or Blender bpy mesh objects directly. Host-specific
  adapters (read geometry in, write relaxed result back out) live outside
  this library, in whichever tool is consuming it.
- **Not a flattening/patterning tool.** FormRelax finds the 3D equilibrium
  shape. Turning that into 2D cutting patches (with the honest ~1-2%
  distortion accounting K3-Tent uses for double-curved patches) is a
  separate downstream step — possibly a future companion tool, not part
  of this library.
- **Not a full FEA replacement.** Dynamic relaxation gives a physically
  plausible equilibrium shape, not certified structural analysis. Don't
  present its output as load-bearing engineering validation.
- **Not trying to reimplement all of Kangaroo2.** Start with the handful
  of goals actually needed for membrane/tensile form-finding (length/
  spring, anchor, pressure or area goals). Resist scope creep toward
  Kangaroo's full goal library (gears, origami folding, reciprocal
  structures, etc.) unless a real use case demands it.

## Architecture

Single pure-Python (+ NumPy) package, no host dependency:

1. **Core data model** (`formrelax/core.py`) — particles (position, mass,
   fixed/free flag), springs/constraints (rest length, stiffness),
   anchors. Minimal, serializable, no CAD types anywhere in this layer.
2. **Solver** (`formrelax/solver.py`) — the actual relaxation loop:
   iterative position updates minimizing total constraint energy
   (position-based dynamics per Müller et al., or classic dynamic
   relaxation with velocity/kinetic damping — pick one to start, don't
   build both at once). Should run and be tested with zero knowledge of
   what's consuming its output.
3. **Goals** (`formrelax/goals/`) — individual constraint types as small,
   composable objects (`LengthGoal`, `AnchorGoal`, `PressureGoal`, ...),
   modeled after the shape of Piker's open Goals reference code, but
   written independently.
4. **Host adapters** (kept OUTSIDE this package, in the consuming
   project): a thin FreeCAD script that reads a Mesh/Sketch into
   FormRelax's particle/spring format and writes the relaxed result back
   as FreeCAD geometry; a thin Blender script doing the same via bpy.
   FormRelax itself should never import `FreeCAD` or `bpy`.

## Build order

1. Core data model + a bare-bones solver implementing just `LengthGoal`
   (springs) and `AnchorGoal` (fixed points) — enough to relax a flat
   grid of points into a simple hanging-chain or catenary shape as the
   first sanity check. Verify against a known analytical result (a
   catenary curve has a closed-form equation — use it as ground truth).
2. Extend to a small mesh (grid of quads/triangles) and relax into a
   simple saddle/hypar shape — the classic minimal-surface test case,
   comparable against published Kangaroo/dynamic-relaxation examples.
3. Add a `PressureGoal` (for inflatable/pneumatic structures) once (1)
   and (2) are solid and tested.
4. Write the FreeCAD adapter script: read a FreeCAD Mesh object's
   vertices/edges into FormRelax's format, run relaxation, write the
   result back as a new Mesh or point cloud.
5. (Optional, only if genuinely useful later) Blender adapter script,
   likely as a Geometry Nodes custom node group calling out to this
   module, or a simple bpy operator.
6. Only after the above is proven: consider whether this warrants
   becoming a real FreeCAD workbench (task panel, live preview) — same
   "prove the core first" discipline as PaperFold and SnapCheck.

## Reference material (open, non-proprietary)

- Müller, M. et al., "Position Based Dynamics" — the standard published
  algorithm reference.
- Dynamic relaxation with kinetic/viscous damping — Adriaenssens et al.
  (cited in Grasshopper forum discussions of Kangaroo's own method).
- Force density method — the other classical form-finding approach
  (used historically for the Munich Olympic Stadium roof); worth knowing
  as an alternative to mass-spring relaxation if position-based dynamics
  proves too unstable for a given case.
- Daniel Piker's open-sourced K2Goals repository — read as a *reference*
  for how individual constraint/energy terms are typically formulated,
  not copied from.
- COMPAS framework (compas_cem, thrust-network-analysis packages) —
  worth checking before writing a given goal/solver piece from scratch;
  COMPAS's core is pure Python and may already have a usable
  implementation of what you're about to build. Don't reinvent what
  COMPAS already provides well — either depend on it directly, or use
  its implementation as the primary reference instead of Kangaroo's.

## Naming

"FormRelax" — describes the operation (finding form via relaxation),
consistent with PaperFold/SnapCheck naming register. Checked clear of
collisions with existing GitHub/PyPI projects at time of naming.

## Status (2026-11-28)

Build-order steps 1 and 2 done, tested, committed locally (not pushed).

- `formrelax/core.py`: `ParticleSystem` (positions, physical masses,
  fixed flags, goal list; `to_dict`/`from_dict` JSON round-trip) and a
  `grid()` helper.
- `formrelax/solver.py`: `relax()`, dynamic relaxation with kinetic
  damping (Barnes 1999), fictitious masses from a Gershgorin stiffness
  bound, stop on max residual force < `tol`. Chosen over PBD because the
  converged state is a true force equilibrium (see the module docstring).
- `formrelax/goals/`: `LengthGoal` (linear springs, rest length 0 gives
  force density springs, optional tension-only), `AnchorGoal` (hard, or
  soft with a strength), `LoadGoal`, `GravityGoal`. All vectorised with
  `np.bincount` scatter; no per-spring Python loops.
- Tests (`python -m pytest -s`, scipy is test-only): catenary within
  3.2e-4 (1.6e-4 of span) at 50 links, horizontal tension within 1.5e-4
  of `w c`, error shrinks O(h^2) with refinement; quad grid on a hypar
  boundary relaxes to `z = c x y` within 4e-12; triangulated and
  corner-only-anchored grids match a direct force density solve within
  1e-11.
- COMPAS checked: COMPAS 2.x core has no DR or form-finding solver
  (COMPAS 1.x had `compas.numerical.dr_numpy`; the same code now lives
  in Block Research Group's separate `compas_dr` package).
  `compas_dr` 0.3.1 (MIT) has viscous-damping DR with RK4 and
  `compas_fd` 0.5.4 (MIT) has force density solvers; both need `compas`
  and `scipy`. Used as references only; FormRelax stays numpy-only.
- Known cost: a near-inextensible chain is stiff. Iterations scale about
  as N * sqrt(EA / tension): 50 links at EA = 1e4 x weight took 31k
  iterations (about 2 s); 100 links at 1e5 took 232k (about 20 s).
  Options if this matters: an inextensibility projection, or an implicit
  or Newton step for stiff cases.
- (Step 3 and 4 follow below.)

### Steps 3 and 4 (2026-11-28)

Done, tested, committed locally (not pushed). 37 pytest tests, about 6 s.

- `PressureGoal(faces, pressure)` (`formrelax/goals/pressure.py`):
  `p * area * n / 3` per vertex, vectorised. Reports `|p|/6 * perimeter`
  per triangle vertex as stiffness: that is the row sum of the 3x3
  Jacobian block norms of the pressure force, so the Gershgorin mass
  bound stays valid (a test checks this against a finite difference
  Jacobian). Force equals `-grad(-p V)` (finite difference test). The
  pressure stiffness is indefinite; a linear-spring balloon has a real
  limit pressure, beyond which DR correctly does not converge.
- `SlidingAnchorGoal(indices, "line"|"plane", vectors, origins, strength)`
  (`formrelax/goals/sliding.py`). Exact mode is a new solver hook,
  `Goal.hard_projection()`: the solver projects start positions onto the
  constraint and projects every residual and velocity update, so nodes
  stay on it to 1e-16. One exact sliding constraint per particle.
- `formrelax/mesh.py`: edges, boundary, grid faces, nearest vertex,
  duplicate welding (host-free, used by adapters).
- Measured against ground truth:
  - regular icosahedron of springs inflated: edge length vs closed form
    `30 k (a - L0) = p 5/4 (3 + sqrt 5) a^2` within 4e-13 (p = 0.1, 0.5)
    and 2e-12 at p = 1.05, just below the limit pressure 1.088.
  - geodesic sphere (642 vertices): discrete Laplace law
    `sum t l = 3 p V` holds to 3e-10; radius vs continuum `p = 2T/R`
    with lattice tension `T = sqrt(3) q`: mean 2.2e-4, worst node 9e-3
    (the geodesic triangles are uneven, so a uniform force density net is
    not perfectly isotropic; mean error 1.2e-2, 2.6e-3, 2.2e-4 for 42,
    162, 642 vertices).
  - square membrane, fixed edge, small pressure, vs the Poisson series
    (centre `0.0737 p a^2 / T`): 7.8e-3 at 11x11, 2.0e-3 at 21x21
    (O(h^2), ratio 3.96); vs the discrete linear solve 1.8e-6 (the
    geometric nonlinearity).
  - half balloon with the cut on a sliding symmetry plane (in-plane
    members at half stiffness) vs the full balloon: 5e-11.
  - net with edge nodes sliding along straight edges vs an exact
    constrained force density solve: 1.3e-12.
- FreeCAD adapter, `hosts/freecad/formrelax_freecad.py` (outside the
  package; puts the repo root on `sys.path`; imports FreeCAD only inside
  the functions that touch FreeCAD objects, so its array part is pytest
  tested in plain Python). `relax_object(obj, anchors="boundary" | None |
  indices, anchor_points=..., edge_model="force_density" | "spring",
  stiffness, rest_factor, pressure, extra_goals)`, Part faces via
  `face.tessellate` plus welding. `FormRelax.FCMacro`: selection driven
  (a mesh plus optional Draft points as lifted anchors).
- FreeCAD verification (`hosts/freecad/run_freecad_tests.sh`, flatpak
  FreeCAD 1.1.4, Python 3.13.16, numpy 2.4.4; memory capped, one run at
  a time): flat 11x11 grid with two corners raised 0.5, corner anchors:
  converged in 255 iterations, centre quadric Hessian det -7.85 (a
  saddle); read back from the Mesh::Feature vs direct formrelax 3e-8
  (FreeCAD stores mesh points as 32-bit floats); FreeCAD numpy 2.4.4 vs
  native numpy 2.3.5 bit identical (0.0). Pillow (pressure) and a Part
  ruled-surface hypar face (499 points) also relax; the force density net
  on the irregular tessellation sits up to 0.024 (h = 0.5) off the exact
  hypar. Offscreen GUI run of the macro (a mesh plus four Draft points selected)
  works (run via exec with `__file__` set, not through the Macro menu).
- Notes and open points:
  - `force_density` on a mesh uses every edge, diagonals too, so the
    effective membrane tension depends on the triangulation (the pillow
    in the FreeCAD test deflects about half the quad-only value). A
    cotangent or area-based membrane goal would make it mesh independent.
  - No constant-volume or gas-law pressure yet (pressure is constant).
  - Next: step 5 (Blender, optional) or a membrane (CST) goal.

### Triangle membranes (2026-11-28)

Done, tested, committed locally (not pushed). 50 pytest tests, about 21 s.
Fixes the open point above: results no longer depend on the triangulation.

- `MembraneGoal(faces, tension, tangential=1.0)` (`formrelax/goals/membrane.py`):
  uniform isotropic surface tension. Area gradient per triangle
  `F_a = sigma/2 (c - b) x n` (vectorised). Stiffness bound derived in the
  docstring, `sigma/2 (2 + l_a * perimeter / 2A)` per vertex; a finite
  difference Jacobian test shows it is a true bound (row sums 0.4 to 0.5
  of it).
  - The plain area gradient (`tangential=None`, the same per-triangle
    formula as Kangaroo's SoapFilm goal) has no tangential stiffness:
    on a Scherk patch vertices slid a full grid spacing, triangles
    collapsed and 17x17 did not converge in 20 000 iterations. Default:
    apply only the normal component of the membrane force (area weighted
    vertex normals), plus the tangent-plane part of a force density net
    (`tangential * sigma` per edge) for mesh control. Kangaroo pairs
    SoapFilm with a TangentialSmooth goal (umbrella Laplacian projected to
    the tangent plane), the same idea, but adds the full film force too.
    The shape is set by the normal balance only (discrete `H = 0`, or
    `2 H sigma = p` with pressure). Not an energy gradient any more.
- `CSTMembraneGoal(faces, young, poisson, thickness, prestress, reference)`
  (`formrelax/goals/cst.py`): St. Venant-Kirchhoff plane stress triangles
  (Green strain, exact large rotations), optional isotropic prestress.
  Energy gradient and stiffness bound checked by finite differences;
  rigid motions give zero force (1e-13).
- Measured (tests/test_membrane.py; "random" = jittered grid with random
  diagonals, or Delaunay of uniform random points):
  - Scherk surface on |x|,|y| <= 1, normal distance: regular 8.0e-4,
    2.2e-4, 5.6e-5 at 9, 17, 33 (ratios 3.70, 3.86: O(h^2)); random
    2.3e-3, 5.4e-4 (ratio 4.2). A force density net on the same boundary
    sits 2.8e-2 off (it is not a minimal surface).
  - catenoid, rings R = 1 at z = +-0.5 (c = 0.848338): radial error
    8.1e-3, 1.9e-3, 4.8e-4 (ratios 4.19, 4.04); random 2.4e-2, 7.1e-3
    (ratio 3.4). At H/R = 0.62 (critical 0.6627) it takes the stable
    branch (5.8e-3). At H/R = 0.70 no catenoid exists; the film pinches
    to radius 0.000 and the solver reports no convergence.
  - pressurised square vs the Poisson series (max error / max w over all
    vertices): grid 7.8e-3, 2.0e-3 (ratio 3.97); random Delaunay 2.3e-2,
    7.1e-3, 2.1e-3 at 11, 21, 41 points per side (ratios 3.3, 3.35, about
    O(h^1.75) on fresh random meshes per level). The old edge net on the
    21 Delaunay mesh: 47 % off. The tangential net also improves the
    Delaunay mesh: min triangle quality 0.03 to 0.31.
  - CST uniaxial stretch to 1.2 on a random Delaunay strip: exact SVK
    closed form to 4e-11.
  - CST inflated clamped disc, p a / E t = 1e-4, dead vertical load, vs
    Hencky (coefficient 0.65344 for nu = 0.3, computed by shooting on the
    Foeppl-von Karman equations with scipy): 7.8e-3, 2.2e-3 (ratio 3.57).
- FreeCAD adapter: `model="auto" | "membrane" | "force_density" | "spring"`
  (`edge_model` still accepted). Auto = membrane when the mesh has a
  boundary and all of it is held (anchors, or exact sliding supports in
  `extra_goals`), else force density (a soap film with a free edge, or
  only corners held, has no equilibrium). Part faces are now meshed with
  MeshPart Mefisto, `max_length="auto"` (bbox diagonal / 30); `None` keeps
  the old OCC tessellation. Macro has `MODEL` and `MAX_LENGTH`.
- FreeCAD checks (run_freecad_tests.sh, all passed; native half moved to
  `hosts/freecad/tests/native_check.py`):
  - pillow 11x11, p = 0.2, Poisson centre 0.01474: edge net 0.00778
    (-47 %), membrane 0.01463 (-0.7 %, the h^2 discretisation error).
    Irregular Mefisto mesh of the square (262 points): edge net 0.00854
    (-42 %), membrane 0.01468 (-0.4 %).
  - Part-face hypar: the earlier 0.024 was mostly the OCC tessellation,
    which keeps straight edges as single segments (4 boundary vertices,
    slivers). Against the true minimal surface on that boundary (65x65
    membrane reference, 7.7e-6 from 33x33; it differs from the hypar by
    2.4e-3): OCC mesh, edge net 2.6e-2, membrane 2.0e-2; Mefisto mesh
    (972 points), edge net 3.6e-3, membrane 5.8e-5.
- Open points:
  - Constant pressure on a closed soap film (bubble) is unstable; needs a
    volume or gas-law goal.
  - Pure prestress membranes cannot carry a free edge; edge cables
    (LengthGoal on the boundary) would fix that, untested so far.
  - CST: no wrinkling (tension field) model, so compressed regions are
    not physical; DR on a flat unstressed sheet is slow (no out of plane
    stiffness until it stretches).

### Volume goals and edge cables (2026-11-28)

Done, tested, committed locally (not pushed). 70 pytest tests (about
40 s) plus 4 refinement studies marked `slow` (`pytest -m slow`, about
16 s; deselected by default via `addopts` in pyproject). Version 0.4.0.
Closes both open points above (bubble stability, free edges).

- `VolumeGoal(faces, mode, volume, pressure, gamma, ambient, origin)`
  (`formrelax/goals/volume.py`). Volume = cones from `origin` (exact for
  closed meshes; for an open mesh on a flat ring, `origin` in the ring
  plane gives exactly the volume under the film).
  - `"gas"`: `p = p0 (V0/V)^gamma - ambient`, applied as the follower
    pressure force `p dV/dx`; it is `-grad` of `-int p dV` (finite
    difference test, gamma 1 and 1.4 with ambient). Stiffness bound: exact
    Gershgorin row sums of the volume Hessian (per neighbour skew blocks
    summed first, so the origin cancels on interior edges) times `|p|`,
    plus `|dp/dV| |g_a| sum |g_j|` for the rank-one gas term; FD Jacobian
    test shows it bounds (row sums hit 1.0 of it for the Hessian part).
  - `"constant"`: exact constraint via a new solver hook,
    `Goal.constraint(x) -> (c, dc/dx)` and
    `Goal.constraint_reaction(x, multipliers, stiffness)`. The solver
    Newton-projects the free particles back onto `c = 0` along the
    (fixed/sliding-restricted) gradients after every move and reset, and
    removes the gradient components of residual and velocity; the
    multiplier is the holding pressure (`goal.pressure`), and its
    geometric stiffness `|p| H_a` goes into the fictitious masses. Volume
    held to 1e-13 relative. Composes with exact sliding supports (the
    gradient is projected first, so the combined projection is exact).
    Chosen over a stiff penalty because a penalty inflates the fictitious
    masses and slows DR; gas mode with large gamma is that penalty.
  - Gas mode refuses a non-positive volume (a flat start has V = 0,
    infinite gas pressure: start with a slight dome).
- `MembraneGoal` free edges: at boundary vertices the force is now the
  full area gradient minus its component along the boundary tangent `t`
  (boundary direction projected into the tangent plane), and the mesh
  control along `t` comes from the boundary edges only. Without this the
  normal-only projection threw away the film's in-surface pull across a
  free edge (what bends an edge cable). First version took the full
  net's `t` part: with an elastic cable that acted as a fake tangential
  load (tension spread 50 %, arc radius 5 % off and not shrinking with
  refinement); boundary-only control vanishes for evenly spaced edge
  nodes, giving tension spread 1e-10. Anchored boundaries unaffected
  (all old tests unchanged). Stiffness bound extended for the turning
  `t`; the existing FD bound test on the fan (all outer vertices are
  boundary) still passes.
- Free floating systems (`relax(rigid="auto")`, new): found while
  probing a slow FreeCAD run (that run itself was slow because a default
  `Part::Box` is 10 mm, so `max_length=0.15` gave 24 320 points; the
  tests now set it to 1). On the unit MeshPart box (356 points) the
  bubble never converged at all. The projected membrane
  force is not an energy gradient, so on an irregular closed mesh it has
  a net force (0.03 to 0.07 here) until equilibrium; with nothing holding
  it the bubble accelerated away (centroid at x = 24, still unrelaxed),
  kinetic energy kept rising, so almost no resets. The icosphere tests
  missed it (symmetry cancels the net force; a jittered icosphere does
  not drift enough either). Fix: when no particle is fixed or sliding and
  no goal has `supports = True` (AnchorGoal, SlidingAnchorGoal), the
  solver removes from the residual the force `m (a + alpha x d)` that
  would accelerate the body rigidly (fictitious masses), then re-projects
  off the constraint gradients (the removed force had a part along the
  volume gradient that set a 1.7e-5 residual floor). Self equilibrated
  forces are untouched, so old free problems run bit for bit the same.
  Tried and dropped: removing rigid modes from residual and velocities in
  the Euclidean metric (a free balloon with a chiral UV triangulation
  ended rotated by 1.3e-3 rad; a valid placement of a free body, but the
  half balloon comparison test caught it), and mass weighted velocity
  removal (still 1.6e-5 rotation, since the masses change every step).
  The MeshPart box mesh is a test fixture (`tests/data/meshpart_box_0p15.npz`):
  with rigid modes kept it drifts 2.7 in 1000 iterations; removed, it
  converges in 2449 to a sphere within 1.2e-2 (multiplier 4e-3).
  Sphere radii are measured with a least squares centre: the vertex mean
  is off when vertices cluster (the OCC sphere has valence 40 poles).
- `CableGoal(edges, tension)` (`formrelax/goals/cable.py`): constant
  tension cable (energy `T l`, stiffness `T/l`), the cable analogue of
  constant sigma. `edge_cables(faces, tension=T | stiffness=k, points,
  rest_factor, exclude)` builds it, or elastic tension only `LengthGoal`
  cables, on all boundary edges. `mesh.icosphere(levels, radius, center)`
  added (vectorised).
- Measured (tests/test_volume.py, tests/test_cables.py; sigma = 1;
  icosphere levels 2/3/4 = 162/642/2562 vertices):
  - gas law bubble from an ellipsoid, `R^2 = 3 p0 V0 / (8 pi sigma)`:
    mean radius error 9.46e-3, 2.37e-3, 5.93e-4 (ratios 3.99, 4.00);
    radius spread 1.4e-3 at 642; gas pressure vs `2 sigma / R_measured`
    3.8e-3 at 642. Adiabatic (gamma 1.4) with ambient pressure, R by
    root finding: 2.7e-3 at 642.
  - constant volume, cube start (and ellipsoid start, same numbers): ends
    as the sphere of the same volume, radius error 1.14e-2, 2.85e-3,
    7.13e-4 (O(h^2)); spread 1.4e-3 at 642; multiplier vs `2 sigma / R`
    3.8e-3, 9.6e-4. 139 to 802 iterations, 0.2 to 5 s.
  - film on a ring of radius 1 holding the cap volume (disk of rings
    6k points, 127/469/1801 vertices): hemisphere (h = 1) max distance
    from the sphere / R 1.98e-2, 4.90e-3, 1.22e-3; h = 0.5: 6.9e-3,
    1.7e-3, 4.3e-4; multiplier vs `2 sigma / R` 2.7e-3 to 3.2e-3 at 469.
    Gas law cap (`p0 V0 / V(h) = 2 sigma / R(h)`, h = 0.42057 by
    root finding): 2.9e-3, 7.2e-4.
  - bubble on a plane (edge on an exact sliding plane plus the exact
    volume): hemisphere, 1.2e-2, 3.1e-3; edge stays on z = 0 to 1e-14.
  - square film, corners anchored, all four edges on cables, vs arcs of
    radius `T / sigma` through the corners: constant tension T = 2, max
    distance / R 3.3e-4, 8.3e-5, 2.1e-5 at 9, 17, 33 per side (ratio
    4.0; the discrete balance is `R = T / (sigma cos(alpha/2))`). Elastic
    tension only cables (EA 20, rest 0.9): resulting T = 2.745, arc vs
    `T_actual / sigma` 8.1e-5, 2.0e-5, 5.0e-6; tension uniform to 1e-10
    and edge nodes evenly spaced (segment ratio 1 + 1e-9). T/sigma = 1.5
    also converges (1.4e-3, 3.5e-4). T/sigma = 1.25 does not, and should
    not: an arc leaves its corner at angle theta to the chord with
    sin theta = (c/2) / R, and on a square the two arcs at a corner stay
    apart only while 90 deg - 2 theta > 0, i.e. T/sigma > sqrt(2) here.
    At 1.25 they would cross; the corner triangle collapses (area 1e-17)
    and the residual stalls (0.15 to 0.5).
  - 3D tent (corners at alternating heights, cabled edges) converges and
    keeps the half-turn symmetry to 1e-8.
- FreeCAD adapter: `volume_mode=None|"gas"|"constant"`, `volume`,
  `gas_pressure`, `gamma`, `ambient`; `cable_tension` or
  `cable_stiffness` + `cable_rest_factor` (cables on all free edges
  except those between two anchors). Auto model: membrane also when the
  free edges get cables, or the mesh is closed with a volume mode. A
  closed mesh wound inwards is flipped (`info["flipped"]`). Unanchored is
  allowed with a volume. `relax_object` attaches `result.info` (with
  the volume goal, so `result.info["volume_goal"].pressure`). Macro:
  `VOLUME_MODE`, `VOLUME`, `GAS_PRESSURE`, `GAMMA`, `AMBIENT`,
  `CABLE_TENSION`, `CABLE_STIFFNESS`, `CABLE_REST_FACTOR`; the report
  line prints volume and pressure.
- FreeCAD checks (run_freecad_tests.sh, all passed, about 20 s for the
  headless part; it now also writes a timed progress file, since
  FreeCADCmd only flushes stdout at exit): earlier results unchanged
  (saddle, pillows, hypar to the same digits; FreeCAD numpy 2.4.4 vs
  native 2.3.5 still bit identical). New:
  - Part box 1x1x1, MeshPart 0.15 (356 points), constant volume: sphere,
    volume 1.000000000000, radius error mean 7.7e-3, max 1.2e-2,
    pressure 3.2370 vs `2 sigma / R` 3.2240; 2449 iterations.
  - Part sphere R = 1, MeshPart 0.15 (869 points, valence 40 at the
    poles), gas law p0 = 1, V0 = 4/3 pi: mean radius 0.71969 vs analytic
    0.70711 (1.8e-2, max 2.7e-2; the coarse, uneven mesh).
  - flat 17x17 film, four corners, `cable_tension=2`: edge vs arc of
    radius 2, max distance 1.65e-4 (sag 0.2678, exact 0.2679).
  - offscreen GUI macro: cables variant (4 Draft points,
    `CABLE_TENSION = 2.0`): edge midpoint y -0.7327 vs arc -0.7321;
    box with `VOLUME_MODE = "constant"`: radius 0.6252 +- 9.9e-4 (the
    sphere of volume 1 has 0.6204; inscribed polyhedron, h^2 error).
- Open points:
  - Free edges: only constant tension or elastic cables along the whole
    boundary; no per edge cable choice in the adapter (`edge_cables`
    with `exclude` can do it in code). Arcs on a square need
    `T / sigma > sqrt(2)` (geometry, see above).
  - The projected membrane is not an energy gradient; free floating
    systems rely on the rigid mode removal. Iteration counts on
    irregular closed meshes (2000 to 3000) are several times the
    icosphere ones (400 to 800).
  - Uneven meshes (OCC sphere poles) cost accuracy (2.7e-2 at 869
    points); a remeshing step or Mefisto on the whole solid could help.
  - `"constant"` mode on an open mesh measures the cone volume from
    `origin`; only exact when the boundary is fixed (or planar with
    `origin` in its plane, or sliding on that plane).
