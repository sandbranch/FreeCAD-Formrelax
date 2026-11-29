# FormRelax: Project Scope

## What this is

**FormRelax** is a small, CAD-independent Python library implementing
physics-based mesh relaxation (dynamic relaxation / position-based
dynamics) for form-finding tensioned/membrane geometry: the same
mathematical territory as Kangaroo2 (Rhino/Grasshopper), but written as
a standalone module that can be called from FreeCAD's Python console,
Blender's Python console, or a bare script, rather than being locked to
one host application.

It exists because the polished tools in this space (Kangaroo2, K3-Tent,
MPanel-Pro) are either host-locked (Kangaroo needs Rhino/Grasshopper) or
commercial and closed (K3-Tent, MPanel). The underlying method (dynamic
relaxation / mass-spring energy minimization) is published, open
engineering literature, not proprietary math. FormRelax is an original
implementation of that published method, informed by Daniel Piker's
openly published Kangaroo2 "Goals" reference code (constraint/energy
formulations), not a port or reverse-engineering of Kangaroo's actual
(closed) solver engine.

## Why this exists as its own project, not folded into PaperFold

Different geometry regime entirely: PaperFold works with developable
flat patterns (no curvature to lose). FormRelax exists specifically for
the harder problem: compound/double-curved surfaces (tent flies,
tensile membranes, molded pack panels) that must be *found* via physics
simulation before they can even be approximately flattened. Keep these
separate; don't let one absorb the other's concerns.

## Explicitly out of scope

- **Not a CAD kernel.** FormRelax operates on simple mesh data (vertices,
  edges/springs, anchors, goal/constraint definitions), not FreeCAD
  Part/Sketch objects or Blender bpy mesh objects directly. Host-specific
  adapters (read geometry in, write relaxed result back out) live outside
  this library, in whichever tool is consuming it.
- **Not a flattening/patterning tool.** FormRelax finds the 3D equilibrium
  shape. Turning that into 2D cutting patches (with the honest ~1-2%
  distortion accounting K3-Tent uses for double-curved patches) is a
  separate downstream step, possibly a future companion tool, not part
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

1. **Core data model** (`formrelax/core.py`): particles (position, mass,
   fixed/free flag), springs/constraints (rest length, stiffness),
   anchors. Minimal, serializable, no CAD types anywhere in this layer.
2. **Solver** (`formrelax/solver.py`): the actual relaxation loop:
   iterative position updates minimizing total constraint energy
   (position-based dynamics per Müller et al., or classic dynamic
   relaxation with velocity/kinetic damping; pick one to start, don't
   build both at once). Should run and be tested with zero knowledge of
   what's consuming its output.
3. **Goals** (`formrelax/goals/`): individual constraint types as small,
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
   (springs) and `AnchorGoal` (fixed points), enough to relax a flat
   grid of points into a simple hanging-chain or catenary shape as the
   first sanity check. Verify against a known analytical result (a
   catenary curve has a closed-form equation; use it as ground truth).
2. Extend to a small mesh (grid of quads/triangles) and relax into a
   simple saddle/hypar shape, the classic minimal-surface test case,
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
   becoming a real FreeCAD workbench (task panel, live preview), same
   "prove the core first" discipline as PaperFold and SnapCheck.

## Reference material (open, non-proprietary)

- Müller, M. et al., "Position Based Dynamics": the standard published
  algorithm reference.
- Dynamic relaxation with kinetic/viscous damping: Adriaenssens et al.
  (cited in Grasshopper forum discussions of Kangaroo's own method).
- Force density method: the other classical form-finding approach
  (used historically for the Munich Olympic Stadium roof); worth knowing
  as an alternative to mass-spring relaxation if position-based dynamics
  proves too unstable for a given case.
- Daniel Piker's open-sourced K2Goals repository: read as a *reference*
  for how individual constraint/energy terms are typically formulated,
  not copied from.
- COMPAS framework (compas_cem, thrust-network-analysis packages):
  worth checking before writing a given goal/solver piece from scratch;
  COMPAS's core is pure Python and may already have a usable
  implementation of what you're about to build. Don't reinvent what
  COMPAS already provides well; either depend on it directly, or use
  its implementation as the primary reference instead of Kangaroo's.

## Naming

"FormRelax" describes the operation (finding form via relaxation),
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

### Performance round: Newton steps, block masses, GPU check (2026-11-28)

Done, tested, committed locally (not pushed). Version 0.5.0. Closes the
round 1 open question (stiff problems) and the slow irregular bubbles.
`bench/run.py` (cases in `bench/cases.py`) times every option below;
all numbers are wall time on this machine (24 threads), same tolerances
as the tests (1e-8 to 1e-12).

- Profiled first. DR cost per iteration was 65 us (51-node chain) to 8 ms
  (2562-node bubble); on the bubbles a third of it is `np.cross` overhead
  and the volume constraint's repeated gradient. That is a constant
  factor; the real cost was the iteration count, so that is what this
  round attacks.
- Measured options, kept only what won and stays exact (the stopping test
  is untouched: largest residual force below `tol`):
  - Better fictitious masses: `relax(masses="block")`. `LengthGoal` and
    `CableGoal` report a 3x3 stiffness block per particle
    (`Goal.accumulate_block`, `block_stiffness = True`; the block bound
    `2 diag(|B|, |B|) >= K_e` keeps the stability argument). Stiff cable
    net 21x21 (EA 1e4): 997 -> 118 iterations. Hanging chain only 2x
    (232k -> 127k): its slow modes are inextensible motions, which move
    nodes along the stiff links too, so no diagonal mass helps. Block
    masses overshoot near a limit point (a spring icosahedron at p = 1.05,
    limit 1.088, ran away), so they stay opt-in for DR (default
    `"scalar"`, bit for bit the old behaviour); Newton uses them always.
  - Inextensibility projection: not built. A hard length constraint
    changes the model (EA = infinity instead of the given EA), and the
    existing exact constraint machinery is dense (K x 3N), so a cable net
    with thousands of edges would pay for it every step. Newton below
    solves the stiff chain at its real EA instead.
  - Newton / implicit steps: `formrelax/newton.py`, `relax(method=...)`.
    Pseudo-transient continuation (Kelley and Keyes 1998): solve
    `(M / tau - J) dx = R` with the block masses as `M`; small `tau` is a
    short overdamped step (so it heads for the stable equilibrium DR
    finds), `tau` starts at 1e3 and grows at least 4x per accepted step
    (switched evolution relaxation), so it becomes Newton. A step must
    lower the residual norm weighted by inverse masses (plain residual
    norm let the stiff axial forces dominate: the chain stalled, the
    MeshPart bubble wandered); backtracking 1, 1/2, 1/4, 1/8, then tau/4;
    13 failures in a row hand over to DR.
    Jacobian: analytic for `LengthGoal`, `CableGoal`, `AnchorGoal`,
    `SlidingAnchorGoal` (soft), loads (zero) and `VolumeGoal` (cross
    product Hessian blocks plus the rank one gas term, kept as a low rank
    border); everything else (`MembraneGoal`, `CSTMembraneGoal`,
    `PressureGoal`) by central differences over `Goal.stencil()` with a
    distance-2 colouring (one force evaluation per colour and axis).
    Fixed particles drop out, exact sliding particles keep their allowed
    directions, held volumes are Lagrange rows; dense borders (volume
    gradient, low rank) go into a Schur complement so the sparse LU only
    sees the sparse part (a bordered SuperLU solve with the six dense
    rigid rows took 1.7 s per step on 2562 vertices; Schur: 0.3 s).
    Free floating bodies: six rigid rows (force columns `m g`, as in the
    DR rigid mode removal), `J + 1e-8 diag` factorised and refined against
    the exact system. Supported bodies that can still move rigidly (a cut
    sliding on its mirror plane) get the rigid motions the supports allow
    as gauge rows, except rotations when a goal's forces do not turn with
    the body (`Goal.turns_with_body = False` for loads and gravity: a
    chain hanging from two anchors can swing about their axis, but that
    swing is real and stiff; gauging it away stalled the chain).
    Solves: scipy sparse LU when installed (scipy stays optional), else
    dense numpy up to `DENSE_LIMIT` = 3000 unknowns.
    `method="auto"` (new default): Newton when scipy is there or the
    problem has at most `AUTO_DENSE_LIMIT` = 1000 unknowns, else DR.
    FreeCAD 1.1.4 (flatpak) and Blender 5.2.5 (snap) have numpy but no
    scipy, so there small problems get dense Newton and larger ones DR.
    Tried and dropped: plain damped Newton with a residual norm line
    search from the start (chain 214 iterations, but from a cube start the
    MeshPart bubble wandered and a film bubble on a plane ended in a
    different, folded equilibrium); gating Newton until DR had cut the
    residual 100x (fine for bubbles, chain back to 82k iterations);
    pinning six coordinates instead of rigid rows (bubble needed 62
    steps instead of 5, the dropped equations matter away from equilibrium).
  - Results, DR -> auto (scipy installed; residual reached by auto is
    usually 1e-15, far below `tol`):

    | case | nodes | DR iterations, time | auto iterations (Newton steps), time |
    |---|---|---|---|
    | chain 50 links, EA 1e4 | 51 | 31 472, 2.06 s | 50 (46), 0.18 s |
    | chain 100 links, EA 1e5 | 101 | 231 978, 19.2 s | 758 (386), 1.80 s |
    | stiff cable net 21x21 | 441 | 997, 0.18 s | 3, 0.02 s |
    | MeshPart box bubble | 356 | 2449, 4.74 s | 18, 1.14 s |
    | cube -> sphere bubble | 642 | 266, 0.74 s | 5, 0.55 s |
    | cube -> sphere bubble | 2562 | 426, 3.43 s | 5, 2.61 s |
    | gas bubble | 642 | 452, 0.79 s | 5, 0.48 s |
    | Scherk membrane 33x33 | 1089 | 501, 0.67 s | 5, 0.53 s |
    | Scherk membrane 65x65 | 4225 | 931, 3.92 s | 6, 1.76 s |
    | pressurised membrane 41x41 | 1681 | 716, 1.46 s | 5, 0.82 s |
    | CST cushion 21x21 | 441 | 3043, 3.31 s | 8, 0.53 s |

    Without scipy (dense): chain 100 links 3.75 s, MeshPart bubble 6.7 s
    (DR 4.7 s), 642 bubble 3.7 s (DR 0.7 s): hence the 1000 unknown limit
    for `auto`.
  - Same answers: the whole suite also runs with Newton forced
    (`FORMRELAX_TEST_METHOD=newton pytest`, a conftest switch) and with DR
    forced (`=dr`); all pass. Under Newton it needed one change: the free
    floating full balloon in the half balloon comparison ends turned by
    0.13 degrees (same shape to 4e-11), since a free body's placement is
    a gauge; the test now places the shapes alike before comparing when
    Newton ran. The stiff chain: DR and Newton both within 5e-8 of a
    1e-12 Newton reference (DR's tol of 3e-8 leaves 1.4e-8 in the soft
    sag mode).
  - New tests (`tests/test_newton.py`, 13): analytic Jacobians and the
    volume constraint Hessian vs finite differences, the coloured FD
    Jacobian vs a dense FD one, chain DR vs Newton, dense vs scipy, auto
    without scipy (monkeypatched) using dense Newton on small and DR on
    large problems, the sliding bubble gauge, block vs scalar masses.
  - GPU (per the cross project "Compute fallback" note): `bench/gpu_spring.py`
    runs one DR iteration of a spring net as a WGSL kernel (one node per
    invocation, CSR gather, no atomics) through wgpu 0.33.0 in a
    gitignored `.venv`, on Mesa lavapipe (`VK_DRIVER_FILES=.../lvp_icd.json`,
    llvmpipe, 24 threads), against the float64 numpy iteration:

    | nodes | numpy f64 | lavapipe, 100 its per submit | lavapipe, synced per iteration |
    |---|---|---|---|
    | 256 | 95 us | 51 us | 186 us |
    | 1 024 | 250 us | 65 us | 197 us |
    | 4 096 | 905 us | 72 us | 247 us |
    | 16 384 | 3.9 ms | 108 us | 284 us |
    | 65 536 | 16 ms | 322 us | 483 us |

    Kinetic damping needs the kinetic energy on the host every iteration
    (the synced column) unless the reset logic moves to the GPU too. Not
    adopted: WGSL has no float64, so a GPU DR stalls far above the
    1e-10 tolerances the tests use and would still need a float64 finish;
    only the spring kernel exists (membrane, CST, volume constraint and
    the rigid removal would all need porting); and at the sizes form
    finding uses (hundreds to a few thousand nodes) Newton already
    converges in 5 to 8 steps, e.g. Scherk 65x65 (4225 nodes) in 1.76 s
    to 6.5e-16, where even an ideal synced GPU DR at 250 us/iteration x
    931 iterations = 0.23 s would reach float32 accuracy only. Worth
    revisiting only for meshes of 50k+ nodes. (The RX 9070 showed up only
    as an OpenGL adapter to wgpu here; not used, other agents had it.)
- `formrelax/model.py` (new): `build_system` / `relax_arrays` moved here
  from the FreeCAD adapter, host independent, shared with the Blender
  adapter; `formrelax_freecad` re-exports them (FreeCAD checks unchanged,
  all passed again). `relax_arrays` takes `method` and `callback`.

### Blender adapter, build step 5 (2026-11-28)

Done, tested, committed locally (not pushed).

- `hosts/blender/formrelax_blender/` (outside the package; `formrelax`
  never imports bpy): an add-on with an operator, Object > FormRelax:
  Relax Mesh (`object.formrelax_relax`, redo panel: model, anchor vertex
  group, tension, rest factor, pressure, volume none/gas/constant, gas
  pressure, edge cable tension, output new object or shape key, solver,
  tolerance, max iterations; progress bar through the solver callback).
  `relax_mesh_object(obj, anchor_group="anchors", output=...,
  **build_kwargs)` for scripts. Reads the object's own mesh (not the
  modifier result) in local coordinates, triangles from
  `loop_triangles`; anchors = vertex group weight > 0.5, else the
  boundary. Builds through `formrelax.model` (moved out of the FreeCAD
  adapter for this), so both hosts make the same systems. Finds
  `formrelax` installed, in a `vendor` folder, or in the repository.
  A Geometry Nodes node group (the plan's other idea) was not done: a
  relaxation is an iterative solve with its own stopping test, which an
  operator expresses directly.
- Blender 5.2.5 LTS (snap), Python 3.13.13, bundled numpy 2.3.4 works;
  no scipy, so `method="auto"` uses dense Newton steps up to 1000
  unknowns and DR above.
- `hosts/blender/run_blender_tests.sh` (memory capped, `blender -b
  --factory-startup --python tests/bl_check.py`, greps
  FORMRELAX_BLENDER_OK since Blender exits 0 on script errors), all
  through the real operator (`bpy.ops.object.formrelax_relax`):
  - saddle (11x11 grid, corner group, two corners lifted 0.5): force
    density, 3 Newton steps; Blender's stored vertices vs formrelax
    directly on the same arrays 2.6e-8 (float32 storage), centre Hessian
    det -0.342.
  - same as a shape key: keys Basis + FormRelax (value 1), key vs direct
    2.6e-8, base mesh untouched (0.0).
  - pillow 21x21, boundary held (no group), membrane, p = 0.02: centre
    0.001471 vs Poisson series 0.001473 (-0.20 %, the h^2 error).
  - ico sphere (642 vertices) squashed 1.4 x 1 x 0.7, constant volume,
    free floating: volume -6.5e-10 (float32), radius error 2.85e-3,
    spread 1.4e-3 (the formrelax test values for 642 vertices).
  - 17x17 film on four corners, edge cable tension 2: edge vs arc of
    radius 2, max distance 1.65e-4 (the FreeCAD check gives the same).
- Extension packaging: `blender_manifest.toml` plus
  `hosts/blender/build_extension.sh`, which stages the add-on with
  `formrelax` vendored and runs `blender --command extension build`
  (output `hosts/blender/dist/formrelax-0.5.0.zip`, 58 kB, gitignored).
  `blender --command extension validate` passes; the unzipped extension
  imported from a directory without the repository found `formrelax` in
  its `vendor` folder and relaxed a pillow. Not installed into the user's
  Blender, not published.

### CI (2026-11-28)

`.github/workflows/test.yml`, modelled on FreeCAD-PushPull's and
FreeCAD-Snapcheck's (actions/checkout@v7, setup-python@v7, cache@v6; v4
and v5 run on the deprecated Node 20). Not run on GitHub yet (not pushed);
every command was run locally first:

- `pytest`: Python 3.10 and 3.13, `pip install -e ".[test]"`, the fast set
  twice (default solver, then `FORMRELAX_TEST_METHOD=dr`); the slow
  refinement studies only on the weekly schedule or a manual run. Local:
  83 passed with Python 3.14 (46 s), 3.10.21 (61 s, uv venv), and with
  `=dr` (56 s) and `=newton` (45 s); slow set 4 passed (20 s).
- `numpy-only`: `pip install .` without scipy, then relaxes a stiff chain
  with `dr`, `newton` and `auto` (asserts scipy is absent). Local, Python
  3.13 venv: dr 31 472 iterations, newton and auto 50 (46 Newton steps),
  FORMRELAX_NUMPY_ONLY_OK.
- `freecad`: the official FreeCAD 1.1.4 AppImage (py311), cached, extracted
  with `--appimage-extract` (no FUSE), `freecadcmd
  hosts/freecad/tests/fc_test_adapter.py` (grep FORMRELAX_FREECAD_OK; it
  exits 0 on errors), `native_check.py` against pip numpy and scipy, and
  the macro under `QT_QPA_PLATFORM=offscreen` (grep FORMRELAX_GUI_OK in its
  own log). Local run with the same AppImage (downloaded 821 MB in 29 s):
  all three pass. The AppImage has Python 3.11.14, numpy 1.26.4 and
  scipy, so there the adapter takes Newton steps (the flatpak has no
  scipy and stays on DR for those sizes); saddle vs native numpy 2.3.5
  still 0.0 (the test requires 1e-12).
- Finding from that run (details in the next paragraph): on the OCC
  sphere mesh (869 points) the gas bubble converged to
  different equilibria with DR and Newton (mean radius 0.71969 vs
  0.70881; analytic 0.70711).

Finding: Newton can stop at an equilibrium DR would not keep. Same mesh
(dumped from the AppImage), both residuals below 1e-10: DR radius error
1.8e-2, Newton 2.4e-3. Perturbing each by 1e-3 and relaxing again: from
DR's state both methods come back to it; from Newton's state Newton
returns to it but DR leaves for DR's state. The Jacobian at Newton's
state has two eigenvalues with positive real part (0.0063, 0.0060) whose
modes are 98 % tangential: the shape is fine (better than DR's), but the
mesh arrangement is unstable under the tangential mesh control force
(the valence 40 poles of the OCC sphere). DR's state has none. So the
claim "same equilibrium" holds only where the equilibrium is unique; with
the non-variational membrane mesh control, several exist. The solver
docstring and README say so now. Possible follow-up, not built: a
stability check after Newton converges (the largest real part of the
Jacobian's eigenvalues, scipy `eigs` with shift-invert), continuing with
DR along an unstable mode when there is one.

### Packaging (2026-11-28)

pip installable, not published anywhere.

- `pyproject.toml`: version now single sourced from
  `formrelax.__version__` (setuptools dynamic attr, 0.5.0); SPDX
  `license = "LGPL-2.1-or-later"` with `license-files`, which needs
  setuptools >= 77 (PEP 639), so the build requirement says so (it said
  >= 61, which would reject the SPDX string); `requires-python >= 3.10`
  (what CI tests; numpy 2 needs it anyway); authors, keywords,
  classifiers, repository URL; extras `fast` (scipy) and `test`.
- `MANIFEST.in`: the sdist carries the tests (with the `meshpart_box`
  fixture and conftest), `hosts/` and `bench/`; the wheel only the
  package.
- Checked with `python -m build` and `twine check` in a scratch venv:
  wheel `formrelax-0.5.0-py3-none-any.whl` (62 kB, 17 package files plus
  dist-info with LICENSE; METADATA License-Expression LGPL-2.1-or-later,
  Requires-Python >=3.10), sdist 55 files; both PASSED. The wheel
  installed into a fresh venv imports from site-packages, reports 0.5.0
  and relaxes; the unpacked sdist's test suite against it: 83 passed.

### Build step 6: task panel with live preview (2026-11-29)

Decision: yes, a task panel is warranted now, a full workbench not yet.
Form finding is tuning (tension, pressure, cable tension, volume) and
looking; the macro made that an edit-constants-and-rerun loop. With
Newton steps a typical mesh relaxes in well under a second, so live
updates are practical. A workbench (toolbar, icons, Addon Manager
listing) can wait for outside users.

- `hosts/freecad/formrelax_panel.py` + `FormRelaxPanel.FCMacro`: select a
  mesh or Part object (plus optional point objects, as in the macro), run
  the macro. Panel: model combo, tension (spin box + log slider
  0.001..1000), pressure (spin box + slider +-1), edge cable tension,
  volume none/constant/gas, gas pressure, Live checkbox (a 300 ms
  single-shot timer relaxes again after a change, starting from the
  last result except for the spring model, whose rest lengths come from
  the start), Relax button, status line (live "relaxing: N iterations,
  residual r" from the solver callback, at most every 0.1 s, then the
  final model, iterations, Newton steps, residual, pressure). The
  preview is a `Mesh::Feature` `<name>_relaxed` labelled "preview"; OK
  relabels it "<name> relaxed", Cancel deletes it.
- `hosts/freecad/tests/fc_gui_panel.py`, now part of
  `run_freecad_tests.sh` (all checks passed) and of CI: real widgets
  under Xvfb (flatpak 1.1.4 locally, and the 1.1.4 AppImage with
  `QT_QPA_PLATFORM=xcb` under `xvfb-run`, which is what CI runs):
  - Relax with pressure 0.2 typed into the spin box (slider follows):
    membrane, 4 Newton steps, preview vs formrelax directly 3.2e-8,
    centre 0.01469 vs Poisson 0.01473.
  - Live: tension slider moved to 1.9953; the timer relaxed again (3
    preview updates), centre 0.01469 -> 0.00736 (half, as it should be),
    vs direct 3.0e-8.
  - Progress: with DR forced (240 iterations) the status line showed a
    new iteration count on every refresh.
  - OK keeps "Flat relaxed" and closes; Cancel removes its preview.
  - Window grab checked by eye: the panel renders as described.
- Found: under Qt's offscreen platform, `FreeCADGui.updateGui()` and
  `QCoreApplication.processEvents()` both hang while a startup script
  runs (the macro test never calls them, so it is fine offscreen). Hence
  Xvfb for the panel test, also in CI (`apt-get install xvfb
  libxcb-cursor0 libegl1 libopengl0 libgl1`; those runner packages are
  the one CI part not verifiable here).

### Stability check after Newton (2026-11-29)

Decision (David): keep `method="auto"` as the default, but make it safe:
after Newton converges, check that the state is stable, and leave it
along its unstable modes if not. Done, tested, committed locally.

- `NewtonSolver.stability()` (`formrelax/newton.py`): eigenvalues of
  `J v = lambda M v` nearest zero, on the motions a Newton step makes
  (free directions, tangent to held volumes, and for free floating bodies
  no rigid motion in the mass metric), `M` the dynamic relaxation masses
  (so `lambda` is a dimensionless growth rate per explicit step).
  Shift and invert at `sigma = -1e-9` (the bordered Newton factorisation,
  refactored into `factor(...) -> solve`) plus a 40 step Arnoldi with full
  reorthogonalisation, plain numpy, so it runs the same with scipy's
  sparse LU or the dense numpy path (Blender and the FreeCAD flatpak have
  no scipy). Checked against dense `numpy.linalg.eig` on the OCC sphere:
  same values to all printed digits. `J - sigma M` is regular along the
  rigid motions, so the gauge needs no `eps I` there (with it, the
  refinement took 20 sweeps per solve on the 2562 vertex bubble: the check
  cost 2.9 s; without, 0.47 s).
- Why eigenvalues of `J` and not its symmetric part: the membrane mesh
  control is not an energy gradient, so `J` is not symmetric (asymmetry
  1 to 3 % in norm on the OCC sphere). At the stable state DR finds there,
  every eigenvalue of `M^-1 J` has real part <= 0 (largest -7.8e-7 besides
  the projected rigid zeros), but the symmetric part of `M^-1/2 J M^-1/2`
  has +7.8e-6: it would call DR's stable state unstable. At Newton's state
  both show the two unstable modes (+2.10e-4, +1.99e-4 mass scaled; the
  CI note's 0.0063 and 0.0060 were unscaled `J`). Overdamped and kinetic
  damping motion near an equilibrium grows along eigenvalues of
  `M^-1 J` with positive real part, so those decide.
- Threshold `STABILITY_TOL = 1e-8`. Over the whole suite (Newton forced
  and auto), the largest real parts at stable states were -9.5e-12 (the
  CST uniaxial strip: a flat sheet's out of plane mechanism, noise
  sized), then -2.3e-7 and below; unstable ones seen are 2e-4 to 4.5e-2.
- `relax(stability="auto" | True | False, max_escapes=3, escape_size=1e-3)`:
  "auto" checks after Newton steps converged, True also after DR. If
  unstable: displace along the sum of the unstable modes (largest node
  move `escape_size` times the model extent), then DR from rest with
  all remaining iterations; only if that runs away (extent grows 10x or
  the residual stops being finite) the opposite sign is tried; check
  again, at most `max_escapes` times; if no way out, the unstable state
  is returned with `stable=False`. `Result.stable`, `.stability_eig`,
  `.escapes`. The check uses DR's masses whichever method ran last (with
  Newton's block masses the same state gave -0.0689 vs -0.0548).
  Tried and dropped: giving the first sign only half the iterations left
  (the OCC sphere escape needs about 11 700, so it failed); handing back
  to Newton once DR had cut the residual 1e3 or 1e5 below its peak
  (OCC sphere 25 s -> 32 s: the stable state has a very soft mode,
  -7.8e-7, which slows Newton's pseudo-transient start as much as DR);
  a larger push (1e-2, 3e-2: no faster). A residual cap as runaway test
  was wrong too: leaving the balloon's unstable branch inwards passes
  through residuals far above the start.
- Measured (`tests/test_stability.py`, 6 fast + 2 slow tests):
  - spring icosahedron at p = 1.05 (limit 1.088), started at 1.02 x the
    unstable edge 2.599847: Newton lands on it; the check reports
    +4.467675e-2, the exact breathing mode value `-E''/(12 m)` to 1e-6
    (scipy and dense numpy); auto leaves it in 92 iterations for the
    stable edge 1.765479 (exact to 1e-10). From p = 0.5 to 1.08 the
    stable root's rightmost eigenvalue softens -0.196, -0.0873, -0.0258;
    near the limit it is the breathing mode (exact to 1e-6).
  - catenoid H/R = 0.62, started on the unstable branch (c = 0.3865):
    the default pseudo-transient Newton already walks off to the stable
    one; pure Newton (`tau0=1e12`) lands on it (neck 0.3917), the check
    reports +9.1e-4, auto leaves it in 671 iterations and matches DR's
    stable catenoid to 5.6e-10. DR alone from the unstable start pinches
    off instead (it moves the other way). Rightmost eigenvalue at H/R 0.5,
    0.62, 0.65: -1.75e-3, -8.50e-4, -4.17e-4 (softening towards 0.6627).
  - OCC sphere gas bubble (`tests/data/meshpart_sphere_0p15.npz`, dumped
    from the flatpak FreeCAD 1.1.4, `shape_to_arrays(max_length=0.15)`,
    869 points): Newton alone radius 0.70881, flagged +2.10e-4 (fast
    test); auto: 6 Newton steps, 1 escape, 11 721 iterations, 25 s,
    radius 0.71969, DR's state to 1.6e-6 after rigid placement
    (slow test; DR alone 2050 iterations, 4.5 s).
- auto vs dr on every bench case, both with the check
  (`stability=True`), all stable, same state: chains 1.4e-8 / 5.8e-8
  (DR's tol), stiff net 5e-13, MeshPart box 4.4e-9 after placement,
  bubbles 8e-11 to 6e-10, Scherk 4e-10 / 8e-10, pillow 2e-9, CST 1e-9,
  OCC sphere 1.6e-6. Check cost on top of auto: Scherk 65x65 0.3 s,
  MeshPart box 0.1 s, 2562 bubble 0.47 s. The full suite passes with the
  default, `=newton` and `=dr` (89 passed each; default about 60 s on
  this machine, so the default run is at the one minute mark).
- Local quirk: the system python's OpenBLAS segfaulted in a dense
  `numpy.linalg.eig` of a 2607 square matrix with its default thread
  count (24); `OPENBLAS_NUM_THREADS=8` works. Only the slow symmetric
  part test does a dense eig.

### Examples gallery, host re-checks (2026-11-29)

- `examples/`: `hanging_chain.py`, `hypar.py`, `catenoid.py`,
  `cushion.py`, `bubble_on_ring.py`, `sail.py`, each printing its check
  and writing `docs/images/<name>.png` (matplotlib, optional; an output
  path as first argument overrides); `make_gallery.py` runs all (about
  5 s); `_common.py` has the renderer and a numpy-only disk mesh (rings
  zipped into triangles, no scipy Delaunay). PNGs 21 to 102 kB, 460x370,
  checked by eye. README "Gallery" section; MANIFEST grafts `examples`
  and `docs`. Printed results (all auto, all `stable True`): chain 3.2e-4
  from the catenary (51 iterations); hypar boundary minimal surface
  4.7e-3 from z = 0.5 x y (expected, it is not the hypar); catenoid
  48x25 radial error 8.5e-4; cushion (sigma 1, p 2) centre 0.1612;
  bubble on a ring, 817 vertices, hemisphere to 2.8e-3, pressure 2.0030;
  sail (T 3, corners 0.9 / 0 / 0 / 0.9) edge midpoint pulled in to
  y = -0.7968. Chose matplotlib over FreeCAD screenshots: no host and
  no Xvfb needed to regenerate.
- Re-checked after the stability change, memory capped, one at a time:
  `run_freecad_tests.sh` (flatpak 1.1.4) ALL FREECAD CHECKS PASSED, same
  numbers as before; `run_blender_tests.sh` ALL BLENDER CHECKS PASSED
  (same numbers); `build_extension.sh` builds
  `formrelax-0.5.0.zip` (62 kB, 17 vendored package files) and
  `extension validate` passes. `build_extension.sh` ran Blender without
  the memory cap; it now wraps it in `systemd-run` like the test script.
- Open: the escape from an unstable state is a full DR run (25 s on the
  OCC sphere vs 4.5 s for DR from the start, because that stable state
  has a very soft mode); the check finds the eigenvalues nearest zero,
  so an instability that is not among the softest modes (a complex pair
  crossing far from zero) would be missed; the FreeCAD panel and Blender
  operator do not show `Result.stable` yet.

### Hosts show stability (2026-11-29)

- `formrelax.model.stability_report(result)` -> `(text, warning)` and
  `describe_result(result, info)` -> `(message, warnings)`: one wording for
  every host. Text: `stable (rightmost eigenvalue -5.48e-02)`,
  `UNSTABLE (eigenvalue +4.47e-02)` or `stability not checked` (dynamic
  relaxation alone, the auto default). Warnings: not converged; Newton first
  ended at N unstable equilibria and the solver left for a stable one; the
  final state is unstable. `relax_arrays` takes `stability` and
  `max_escapes` and puts `stable`, `stability_eig`, `escapes`, `message`,
  `warnings` into `info` (so FreeCAD's `result.info` has them).
- FreeCAD macro: Report view line is `info["message"]`, each warning goes
  through `Console.PrintWarning`; new constant `MAX_ESCAPES = 3`. Task
  panel: status line is the message, plus a bold orange warning label shown
  only when there are warnings; new Rest factor spin box (the springs model
  had no way to set it in the panel). Blender operator: INFO report with
  the message, one WARNING report per warning, new Max escapes property;
  `formrelax_blender.LAST_REPORT` keeps the last `(message, warnings)` (a
  script cannot read an operator's reports in background mode).
- Test case in every host: the spring icosahedron at p = 1.05 started at
  1.02 x the unstable edge (built from `fr.mesh.icosphere(0)`, model
  "spring", rest factor 1 / scale). Default: 3 Newton steps land on the
  unstable state, one escape, edge 1.765479 (stable root), warning shown;
  `max_escapes=0`: edge 2.599847, `UNSTABLE (eigenvalue +4.47e-02)`.
  pytest (`test_result_info_reports_stability`), FreeCAD headless (step 7),
  macro (both variants), panel (escape case; the spin box rounds the rest
  factor to 4 decimals, so it compares with formrelax run directly on the
  panel's value, 1.6e-8), Blender operator (both variants). All host
  scripts passed (flatpak FreeCAD 1.1.4, Blender 5.2.5 snap). Found on the
  way: numpy 2's `repr(np.float64)` is `np.float64(...)`, which broke the
  macro test's constant substitution; cast to float.

### Faster default test run (2026-11-29)

Default `pytest` 55 s -> 33 s on this machine (90 tests; `=dr` 56 -> 40 s,
`=newton` 34 s); slow set now 8 tests, 54 s. Every feature keeps a fast
test. Changes, measured per test:

- stiff chain DR vs Newton, 12.0 -> 2.4 s: its tight Newton reference used
  `tol=1e-12`, below this chain's roundoff floor (the residual stalls at
  4e-11 to 9e-11), so it never converged and dynamic relaxation ran on to
  `max_iter` (100 000 iterations, 11 s) while the assertion still passed.
  Now `tol=2e-10`: same positions to 4e-16. (Solver note: a Newton run
  that stalls at roundoff hands the remaining iterations to DR; not
  changed.)
- CST inflated disc vs Hencky, 5.5 -> 1.2 s: fast test is the coarse disc
  (error 7.8e-3 < 1e-2); the two-level ratio moved to
  `test_cst_inflated_disc_refinement` (slow). The fine disc spends about
  120 iterations creeping from the flat unstressed sheet before Newton
  converges (no out of plane stiffness at the start).
- film beyond critical separation, 4.1 -> 2.3 s: `max_iter` 2500 -> 300
  (neck already 1e-4 there). Most of the remaining time is the Newton
  attempts on a problem with no equilibrium (1.7 s) before DR.
- free floating MeshPart box, 4.6 -> 2.9 s: the rigid-modes-kept run (the
  drift demonstration) uses `method="dr"`; Newton on that ungauged body only
  failed (1.1 s).
- film on a ring holding a cap volume, h = 1: 2.8 -> 0.5 s. Constant mode
  now starts from a paraboloid of the target volume; the coarse mesh still
  starts flat (`flat=True`), so the flat start stays covered. From flat
  the solver projects the disk onto the hemisphere's volume, a strongly
  distorted start, and Newton creeps: n = 12, 46 iterations / 2.6 s; n = 24
  (slow test), 904 iterations / 10 s; from the paraboloid 5 steps, 0.3 s
  and 1.1 s, same errors to all digits.
- catenoid convergence: k = 4 level moved to `test_catenoid_refinement`
  (slow); fast keeps k = 1, 2 (ratio 4.19) and the random meshes.
- slow dense eig test: the two dense eigen solves run in a child process
  with `OPENBLAS_NUM_THREADS=8` (the thread count can only be set before
  numpy loads OpenBLAS), so it cannot segfault on this machine's system
  numpy with 24 threads. Same values (5.88e-16, 7.82e-06), 7 s.

### Faster escape evaluated; far unstable eigenvalues (2026-11-29)

Escape from an unstable state (piece 3). Measured with the unstable
spring balloon (p = 1.05), the catenoid on its unstable branch (H/R 0.62,
pure Newton start) and the OCC sphere gas bubble; times under a load
average of about 11 from other agents' jobs, so absolute values are high:

| escape | balloon | catenoid | OCC sphere |
|---|---|---|---|
| push + DR (default, unchanged) | 92 its, 0.06 s | 671 its, 1.0 s | 11 721 its, 27 s |
| push + implicit Euler flow | 24 steps, 0.12 s | 29 steps, 1.7 s | not converged after 200 steps, 47 s |
| DR from the starting shape | runs away (falls back) | pinches off, 20 000 its, 19 s | 2056 its, 6.9 s |

- A damped or line searched Newton cannot leave an unstable equilibrium:
  its acceptance test asks for a lower residual, and the residual must rise
  on the way out. So the Newton variant tried was a linearly implicit Euler
  flow of `M dx/dt = R` (one Newton system per step, step kept when the
  residual it lands on matches the linear prediction `M dx / tau` to 1/2,
  tau x2 or x4 on success, /4 on failure). First version returned to the
  unstable state every time: backward Euler with `lambda tau > 2` contracts
  an unstable mode (factor `1 / (1 - lambda tau)`). With `tau <= 0.5 /
  lambda_u` until the residual had passed its peak and fallen 10x it did
  escape, correctly (balloon 1e-14, catenoid 5.9e-10 from DR's state), but
  each step costs a coloured finite difference membrane Jacobian plus an LU
  (0.24 s on the 869 point OCC sphere against about 2 ms per DR iteration):
  65 steps (15 s) to get over the hill there, then it crept along the very
  soft stable mode (-7.8e-7) at residual 1.5e-5. Not adopted, code removed.
- DR from the start instead of from the pushed state: a 4x win on the OCC
  sphere (same state as DR alone, 2.2e-16), but the starting shape is no
  better than the unstable state in general: from the balloon's start DR
  blows it up, from the catenoid's it pinches off (a whole wasted run to
  `max_iter`). Tried to tell the cases apart by the unstable modes'
  tangential share (motion in the area weighted vertex normal tangent
  planes of mesh controlled membranes): OCC 0.26, catenoid 0.11. Too close
  to rest a default on (the earlier "98 % tangential" note was a different
  measure, unscaled `J`), and the catenoid is a mesh controlled membrane
  too. So it is opt-in: `relax(escape="restart")` tries DR from the start
  once, then falls back to the push with what is left (`escape="push"`
  is the default). Tests: balloon restart runs away and falls back (fast),
  OCC sphere restart 2056 iterations (slow).

Instability far from zero (piece 4).

- Yes, it could be missed, two ways. (a) The check kept only the 6 Ritz
  values largest in magnitude, i.e. nearest zero. With the shift just left
  of zero an unstable real eigenvalue is alone on the positive side of the
  transformed spectrum and Arnoldi often has converged it, but it was thrown
  away. (b) Behind very soft stable modes the transformed spectrum spans
  1 / |softest| and a far unstable eigenvalue does not converge in 40 steps
  at all. Constructed case (`test_unstable_eigenvalue_far_from_zero_is_found`):
  a straight force density chain between two anchors whose middle node is
  repelled from its place (a test goal with force `k (x - x0)`, k = 4):
  eigenvalue +0.46481624 (triple; dense eig on 101 nodes), 72 stable ones
  between -0.3 and 0. At 101 nodes (softest -2.0e-3) the zero shift run had
  converged it but reported stable; at 301, 1001, 2001 nodes (softest
  -2.2e-4, -2.0e-5, -4.9e-6) it never converged.
- Fix: the check keeps every converged Ritz pair (`nev=None`; Ritz values
  below 1e-10 of the largest are dropped, they are roundoff in an invariant
  subspace and mapped to "eigenvalues" of 1e16 on the balloon), and when
  that finds nothing unstable, a second run at `PROBE_SIGMA = 1.0` (right of
  zero; with Gershgorin masses the spectrum lies within about 2 of zero).
  There `theta = 1 / (lambda - 1)` puts every eigenvalue with positive real
  part at the edge of the transformed spectrum, away from the stable
  cluster: +0.4648 found at all sizes (to 1e-6). The Jacobian is computed
  once and shared by both runs (`jac=` on `factor` and `stability`).
  Cost of the second run: Scherk 65x65 0.37 s (first run 0.38 s), 2562
  vertex bubble 0.45 s, pillow 41x41 0.09 s, chain 7 ms. Still not covered:
  a complex pair with a small positive real part and a large imaginary part
  (both transforms put it in the interior); `J` is nearly symmetric here
  (the membrane control's asymmetry is 1 to 3 %), so eigenvalues are close
  to real.
- Found on the way: an exactly straight chain between two anchors made the
  stability check silently return nothing. The "rigid rotation the supports
  allow" about the anchor axis moves no particle (all lie on the axis), so
  its gauge row was zero and the bordered system singular. Vanishing rigid
  modes are now dropped (`_allowed_rigid_modes`). A nearly straight chain
  had worked only because the row was 1e-12 instead of 0.
- Suite: 92 fast tests, 38 s under that load (33 s before the probe at a
  lower load), `=dr` 44 s; slow set 9 tests passed; FreeCAD and Blender
  host scripts pass.
- Open: the escape itself is still a full DR run when the stable state has
  a very soft mode (27 s on the OCC sphere); `escape="restart"` helps there
  when the user knows the start is good. Newton creeping from flat starts
  (CST sheet, flat film projected onto a large volume) is a separate,
  measured weakness (see the test timing section).

### CI fix; Newton from flat starts (2026-11-29)

CI for 0b49f4a failed in the FreeCAD job's panel check only: under the
runner's Xvfb the task panel's parent window is not shown, so
`QWidget.isVisible()` on the warning label was False although the panel had
set it visible. The check now uses `isHidden()` (the label's own flag), also
for the "no warning" case, which had passed trivially. Verified locally with
the flatpak, pushed as a CI-only commit (b8039fc "CI: panel test checks the
warning label's own visibility flag"); that run passed all four jobs.

Newton creeping from flat starts: diagnosed, fixed two ways, both adopted.
New bench cases (`bench/cases.py`): `cap_flat12/24` (flat film on a ring
holding a hemisphere's volume, the test suite's Delaunay disk, scipy),
`cap_flat24_h05`, `cap_flat24_rings` (the zipped ring mesh), `hencky_flat8/16`
(CST disc, clamped, dead load, flat unstressed start), `cst_sheet_flat21`
(square CST sheet, follower pressure, no prestress, flat).

- Diagnosis, CST sheet (traced every Newton step: tau, accepted fraction,
  merit). Each step must lower the mass weighted residual norm. At the flat,
  unstressed state the Jacobian has no out of plane stiffness and no
  coupling between out of plane and in-plane motion, so a step only lifts.
  Measured on the 217 node disc: lifting by a lowers the out of plane
  residual only by O(a^3) (it stays at 5.32e-6 up to a = 3e-3 and falls
  only near the answer, 0.03), while the in-plane forces the lift creates
  raise the residual at O(a^2) (in-plane part 2e-7 at a = 1e-3, 2e-5 at
  1e-2). Along "lift, then relax in-plane" the residual does fall
  monotonically, but every single linearised step overshoots in-plane
  first, so steps are rejected or cut to 1/8 and tau cannot grow: 127
  iterations (70 Newton steps), 3.7 s.
- Diagnosis, flat film plus held volume: the solver's first projection onto
  the volume moves along the raw volume gradient (area weighted vertex
  normals, all vertical at a flat disk): the disk rises as a plateau with a
  vertical wall of slivers at the held rim. From there Newton wandered (n = 24,
  904 iterations, 10 s). Mesh dependent: the zipped ring mesh got through in
  6 steps, the Delaunay one did not.
- Tried and dropped (env switches during the experiment, removed):
  - second order correction (one more Newton step from the rejected trial
    before judging it): hencky8 127 -> 99, 6.2 s (slower per step);
  - watchdog / non-monotone acceptance (up to 4 or 8 steps allowed to raise
    the residual up to 10x the best): 130 / 135, no gain; once lifted, the
    residual stays above its flat value until in-plane is relaxed, so the
    window ran out;
  - a graph Laplacian added to the pseudo-transient mass term (smooth steps,
    zero at the held rim): hencky8 75 iterations at the best weight, and
    Newton failed outright on the CST sheet with pressure.
- Adopted 1, energy acceptance: `Goal.variational` (base False; True for
  LengthGoal, CableGoal, AnchorGoal, SlidingAnchorGoal, LoadGoal,
  GravityGoal, CSTMembraneGoal, PressureGoal, VolumeGoal, and MembraneGoal
  with `tangential=None`; the default projected membrane is not). When every
  goal is variational and the system is held (no rigid mode removal), a
  Newton trial that does not lower the residual is still accepted if it
  lowers the total energy (constraint holding volumes are on the manifold
  after `correct`, so their energy is consistent). Hencky 8: 127 -> 11 steps
  (3.7 -> 0.35 s), Hencky 16: 232 -> 12 (26 -> 1.6 s), CST sheet: 90 -> 10
  (6.1 -> 0.8 s), and, unplanned, the stiff chains: chain50 50 -> 20,
  chain100 758 -> 25 steps (1.59 -> 0.05 s; the open question since round 1
  is now 0.05 s against 20 s of DR). New test checks every goal that claims
  `variational` against finite differences of its energy.
- Adopted 2, smooth start for held constraints (`smooth_correct` in
  `relax`): when the plain projection would move some particle by more than
  1e-3 of the extent, the constraint gradients are first smoothed by
  `(L + 0.01 I)^-1` (graph Laplacian of all goal stencils, held particles as
  zero boundary values, Jacobi CG in numpy, so no scipy needed), projected
  with those directions, then `correct` finishes exactly. A flat disk then
  becomes a bulge (a paraboloid on a disk). cap_flat12 46 -> 5, cap_flat24
  904 -> 5 (10.3 -> 1.2 s), h = 0.5 6 -> 5; DR also gains a little
  (cap_flat24 782 -> 692 iterations). Starts already on the constraint (all
  the bubbles: target = start volume) are untouched.
- Same results: every bench case with both changes vs before, after rigid
  placement: 0 to 3e-9 (cap_flat24, its tol 1e-10), most 1e-16. The table in
  the README compares dr / newton / auto / auto without scipy per case; the
  largest difference from auto is 1e-8 / 3e-8 for the chains (DR's tol) and
  1e-9 or less elsewhere.
- Tests: `test_variational_goals_force_is_minus_energy_gradient` (10 goals),
  `test_projected_membrane_is_not_variational`,
  `test_flat_unstressed_sheet_takes_few_newton_steps` (6 ring CST disc:
  9 Newton steps; with CST's flag off 99 iterations, 56 steps; DR agrees to
  1e-9); the film-on-a-ring test now starts both levels flat and asserts
  fewer than 10 iterations (was 46 at n = 12). Fast suite 92 -> 104 tests,
  33 to 38 s (`=newton` 33 s, `=dr` 41 s, all pass); slow set 9 passed, 69 s
  (cap refinement 10 s -> 1.6 s, CST disc refinement 4 s -> 0.9 s).
- Hosts re-checked (memory capped, one at a time): `run_freecad_tests.sh`
  ALL FREECAD CHECKS PASSED, `run_blender_tests.sh` ALL BLENDER CHECKS
  PASSED, same numbers as before.
- `bench/table.py [--readme]`: runs every case with dr, newton, auto and
  auto as if scipy were missing, writes the README table between the
  `bench-table` markers. `bench/run.py --save DIR` keeps final positions
  for comparisons.
- Found: this machine's system numpy (Debian OpenBLAS, 24 threads) spends
  117 ms on a 160 x 160 `linalg.solve` when other jobs load the machine
  (0.2 ms with `OPENBLAS_NUM_THREADS=4`). So the earlier "dense Newton is
  slow without scipy" numbers (642 bubble 3.7 s, the basis of
  `AUTO_DENSE_LIMIT = 1000`) were partly oversubscription. FreeCAD's flatpak
  numpy (0.6 ms; 1000 x 1000 in 7.3 ms) and Blender's (0.4 ms; 65 ms) do not
  show it. The README table was regenerated with `OPENBLAS_NUM_THREADS=4`.
- Open: re-measure `AUTO_DENSE_LIMIT` inside FreeCAD and Blender (their numpy
  solves 1000 x 1000 in 7 to 65 ms, so the dense limit could likely rise and
  more host problems get Newton steps); the default projected membrane gets
  no energy acceptance, so a flat soap film with mesh control and no volume
  could still creep (none in the bench does: the pillow and Scherk cases take
  5 to 6 steps); free floating systems are excluded from it too.

### Dense Newton limit measured in the hosts; cut steps; BLAS threads (2026-11-29)

CI for e328b66 passed (all four jobs); nothing CI-only was needed.

- `bench/host_bench.py` runs inside a host's own Python (FreeCADCmd from the
  flatpak, `blender -b --python`, or plain python3 with scipy hidden): 34
  scipy free cases (chains, nets, bubbles, Scherk, pillows, CST pillow, ring
  caps, Hencky discs, CST sheets, cable film, flattened bubbles) at 150 to
  2500 unknowns, each with dr, newton (dense) and auto, recording total time,
  steps, factorisation and Jacobian time; plus dense solve timings and the
  library's probe. `bench/host_limit.py fc.json bl.json` prints the summary.
  Run memory capped, one host at a time.
- First finding: the dense path spent 2 to 3 times the solve on assembling
  `T.T @ J @ T` with dense matrices (two N3 x N3 x ndof matmuls). Now the COO
  triplets go through T directly (each full coordinate maps to at most three
  reduced ones, `_tmap`, one `bincount` into K): factor on Scherk 23x23 0.42 s
  -> 0.08 s self time; `T @ z` is a bincount too.
- Host numpy speed differs by 14x: dense solve 2000 x 2000 FreeCAD 1.1.4
  flatpak (numpy 2.4.4, OpenBLAS) 27 ms, Blender 5.2.5 snap (numpy 2.3.4)
  0.6 s; 3000 x 3000: 0.13 s vs 1.8 s. So one constant cannot fit both:
  FreeCAD gains from Newton up to about 2200 unknowns, Blender loses from
  about 870 (Scherk 19x19: DR 0.22 s, dense Newton 0.58 s; net 21x21 0.17 vs
  0.58 s; Scherk 31x31 at 2523 unknowns: 0.6 vs 9.6 s).
- Easy problems (DR in a few hundred iterations) are 1.2 to 1.7x slower with
  Newton even at 363 unknowns (Scherk 13x13 0.14 vs 0.24 s): that is the per
  step cost of the finite difference membrane Jacobian (about 20 ms there)
  and the stability check, not the dense solve, and it is the same with scipy.
- Chosen: `AUTO_DENSE_LIMIT` (1000 unknowns) replaced by a runtime probe,
  `newton.dense_newton_pays(ndof)`: Newton without scipy while one dense solve
  of the problem's size takes at most `DENSE_SOLVE_BUDGET` = 25 ms here.
  Probes 250, doubling, then the size rounded up to 100; stops at the first
  probe over budget or when a cubic extrapolation already fits; cached per
  size for the process (the task panel's live preview pays once). Probe cost
  once: up to about 0.4 s (Blender stops at its 1000 probe, 65 ms). With that
  budget the limit lands near 2000 in FreeCAD and near 750 in Blender, and in
  both hosts auto was at most about 0.3 s slower than DR on every case except
  the flattened bubbles below, while chains (20 s -> 0.06 s), Hencky (5.6 s ->
  0.5 s), CST sheets, cst_pillow, meshpart bubble (5.3 -> 1.4 s in FreeCAD)
  got 3 to 300x faster where they are under the limit. The price: Hencky 16 /
  CST sheet 29 (2163 to 2187 unknowns) stay on DR (24 s / 14 s) in both hosts,
  where dense Newton would take 2.3 / 5.6 s in FreeCAD; Blender's
  cst_pillow21 (1083) stays on DR, 3.5 s vs 1.3 s.
- OpenBLAS oversubscription guard: `relax` is now a thin wrapper
  (`functools.wraps(_relax)`, same signature and docstring) that, when dense
  solves are possible (no scipy or `linear_solver="dense"`, and Newton or a
  stability check may run), enters `newton.blas_threads()`: with threadpoolctl
  installed, BLAS capped at `DENSE_THREADS` = 8 for that call only (a cached
  `ThreadpoolController`, `limit()` costs 8 us), nullcontext otherwise. Not an
  env var at import: it would come too late (numpy has loaded BLAS by then)
  and would change the user's other numpy code. Measured on this machine,
  load 13: 1000 x 1000 solve 795 ms default (24 threads), 5.6 ms at 4, 5.0 ms
  at 8, 14 ms at 1. Neither host ships threadpoolctl and neither
  oversubscribes; without it a slow BLAS just fails the probe, so auto uses
  DR. The README table was regenerated without `OPENBLAS_NUM_THREADS`.
- Task 2, creeping. Constructed (`bench/cases.py` and a scratch script):
  hypar saddle film on a fixed boundary 25x25 (5 steps), the same twisted
  harder (5), flat film on edge cables with two corners lifted
  (`cable_film21`, 7 steps, DR 1519 iterations), ring film under load (4),
  catenoid (5), flattened bubbles with held volume (7), flattened gas bubbles
  (free floating, default membrane): those crept. 162 vertices squashed to
  0.05: 41 iterations (27 steps), 1.5 s vs DR 0.25 s; squashed to 0.1: 38
  steps then handed to DR, 1117 iterations, 4.4 s. Trace: tau grew 4x after
  every accepted step even when the line search had cut it to 1/8, so the
  next step overshot, failed, tau fell 4x per failure, round and round.
  - Tried: energy acceptance for free floating systems (no change: the
    membrane is not variational anyway) and the plain area as a surrogate
    energy for the projected membrane (`cable_film21` 7 -> 170 steps, 14.7 s;
    dropped). Tau left unchanged after a cut step: 1117 -> 598 iterations.
  - Adopted: after an accepted step that was cut to alpha < 1, `tau *= 2
    alpha` (kept at 1/2, shrunk below). Squashed 0.1: 1117 -> 15 iterations
    (4.4 -> 0.63 s), 0.05: 41 -> 16, 642 vertices at 0.05: 34 -> 22; meshpart
    bubble 18 -> 15 steps, Hencky 8/16 11/12 -> 10/11, chain100 25 -> 26,
    every other bench case unchanged. New bench cases `cable_film21`,
    `flat_bubble162`, `flat_bubble642`; test
    `test_flattened_gas_bubble_inflates_in_few_newton_steps`.
  - Still slower than DR: the flattened bubbles inflate (volume x10 to x20)
    in 13 to 16 Newton steps at 40 to 120 ms each against 270 to 440 DR
    iterations at about 2 ms (flat_bubble162 0.74 vs 0.29 s, flat_bubble642
    2.7 vs 0.86 s, with scipy too). The per step cost is mostly the coloured
    finite difference Jacobian of the membrane; an analytic membrane
    Jacobian is the fix if that matters.
- Tests: `test_dense_newton_pays_follows_the_probed_solve_time` (fake solve
  timings: probe order, early stop, DENSE_LIMIT), `test_blas_threads_is_scoped`
  (threadpoolctl, skipped without), the auto without scipy test now forces the
  budget to ~0 for its DR case. Fast suite 106 + 1 passed (auto 35 s, `=newton`
  33 s, `=dr` 46 s), slow set 9 passed (70 s). Hosts re-checked:
  ALL FREECAD CHECKS PASSED, ALL BLENDER CHECKS PASSED.
- Same results: README table max difference from auto 1e-8 / 3e-8 (chains,
  DR's tol), 3e-9 or less elsewhere.
- Open: analytic `MembraneGoal` Jacobian (would cut the per step cost that
  makes Newton 1.2 to 3x slower than DR on easy membrane problems, with or
  without scipy); the host bench data files are not kept in the repo (rerun
  `bench/host_bench.py`, about 4 min in FreeCAD, 9 min in Blender).

### Analytic membrane, CST and pressure Jacobians (2026-11-29)

CI for b85b8ce passed (all four jobs); nothing CI-only was needed.

- `MembraneGoal.jacobian` (default projected membrane with mesh control,
  free edge handling, and the plain `tangential=None` area gradient),
  `CSTMembraneGoal.jacobian` and `PressureGoal.jacobian`: derivations in
  the module docstrings of `goals/membrane.py` and `goals/cst.py`. The
  projected membrane: every block is a per row vertex 3x3 matrix times a per
  element block (`nu nu^T` on the area Hessian blocks, `W Q` on the `[e_l]x`
  blocks from the turning vertex normal, `I - nu nu^T` on the net Laplacian;
  free edge rows swap in `I - t t^T`, the boundary net with `t t^T`, and the
  turning boundary tangent). All batched 3x3 matmuls (einsum was 1.6x
  slower), COO triplets. No goal uses finite differences any more; `_FDPlan`
  stays, as the test reference and for user goals with only `stencil()`.
- Verified: against complex step derivatives (no subtraction, so exact to
  rounding) relative error 2e-16 to 6e-16 on closed spheres (2 sizes), a
  regular grid and a random Delaunay mesh with free edges, a flat grid and an
  open tube (two boundary loops), for the membrane (tangential 1, 0.3, None),
  CST (prestress, anisotropic reference) and pressure. For that the force
  code takes complex positions: `_norm` (sqrt of einsum) instead of
  `np.linalg.norm`, `scatter_add` splits complex values, membrane work arrays
  take `x.dtype`. Against the coloured finite difference Jacobian Newton used
  before (h = 6e-6 extent): 3e-11 to 5e-10 relative on smooth meshes, 3e-6
  near the random Delaunay mesh's slivers (the finite differences' own error;
  it scales as h^2). Test `test_surface_goal_jacobians_are_exact` (30 cases,
  3 s) checks both.
- Same results: every bench case with Newton (scipy) before vs after: the
  same iterations and Newton steps, positions within 1e-11 (after rigid
  placement for free bodies, else 1.4e-7 is the gauge), most 1e-15.
  Stability check: `stable` identical on every case, `stability_eig` within
  2e-8 to 4e-5 relative (the old finite difference noise). README table max
  differences unchanged (1e-8 / 3e-8 chains, 3e-9 or less elsewhere).
- Per step Jacobian (bench, scipy, this machine at load 10 to 12; final
  code): meshpart bubble 50 -> 6 ms, cube bubble 642 63 -> 10, Scherk 33
  61 -> 10, cst_pillow21 60 -> 2.7, Hencky 16 86 -> 4.7, CST sheet 21 65 ->
  2.6, cable film 40 -> 3.9, flat bubble 162 34 -> 2.2, cap_flat24 104 -> 23.
  The largest meshes are memory bound and noisy: back to back in one process,
  membrane (+ pressure) analytic vs coloured finite differences: Scherk 65
  61 to 135 ms vs 147 to 153 (1.1M triplets), cube bubble 2562 35 vs 139,
  pillow41 22 to 27 vs 96, Scherk 33 10 vs 51. Batched matmul instead of
  einsum: 1.6x on the Jacobian itself.
  Total time, newton: meshpart bubble 1.06 -> 0.39 s, cube 642 0.70 -> 0.35,
  Scherk 33 0.51 -> 0.22, cst_pillow21 0.62 -> 0.11, cap_flat12 0.34 ->
  0.13, Hencky 8 0.32 -> 0.085, Hencky 16 1.58 -> 0.63, CST sheet 21 0.85 ->
  0.15, cable film 0.42 -> 0.12, flat bubble 162 0.66 -> 0.155 (now faster
  than DR's 0.26 s), flat bubble 642 2.45 -> 1.17, cap_flat24 1.01 -> 0.58;
  1.0 to 1.3x on cube 2562, Scherk 65, pillow41, where the sparse LU
  dominates. Test suite 35 s -> 22 s (`=newton` 22 s, `=dr` 44 s), slow set
  70 s -> 57 s. README table regenerated.
- Hosts (bench/host_bench.py, memory capped, one at a time; old code from a
  worktree of b85b8ce with newton and auto only): Jacobian per step in
  FreeCAD 1.1.4 flatpak 23 to 124 ms -> 0.9 to 17 ms, in Blender 5.2.5 snap
  16 to 118 ms -> 0.7 to 11 ms. Dense Newton total, FreeCAD: Scherk 13
  0.28 -> 0.09 s, Hencky 6/8/12 3.8/3.0/2.4x, CST sheet 13/21 2.8/2.3x,
  cst_pillow 13/21 3.3/2.3x, flat bubble 162 1.02 -> 0.31 s, meshpart
  1.61 -> 0.83 s; Blender similar up to its limit (Hencky 6 3.1x, cst_pillow13
  2.5x, flat bubble 162 2.1x). Above about 1500 unknowns the dense
  factorisation dominates and nothing changed (noise of +-50% there between
  repeated runs, the machine is shared). In FreeCAD Newton is now faster than
  DR on every case up to 1317 unknowns, also the easy ones that were 1.2 to
  1.7x slower before (Scherk 13 0.09 vs DR 0.15 s, Scherk 19 0.20 vs 0.22).
- Budget re-analysis (scratch script simulating auto for budgets 10 to 1000
  ms from the dr and newton runs, plus a repeat of the cases near the
  limit): the easy cases break even near a 20 ms solve in both hosts
  (FreeCAD around 1300 to 1500 unknowns, Blender between 507 and 867), so
  `DENSE_SOLVE_BUDGET` stays at 25 ms (comment updated). Trade-off if David
  wants it: 100 ms would give Blender hencky12 12.4 -> 1.4 s, cst_sheet21
  5.5 -> 1.1, cst_pillow21 3.5 -> 1.0, meshpart 4.5 -> 1.9 (total over the 34
  cases 85 -> 77 s) at up to +0.5 s on easy cases (net21, scherk19,
  cap_rings12); in FreeCAD it would include the 1926 to 2500 unknown cases:
  total 59 -> 38 s (hencky16 23.6 -> 2.7, cst_sheet29 13 -> 3.8) but flat
  bubble 642 +4.6 s, Scherk 31 +3.7 s.
- Hosts re-checked: ALL FREECAD CHECKS PASSED, ALL BLENDER CHECKS PASSED.
- Open: the dense path's per step cost is now the assembly of K (a size^2
  bincount) and the solve, and the stability check inverts K twice
  (`many=True`, about 3 solves each); an LU with reused factors (numpy has
  none without scipy) or fewer stability solves would lower the dense limit's
  fixed cost. With scipy, the big cases are sparse LU bound (cube 2562: 3.3 s
  of which Jacobian 0.34 s).

### CI fix: escape side from the fold rule, not the eigenvector sign (2026-11-29)

CI for a0c57a9 failed in both pytest jobs (run 46228093739):
`test_catenoid_unstable_branch_is_detected_and_left` ended with 1 escape,
6000 iterations, neck 0.3917 (the unstable catenoid), `converged` True,
`stable` False. Not reproducible here with CI's exact numpy 2.5.5 / scipy
1.18.1 (uv venv, Python 3.13), nor with any `OPENBLAS_CORETYPE`.

- Root cause: the escape pushed along `+d`, the unstable eigenvector, whose
  sign is arbitrary (Arnoldi and BLAS rounding differ by CPU; this Ryzen
  5900X gets outward, the runners got inward). Forcing `-d` here reproduces
  CI to the digit (neck 0.3917, eigenvalue 9.106e-04, 6000 iterations,
  3.2e-01 from DR). Inwards the film pinches off: neck 0.004 after 1000
  iterations, residual stuck at 0.07 to 0.2 for 20 000 iterations, never
  converging and never "running away" (the extent does not grow), so `-d`
  ate the budget, the other side was never tried, and the unstable state
  was returned. The OCC sphere escapes either way (11 721 vs 15 861
  iterations), so a stall detector would have been fragile: its successful
  escape has residual plateaus of about 3500 iterations.
- Fix: the side comes from the geometry. An unstable equilibrium next to a
  stable one is a fold pair, `E(s) = E0 - a s^2/2 + b s^3/3` along the push,
  stable neighbour at `s = a/b`, where the instability weakens. `b` from
  two extra force evaluations, `b = -(d.R(+d) + d.R(-d) - 2 d.R(0)) / 2`;
  go to `sign(b)` first, the other side if that runs away or converges back
  to the unstable state (within half the push, now also counted as a failed
  try). Catenoid: outward with either eigenvector sign, 671 iterations;
  balloon: inward (its stable root) either way, 92 iterations; OCC sphere
  unchanged (11 721).
- Status after no way out stays `converged` True, `stable` False: the
  returned state is an equilibrium, just unstable; documented in the
  `stability` docstring.
- Test `test_escape_side_does_not_depend_on_the_eigenvector_sign`
  (parametrised, flips the modes `NewtonSolver.stability` returns): catenoid
  and balloon reach their stable states with both signs.
- OCC sphere: its unstable modes are a tangential mesh arrangement, not a
  fold pair, and the rule picks the side that takes 15 861 iterations here
  instead of 11 721 (both reach DR's state, 7.5e-8 after placement; the slow
  test's budget is 20 000). Before, which side it got was the eigen
  solver's coin toss.
- Checked: fast suite default, `=newton`, `=dr` 139 passed each; slow set 9
  passed; FreeCAD and Blender host scripts pass. In the CI numpy 2.5.5 venv
  two scipy-free dense tests fail on this machine only with its 24 thread
  pip OpenBLAS (`SVD did not converge`, also without this change); with
  `OPENBLAS_NUM_THREADS=4` all pass (CI runners have 4 cores).
