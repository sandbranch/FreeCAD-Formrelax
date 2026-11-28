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
