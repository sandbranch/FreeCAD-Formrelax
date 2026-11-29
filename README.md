# FormRelax

CAD-independent form finding by dynamic relaxation, in pure Python and
NumPy. It finds the static equilibrium shape of particles joined by
springs, held by anchors and loaded by forces: hanging chains, cable
nets, tensioned membranes. It never imports FreeCAD or Blender; host
adapters live in the projects that use it.

Status: early. The data model, the solver and the `LengthGoal`,
`AnchorGoal`, `SlidingAnchorGoal`, `LoadGoal`, `GravityGoal`,
`PressureGoal`, `VolumeGoal` (gas law or constant volume), `CableGoal`
(edge cables), `MembraneGoal` (soap film) and `CSTMembraneGoal`
(elastic membrane) goals exist and are tested against analytical results. A
FreeCAD adapter and macro live in `hosts/freecad/`, a Blender add-on in
`hosts/blender/`. See `CLAUDE.md` for the plan.

## Install

```sh
pip install -e .            # needs numpy only
pip install -e .[fast]      # adds scipy: sparse Newton steps for large problems
pip install -e .[test]      # adds pytest and scipy for the tests
python -m pytest -s          # about 35 s
python -m pytest -s -m slow  # refinement studies and the OCC sphere escape, about a minute more
FORMRELAX_TEST_METHOD=dr python -m pytest   # the suite with one solver forced (dr or newton)
```

## Gallery

Each image comes from a short script in `examples/` (`python3
examples/make_gallery.py` reruns them all; matplotlib draws the images,
and without it the scripts still run and print their checks):

| | |
|---|---|
| ![Hanging chain](docs/images/hanging_chain.png) | ![Minimal surface on a hypar boundary](docs/images/hypar.png) |
| `hanging_chain.py`: 50 stiff links vs the catenary, 3.2e-4 apart | `hypar.py`: soap film on a hypar boundary (a minimal surface, up to 4.7e-3 from z = 0.5 x y) |
| ![Catenoid](docs/images/catenoid.png) | ![Cushion](docs/images/cushion.png) |
| `catenoid.py`: film between two rings, radial error 8.5e-4 | `cushion.py`: square membrane, edge held, under pressure |
| ![Bubble on a ring](docs/images/bubble_on_ring.png) | ![Sail](docs/images/sail.png) |
| `bubble_on_ring.py`: film on a ring holding a hemisphere's volume, pressure 2.003 (Laplace: 2) | `sail.py`: film on four corners at alternating heights, cables on the free edges |

## Example: a hanging chain

```python
import numpy as np
import formrelax as fr

n = 50                                   # links
length, span = 3.0, 2.0
t = np.linspace(0.0, 1.0, n + 1)
points = np.column_stack([span * (t - 0.5), np.zeros(n + 1), -0.5 * np.sin(np.pi * t)])
edges = np.column_stack([np.arange(n), np.arange(1, n + 1)])

chain = fr.ParticleSystem(points)
chain.add(
    fr.LengthGoal(edges, rest_lengths=length / n, stiffness=1e4 * length / (length / n)),
    fr.AnchorGoal([0, n]),                               # hard anchors where they start
    fr.LoadGoal(np.arange(1, n), (0.0, 0.0, -length / n)),  # unit weight per length
)
result = fr.relax(chain, tol=1e-8)
print(result.converged, result.iterations, result.positions[n // 2])
```

## Example: a hypar saddle

```python
import numpy as np
import formrelax as fr

n = 11
points, edges = fr.grid(n, n, size=(2, 2), origin=(-1, -1, 0))
ij = np.arange(n * n).reshape(n, n)
boundary = np.unique(np.concatenate([ij[0], ij[-1], ij[:, 0], ij[:, -1]]))
targets = points[boundary].copy()
targets[:, 2] = 0.5 * targets[:, 0] * targets[:, 1]   # corners at alternating heights

net = fr.ParticleSystem(points)
net.add(
    fr.LengthGoal(edges, rest_lengths=0.0, stiffness=1.0),  # force density springs
    fr.AnchorGoal(boundary, targets),
)
saddle = fr.relax(net, tol=1e-12).positions               # exactly z = 0.5 x y
```

## Example: an inflated cushion

```python
import numpy as np
import formrelax as fr

n = 21
points, edges = fr.grid(n, n)                 # unit square, quad edges
faces = fr.mesh.grid_faces(n, n)              # triangles, normals up
net = fr.ParticleSystem(points)
net.add(
    fr.LengthGoal(edges, rest_lengths=0.0, stiffness=1.0),   # membrane tension T = 1
    fr.PressureGoal(faces, 0.01),                            # pushes along +z
    fr.AnchorGoal(fr.mesh.boundary_vertices(faces)),
)
w = fr.relax(net, tol=1e-14).positions[:, 2]
print(w.max())   # 7.353e-4; small-deflection theory gives 0.0737 p a^2 / T = 7.367e-4
```

## Example: a soap film between two rings (catenoid)

```python
import numpy as np
import formrelax as fr

nt, nz, H = 32, 17, 0.5                       # rings of radius 1 at z = +-0.5
T, Z = np.meshgrid(2 * np.pi * np.arange(nt) / nt, np.linspace(-H, H, nz))
points = np.column_stack([np.cos(T).ravel(), np.sin(T).ravel(), Z.ravel()])
idx = np.arange(nt * nz).reshape(nz, nt)
nxt = np.roll(idx, -1, axis=1)
a, b, c, d = idx[:-1].ravel(), nxt[:-1].ravel(), idx[1:].ravel(), nxt[1:].ravel()
faces = np.vstack([np.column_stack([a, b, d]), np.column_stack([a, d, c])])

film = fr.ParticleSystem(points)
film.add(fr.MembraneGoal(faces, tension=1.0), fr.AnchorGoal(np.r_[idx[0], idx[-1]]))
x = fr.relax(film, tol=1e-10).positions
print(np.hypot(x[:, 0], x[:, 1]).min())   # 0.8464; r = c cosh(z/c) gives c = 0.8483
```

Pulling the rings further apart than about 0.6627 radii (`H` above 0.6627
here) leaves no catenoid: the film pinches off and the solver reports no
convergence.

## Example: soap bubbles (gas law, constant volume)

A closed soap film under a constant pressure has no stable equilibrium
(the Laplace pressure `2 sigma / R` falls as the bubble grows). Trap the
gas instead:

```python
import numpy as np
import formrelax as fr

points, faces = fr.mesh.icosphere(3)                  # 642 vertices, wound outwards
start = points / np.abs(points).max(axis=1)[:, None]  # squash it into a cube

bubble = fr.ParticleSystem(start)
vol = fr.VolumeGoal(faces, "constant")                # hold the starting volume exactly
bubble.add(fr.MembraneGoal(faces, tension=1.0), vol)
x = fr.relax(bubble, tol=1e-10).positions             # a sphere of the cube's volume
R = (3 * vol.volume_target / (4 * np.pi)) ** (1 / 3)
print(np.linalg.norm(x - x.mean(0), axis=1).mean() / R, vol.pressure * R / 2)  # 1.0029, 1.0010

gas = fr.VolumeGoal(faces, "gas", volume=4 / 3 * np.pi, pressure=1.0)  # p = p0 V0 / V
# optional: gamma=1.4 (adiabatic), ambient=outside pressure
```

`"constant"` is an exact constraint, not a stiff penalty: the solver
pulls the particles back onto the volume after every step and removes the
force along the volume gradient; that removed force is the pressure, in
`vol.pressure` afterwards. For an open mesh (a film on a ring) the volume
is that of the cones from `origin` to the triangles: put `origin` in the
plane of a flat boundary and it is exactly the volume under the film.

## Example: free edges with cables

A film held only at a few points needs cables along its free edges. With
a cable of tension `T` the film pulls each edge into a circular arc of
radius `T / sigma` between supports:

```python
n = 17
points, _ = fr.grid(n, n, size=(2, 2), origin=(-1, -1, 0))
faces = fr.mesh.grid_faces(n, n)
film = fr.ParticleSystem(points)
film.add(fr.MembraneGoal(faces, tension=1.0),
         fr.edge_cables(faces, tension=2.0),           # constant tension cables on all free edges
         fr.AnchorGoal([0, n - 1, n * (n - 1), n * n - 1]))
x = fr.relax(film, tol=1e-10).positions               # four arcs of radius 2 through the corners
```

`edge_cables(faces, stiffness=k, points=points, rest_factor=0.9)` makes
elastic, tension only `LengthGoal` cables instead (prestressed by the
shorter rest length); the arc radius is then the cable's resulting
tension over `sigma`.

## Edge springs or triangles?

A net of edge springs (`LengthGoal`) is a cable net: its effective
membrane tension depends on how the surface is triangulated (diagonals
make it stiffer, irregular meshes make it anisotropic). Measured: a
pressurised square with diagonals deflects about half as much as theory
says, and changes with the diagonal pattern. For a fabric or soap film
use the triangle goals, whose result does not depend on the mesh:

- `MembraneGoal(faces, tension, tangential=1.0)`: uniform isotropic surface
  tension (a soap film, or a fabric's prestress). The shape comes from
  the normal part of the triangle area gradient; a tangent-plane-only
  force density net keeps the vertices spread over the surface (the pure
  area gradient lets triangles collapse). `tangential=None` gives the
  plain area gradient. Needs the whole boundary held, or cables on the
  free edges (at boundary vertices the film's in-surface pull across the
  edge is kept, which is what bends an edge cable).
- `CSTMembraneGoal(faces, young, poisson, thickness, prestress=0, reference=None)`:
  linear elastic (St. Venant-Kirchhoff) plane stress triangles with a
  reference shape, for stretch under load.

## FreeCAD

`hosts/freecad/formrelax_freecad.py` reads a `Mesh::Feature` (or a Part
face, meshed with MeshPart) into arrays, anchors the boundary (or chosen
vertices, or the vertices nearest given points, moved to those points),
optionally adds pressure, relaxes and writes a new `Mesh::Feature`. The
`model` argument picks the surface model: `"membrane"` (a `MembraneGoal`,
mesh independent), `"force_density"` or `"spring"` (one `LengthGoal` per
edge). The default `"auto"` uses the membrane when the whole boundary is
held, the free edges get cables (`cable_tension=` or `cable_stiffness=`)
or a closed mesh gets a volume (`volume_mode="gas"` with `gas_pressure=`,
or `volume_mode="constant"`), and the force density net otherwise (a
soap film with an uncabled free edge has no equilibrium). Closed meshes
wound inwards are flipped. It adds the repository to
`sys.path` itself, so nothing needs installing into FreeCAD; it works
with FreeCAD 1.1.4's bundled numpy 2.4.4.

```python
import sys; sys.path.insert(0, "/path/to/FreeCAD-Formrelax/hosts/freecad")
import formrelax_freecad as frc
new_obj, result = frc.relax_object(App.ActiveDocument.Mesh)   # boundary held
new_obj, result = frc.relax_object(obj, anchors=None,         # corners lifted
    anchor_points=[(0, 0, 0.5), (1, 0, 0), (0, 1, 0), (1, 1, 0.5)])
new_obj, result = frc.relax_object(App.ActiveDocument.Box,    # a Part solid as a bubble
    volume_mode="constant")
new_obj, result = frc.relax_object(obj, anchors=corner_ids,   # free edges on cables
    cable_tension=2.0)
```

`hosts/freecad/FormRelaxPanel.FCMacro` opens a task panel for the
selected mesh: model, tension and pressure (spin boxes with sliders),
the springs' rest factor, edge cable tension, volume, a Relax button
with a live iteration count, and a Live mode that relaxes again whenever
a value changes; the preview mesh updates while it iterates. OK keeps
the result, Cancel removes it.

Every host reports the result's stability (see "Solver methods" below): the
macro's Report view line, the panel's status line and the Blender
operator's report end with `stable (rightmost eigenvalue ...)`,
`UNSTABLE (eigenvalue ...)` or `stability not checked` (dynamic
relaxation alone), and a warning follows when the solver had to leave an
unstable equilibrium on its way, when the final state is unstable, or
when it did not converge. `result.info` carries `stable`,
`stability_eig`, `escapes`, `message` and `warnings`
(`formrelax.model.describe_result`). The macro's `MAX_ESCAPES` and the
Blender redo panel's Max escapes set how many unstable states to leave
(0: only report).

`hosts/freecad/FormRelax.FCMacro` does a one-shot relax from the GUI: select a
mesh (or Part object), optionally plus some Draft points to pull the
nearest mesh vertices to, and run it. Settings are at the top of the
macro (`VOLUME_MODE`, `GAS_PRESSURE` for closed meshes; `CABLE_TENSION`
or `CABLE_STIFFNESS` for free edges). `hosts/freecad/run_freecad_tests.sh` runs the headless FreeCAD
check, the macro and the task panel (flatpak `org.freecad.FreeCAD`, the
panel under Xvfb).

## Blender

`hosts/blender/formrelax_blender/` is a small Blender add-on (Blender
4.2 or newer; tested with 5.2.5 and its bundled numpy 2.3.4). Object >
FormRelax: Relax Mesh relaxes the active mesh: vertices in the vertex
group `anchors` stay put (no group: the whole boundary is held), the
model, tension, pressure, volume (gas law or constant), edge cable
tension and solver are in the redo panel (F9), and the result is a new
object or a `FormRelax` shape key. It uses the same `formrelax.model`
as the FreeCAD adapter.

- From a checkout, in Blender's Python console: put `hosts/blender` on
  `sys.path`, then `import formrelax_blender; formrelax_blender.register()`.
  It finds the `formrelax` package in the repository itself.
- As an extension: `hosts/blender/build_extension.sh` builds
  `hosts/blender/dist/formrelax-0.5.0.zip` with `formrelax` vendored
  inside; install it with Edit > Preferences > Get Extensions > Install
  from Disk.
- Scripting: `formrelax_blender.relax_mesh_object(obj, pressure=0.1,
  output="SHAPE_KEY")` returns the new object or key, the solver result
  and the build info.

`hosts/blender/run_blender_tests.sh` runs the headless check
(`blender -b --python hosts/blender/tests/bl_check.py`).

## Solver methods

`relax(system, method="auto")` is the default. With scipy installed, or
for problems small enough for dense numpy solves on this host, it takes
implicit Newton steps (pseudo-transient continuation, see
`formrelax/newton.py`): a few steps instead of hundreds or thousands of
dynamic relaxation iterations, and far fewer for stiff problems (a
100-link chain at EA = 1e5 x weight: 0.05 s instead of 20 s). Otherwise
it uses dynamic relaxation. Without scipy "small enough" is measured,
not a fixed count: the first time, `relax` times a few dense solves with
the host's own numpy and takes Newton steps while one solve of the
problem's size takes at most 25 ms (`newton.DENSE_SOLVE_BUDGET`). Measured
inside the hosts (`bench/host_bench.py`, 31 cases at 150 to 2500
unknowns): with that budget the easy problems, where dynamic relaxation
needs only a few hundred iterations, got at most about 0.3 s slower,
while stiff and flat start problems got 3 to 300 times faster. That puts
the limit near 2000 unknowns in FreeCAD 1.1.4's flatpak (a 2000 x 2000
solve: 27 ms) and near 750 in Blender 5.2's snap, whose numpy is much
slower at this (2000 x 2000: 0.6 s; 3000 x 3000: 1.8 s against FreeCAD's
0.13 s). If threadpoolctl is installed, dense solves run with at most 8
BLAS threads, for that call only: an OpenBLAS with one thread per core
took 0.8 s instead of 5 ms for a 1000 x 1000 solve on a loaded machine.
Without threadpoolctl such a slow BLAS just shows up in the probe and
`auto` uses dynamic relaxation; `OPENBLAS_NUM_THREADS=8` set before
starting Python fixes it too. `method="dr"` and `method="newton"` force
one or the other. Both stop on the same test (largest residual force
below `tol`), so both return equilibria of the goals, and where the
equilibrium is unique the same one (a free floating body, which nothing
fixes, can end up placed differently by a small rigid motion).

Where several equilibria exist, Newton converges to whichever is near,
stable or not, while dynamic relaxation follows the (fictitious) motion
and so only stops at stable ones. So after Newton converges, `relax`
checks stability: it computes eigenvalues of the force Jacobian (mass
scaled, on the motions the supports and constraints allow) twice, once
nearest zero (the softest modes, where a limit point or bifurcation puts
the unstable ones) and once shifted to the right, which finds an
unstable eigenvalue far from zero that very soft stable modes would
otherwise hide. If one has a positive real part it pushes the state
along those unstable modes and lets dynamic relaxation carry on to a
stable equilibrium. `Result.stable`, `Result.stability_eig` (the largest
real part found: a growth rate per step, negative when stable) and
`Result.escapes` report it. `stability=True` checks after dynamic
relaxation too, `False` skips the check. Measured: a spring balloon
started beyond its unstable branch, the catenoid between rings at
H/R = 0.62 started on its unstable (thin necked) branch, and a gas bubble
on FreeCAD's uneven OCC sphere mesh, where Newton found a tangentially
unstable vertex arrangement, all end where dynamic relaxation ends. The
check costs about two Newton steps (0.15 to 0.9 s on 1000 to 4000
vertices); leaving an unstable state costs a dynamic relaxation run
(27 s for the OCC sphere bubble, whose stable state has a very soft
mode). `escape="restart"` instead runs dynamic relaxation from the
starting shape (falling back to the push if that fails): 6.9 s on the
OCC sphere, but a wasted run where the start leads nowhere (a catenoid
started on its unstable branch pinches off), so it is opt-in.
scipy is optional: `pip install formrelax[fast]` adds it.

Flat starts. A flat sheet with no stress has no stiffness across its
plane, and lifting it lowers the out of plane residual only at third
order, while the in-plane forces the lift creates raise the residual at
second order until the next step relaxes them. Newton steps that had to
lower the residual crept there (a CST disc under load from flat: 127
iterations, 3.7 s). When every goal is variational (its force is minus
the gradient of its energy: springs, cables, anchors, loads, gravity,
CST, pressure, gas and held volumes, and `MembraneGoal(...,
tangential=None)`) and the system is held, a step is also accepted when
it lowers the total energy, which falls all along the lift: 11 steps,
0.35 s, and the stiff 100-link chain went from 758 to 25 steps. The
default `MembraneGoal` (with mesh control) is not variational, so this
does not apply to it, nor to free floating systems; there the line
search alone guards the steps, and a step it had to cut now shrinks the
pseudo time step instead of growing it (a flattened gas bubble inflating
to a sphere: 38 Newton steps, then 1079 dynamic relaxation iterations,
4.4 s; now 13 steps, 0.15 s, with dynamic relaxation at 0.3 s). A flat soap film with the default membrane and no volume did not
creep: on edge cables with two corners lifted it takes 7 steps, a saddle
on a fixed boundary 5. A held volume far from its target (a flat film
that must hold a hemisphere) is first reached by a smooth bulge, the
volume gradient smoothed by a graph Laplacian, instead of a plateau with
a vertical wall at the rim: 904 iterations (10 s) became 5 steps (1.2
s). Both change only the path, not the stopping test: every bench result
is the same to the tolerance.

`python3 bench/run.py [-m auto|dr|newton] [case]` times the benchmark
problems; `python3 bench/table.py --readme` regenerates this table
(iterations, with Newton steps in brackets where they differ, and wall
time including the stability check; "auto, no scipy" is what FreeCAD's
flatpak and Blender's snap get: dense Newton steps while a solve fits
the budget on the machine running the table, dynamic relaxation above;
the last column is the largest difference of any result from auto's):

<!-- bench-table:start -->
| case | nodes | dr | newton | auto | auto, no scipy | max difference |
|---|---|---|---|---|---|---|
| chain50_1e4 | 51 | 31472, 2.54 s | 20, 0.04 s | 20, 0.03 s | 20, 0.04 s | 1e-08 |
| chain100_1e5 | 101 | 231978, 20.41 s | 26, 0.05 s | 26, 0.05 s | 26, 0.06 s | 3e-08 |
| net21_1e4 | 441 | 997, 0.17 s | 3, 0.05 s | 3, 0.05 s | 3, 0.29 s | 3e-13 |
| meshpart_bubble | 356 | 2449, 4.29 s | 15, 0.31 s | 15, 0.32 s | 15, 1.39 s | 3e-09 |
| cube_bubble642 | 642 | 266, 0.66 s | 5, 0.31 s | 5, 0.30 s | 266, 0.97 s | 8e-11 |
| cube_bubble2562 | 2562 | 426, 3.12 s | 5, 3.50 s | 5, 3.34 s | 426, 3.14 s | 4e-10 |
| gas_bubble642 | 642 | 452, 0.83 s | 5, 0.32 s | 5, 0.31 s | 452, 0.80 s | 6e-10 |
| scherk33 | 1089 | 501, 0.59 s | 5, 0.52 s | 5, 0.45 s | 501, 0.66 s | 4e-10 |
| scherk65 | 4225 | 931, 3.09 s | 6, 2.46 s | 6, 2.29 s | 931, 2.92 s | 8e-10 |
| pillow41 | 1681 | 716, 1.38 s | 5, 1.01 s | 5, 0.81 s | 716, 1.37 s | 1e-09 |
| cst_pillow21 | 441 | 3043, 3.53 s | 8, 0.10 s | 8, 0.10 s | 8, 0.37 s | 6e-10 |
| cap_flat12 | 469 | 377, 0.73 s | 5, 0.14 s | 5, 0.13 s | 5, 0.47 s | 2e-10 |
| cap_flat24 | 1801 | 692, 3.15 s | 5, 0.83 s | 5, 0.90 s | 692, 3.09 s | 7e-10 |
| cap_flat24_h05 | 1801 | 553, 2.49 s | 5, 0.89 s | 5, 0.93 s | 553, 2.54 s | 6e-10 |
| cap_flat24_rings | 1801 | 656, 3.02 s | 5, 0.96 s | 5, 0.84 s | 656, 3.25 s | 5e-10 |
| hencky_flat8 | 217 | 9042, 5.32 s | 10, 0.08 s | 10, 0.08 s | 10, 0.12 s | 2e-11 |
| hencky_flat16 | 817 | 13600, 23.64 s | 11, 0.56 s | 11, 0.54 s | 13600, 25.26 s | 3e-11 |
| cst_sheet_flat21 | 441 | 4971, 5.89 s | 10, 0.17 s | 10, 0.15 s | 10, 0.44 s | 1e-09 |
| cable_film21 | 441 | 1519, 1.16 s | 7, 0.14 s | 7, 0.14 s | 7, 0.55 s | 6e-10 |
| flat_bubble162 | 162 | 268, 0.26 s | 15 (13), 0.15 s | 15 (13), 0.15 s | 15 (13), 0.24 s | 7e-11 |
| flat_bubble642 | 642 | 442, 0.79 s | 22 (16), 1.18 s | 22 (16), 1.15 s | 442, 0.74 s | 5e-10 |
<!-- bench-table:end -->

Measured 2026-11-29 on a 24 thread machine shared with other jobs (load
average about 10), system numpy with threadpoolctl (so dense solves ran
with 8 BLAS threads; no environment variables set). The "auto, no scipy"
column includes the one-off solve probe (up to 0.4 s, e.g. net21 and
cube_bubble642, the first cases of their size). Every goal has an
analytic Jacobian (the membranes and pressure got theirs 2026-11-29; the
finite difference Jacobian they used before cost 25 to 180 ms per step,
the analytic one 1 to 75 ms, 4 to 25 times less on meshes up to 1800
nodes), so a Newton step costs mostly its factorisation. Newton still loses where the shape changes a lot and
dynamic relaxation needs few iterations: the larger flattened gas bubble
inflates to a sphere in 16 Newton steps against 440 cheap iterations.

## Concepts

- `ParticleSystem(positions, masses=None, fixed=None, goals=None)` holds
  the arrays and the goals. `to_dict()` / `from_dict()` round-trip it
  through JSON.
- Goals act on index arrays, so the solver's inner loop has no
  per-spring Python code:
  - `LengthGoal(edges, rest_lengths=None, stiffness=1.0, tension_only=False)`:
    linear springs, force `k (l - L0)`. `rest_lengths=None` uses the
    starting lengths; `0` gives force density springs.
  - `AnchorGoal(indices, targets=None, strength=None)`: hard anchor by
    default, a zero-length spring of the given strength otherwise.
  - `SlidingAnchorGoal(indices, kind, vectors, origins=None, strength=None)`:
    keep particles on a line (`kind="line"`, `vectors` = direction) or a
    plane (`kind="plane"`, `vectors` = normal); exact by default, soft
    with a strength. For membrane edges on edge cables or tracks, and for
    symmetry planes (give members lying in the plane half stiffness).
  - `PressureGoal(faces, pressure)`: `p * area * normal` per triangle, a
    third to each vertex; positive pushes along the right-hand normal.
  - `VolumeGoal(faces, mode="gas"|"constant", volume=None, pressure=1.0, gamma=1.0, ambient=0.0, origin=0)`:
    trapped gas `p = pressure (volume / V)^gamma - ambient`, or the
    volume held exactly (see the bubble example).
  - `CableGoal(edges, tension)`: constant tension cables;
    `edge_cables(faces, tension=... | stiffness=..., points, rest_factor, exclude)`
    puts cables (or elastic tension only `LengthGoal`s) on every free edge.
  - `MembraneGoal(faces, tension=1.0, tangential=1.0)` and
    `CSTMembraneGoal(...)`: see "Edge springs or triangles?" above.
  - `LoadGoal(indices, forces)` and `GravityGoal(g)` for external loads.
- `relax(system, tol=1e-8, max_iter=100000, ...)` runs Newton steps or
  dynamic relaxation with kinetic damping (see "Solver methods") and
  returns a `Result` (positions, converged, iterations, residual, resets,
  newton_steps, stable, stability_eig, escapes). It stops when the largest residual force
  on any free particle is below `tol`, so the answer is a force
  equilibrium of the goals, not an artefact of the iteration count. The
  input system's positions are left alone unless `inplace=True`. A system
  nothing holds (a floating bubble) is relaxed without rigid drift
  (`rigid="auto"`).
- `formrelax.mesh`: `edges_from_faces`, `boundary_vertices`,
  `boundary_edges`, `grid_faces`, `nearest_vertices`,
  `merge_duplicate_points`, `icosphere`, for building systems from
  triangle meshes.
- Custom goals can add exact scalar constraints through
  `Goal.constraint(x)` (values and gradients) and receive the multipliers
  in `Goal.constraint_reaction`; `VolumeGoal("constant")` is the example.

## What it is not

Dynamic relaxation gives a physically plausible equilibrium shape for the
goals you specify, not certified structural analysis. Uniform force
density springs give a hypar on a hypar boundary, which is close to but
not the same as a true minimal surface (on a unit square with corners
0.5 up and down they differ by 2.4e-3); `MembraneGoal` finds the minimal
surface.

## References

- U. Pinkall and K. Polthier, "Computing discrete minimal surfaces and
  their conjugates", Experimental Mathematics 2(1), 1993 (the cotangent
  form of the triangle area gradient).
- H. Hencky, "Ueber den Spannungszustand in kreisrunden Platten mit
  verschwindender Biegungssteifigkeit", 1915 (inflated clamped disc; the
  tests recompute its coefficient by shooting: 0.6534 for nu = 0.3).

- M. R. Barnes, "Form finding and analysis of tension structures by
  dynamic relaxation", International Journal of Space Structures 14(2),
  1999 (kinetic damping, fictitious masses).
- H.-J. Schek, "The force density method for form finding and
  computation of general networks", 1974.
- COMPAS (`compas_dr`, `compas_fd`, MIT licensed) has viscous-damping DR
  and force density solvers; they were read as references. FormRelax
  does not depend on them.

## Licence

LGPL-2.1-or-later, matching FreeCAD. See `LICENSE`.
