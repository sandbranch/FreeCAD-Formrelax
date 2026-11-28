# FormRelax

CAD-independent form finding by dynamic relaxation, in pure Python and
NumPy. It finds the static equilibrium shape of particles joined by
springs, held by anchors and loaded by forces: hanging chains, cable
nets, tensioned membranes. It never imports FreeCAD or Blender; host
adapters live in the projects that use it.

Status: early. The data model, the solver and the `LengthGoal`,
`AnchorGoal`, `LoadGoal` and `GravityGoal` goals exist and are tested
against analytical results. See `CLAUDE.md` for the plan.

## Install

```sh
pip install -e .            # needs numpy only
pip install -e .[test]      # adds pytest and scipy for the tests
python -m pytest -s
```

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
  - `LoadGoal(indices, forces)` and `GravityGoal(g)` for external loads.
- `relax(system, tol=1e-8, max_iter=100000, ...)` runs dynamic relaxation
  with kinetic damping and returns a `Result` (positions, converged,
  iterations, residual, resets). It stops when the largest residual force
  on any free particle is below `tol`, so the answer is a force
  equilibrium of the goals, not an artefact of the iteration count. The
  input system's positions are left alone unless `inplace=True`.

## What it is not

Dynamic relaxation gives a physically plausible equilibrium shape for the
goals you specify, not certified structural analysis. Uniform force
density springs give a hypar on a hypar boundary, which is close to but
not the same as a true minimal surface.

## References

- M. R. Barnes, "Form finding and analysis of tension structures by
  dynamic relaxation", International Journal of Space Structures 14(2),
  1999 (kinetic damping, fictitious masses).
- H.-J. Schek, "The force density method for form finding and
  computation of general networks", 1974.
- COMPAS (`compas_dr`, `compas_fd`, MIT licensed) has viscous-damping DR
  and force density solvers; they were read as references. FormRelax
  does not depend on them.
