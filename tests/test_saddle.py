"""Build-order step 2: a grid relaxes into a hypar saddle.

With zero-rest-length springs of equal stiffness (the force density
method with uniform force density q), equilibrium means every free node
sits at the average of its neighbours: the coordinates are discrete
harmonic functions. On a uniform quad grid the bilinear function
``x * y`` is discrete harmonic (its second differences along each grid
direction vanish), and so are ``x`` and ``y``. So a square grid whose
boundary lies on the hypar ``z = c x y`` (corners at alternating heights,
straight edges between them, which is what a hypar's ruled boundary is)
must relax to exactly ``z = c x y`` with the planar grid undistorted.

For geometries without a closed form (a triangulated grid; only the four
corners anchored) the equilibrium is still exactly known: it is the
solution of the linear force density equations, which we solve directly
with numpy and compare against.

Note: uniform force density gives a hypar, which is close to but not the
same as the true minimal surface spanning those edges.
"""

import numpy as np
import pytest

import formrelax as fr

C = 0.5


def boundary_indices(n):
    ij = np.arange(n * n).reshape(n, n)
    return np.unique(np.concatenate([ij[0], ij[-1], ij[:, 0], ij[:, -1]]))


def corner_indices(n):
    return np.array([0, n - 1, n * (n - 1), n * n - 1])


def force_density_solution(points, edges, fixed, q=1.0):
    """Direct solve of sum_j q (x_j - x_i) = 0 for free i, fixed nodes given."""
    n = len(points)
    L = np.zeros((n, n))
    i, j = edges[:, 0], edges[:, 1]
    np.add.at(L, (i, j), -q)
    np.add.at(L, (j, i), -q)
    np.add.at(L, (i, i), q)
    np.add.at(L, (j, j), q)
    free = np.setdiff1d(np.arange(n), fixed)
    x = points.copy()
    x[free] = np.linalg.solve(L[np.ix_(free, free)], -L[np.ix_(free, fixed)] @ points[fixed])
    return x


def hypar_grid(n, triangles=False, noise=0.05):
    pts, edges = fr.grid(n, n, size=(2.0, 2.0), origin=(-1.0, -1.0, 0.0), triangles=triangles)
    flat = pts.copy()
    pts[:, 2] = C * pts[:, 0] * pts[:, 1]  # targets for anchored nodes
    start = flat + np.random.default_rng(1).normal(0.0, noise, flat.shape)
    return flat, pts, start, edges


@pytest.mark.parametrize("n", [11, 21])
def test_quad_grid_relaxes_to_bilinear_hypar(n):
    flat, target, start, edges = hypar_grid(n)
    bnd = boundary_indices(n)
    system = fr.ParticleSystem(start)
    system.add(fr.LengthGoal(edges, rest_lengths=0.0, stiffness=1.0), fr.AnchorGoal(bnd, target[bnd]))
    result = fr.relax(system, tol=1e-12)
    assert result.converged
    p = result.positions
    z_err = np.abs(p[:, 2] - C * p[:, 0] * p[:, 1]).max()
    xy_err = np.abs(p[:, :2] - flat[:, :2]).max()
    print(f"\n{n}x{n} quads: max |z - c x y| = {z_err:.2e}, max xy drift = {xy_err:.2e}, "
          f"{result.iterations} iterations")
    assert z_err < 1e-10
    assert xy_err < 1e-10


def test_triangle_grid_matches_force_density_solve():
    n = 15
    flat, target, start, edges = hypar_grid(n, triangles=True)
    bnd = boundary_indices(n)
    system = fr.ParticleSystem(start)
    system.add(fr.LengthGoal(edges, rest_lengths=0.0, stiffness=1.0), fr.AnchorGoal(bnd, target[bnd]))
    result = fr.relax(system, tol=1e-12)
    assert result.converged
    exact = force_density_solution(target, edges, bnd)
    err = np.abs(result.positions - exact).max()
    print(f"\n{n}x{n} triangles vs direct solve: max error {err:.2e}")
    assert err < 1e-10
    # Still a saddle (heights of both signs), though not the bilinear one:
    # the same-direction diagonals bias it, so there is no closed form here.
    assert result.positions[:, 2].min() < 0.0 < result.positions[:, 2].max()


def test_corner_anchors_only_matches_force_density_solve():
    """Only the four corners held at alternating heights; edges pull in."""
    n = 11
    flat, target, start, edges = hypar_grid(n)
    corners = corner_indices(n)
    system = fr.ParticleSystem(start)
    system.add(fr.LengthGoal(edges, rest_lengths=0.0, stiffness=1.0), fr.AnchorGoal(corners, target[corners]))
    result = fr.relax(system, tol=1e-12)
    assert result.converged
    exact = force_density_solution(target, edges, corners)
    err = np.abs(result.positions - exact).max()
    print(f"\ncorner-anchored {n}x{n}: max error vs direct solve {err:.2e}, {result.iterations} iterations")
    assert err < 1e-10
