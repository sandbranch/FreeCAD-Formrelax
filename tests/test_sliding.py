"""Sliding anchors: particles confined to a line or a plane.

Ground truth here is either a hand calculation or, for a whole net, the
exact solution of the constrained force density problem (a linear least
squares system, since force density springs are linear and the
constraints are affine).
"""

import json

import numpy as np

import formrelax as fr


def test_line_balances_load_and_spring():
    # Particle on the line x = 1, z = 0 (direction y); a zero-length spring
    # k = 2 to the origin; load 3 along +y. Along the line: -k y + 3 = 0.
    system = fr.ParticleSystem([[0, 0, 0], [0.7, -0.5, 0.4]])
    system.add(
        fr.AnchorGoal([0]),
        fr.SlidingAnchorGoal([1], "line", (0, 1, 0), origins=(1, 0, 0)),
        fr.LengthGoal([[0, 1]], rest_lengths=0.0, stiffness=2.0),
        fr.LoadGoal([1], (0, 3.0, 0)),
    )
    result = fr.relax(system, tol=1e-12)
    assert result.converged
    assert np.allclose(result.positions[1], [1.0, 1.5, 0.0], atol=1e-12)


def test_plane_finds_foot_of_perpendicular():
    # Particle on the tilted plane through (0, 0, 1) with normal (1, 1, 1),
    # pulled by a zero-length spring towards q: it ends at q's projection.
    n = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    o = np.array([0.0, 0.0, 1.0])
    q = np.array([2.0, -1.0, 3.0])
    system = fr.ParticleSystem([q, [5.0, 5.0, 5.0]])
    system.add(
        fr.AnchorGoal([0]),
        fr.SlidingAnchorGoal([1], "plane", n, origins=o),
        fr.LengthGoal([[0, 1]], rest_lengths=0.0, stiffness=1.0),
    )
    result = fr.relax(system, tol=1e-12)
    foot = q - np.dot(q - o, n) * n
    assert result.converged
    assert np.allclose(result.positions[1], foot, atol=1e-12)


def test_soft_plane():
    # Zero-length spring (k = 1) up to (0, 0, 2); soft plane z = 0 with
    # strength s = 3 pulling down: z = k * 2 / (k + s) = 0.5.
    system = fr.ParticleSystem([[0, 0, 2], [0, 0, 0]])
    system.add(
        fr.AnchorGoal([0]),
        fr.SlidingAnchorGoal([1], "plane", (0, 0, 1), origins=(0, 0, 0), strength=3.0),
        fr.LengthGoal([[0, 1]], rest_lengths=0.0, stiffness=1.0),
    )
    result = fr.relax(system, tol=1e-12)
    assert np.allclose(result.positions[1], [0, 0, 0.5], atol=1e-12)


def _constrained_force_density(n_nodes, edges, fixed, fixed_pos, slide, origins, dirs):
    """Exact minimiser of 0.5 sum |x_i - x_j|^2 with fixed nodes and nodes on lines.

    Unknowns: 3 coordinates per unconstrained node, one parameter t per
    sliding node (x = o + t d). Returns all positions.
    """
    L = np.zeros((n_nodes, n_nodes))
    i, j = edges[:, 0], edges[:, 1]
    np.add.at(L, (i, j), -1.0)
    np.add.at(L, (j, i), -1.0)
    np.add.at(L, (i, i), 1.0)
    np.add.at(L, (j, j), 1.0)
    K = np.kron(L, np.eye(3))
    free = np.setdiff1d(np.arange(n_nodes), np.concatenate([fixed, slide]))
    nu = 3 * len(free) + len(slide)
    B = np.zeros((3 * n_nodes, nu))
    c = np.zeros(3 * n_nodes)
    for col, node in enumerate(free):
        B[3 * node:3 * node + 3, 3 * col:3 * col + 3] = np.eye(3)
    for k, node in enumerate(slide):
        B[3 * node:3 * node + 3, 3 * len(free) + k] = dirs[k]
        c[3 * node:3 * node + 3] = origins[k]
    for node, p in zip(fixed, fixed_pos):
        c[3 * node:3 * node + 3] = p
    u = np.linalg.solve(B.T @ K @ B, -B.T @ K @ c)
    return (B @ u + c).reshape(n_nodes, 3)


def test_net_with_edge_nodes_sliding_on_straight_edges():
    """Hypar net: corners fixed, edge nodes free to run along the straight
    edges between the corners (edge cables that let the net slide)."""
    n, c = 9, 0.5
    pts, edges = fr.grid(n, n, size=(2.0, 2.0), origin=(-1.0, -1.0, 0.0))
    ij = np.arange(n * n).reshape(n, n)
    corners = np.array([ij[0, 0], ij[0, -1], ij[-1, 0], ij[-1, -1]])
    corner_pos = pts[corners].copy()
    corner_pos[:, 2] = c * corner_pos[:, 0] * corner_pos[:, 1]

    def corner_of(node):
        return corner_pos[list(corners).index(node)]

    slide, origins, dirs = [], [], []
    for side in (ij[0], ij[-1], ij[:, 0], ij[:, -1]):
        a, b = corner_of(side[0]), corner_of(side[-1])
        d = (b - a) / np.linalg.norm(b - a)
        for node in side[1:-1]:
            slide.append(node)
            origins.append(a)
            dirs.append(d)
    slide, origins, dirs = np.array(slide), np.array(origins), np.array(dirs)

    start = pts + np.random.default_rng(3).normal(0.0, 0.05, pts.shape)
    system = fr.ParticleSystem(start)
    system.add(
        fr.LengthGoal(edges, rest_lengths=0.0, stiffness=1.0),
        fr.AnchorGoal(corners, corner_pos),
        fr.SlidingAnchorGoal(slide, "line", dirs, origins=origins),
    )
    result = fr.relax(system, tol=1e-12)
    assert result.converged
    x = result.positions
    exact = _constrained_force_density(n * n, edges, corners, corner_pos, slide, origins, dirs)
    err = np.abs(x - exact).max()
    # Distance of each sliding node from its line.
    rel = x[slide] - origins
    off = np.linalg.norm(rel - np.sum(rel * dirs, axis=1)[:, None] * dirs, axis=1).max()
    moved = np.abs(x[slide] - pts[slide]).max()
    print(f"\nsliding edges {n}x{n}: max error vs exact {err:.2e}, max off-line {off:.2e}, "
          f"edge nodes moved up to {moved:.3f}, {result.iterations} iterations")
    assert err < 1e-10
    assert off < 1e-12
    assert moved > 0.01  # they really slid


def test_sliding_round_trip():
    system = fr.ParticleSystem([[0, 0, 0], [1, 0, 0]])
    system.add(fr.SlidingAnchorGoal([1], "plane", (0, 0, 2), strength=4.0))
    restored = fr.ParticleSystem.from_dict(json.loads(json.dumps(system.to_dict())))
    g = restored.goals[0]
    assert g.kind == "plane" and np.allclose(g.vectors, [[0, 0, 1]]) and np.allclose(g.strength, 4.0)
