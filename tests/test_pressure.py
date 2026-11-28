"""Build-order step 3: PressureGoal (inflatables).

Ground truths:

* Regular icosahedron of identical springs under pressure. By symmetry it
  stays a regular icosahedron, so the discrete equilibrium is exact:
  with edge a, V = 5/12 (3 + sqrt 5) a^3 and dE/da = 0 for
  E = 30 * k/2 (a - L0)^2 - p V gives 30 k (a - L0) = p * 5/4 (3 + sqrt 5) a^2.
* Any closed spring mesh in pressure equilibrium satisfies the discrete
  Laplace law (virtual work for a uniform dilation x -> s x):
  sum_e t_e l_e = 3 p V. For a sphere with uniform membrane tension T it
  reduces to p = 2T/R. On a geodesic sphere whose springs all carry the
  same force density q = t/l, the equivalent membrane tension is
  T = sqrt(3) q (triangular lattice), so springs of stiffness k and rest
  lengths r * (initial lengths) on the unit sphere predict
  p = 2 sqrt(3) k (1 - r/R) / R.
* Square membrane, fixed edge, force density q (membrane tension T = q),
  small pressure: deflection solves T lap(w) = -p, whose centre value is
  the classical series
  16 p a^2/(pi^4 T) sum_{m,n odd} sin(m pi/2) sin(n pi/2) / (m n (m^2 + n^2))
  = 0.0737 p a^2 / T.
* Symmetry: half a mirror-symmetric balloon, with the cut nodes on a
  sliding plane and the springs lying in that plane at half stiffness,
  must reproduce the full balloon.
"""

import json

import numpy as np

import formrelax as fr


def icosahedron():
    t = (1.0 + 5.0**0.5) / 2.0
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                  [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    v /= np.linalg.norm(v, axis=1)[:, None]
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
                  [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
                  [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    return v, f


def icosphere(levels):
    v, f = icosahedron()
    for _ in range(levels):
        verts = list(v)
        cache = {}

        def mid(i, j):
            key = (min(i, j), max(i, j))
            if key not in cache:
                m = (verts[i] + verts[j]) / 2.0
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]

        nf = []
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        v, f = np.array(verts), np.array(nf)
    return v, f


def test_icosahedron_volume_and_winding():
    v, f = icosahedron()
    a = np.linalg.norm(v[f[0, 1]] - v[f[0, 0]])
    assert np.isclose(fr.PressureGoal(f).volume(v), 5.0 / 12.0 * (3.0 + 5.0**0.5) * a**3, rtol=1e-14)


def test_pressure_force_is_gradient_of_pV():
    v, f = icosphere(1)
    x = v * (1.0 + 0.1 * np.random.default_rng(0).random((len(v), 1)))
    goal = fr.PressureGoal(f, 0.7)
    force = np.zeros_like(x)
    goal.accumulate(x, force, np.zeros(len(x)))
    h, num = 1e-6, np.zeros_like(x)
    for i in range(len(x)):
        for c in range(3):
            xp, xm = x.copy(), x.copy()
            xp[i, c] += h
            xm[i, c] -= h
            num[i, c] = -(goal.energy(xp) - goal.energy(xm)) / (2 * h)
    assert np.abs(force - num).max() < 1e-8
    assert np.abs(force.sum(axis=0)).max() < 1e-12  # closed mesh: no net force


def test_pressure_stiffness_bound_covers_jacobian():
    """The solver's stability argument needs, per particle, the row sum of
    Jacobian block norms to be at most 2x the stiffness the goal reports."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(5, 3))
    f = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [1, 4, 2]])
    goal = fr.PressureGoal(f, [1.3, -0.4, 2.0, 0.8])
    s = np.zeros(5)
    goal.accumulate(x, np.zeros_like(x), s)
    h = 1e-6
    J = np.zeros((5, 3, 5, 3))
    for j in range(5):
        for c in range(3):
            fp, fm = np.zeros_like(x), np.zeros_like(x)
            xp, xm = x.copy(), x.copy()
            xp[j, c] += h
            xm[j, c] -= h
            goal.accumulate(xp, fp, np.zeros(5))
            goal.accumulate(xm, fm, np.zeros(5))
            J[:, :, j, c] = (fp - fm) / (2 * h)
    rows = np.array([sum(np.linalg.norm(J[i, :, j, :], 2) for j in range(5)) for i in range(5)])
    assert np.all(rows <= 2.0 * s + 1e-9)


def _icosahedron_exact_edge(p, k, L0):
    c = p * 1.25 * (3.0 + 5.0**0.5)
    return (30 * k - np.sqrt((30 * k) ** 2 - 4 * c * 30 * k * L0)) / (2 * c)


def test_inflated_icosahedron_matches_closed_form():
    v, f = icosahedron()
    e = fr.mesh.edges_from_faces(f)
    L0, k = np.linalg.norm(v[e[0, 1]] - v[e[0, 0]]), 1.0
    # Limit pressure (no equilibrium beyond): 30 k = 4 c L0, about 1.088 here.
    for p in (0.1, 0.5, 1.05):
        system = fr.ParticleSystem(v)
        system.add(fr.LengthGoal(e, L0, k), fr.PressureGoal(f, p))
        result = fr.relax(system, tol=1e-12)
        assert result.converged
        x = result.positions
        a = np.linalg.norm(x[e[:, 1]] - x[e[:, 0]], axis=1)
        exact = _icosahedron_exact_edge(p, k, L0)
        print(f"\nicosahedron p={p}: edge {a.mean():.12f} vs exact {exact:.12f}, "
              f"max error {np.abs(a - exact).max():.1e}, {result.iterations} iterations")
        assert np.abs(a - exact).max() < 1e-10


def test_icosahedron_beyond_limit_pressure_does_not_converge():
    v, f = icosahedron()
    e = fr.mesh.edges_from_faces(f)
    L0 = np.linalg.norm(v[e[0, 1]] - v[e[0, 0]])
    system = fr.ParticleSystem(v)
    system.add(fr.LengthGoal(e, L0, 1.0), fr.PressureGoal(f, 1.2))
    result = fr.relax(system, tol=1e-10, max_iter=300)
    assert not result.converged
    assert np.linalg.norm(result.positions, axis=1).min() > 1.5  # balloon runs away


def test_geodesic_sphere_laplace_law():
    v, f = icosphere(3)  # 642 vertices
    e = fr.mesh.edges_from_faces(f)
    L = np.linalg.norm(v[e[:, 1]] - v[e[:, 0]], axis=1)
    p, k, r = 0.5, 1.0, 0.8
    system = fr.ParticleSystem(v)
    system.add(fr.LengthGoal(e, r * L, k), fr.PressureGoal(f, p))
    result = fr.relax(system, tol=1e-10)
    assert result.converged
    x = result.positions
    l = np.linalg.norm(x[e[:, 1]] - x[e[:, 0]], axis=1)
    t = k * (l - r * L)
    V = fr.PressureGoal(f).volume(x)
    virial = abs((t * l).sum() - 3 * p * V) / (t * l).sum()
    # Continuum prediction: p R^2 = 2 sqrt(3) k (R - r).
    b = 2.0 * 3.0**0.5 * k / p
    R = (b - np.sqrt(b * b - 4.0 * b * r)) / 2.0
    radius = np.linalg.norm(x, axis=1)
    mean_err = abs(radius.mean() - R) / R
    max_err = np.abs(radius - R).max() / R
    print(f"\ngeodesic sphere, 642 vertices: sum(t l) vs 3pV rel {virial:.1e}; "
          f"radius {radius.mean():.5f} vs Laplace {R:.5f}: mean rel error {mean_err:.1e}, "
          f"max {max_err:.1e}; {result.iterations} iterations")
    assert virial < 1e-8
    assert mean_err < 2e-3
    assert max_err < 1.5e-2  # node-to-node scatter from the uneven geodesic triangles


def _square_series_centre(p, a, T, terms=200):
    m = np.arange(1, terms, 2)
    M, N = np.meshgrid(m, m)
    s = np.sum(np.sin(M * np.pi / 2) * np.sin(N * np.pi / 2) / (M * N * (M * M + N * N)))
    return 16.0 * p * a * a / (np.pi**4 * T) * s


def _square_membrane(n, p, q=1.0, a=1.0):
    pts, edges = fr.grid(n, n, size=(a, a))
    faces = fr.mesh.grid_faces(n, n)
    bnd = fr.mesh.boundary_vertices(faces)
    system = fr.ParticleSystem(pts)
    system.add(fr.LengthGoal(edges, 0.0, q), fr.PressureGoal(faces, p), fr.AnchorGoal(bnd))
    return system, pts, edges, bnd


def test_square_membrane_small_pressure_matches_poisson():
    p, q, a = 0.01, 1.0, 1.0
    wc = _square_series_centre(p, a, q)
    errs = []
    for n in (11, 21):
        system, pts, edges, bnd = _square_membrane(n, p, q, a)
        result = fr.relax(system, tol=1e-14)
        assert result.converged
        x = result.positions
        # Discrete linear theory: 5-point Laplacian, nodal area h^2.
        N, h = n * n, a / (n - 1)
        Lm = np.zeros((N, N))
        i, j = edges.T
        np.add.at(Lm, (i, j), -1.0)
        np.add.at(Lm, (j, i), -1.0)
        np.add.at(Lm, (i, i), 1.0)
        np.add.at(Lm, (j, j), 1.0)
        free = np.setdiff1d(np.arange(N), bnd)
        w = np.zeros(N)
        w[free] = np.linalg.solve(q * Lm[np.ix_(free, free)], np.full(len(free), p * h * h))
        lin_err = np.abs(x[:, 2] - w).max() / w.max()
        err = abs(x[N // 2, 2] - wc) / wc
        errs.append(err)
        print(f"\nsquare membrane {n}x{n}: centre {x[N // 2, 2]:.6e} vs series {wc:.6e}, "
              f"rel error {err:.1e}; vs discrete linear solve {lin_err:.1e}; {result.iterations} iterations")
        assert lin_err < 1e-5  # only the geometric nonlinearity, O(slope^2)
    assert errs[0] < 1e-2 and errs[1] < 2.5e-3
    assert 3.5 < errs[0] / errs[1] < 4.5  # O(h^2)


def test_pressure_round_trip():
    v, f = icosahedron()
    system = fr.ParticleSystem(v)
    system.add(fr.PressureGoal(f, np.arange(20.0)))
    restored = fr.ParticleSystem.from_dict(json.loads(json.dumps(system.to_dict())))
    assert np.array_equal(restored.goals[0].faces, f)
    assert np.array_equal(restored.goals[0].pressure, np.arange(20.0))


def uv_sphere(nlat, nlon, half=False):
    """Latitude/longitude sphere, faces wound outwards, mirror symmetric in y.

    Quads with longitude index below nlon/2 use one diagonal and the rest
    the other, so the mesh maps onto itself under y -> -y. ``half=True``
    returns only the y >= 0 half (longitudes 0..pi inclusive), an open
    mesh whose cut edge lies in the plane y = 0.
    """
    nl = nlon // 2 + 1 if half else nlon
    lons = np.linspace(0.0, np.pi, nl) if half else np.linspace(0.0, 2 * np.pi, nlon, endpoint=False)
    th = np.pi * np.arange(1, nlat) / nlat
    T, P = np.meshgrid(th, lons, indexing="ij")
    rings = np.column_stack([(np.sin(T) * np.cos(P)).ravel(), (np.sin(T) * np.sin(P)).ravel(), np.cos(T).ravel()])
    pts = np.vstack([[0.0, 0.0, 1.0], rings, [0.0, 0.0, -1.0]])
    south = len(pts) - 1

    def ring(i, j):
        return 1 + (i - 1) * nl + (j % nl)

    faces = []
    for j in range(nl - 1 if half else nl):
        faces.append([0, ring(1, j), ring(1, j + 1)])
        for i in range(1, nlat - 1):
            a, b, c, d = ring(i, j), ring(i + 1, j), ring(i + 1, j + 1), ring(i, j + 1)
            faces += [[a, b, c], [a, c, d]] if j < nlon // 2 else [[a, b, d], [b, c, d]]
        faces.append([south, ring(nlat - 1, j + 1), ring(nlat - 1, j)])
    return pts, np.array(faces)


def test_half_balloon_on_symmetry_plane_matches_full_balloon():
    p, k, r = 0.5, 1.0, 0.8
    v, f = uv_sphere(12, 24)
    e = fr.mesh.edges_from_faces(f)
    L = np.linalg.norm(v[e[:, 1]] - v[e[:, 0]], axis=1)
    full = fr.ParticleSystem(v)
    full.add(fr.LengthGoal(e, r * L, k), fr.PressureGoal(f, p))
    rf = fr.relax(full, tol=1e-11)
    xf = rf.positions

    vh, fh = uv_sphere(12, 24, half=True)
    eh = fr.mesh.edges_from_faces(fh)
    Lh = np.linalg.norm(vh[eh[:, 1]] - vh[eh[:, 0]], axis=1)
    cut = np.abs(vh[:, 1]) < 1e-12
    kh = np.where(cut[eh[:, 0]] & cut[eh[:, 1]], 0.5 * k, k)  # members in the mirror plane
    half = fr.ParticleSystem(vh)
    half.add(
        fr.LengthGoal(eh, r * Lh, kh),
        fr.PressureGoal(fh, p),
        fr.SlidingAnchorGoal(np.flatnonzero(cut), "plane", (0.0, 1.0, 0.0)),
    )
    result = fr.relax(half, tol=1e-11)
    assert result.converged
    xh = result.positions
    match = fr.mesh.nearest_vertices(v, vh)  # same start positions
    assert np.abs(v[match] - vh).max() < 1e-12
    if rf.newton_steps:
        # The full balloon floats free, so its placement is a gauge choice:
        # Newton steps end it turned by about 0.1 degree against dynamic
        # relaxation (same shape to 4e-11). Compare the shapes, placed alike.
        a, b = xf[match] - xf[match].mean(axis=0), xh - xh.mean(axis=0)
        U, _, Vt = np.linalg.svd(a.T @ b)
        Q = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        xf = (xf - xf[match].mean(axis=0)) @ Q + xh.mean(axis=0)
    err = np.abs(xf[match] - xh).max()
    print(f"\nhalf balloon vs full balloon: max difference {err:.1e}, "
          f"cut nodes off plane {np.abs(xh[cut, 1]).max():.1e}")
    assert err < 1e-9
    assert np.abs(xh[cut, 1]).max() < 1e-14
