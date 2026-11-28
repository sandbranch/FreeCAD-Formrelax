"""Build-order step 1: a hanging chain must relax to the analytical catenary.

Set-up: a chain of unstretched length ``S`` hangs between two anchors at
the same height, ``2a`` apart, under a uniform weight ``w`` per unit
length (lumped onto the nodes). The continuous solution is

    z(x) = c cosh(x / c) - c cosh(a / c),    with  S = 2 c sinh(a / c),

and the horizontal tension is ``H = w c`` everywhere. ``c`` is found
numerically from ``S`` and ``a`` (scipy is a test-only dependency).

Two effects separate the relaxed chain from that curve, both small and
both checked here: the discretisation (nodes joined by straight links,
error O(h^2)) and the springs' elasticity (axial stiffness ``EA`` is
finite; here ``EA = 1e4 * total weight`` so strains are about 1e-4).
"""

import numpy as np
import pytest
from scipy.optimize import brentq

import formrelax as fr

A = 1.0  # half span
S = 3.0  # chain length
W = 1.0  # weight per unit length
EA_RATIO = 1e4  # axial stiffness EA relative to total chain weight


def catenary_parameter(a, s):
    return brentq(lambda c: 2.0 * c * np.sinh(a / c) - s, 0.05 * a, 1e3 * a)


def hanging_chain(n_links, ea_ratio=EA_RATIO):
    L0 = S / n_links
    t = np.linspace(0.0, 1.0, n_links + 1)
    # Start in a rough sag (in the x-z plane) so springs start near their rest length.
    pts = np.column_stack([-A + 2.0 * A * t, np.zeros(n_links + 1), -0.5 * np.sin(np.pi * t)])
    edges = np.column_stack([np.arange(n_links), np.arange(1, n_links + 1)])
    ea = ea_ratio * W * S
    system = fr.ParticleSystem(pts)
    length = fr.LengthGoal(edges, rest_lengths=L0, stiffness=ea / L0)
    system.add(
        length,
        fr.AnchorGoal([0, n_links]),
        fr.LoadGoal(np.arange(1, n_links), (0.0, 0.0, -W * L0)),
    )
    result = fr.relax(system, tol=1e-8 * W * S, max_iter=200_000)
    return system, length, result


def max_deviation(positions, c):
    z_exact = c * np.cosh(positions[:, 0] / c) - c * np.cosh(A / c)
    return np.abs(positions[:, 2] - z_exact).max()


@pytest.fixture(scope="module")
def chain50():
    return hanging_chain(50)


def test_catenary_shape(chain50):
    _, _, result = chain50
    assert result.converged
    c = catenary_parameter(A, S)
    dev = max_deviation(result.positions, c)
    print(f"\n50 links: max |z - z_catenary| = {dev:.3e} ({dev / (2 * A):.3e} of span), "
          f"{result.iterations} iterations, {result.resets} resets")
    # Measured 3.2e-4 (1.6e-4 of span); sag is about 1.2, so this is tight.
    assert dev < 5e-4
    assert np.abs(result.positions[:, 1]).max() == 0.0  # stays in its plane


def test_catenary_horizontal_tension(chain50):
    system, length, result = chain50
    c = catenary_parameter(A, S)
    x = result.positions
    f = length.axial_forces(x)
    d = x[length.edges[:, 1]] - x[length.edges[:, 0]]
    horizontal = f * d[:, 0] / np.linalg.norm(d, axis=1)
    # Constant along the chain (statics) and equal to w c (catenary theory).
    assert np.ptp(horizontal) < 1e-6 * W * S
    rel = abs(horizontal.mean() - W * c) / (W * c)
    print(f"\nH = {horizontal.mean():.6f}, w c = {W * c:.6f}, relative error {rel:.2e}")
    assert rel < 1e-3


def test_catenary_converges_with_refinement():
    """Halving the link length should cut the error about 4x (O(h^2))."""
    c = catenary_parameter(A, S)
    e20 = max_deviation(hanging_chain(20)[2].positions, c)
    e40 = max_deviation(hanging_chain(40)[2].positions, c)
    print(f"\nerror 20 links {e20:.3e}, 40 links {e40:.3e}, ratio {e20 / e40:.2f}")
    assert e20 / e40 > 3.0
