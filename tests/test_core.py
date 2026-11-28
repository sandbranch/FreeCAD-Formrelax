"""Data model, serialisation and goal-level behaviour."""

import json

import numpy as np

import formrelax as fr


def test_single_spring_with_load_matches_hand_calc():
    # A vertical spring of rest length 1, stiffness 100, hanging a 5 N load.
    system = fr.ParticleSystem([[0, 0, 0], [0, 0, -1]])
    system.add(
        fr.LengthGoal([[0, 1]], rest_lengths=1.0, stiffness=100.0),
        fr.AnchorGoal([0]),
        fr.LoadGoal([1], (0, 0, -5.0)),
    )
    result = fr.relax(system, tol=1e-12)
    assert result.converged
    assert np.allclose(result.positions[1], [0, 0, -1.05], atol=1e-12)


def test_gravity_uses_masses():
    system = fr.ParticleSystem([[0, 0, 0], [0, 0, -1]], masses=[0.0, 2.0])
    system.add(fr.LengthGoal([[0, 1]], 1.0, 100.0), fr.AnchorGoal([0]), fr.GravityGoal((0, 0, -10.0)))
    result = fr.relax(system, tol=1e-12)
    assert np.allclose(result.positions[1], [0, 0, -1.2], atol=1e-12)


def test_soft_anchor_balances_spring():
    # Particle pulled by a soft anchor (k=1) towards x=0 and a spring (k=1, L0=0) towards fixed x=2.
    system = fr.ParticleSystem([[0, 0, 0], [2, 0, 0]])
    system.add(
        fr.AnchorGoal([0], [[0, 0, 0]], strength=1.0),
        fr.AnchorGoal([1]),
        fr.LengthGoal([[0, 1]], rest_lengths=0.0, stiffness=1.0),
    )
    result = fr.relax(system, tol=1e-12)
    assert np.allclose(result.positions[0], [1, 0, 0], atol=1e-12)


def test_tension_only_edge_goes_slack():
    # A cable longer than the gap carries nothing; the load is taken by the spring.
    system = fr.ParticleSystem([[0, 0, 0], [0, 0, -1], [0, 0, -2]])
    system.add(
        fr.AnchorGoal([0, 2]),
        fr.LengthGoal([[0, 1]], rest_lengths=1.0, stiffness=100.0),
        fr.LengthGoal([[1, 2]], rest_lengths=5.0, stiffness=100.0, tension_only=True),
        fr.LoadGoal([1], (0, 0, -1.0)),
    )
    result = fr.relax(system, tol=1e-12)
    assert np.allclose(result.positions[1], [0, 0, -1.01], atol=1e-12)


def test_round_trip_through_json():
    pts, edges = fr.grid(4, 3, triangles=True)
    system = fr.ParticleSystem(pts, masses=np.arange(12.0))
    system.fixed[3] = True
    system.add(
        fr.LengthGoal(edges, stiffness=2.0, tension_only=True),
        fr.AnchorGoal([0, 11], strength=5.0),
        fr.LoadGoal([4, 5], (0, 0, -1)),
        fr.GravityGoal(),
    )
    restored = fr.ParticleSystem.from_dict(json.loads(json.dumps(system.to_dict())))
    assert np.array_equal(restored.positions, system.positions)
    assert np.array_equal(restored.masses, system.masses)
    assert np.array_equal(restored.fixed, system.fixed)
    assert [type(g) for g in restored.goals] == [type(g) for g in system.goals]
    assert restored.goals[0].tension_only
    a = fr.relax(system.copy(), tol=1e-10).positions
    b = fr.relax(restored, tol=1e-10).positions
    assert np.allclose(a, b)


def test_relax_does_not_mutate_positions_unless_inplace():
    system = fr.ParticleSystem([[0, 0, 0], [0, 0, -1]])
    system.add(fr.LengthGoal([[0, 1]], 1.0, 100.0), fr.AnchorGoal([0]), fr.LoadGoal([1], (0, 0, -5.0)))
    before = system.positions.copy()
    fr.relax(system)
    assert np.array_equal(system.positions, before)
    fr.relax(system, inplace=True)
    assert system.positions[1, 2] < -1.04


def test_no_host_imports():
    import sys

    assert "FreeCAD" not in sys.modules
    assert "bpy" not in sys.modules
