"""FormRelax: CAD-independent form finding by dynamic relaxation.

Pure Python + NumPy. Never imports FreeCAD or bpy; host adapters live in
the consuming project.
"""

from .core import ParticleSystem, grid
from . import mesh, model
from .goals import (AnchorGoal, CableGoal, CSTMembraneGoal, edge_cables, Goal, GravityGoal, LengthGoal, LoadGoal, MembraneGoal,
                    PressureGoal, SlidingAnchorGoal, VolumeGoal)
from .solver import Result, relax

__version__ = "0.5.0"

__all__ = [
    "ParticleSystem",
    "grid",
    "Goal",
    "AnchorGoal",
    "SlidingAnchorGoal",
    "LengthGoal",
    "CableGoal",
    "edge_cables",
    "LoadGoal",
    "GravityGoal",
    "PressureGoal",
    "MembraneGoal",
    "CSTMembraneGoal",
    "VolumeGoal",
    "mesh",
    "model",
    "Result",
    "relax",
]
