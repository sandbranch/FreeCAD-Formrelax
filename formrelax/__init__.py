"""FormRelax: CAD-independent form finding by dynamic relaxation.

Pure Python + NumPy. Never imports FreeCAD or bpy; host adapters live in
the consuming project.
"""

from .core import ParticleSystem, grid
from . import mesh
from .goals import AnchorGoal, Goal, GravityGoal, LengthGoal, LoadGoal, PressureGoal, SlidingAnchorGoal
from .solver import Result, relax

__version__ = "0.2.0"

__all__ = [
    "ParticleSystem",
    "grid",
    "Goal",
    "AnchorGoal",
    "SlidingAnchorGoal",
    "LengthGoal",
    "LoadGoal",
    "GravityGoal",
    "PressureGoal",
    "mesh",
    "Result",
    "relax",
]
