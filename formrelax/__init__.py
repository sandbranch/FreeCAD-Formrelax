"""FormRelax: CAD-independent form finding by dynamic relaxation.

Pure Python + NumPy. Never imports FreeCAD or bpy; host adapters live in
the consuming project.
"""

from .core import ParticleSystem, grid
from .goals import AnchorGoal, Goal, GravityGoal, LengthGoal, LoadGoal
from .solver import Result, relax

__version__ = "0.1.0"

__all__ = [
    "ParticleSystem",
    "grid",
    "Goal",
    "AnchorGoal",
    "LengthGoal",
    "LoadGoal",
    "GravityGoal",
    "Result",
    "relax",
]
