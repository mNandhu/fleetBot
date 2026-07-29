"""fleetbot - a multi-bot warehouse simulator for comparing fleet control algorithms."""

from .algorithms import Algorithm, Param, catalogue, create, register
from .core import Action, Cell, Observation, World, WorldSpec, get_layout
from .runner import benchmark, run_episode, train

__version__ = "0.1.0"

__all__ = [
    "Action",
    "Algorithm",
    "Cell",
    "Observation",
    "Param",
    "World",
    "WorldSpec",
    "benchmark",
    "catalogue",
    "create",
    "get_layout",
    "register",
    "run_episode",
    "train",
]
