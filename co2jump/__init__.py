"""CO₂Jump — Self-Correcting Coupled Markov Jump Processes for concurrent image
understanding and generation (NeurIPS 2026)."""

from .sampler import CO2JumpConfig, CO2JumpOutput, JointLayout, co2jump_sample
from .tasks import TASKS, TaskSpec
from .pipeline import CO2JumpPipeline, CO2JumpResult
from .viz import draw_boxes, parse_scene_graph

__version__ = "1.0.0"

__all__ = [
    "CO2JumpConfig",
    "CO2JumpOutput",
    "CO2JumpPipeline",
    "CO2JumpResult",
    "JointLayout",
    "TASKS",
    "TaskSpec",
    "co2jump_sample",
    "draw_boxes",
    "parse_scene_graph",
]
