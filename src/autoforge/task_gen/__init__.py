"""
Task Generation Module

This module implements Section 3.3 of AutoForge:
- Environment Initialization
- Tool Sequence Execution
- Task Refinement

Final output: RL training sample Dₖ = (Qₖ, Sₖ, Sₖ*, F)
"""

from .task_generator import TaskGenerator, TrainingTask

__all__ = ["TaskGenerator", "TrainingTask"]
