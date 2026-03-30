"""
AutoForge: Automated Environment Synthesis for Agentic Reinforcement Learning

This is an unofficial implementation based on the paper:
"AutoForge: Automated Environment Synthesis for Agentic Reinforcement Learning"
(arXiv:2512.22857)

Key Components:
1. Environment Synthesis - Auto-generate simulation environments from tool docs
2. Tool-Sequence Generation - Build task DAGs via tool dependency graphs
3. Task Generation - Create high-difficulty verifiable tasks
4. ERPO Algorithm - Environment-level RL with Proximal Optimization
"""

__version__ = "0.1.0"
__author__ = "AutoForge Reproduction"

from .synthesis import EnvironmentSynthesizer
from .tool_graph import ToolGraph, ToolSequenceGenerator
from .task_gen import TaskGenerator
from .erpo import ERPO, ERPOConfig

__all__ = [
    "EnvironmentSynthesizer",
    "ToolGraph",
    "ToolSequenceGenerator",
    "TaskGenerator",
    "ERPO",
    "ERPOConfig",
]
