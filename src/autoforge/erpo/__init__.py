"""
ERPO (Environment-level RL with Proximal Optimization) Module

This module implements the ERPO algorithm from AutoForge:
- User-Centric Rollout
- Interleaved Thinking
- Masked Erroneous User (MEU)
- Environment-level Advantage Estimation
"""

from .config import ERPOConfig
from .erpo import ERPO
from .rollout import UserCentricRollout, Trajectory
from .advantage import EnvironmentLevelAdvantage
from .meu import MaskedErroneousUser

__all__ = [
    "ERPOConfig",
    "ERPO",
    "UserCentricRollout",
    "Trajectory",
    "EnvironmentLevelAdvantage",
    "MaskedErroneousUser",
]
