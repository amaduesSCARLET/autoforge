"""
Environment-level Advantage Estimation

Implements environment-level advantage estimation for ERPO.

Key insight: Use standard deviation computed across all samples
from the same environment, not just the current group.

Reference: AutoForge Section 3.4.3
"we compute the standard deviation of rewards across all samples
within a given environment, rather than using the sample standard
deviation of the current group"
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

from .rollout import Trajectory


@dataclass
class AdvantageStats:
    """Statistics for advantage computation"""
    mean: float
    std: float
    count: int
    environment_id: str


class EnvironmentLevelAdvantage:
    """
    Computes advantages using environment-level normalization.

    Standard GRPO: A = (r - μ_group) / σ_group
    ERPO: A = (r - μ_group) / σ_env

    The environment-level std is more stable because:
    1. Uses more samples for estimation
    2. Less sensitive to outliers in small groups
    3. Better handles reward distribution shifts
    """

    def __init__(self, eps: float = 1e-8):
        """
        Args:
            eps: Small constant for numerical stability
        """
        self.eps = eps

        # Store rewards by environment for std computation
        self.env_rewards: Dict[str, List[float]] = defaultdict(list)
        self.env_stats: Dict[str, AdvantageStats] = {}

    def update_environment_stats(
        self,
        env_id: str,
        rewards: List[float],
    ) -> None:
        """
        Update statistics for an environment.

        Args:
            env_id: Environment identifier
            rewards: New rewards to add
        """
        self.env_rewards[env_id].extend(rewards)

        # Recompute stats
        all_rewards = self.env_rewards[env_id]
        self.env_stats[env_id] = AdvantageStats(
            mean=np.mean(all_rewards),
            std=np.std(all_rewards) + self.eps,
            count=len(all_rewards),
            environment_id=env_id,
        )

    def compute_advantages(
        self,
        rewards: List[float],
        env_id: str,
        use_group_mean: bool = True,
        use_env_std: bool = True,
    ) -> np.ndarray:
        """
        Compute advantages for a group of samples.

        Args:
            rewards: Rewards for current group
            env_id: Environment ID for looking up stats
            use_group_mean: Use group mean (True) or env mean (False)
            use_env_std: Use environment std (True) or group std (False)

        Returns:
            Array of advantages
        """
        rewards = np.array(rewards)

        # Compute mean
        if use_group_mean:
            mean = np.mean(rewards)
        else:
            if env_id in self.env_stats:
                mean = self.env_stats[env_id].mean
            else:
                mean = np.mean(rewards)

        # Compute std
        if use_env_std:
            if env_id in self.env_stats:
                std = self.env_stats[env_id].std
            else:
                std = np.std(rewards) + self.eps
        else:
            std = np.std(rewards) + self.eps

        # Compute advantages
        advantages = (rewards - mean) / std

        return advantages

    def compute_advantages_batch(
        self,
        trajectories: List[Trajectory],
        env_ids: List[str],
        group_size: int = 8,
    ) -> np.ndarray:
        """
        Compute advantages for a batch of trajectories.

        Groups trajectories by task and computes advantages within groups
        using environment-level standard deviation.

        Args:
            trajectories: List of trajectories
            env_ids: Environment ID for each trajectory
            group_size: Number of samples per group

        Returns:
            Array of advantages
        """
        # Group by task
        task_groups: Dict[str, List[Tuple[int, Trajectory, str]]] = defaultdict(list)

        for i, (traj, env_id) in enumerate(zip(trajectories, env_ids)):
            task_groups[traj.task_id].append((i, traj, env_id))

        # Compute advantages for each group
        advantages = np.zeros(len(trajectories))

        for task_id, group in task_groups.items():
            indices = [g[0] for g in group]
            rewards = [g[1].final_reward for g in group]
            env_id = group[0][2]  # Assume same env for task

            # Update environment stats
            self.update_environment_stats(env_id, rewards)

            # Compute advantages
            group_advantages = self.compute_advantages(
                rewards, env_id,
                use_group_mean=True,
                use_env_std=True,
            )

            for idx, adv in zip(indices, group_advantages):
                advantages[idx] = adv

        return advantages

    def get_environment_stats(self, env_id: str) -> Optional[AdvantageStats]:
        """Get current stats for an environment"""
        return self.env_stats.get(env_id)

    def reset_environment(self, env_id: str) -> None:
        """Reset stats for an environment"""
        if env_id in self.env_rewards:
            del self.env_rewards[env_id]
        if env_id in self.env_stats:
            del self.env_stats[env_id]

    def reset_all(self) -> None:
        """Reset all statistics"""
        self.env_rewards.clear()
        self.env_stats.clear()


def compute_grpo_advantages(
    rewards: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Standard GRPO advantage computation (for comparison).

    A = (r - μ) / σ

    Args:
        rewards: Array of rewards
        eps: Numerical stability constant

    Returns:
        Array of advantages
    """
    mean = np.mean(rewards)
    std = np.std(rewards) + eps
    return (rewards - mean) / std


def compute_erpo_advantages(
    group_rewards: np.ndarray,
    env_rewards: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    ERPO advantage computation.

    A = (r - μ_group) / σ_env

    Args:
        group_rewards: Rewards for current group
        env_rewards: All rewards from the environment
        eps: Numerical stability constant

    Returns:
        Array of advantages
    """
    group_mean = np.mean(group_rewards)
    env_std = np.std(env_rewards) + eps
    return (group_rewards - group_mean) / env_std
