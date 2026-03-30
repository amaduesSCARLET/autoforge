"""
ERPO Algorithm Implementation

Main training loop for ERPO (Environment-level RL with Proximal Optimization).

Combines:
1. User-Centric Rollout
2. Interleaved Thinking
3. Masked Erroneous User (MEU)
4. Environment-level Advantage Estimation
5. PPO-style policy optimization

Reference: AutoForge Section 3.4
"""

import os
import json
import logging
from typing import Dict, List, Any, Optional, Tuple, Iterator
from dataclasses import dataclass
from collections import defaultdict
import numpy as np

try:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from .config import ERPOConfig
from .rollout import UserCentricRollout, Trajectory
from .advantage import EnvironmentLevelAdvantage, compute_erpo_advantages
from .meu import MaskedErroneousUser
from ..task_gen.task_generator import TrainingTask


logger = logging.getLogger(__name__)


@dataclass
class ERPOBatch:
    """A batch of data for ERPO training"""
    trajectories: List[Trajectory]
    tasks: List[TrainingTask]
    advantages: np.ndarray
    meu_masks: np.ndarray
    env_ids: List[str]


class ERPO:
    """
    ERPO Training Algorithm.

    Main training loop:
    1. Sample tasks from environment
    2. Generate rollouts with User-Centric approach
    3. Compute rewards (outcome-based)
    4. Apply MEU filtering
    5. Compute environment-level advantages
    6. Update policy with PPO
    """

    def __init__(
        self,
        config: ERPOConfig,
        environment,
        policy_model=None,
        user_model=None,
        llm_client=None,
    ):
        """
        Args:
            config: ERPO configuration
            environment: Synthesized environment
            policy_model: Policy model (or name for loading)
            user_model: User simulation model (or name for loading)
            llm_client: LLM client for API calls
        """
        self.config = config
        self.environment = environment
        self.llm_client = llm_client

        # Initialize components
        self.rollout_engine = UserCentricRollout(
            policy_model=policy_model or config.policy_model,
            user_model=user_model or config.user_model,
            environment=environment,
            config=config,
            llm_client=llm_client,
        )

        self.meu = MaskedErroneousUser(
            llm_client=llm_client,
            threshold=config.user_error_detection_threshold,
        ) if config.meu_enabled else None

        self.advantage_estimator = EnvironmentLevelAdvantage()

        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_reward = float('-inf')

        # Metrics
        self.metrics_history: List[Dict[str, float]] = []

    def train(
        self,
        tasks: List[TrainingTask],
        num_epochs: Optional[int] = None,
        callback=None,
    ) -> Dict[str, Any]:
        """
        Main training loop.

        Args:
            tasks: Training tasks
            num_epochs: Number of epochs (overrides config)
            callback: Optional callback function(step, metrics)

        Returns:
            Training statistics
        """
        num_epochs = num_epochs or self.config.num_epochs

        logger.info(f"Starting ERPO training with {len(tasks)} tasks for {num_epochs} epochs")

        for epoch in range(num_epochs):
            self.epoch = epoch
            epoch_metrics = self._train_epoch(tasks, callback)

            logger.info(f"Epoch {epoch + 1}/{num_epochs}: {epoch_metrics}")

            # Save checkpoint
            if (epoch + 1) % self.config.save_interval == 0:
                self._save_checkpoint(epoch)

        return self._get_training_summary()

    def _train_epoch(
        self,
        tasks: List[TrainingTask],
        callback=None,
    ) -> Dict[str, float]:
        """Train for one epoch"""
        epoch_rewards = []
        epoch_successes = []
        epoch_meu_filtered = 0

        # Process tasks in batches
        for batch_idx in range(0, len(tasks), self.config.batch_size):
            batch_tasks = tasks[batch_idx:batch_idx + self.config.batch_size]

            # Generate rollouts
            batch = self._generate_batch(batch_tasks)

            # Update policy
            loss = self._update_policy(batch)

            # Collect metrics
            epoch_rewards.extend([t.final_reward for t in batch.trajectories])
            epoch_successes.extend([t.success for t in batch.trajectories])
            epoch_meu_filtered += np.sum(batch.meu_masks == 0)

            self.global_step += 1

            if callback:
                callback(self.global_step, {
                    "loss": loss,
                    "mean_reward": np.mean([t.final_reward for t in batch.trajectories]),
                })

            # Logging
            if self.global_step % self.config.log_interval == 0:
                logger.info(
                    f"Step {self.global_step}: "
                    f"reward={np.mean([t.final_reward for t in batch.trajectories]):.3f}, "
                    f"success_rate={np.mean([t.success for t in batch.trajectories]):.3f}"
                )

        metrics = {
            "mean_reward": np.mean(epoch_rewards),
            "success_rate": np.mean(epoch_successes),
            "meu_filtered": epoch_meu_filtered,
            "num_samples": len(epoch_rewards),
        }

        self.metrics_history.append(metrics)
        return metrics

    def _generate_batch(self, tasks: List[TrainingTask]) -> ERPOBatch:
        """Generate a batch of rollouts"""
        all_trajectories = []
        all_tasks = []
        env_ids = []

        # Generate multiple samples per task
        for task in tasks:
            for _ in range(self.config.group_size):
                traj = self.rollout_engine.rollout(task)
                all_trajectories.append(traj)
                all_tasks.append(task)
                env_ids.append(task.metadata.get("domain", "default"))

        # Compute MEU masks
        if self.meu and self.config.meu_enabled:
            meu_masks = np.array(self.meu.compute_meu_mask(
                all_trajectories,
                [t.description for t in all_tasks],
            ))
        else:
            meu_masks = np.ones(len(all_trajectories))

        # Update environment stats with rewards
        rewards = [t.final_reward for t in all_trajectories]
        for env_id in set(env_ids):
            env_rewards = [r for r, e in zip(rewards, env_ids) if e == env_id]
            self.advantage_estimator.update_environment_stats(env_id, env_rewards)

        # Compute advantages
        advantages = self.advantage_estimator.compute_advantages_batch(
            all_trajectories,
            env_ids,
            group_size=self.config.group_size,
        )

        # Apply MEU mask to advantages
        advantages = advantages * meu_masks

        return ERPOBatch(
            trajectories=all_trajectories,
            tasks=all_tasks,
            advantages=advantages,
            meu_masks=meu_masks,
            env_ids=env_ids,
        )

    def _update_policy(self, batch: ERPOBatch) -> float:
        """
        Update policy using PPO-style optimization.

        This is a placeholder for the actual training loop.
        In practice, you would:
        1. Tokenize trajectories
        2. Compute log probabilities
        3. Compute PPO loss with clipping
        4. Backpropagate and update
        """
        if not TORCH_AVAILABLE:
            # Mock training for testing
            return np.random.random() * 0.1

        # Placeholder: actual implementation would use the model
        # Here we just return a mock loss
        loss = 0.0

        for traj, task, adv, mask in zip(
            batch.trajectories,
            batch.tasks,
            batch.advantages,
            batch.meu_masks,
        ):
            if mask == 0:
                continue  # Skip MEU-filtered samples

            # In actual implementation:
            # 1. Get policy actions from trajectory
            # 2. Compute new log probs
            # 3. Compute ratio and clipped ratio
            # 4. Compute PPO loss
            # loss += ppo_loss(old_log_probs, new_log_probs, adv, self.config.clip_range)

            loss += abs(adv) * 0.01  # Mock loss

        return loss / max(1, len(batch.trajectories))

    def _compute_ppo_loss(
        self,
        old_log_probs: np.ndarray,
        new_log_probs: np.ndarray,
        advantages: np.ndarray,
        clip_range: float,
    ) -> float:
        """
        Compute PPO loss with clipping.

        L = -min(ratio * A, clip(ratio, 1-ε, 1+ε) * A)
        """
        if not TORCH_AVAILABLE:
            # NumPy fallback
            ratio = np.exp(new_log_probs - old_log_probs)
            clipped_ratio = np.clip(ratio, 1 - clip_range, 1 + clip_range)
            loss = -np.minimum(ratio * advantages, clipped_ratio * advantages)
            return np.mean(loss)

        # PyTorch implementation
        old_log_probs = torch.tensor(old_log_probs)
        new_log_probs = torch.tensor(new_log_probs)
        advantages = torch.tensor(advantages)

        ratio = torch.exp(new_log_probs - old_log_probs)
        clipped_ratio = torch.clamp(ratio, 1 - clip_range, 1 + clip_range)
        loss = -torch.min(ratio * advantages, clipped_ratio * advantages)

        return loss.mean().item()

    def evaluate(
        self,
        tasks: List[TrainingTask],
        num_samples: int = 1,
    ) -> Dict[str, float]:
        """
        Evaluate current policy on tasks.

        Args:
            tasks: Evaluation tasks
            num_samples: Samples per task

        Returns:
            Evaluation metrics
        """
        all_rewards = []
        all_successes = []
        all_turns = []
        all_tool_calls = []

        for task in tasks:
            for _ in range(num_samples):
                traj = self.rollout_engine.rollout(task)
                all_rewards.append(traj.final_reward)
                all_successes.append(traj.success)
                all_turns.append(traj.num_turns)
                all_tool_calls.append(traj.num_tool_calls)

        return {
            "mean_reward": np.mean(all_rewards),
            "success_rate": np.mean(all_successes),
            "mean_turns": np.mean(all_turns),
            "mean_tool_calls": np.mean(all_tool_calls),
            "std_reward": np.std(all_rewards),
        }

    def _save_checkpoint(self, epoch: int) -> str:
        """Save training checkpoint"""
        checkpoint_dir = os.path.join(self.config.output_dir, f"checkpoint-{epoch}")
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Save config
        with open(os.path.join(checkpoint_dir, "config.json"), 'w') as f:
            json.dump(self.config.to_dict(), f, indent=2)

        # Save metrics
        with open(os.path.join(checkpoint_dir, "metrics.json"), 'w') as f:
            json.dump(self.metrics_history, f, indent=2)

        # Save training state
        state = {
            "epoch": epoch,
            "global_step": self.global_step,
            "best_reward": self.best_reward,
        }
        with open(os.path.join(checkpoint_dir, "state.json"), 'w') as f:
            json.dump(state, f, indent=2)

        logger.info(f"Saved checkpoint to {checkpoint_dir}")
        return checkpoint_dir

    def _get_training_summary(self) -> Dict[str, Any]:
        """Get summary of training"""
        if not self.metrics_history:
            return {}

        rewards = [m["mean_reward"] for m in self.metrics_history]
        success_rates = [m["success_rate"] for m in self.metrics_history]

        return {
            "final_reward": rewards[-1],
            "final_success_rate": success_rates[-1],
            "best_reward": max(rewards),
            "best_success_rate": max(success_rates),
            "total_steps": self.global_step,
            "total_epochs": self.epoch + 1,
            "reward_improvement": rewards[-1] - rewards[0] if len(rewards) > 1 else 0,
        }

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str,
        environment,
        llm_client=None,
    ) -> "ERPO":
        """Load ERPO from checkpoint"""
        # Load config
        with open(os.path.join(checkpoint_dir, "config.json")) as f:
            config_dict = json.load(f)
        config = ERPOConfig.from_dict(config_dict)

        # Create instance
        erpo = cls(config, environment, llm_client=llm_client)

        # Load state
        with open(os.path.join(checkpoint_dir, "state.json")) as f:
            state = json.load(f)
        erpo.epoch = state["epoch"]
        erpo.global_step = state["global_step"]
        erpo.best_reward = state["best_reward"]

        # Load metrics
        with open(os.path.join(checkpoint_dir, "metrics.json")) as f:
            erpo.metrics_history = json.load(f)

        return erpo
