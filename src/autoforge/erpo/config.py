"""
ERPO Configuration

Configuration dataclass for ERPO algorithm hyperparameters.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List


@dataclass
class ERPOConfig:
    """
    Configuration for ERPO algorithm.

    Reference: AutoForge Section 3.4 and Appendix
    """
    # Model settings
    policy_model: str = "Qwen/Qwen2.5-7B-Instruct"
    user_model: str = "Qwen/Qwen2.5-7B-Instruct"
    reward_model: Optional[str] = None  # Use rule-based reward if None

    # Training hyperparameters
    learning_rate: float = 1e-6
    num_epochs: int = 3
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    max_grad_norm: float = 1.0

    # RL settings
    gamma: float = 1.0  # Discount factor (1.0 for episodic)
    kl_coef: float = 0.01  # KL divergence coefficient
    clip_range: float = 0.2  # PPO clipping range
    value_coef: float = 0.5  # Value loss coefficient
    entropy_coef: float = 0.01  # Entropy bonus coefficient

    # ERPO-specific settings
    group_size: int = 8  # Number of samples per task for GRPO
    environment_level_normalization: bool = True  # Use environment-level std
    meu_enabled: bool = True  # Enable Masked Erroneous User
    interleaved_thinking: bool = True  # Enable interleaved thinking

    # Rollout settings
    max_turns: int = 20  # Maximum turns per episode
    max_tool_calls: int = 10  # Maximum tool calls per turn
    temperature: float = 0.7  # Sampling temperature
    top_p: float = 0.95  # Nucleus sampling

    # User agent settings
    user_temperature: float = 0.8
    user_error_detection_threshold: float = 0.7  # For MEU

    # Reward settings
    success_reward: float = 1.0
    failure_reward: float = 0.0
    partial_reward_enabled: bool = False
    step_penalty: float = 0.0  # Penalty per step (0 = no penalty)

    # Logging and checkpointing
    log_interval: int = 10
    save_interval: int = 100
    eval_interval: int = 50
    output_dir: str = "./outputs"

    # Hardware settings
    mixed_precision: str = "bf16"  # "no", "fp16", "bf16"
    gradient_checkpointing: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "policy_model": self.policy_model,
            "user_model": self.user_model,
            "reward_model": self.reward_model,
            "learning_rate": self.learning_rate,
            "num_epochs": self.num_epochs,
            "batch_size": self.batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "max_grad_norm": self.max_grad_norm,
            "gamma": self.gamma,
            "kl_coef": self.kl_coef,
            "clip_range": self.clip_range,
            "value_coef": self.value_coef,
            "entropy_coef": self.entropy_coef,
            "group_size": self.group_size,
            "environment_level_normalization": self.environment_level_normalization,
            "meu_enabled": self.meu_enabled,
            "interleaved_thinking": self.interleaved_thinking,
            "max_turns": self.max_turns,
            "max_tool_calls": self.max_tool_calls,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "user_temperature": self.user_temperature,
            "user_error_detection_threshold": self.user_error_detection_threshold,
            "success_reward": self.success_reward,
            "failure_reward": self.failure_reward,
            "partial_reward_enabled": self.partial_reward_enabled,
            "step_penalty": self.step_penalty,
            "log_interval": self.log_interval,
            "save_interval": self.save_interval,
            "eval_interval": self.eval_interval,
            "output_dir": self.output_dir,
            "mixed_precision": self.mixed_precision,
            "gradient_checkpointing": self.gradient_checkpointing,
        }

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "ERPOConfig":
        """Create from dictionary"""
        return cls(**{k: v for k, v in config_dict.items() if k in cls.__dataclass_fields__})
