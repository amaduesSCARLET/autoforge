"""
Masked Erroneous User (MEU)

Implements the MEU mechanism to filter out trajectories
where failure was caused by user agent errors rather than
policy agent errors.

Reference: AutoForge Section 3.4.2
"to mitigate the negative impact of flawed user interactions
on policy learning, we propose Masked Erroneous User"
"""

import json
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass

from .rollout import Trajectory, MessageRole


@dataclass
class MEUResult:
    """Result from MEU analysis"""
    is_user_error: bool
    confidence: float
    error_type: Optional[str] = None
    error_turn: Optional[int] = None
    explanation: Optional[str] = None


class MaskedErroneousUser:
    """
    Analyzes trajectories to identify user agent errors.

    User errors include:
    1. Providing incorrect information
    2. Contradicting previous statements
    3. Making unreasonable requests
    4. Prematurely ending conversation
    5. Misunderstanding assistant's questions
    """

    MEU_ANALYSIS_PROMPT = """Analyze this conversation trajectory to determine if the task failure
was caused by the USER agent's errors rather than the ASSISTANT agent's performance.

Conversation:
{conversation}

Task Description: {task_description}
Task Outcome: {outcome}

User errors include:
- Providing incorrect or inconsistent information
- Contradicting previous statements
- Making unreasonable or impossible requests
- Prematurely ending the conversation
- Misunderstanding the assistant's questions
- Not providing requested information

Analyze the conversation and determine:
1. Was this failure primarily caused by user agent errors?
2. If yes, what type of error and at which turn?
3. Confidence level (0-1)

Output as JSON:
{{
    "is_user_error": true/false,
    "confidence": 0.0-1.0,
    "error_type": "type of error or null",
    "error_turn": turn_number or null,
    "explanation": "brief explanation"
}}
"""

    def __init__(
        self,
        llm_client=None,
        model_name: str = "qwen3-thinking",
        threshold: float = 0.7,
    ):
        """
        Args:
            llm_client: LLM client for analysis
            model_name: Model to use
            threshold: Confidence threshold for marking as user error
        """
        self.llm_client = llm_client
        self.model_name = model_name
        self.threshold = threshold

    def analyze_trajectory(
        self,
        trajectory: Trajectory,
        task_description: str,
    ) -> MEUResult:
        """
        Analyze a trajectory to determine if failure was due to user error.

        Args:
            trajectory: The trajectory to analyze
            task_description: The original task

        Returns:
            MEUResult: Analysis result
        """
        if trajectory.success:
            # No need to analyze successful trajectories
            return MEUResult(is_user_error=False, confidence=1.0)

        if self.llm_client:
            return self._llm_analyze(trajectory, task_description)
        else:
            return self._heuristic_analyze(trajectory, task_description)

    def _llm_analyze(
        self,
        trajectory: Trajectory,
        task_description: str,
    ) -> MEUResult:
        """Use LLM to analyze trajectory"""
        # Format conversation
        conv_lines = []
        for i, msg in enumerate(trajectory.messages):
            if msg.role == MessageRole.SYSTEM:
                continue
            role = msg.role.value.upper()
            conv_lines.append(f"Turn {i}: [{role}] {msg.content[:500]}")

        conversation = "\n".join(conv_lines)
        outcome = "SUCCESS" if trajectory.success else "FAILURE"

        prompt = self.MEU_ANALYSIS_PROMPT.format(
            conversation=conversation,
            task_description=task_description,
            outcome=outcome,
        )

        response = self.llm_client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )

        result_text = response.choices[0].message.content

        try:
            import re
            match = re.search(r'\{[\s\S]*\}', result_text)
            if match:
                result = json.loads(match.group(0))
                return MEUResult(
                    is_user_error=result.get("is_user_error", False),
                    confidence=result.get("confidence", 0.5),
                    error_type=result.get("error_type"),
                    error_turn=result.get("error_turn"),
                    explanation=result.get("explanation"),
                )
        except (json.JSONDecodeError, KeyError):
            pass

        return MEUResult(is_user_error=False, confidence=0.5)

    def _heuristic_analyze(
        self,
        trajectory: Trajectory,
        task_description: str,
    ) -> MEUResult:
        """Use heuristics to detect user errors"""
        user_messages = [m for m in trajectory.messages if m.role == MessageRole.USER]

        # Check for common user error patterns
        for i, msg in enumerate(user_messages):
            content = msg.content.lower()

            # Pattern 1: Very short responses that don't provide info
            if len(content) < 10 and "?" not in content:
                if any(word in content for word in ["ok", "yes", "no", "thanks"]):
                    continue  # These are valid
                return MEUResult(
                    is_user_error=True,
                    confidence=0.6,
                    error_type="insufficient_information",
                    error_turn=i,
                    explanation="User provided very brief response without information",
                )

            # Pattern 2: Contradictions
            if i > 0:
                prev_content = user_messages[i - 1].content.lower()
                if self._detect_contradiction(prev_content, content):
                    return MEUResult(
                        is_user_error=True,
                        confidence=0.7,
                        error_type="contradiction",
                        error_turn=i,
                        explanation="User contradicted previous statement",
                    )

            # Pattern 3: Premature stop
            if "###STOP###" in msg.content and i < len(user_messages) - 1:
                # Stop signal not at end
                return MEUResult(
                    is_user_error=True,
                    confidence=0.8,
                    error_type="premature_stop",
                    error_turn=i,
                    explanation="User sent stop signal prematurely",
                )

        return MEUResult(is_user_error=False, confidence=0.5)

    def _detect_contradiction(self, prev: str, current: str) -> bool:
        """Simple contradiction detection"""
        # Check for negation patterns
        negation_pairs = [
            ("yes", "no"),
            ("want", "don't want"),
            ("need", "don't need"),
            ("correct", "incorrect"),
        ]

        for pos, neg in negation_pairs:
            if (pos in prev and neg in current) or (neg in prev and pos in current):
                return True

        return False

    def compute_meu_mask(
        self,
        trajectories: List[Trajectory],
        task_descriptions: List[str],
    ) -> List[float]:
        """
        Compute MEU masks for a batch of trajectories.

        Returns mask values:
        - 1.0: Include in training (not user error or successful)
        - 0.0: Exclude from training (user error)

        Args:
            trajectories: List of trajectories
            task_descriptions: Corresponding task descriptions

        Returns:
            List of mask values (0.0 or 1.0)
        """
        masks = []

        for traj, task_desc in zip(trajectories, task_descriptions):
            if traj.success:
                masks.append(1.0)
            else:
                result = self.analyze_trajectory(traj, task_desc)
                if result.is_user_error and result.confidence >= self.threshold:
                    masks.append(0.0)
                else:
                    masks.append(1.0)

        return masks
