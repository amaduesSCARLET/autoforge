"""
User-Centric Rollout

Implements the rollout process with:
- User-centric interaction (user initiates, policy responds)
- Interleaved thinking (preserve reasoning across turns)
- Tool calling and environment interaction

Reference: AutoForge Section 3.4.1
"""

import json
import copy
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum


class MessageRole(str, Enum):
    """Message roles in the conversation"""
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass
class Message:
    """A single message in the conversation"""
    role: MessageRole
    content: str
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None
    thinking: Optional[str] = None  # For interleaved thinking
    name: Optional[str] = None  # Tool name for tool messages

    def to_dict(self) -> Dict[str, Any]:
        """Convert to OpenAI-compatible format"""
        msg = {"role": self.role.value, "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            msg["tool_call_id"] = self.tool_call_id
        if self.name:
            msg["name"] = self.name
        return msg


@dataclass
class Trajectory:
    """
    A complete trajectory from a single rollout.

    Contains all messages, actions, rewards, and metadata.
    """
    task_id: str
    messages: List[Message] = field(default_factory=list)
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    final_reward: float = 0.0
    success: bool = False
    thinking_history: List[str] = field(default_factory=list)  # Interleaved thinking
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_turns(self) -> int:
        """Number of conversation turns"""
        return sum(1 for m in self.messages if m.role == MessageRole.ASSISTANT)

    @property
    def num_tool_calls(self) -> int:
        """Total number of tool calls"""
        return len(self.tool_calls)

    def get_policy_actions(self) -> List[Message]:
        """Get all policy (assistant) messages"""
        return [m for m in self.messages if m.role == MessageRole.ASSISTANT]

    def get_full_conversation(self) -> List[Dict[str, Any]]:
        """Get full conversation in OpenAI format"""
        return [m.to_dict() for m in self.messages]


class UserCentricRollout:
    """
    Performs user-centric rollouts for ERPO training.

    Key features:
    1. User agent initiates the conversation
    2. Policy agent responds with tool calls or messages
    3. Environment executes tool calls
    4. Interleaved thinking is preserved across turns
    """

    SYSTEM_PROMPT_POLICY = """You are a helpful AI assistant that helps users complete tasks.
You have access to the following tools:
{tools}

When you need to take an action, use the appropriate tool.
Think step by step and explain your reasoning.
"""

    SYSTEM_PROMPT_USER = """You are simulating a user who wants to complete a task.

Task: {task_description}

Instructions:
- Respond naturally as if you were the user
- Provide information when asked by the assistant
- Confirm or clarify when needed
- Say "###STOP###" when your task is completed satisfactorily
- Say "###TRANSFER###" if you want to speak to a human

User Profile: {user_profile}
"""

    def __init__(
        self,
        policy_model,
        user_model,
        environment,
        config,
        llm_client=None,
    ):
        """
        Args:
            policy_model: Policy model for generating actions
            user_model: User model for simulating user responses
            environment: The environment for tool execution
            config: ERPOConfig
            llm_client: LLM client for API calls
        """
        self.policy_model = policy_model
        self.user_model = user_model
        self.environment = environment
        self.config = config
        self.llm_client = llm_client

    def rollout(
        self,
        task,
        initial_state: Optional[Dict[str, Any]] = None,
    ) -> Trajectory:
        """
        Perform a complete rollout for a task.

        Args:
            task: TrainingTask to complete
            initial_state: Optional initial state override

        Returns:
            Trajectory: Complete trajectory with rewards
        """
        # Initialize
        self.environment.reset(initial_state or task.initial_state)
        trajectory = Trajectory(task_id=task.id)

        # Build system prompts
        policy_system = self._build_policy_system_prompt()
        user_system = self._build_user_system_prompt(task)

        # Initialize conversation
        trajectory.messages.append(Message(
            role=MessageRole.SYSTEM,
            content=policy_system,
        ))

        # User initiates with task request
        user_message = self._generate_user_message(
            task.description,
            [],
            user_system,
            is_initial=True,
        )
        trajectory.messages.append(Message(
            role=MessageRole.USER,
            content=user_message,
        ))

        # Main interaction loop
        done = False
        turn = 0

        while not done and turn < self.config.max_turns:
            turn += 1

            # Policy generates response
            policy_response = self._generate_policy_response(
                trajectory,
                trajectory.thinking_history if self.config.interleaved_thinking else None,
            )

            # Extract thinking if present
            thinking, content, tool_calls = self._parse_policy_response(policy_response)

            if thinking and self.config.interleaved_thinking:
                trajectory.thinking_history.append(thinking)

            # Add assistant message
            assistant_msg = Message(
                role=MessageRole.ASSISTANT,
                content=content,
                tool_calls=tool_calls,
                thinking=thinking,
            )
            trajectory.messages.append(assistant_msg)

            # Handle tool calls
            if tool_calls:
                for tc in tool_calls:
                    tool_result = self._execute_tool_call(tc)
                    trajectory.tool_calls.append({
                        "call": tc,
                        "result": tool_result,
                    })

                    # Add tool response message
                    trajectory.messages.append(Message(
                        role=MessageRole.TOOL,
                        content=json.dumps(tool_result),
                        tool_call_id=tc.get("id"),
                        name=tc.get("function", {}).get("name"),
                    ))

                # Check if more tool calls needed
                if len(trajectory.tool_calls) >= self.config.max_tool_calls:
                    done = True
                    continue

            # Generate user response
            user_response = self._generate_user_message(
                task.description,
                trajectory.messages,
                user_system,
            )

            # Check for termination signals
            if "###STOP###" in user_response:
                done = True
                trajectory.success = True
            elif "###TRANSFER###" in user_response:
                done = True
                trajectory.success = False
            else:
                trajectory.messages.append(Message(
                    role=MessageRole.USER,
                    content=user_response,
                ))

        # Compute final reward
        trajectory.final_reward = self._compute_reward(
            trajectory,
            task.expected_state,
        )

        return trajectory

    def _build_policy_system_prompt(self) -> str:
        """Build system prompt for policy agent"""
        tools_desc = []
        for name, tool in self.environment.tools.items():
            tools_desc.append(f"- {name}: {tool.description}")

        return self.SYSTEM_PROMPT_POLICY.format(
            tools="\n".join(tools_desc)
        )

    def _build_user_system_prompt(self, task) -> str:
        """Build system prompt for user agent"""
        return self.SYSTEM_PROMPT_USER.format(
            task_description=task.description,
            user_profile=json.dumps(task.metadata.get("user_profile", {})),
        )

    def _generate_policy_response(
        self,
        trajectory: Trajectory,
        thinking_history: Optional[List[str]] = None,
    ) -> str:
        """Generate policy agent response"""
        messages = [m.to_dict() for m in trajectory.messages]

        # Add thinking history context if enabled
        if thinking_history and self.config.interleaved_thinking:
            thinking_context = "\n\n[Previous reasoning]\n" + "\n---\n".join(thinking_history[-3:])
            if messages and messages[-1]["role"] == "user":
                messages[-1]["content"] += thinking_context

        # Get tool schemas
        tools = self.environment.get_tool_schemas()

        if self.llm_client:
            response = self.llm_client.chat.completions.create(
                model=self.policy_model,
                messages=messages,
                tools=tools,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
            )
            return response.choices[0].message
        else:
            # Mock response for testing
            return {"content": "I'll help you with that.", "tool_calls": None}

    def _parse_policy_response(
        self, response
    ) -> Tuple[Optional[str], str, Optional[List[Dict]]]:
        """
        Parse policy response to extract thinking, content, and tool calls.

        Supports interleaved thinking format:
        <thinking>...</thinking>
        Content here
        """
        import re

        if isinstance(response, dict):
            content = response.get("content", "")
            tool_calls = response.get("tool_calls")
        else:
            content = response.content or ""
            tool_calls = response.tool_calls

        # Extract thinking block
        thinking = None
        thinking_match = re.search(r'<thinking>(.*?)</thinking>', content, re.DOTALL)
        if thinking_match:
            thinking = thinking_match.group(1).strip()
            content = re.sub(r'<thinking>.*?</thinking>', '', content, flags=re.DOTALL).strip()

        # Convert tool calls to dict format
        if tool_calls and not isinstance(tool_calls[0], dict):
            tool_calls = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                }
                for tc in tool_calls
            ]

        return thinking, content, tool_calls

    def _execute_tool_call(self, tool_call: Dict[str, Any]) -> Any:
        """Execute a tool call in the environment"""
        func_info = tool_call.get("function", {})
        tool_name = func_info.get("name")
        arguments = func_info.get("arguments", "{}")

        if isinstance(arguments, str):
            arguments = json.loads(arguments)

        try:
            result = self.environment.use_tool(tool_name, **arguments)
            return {"success": True, "result": result}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _generate_user_message(
        self,
        task_description: str,
        messages: List[Message],
        system_prompt: str,
        is_initial: bool = False,
    ) -> str:
        """Generate user agent message"""
        if is_initial:
            # Initial request from user
            return task_description

        # Build conversation from user's perspective (role reversal)
        user_messages = [{"role": "system", "content": system_prompt}]

        for msg in messages:
            if msg.role == MessageRole.SYSTEM:
                continue
            elif msg.role == MessageRole.USER:
                # User messages become assistant (from user sim's perspective)
                user_messages.append({"role": "assistant", "content": msg.content})
            elif msg.role == MessageRole.ASSISTANT:
                # Assistant messages become user (from user sim's perspective)
                user_messages.append({"role": "user", "content": msg.content})
            elif msg.role == MessageRole.TOOL:
                # Tool results shown as context
                user_messages.append({
                    "role": "user",
                    "content": f"[Tool {msg.name} result: {msg.content}]"
                })

        if self.llm_client:
            response = self.llm_client.chat.completions.create(
                model=self.user_model,
                messages=user_messages,
                temperature=self.config.user_temperature,
            )
            return response.choices[0].message.content
        else:
            return "Thank you, that's helpful."

    def _compute_reward(
        self,
        trajectory: Trajectory,
        expected_state: Dict[str, Any],
    ) -> float:
        """
        Compute reward for trajectory.

        Reference: AutoForge "outcome-based binary reward"
        """
        # Check if final state matches expected state
        current_state = self.environment.get_state_snapshot()

        if self.environment.compare_states(expected_state):
            reward = self.config.success_reward
        else:
            reward = self.config.failure_reward

        # Apply step penalty if configured
        if self.config.step_penalty > 0:
            reward -= self.config.step_penalty * trajectory.num_turns

        return reward

    def batch_rollout(
        self,
        tasks: List,
        num_samples_per_task: int = 1,
    ) -> List[Trajectory]:
        """
        Perform rollouts for multiple tasks.

        Args:
            tasks: List of tasks
            num_samples_per_task: Number of rollouts per task

        Returns:
            List of trajectories
        """
        trajectories = []

        for task in tasks:
            for _ in range(num_samples_per_task):
                traj = self.rollout(task)
                trajectories.append(traj)

        return trajectories
