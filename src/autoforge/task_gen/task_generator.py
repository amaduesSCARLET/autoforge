"""
Task Generator

Generates RL training tasks from tool sequences.

Reference: AutoForge Section 3.3 - Task Generation

Pipeline:
1. Environment Initialization - Fill state with concrete values
2. Tool Sequence Execution - Execute sequence to get final state S*
3. Task Refinement - Generate natural language description Q

Output: Dₖ = (Qₖ, Sₖ, Sₖ*, F)
- Qₖ: Task description (natural language)
- Sₖ: Initial state
- Sₖ*: Expected final state
- F: Available tools
"""

import json
import copy
import uuid
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

from ..synthesis.environment_synthesizer import SynthesizedEnvironment
from ..tool_graph.sequence_generator import ToolSequence, ToolSequenceNode


@dataclass
class TrainingTask:
    """
    A training task for RL.

    Corresponds to AutoForge's Dₖ = (Qₖ, Sₖ, Sₖ*, F)
    """
    id: str
    description: str  # Qₖ - Natural language task description
    initial_state: Dict[str, Any]  # Sₖ - Initial environment state
    expected_state: Dict[str, Any]  # Sₖ* - Expected final state
    tools: List[str]  # F - Available tool names
    tool_sequence: Optional[ToolSequence] = None  # Ground truth sequence
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            "id": self.id,
            "description": self.description,
            "initial_state": self.initial_state,
            "expected_state": self.expected_state,
            "tools": self.tools,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainingTask":
        """Create from dictionary"""
        return cls(
            id=data["id"],
            description=data["description"],
            initial_state=data["initial_state"],
            expected_state=data["expected_state"],
            tools=data["tools"],
            metadata=data.get("metadata", {}),
        )

    def to_vitabench_format(self) -> Dict[str, Any]:
        """Convert to VitaBench task format for compatibility"""
        return {
            "id": self.id,
            "domain": self.metadata.get("domain", "general"),
            "environment": self.initial_state,
            "instructions": self.description,
            "user_scenario": {
                "user_profile": self.metadata.get("user_profile", {}),
            },
            "evaluation_criteria": {
                "expected_states": [{"state": self.expected_state}],
                "overall_rubrics": self.metadata.get("rubrics", []),
            },
            "message_history": [],
        }


class TaskGenerator:
    """
    Generates training tasks from tool sequences and environments.

    Implements the full AutoForge task generation pipeline:
    1. Initialize environment with concrete values
    2. Execute tool sequence to derive expected state
    3. Generate natural language task description
    """

    INIT_STATE_PROMPT = """You are generating realistic data for a simulated environment.

State Structure:
{state_structure}

Domain: {domain}

Generate realistic, diverse data that fills this state structure.
The data should be coherent (e.g., user addresses should be in reasonable locations,
product prices should be realistic for their category).

Output as JSON matching the state structure.
"""

    TASK_DESCRIPTION_PROMPT = """Generate a natural language task description for this scenario.

Initial State Summary:
{initial_state_summary}

Tool Sequence to Execute:
{tool_sequence}

Expected Outcome:
{expected_outcome}

The task description should:
1. Be from a user's perspective (what they want to accomplish)
2. NOT mention specific tools or technical details
3. Be natural and conversational
4. Include enough context for an AI assistant to understand the goal

Generate ONLY the task description, nothing else.
"""

    REFINEMENT_PROMPT = """Refine this task description to be more natural and detailed.

Original Description: {description}

Context:
- Domain: {domain}
- User Profile: {user_profile}
- Available Actions: {available_actions}

Make the description:
1. More conversational and natural
2. Include user's motivation or context
3. Have appropriate level of detail

Output ONLY the refined description.
"""

    def __init__(
        self,
        environment: SynthesizedEnvironment,
        llm_client=None,
        model_name: str = "qwen3-thinking",
    ):
        """
        Args:
            environment: The synthesized environment to use
            llm_client: LLM client for generation
            model_name: Model to use
        """
        self.environment = environment
        self.llm_client = llm_client
        self.model_name = model_name
        self._task_counter = 0

    def generate_task(
        self,
        tool_sequence: ToolSequence,
        user_profile: Optional[Dict[str, Any]] = None,
    ) -> TrainingTask:
        """
        Generate a training task from a tool sequence.

        Args:
            tool_sequence: The sequence of tools to execute
            user_profile: Optional user profile for context

        Returns:
            TrainingTask: Complete training task
        """
        # Step 1: Initialize environment state
        initial_state = self._initialize_state(user_profile)

        # Step 2: Execute tool sequence to get expected state
        expected_state, execution_trace = self._execute_sequence(
            tool_sequence, initial_state
        )

        # Step 3: Generate task description
        description = self._generate_description(
            initial_state, tool_sequence, expected_state, user_profile
        )

        # Step 4: Refine description (optional)
        if self.llm_client:
            description = self._refine_description(description, user_profile)

        # Create task
        self._task_counter += 1
        task_id = f"task_{self._task_counter}_{uuid.uuid4().hex[:8]}"

        return TrainingTask(
            id=task_id,
            description=description,
            initial_state=initial_state,
            expected_state=expected_state,
            tools=list(self.environment.tools.keys()),
            tool_sequence=tool_sequence,
            metadata={
                "domain": self.environment.name,
                "user_profile": user_profile or {},
                "execution_trace": execution_trace,
                "generated_at": datetime.now().isoformat(),
            },
        )

    def generate_batch(
        self,
        tool_sequences: List[ToolSequence],
        user_profiles: Optional[List[Dict[str, Any]]] = None,
    ) -> List[TrainingTask]:
        """Generate multiple tasks"""
        if user_profiles is None:
            user_profiles = [None] * len(tool_sequences)

        tasks = []
        for seq, profile in zip(tool_sequences, user_profiles):
            task = self.generate_task(seq, profile)
            tasks.append(task)

        return tasks

    def _initialize_state(
        self, user_profile: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Initialize environment state with concrete values.

        Reference: AutoForge "fill in specific values for each attribute"
        """
        if self.llm_client:
            return self._llm_initialize_state(user_profile)
        else:
            return self._template_initialize_state(user_profile)

    def _llm_initialize_state(
        self, user_profile: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Use LLM to generate realistic state data"""
        state_structure = self._get_state_structure_description()

        prompt = self.INIT_STATE_PROMPT.format(
            state_structure=state_structure,
            domain=self.environment.name,
        )

        if user_profile:
            prompt += f"\n\nUser Profile: {json.dumps(user_profile, indent=2)}"
            prompt += "\nEnsure the generated data is relevant to this user."

        response = self.llm_client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.8,  # Higher for diversity
        )

        result = response.choices[0].message.content

        try:
            state = json.loads(self._extract_json(result))
        except json.JSONDecodeError:
            state = self._template_initialize_state(user_profile)

        # Add standard fields
        state["time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if user_profile:
            state["user_id"] = user_profile.get("id", "U000001")

        return state

    def _template_initialize_state(
        self, user_profile: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Use templates to initialize state (no LLM)"""
        state = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "user_id": "U000001",
            "users": {
                "U000001": {
                    "id": "U000001",
                    "name": "Test User",
                    "phone": "13800138000",
                    "address": "123 Main Street",
                    "balance": 500.00,
                }
            },
            "stores": {
                "S001": {
                    "id": "S001",
                    "name": "Delicious Restaurant",
                    "category": "Chinese",
                    "rating": 4.5,
                    "delivery_fee": 5.0,
                    "min_order": 20.0,
                },
                "S002": {
                    "id": "S002",
                    "name": "Pizza Palace",
                    "category": "Italian",
                    "rating": 4.2,
                    "delivery_fee": 3.0,
                    "min_order": 15.0,
                },
            },
            "products": {
                "P001": {
                    "id": "P001",
                    "store_id": "S001",
                    "name": "Kung Pao Chicken",
                    "price": 25.0,
                    "category": "Main Course",
                },
                "P002": {
                    "id": "P002",
                    "store_id": "S001",
                    "name": "Fried Rice",
                    "price": 15.0,
                    "category": "Rice",
                },
                "P003": {
                    "id": "P003",
                    "store_id": "S002",
                    "name": "Margherita Pizza",
                    "price": 35.0,
                    "category": "Pizza",
                },
            },
            "orders": {},
            "weather": [
                {"location": "city_center", "condition": "sunny", "temperature": 25},
            ],
        }

        if user_profile:
            state["user_id"] = user_profile.get("id", "U000001")
            if "U000001" in state["users"]:
                state["users"]["U000001"].update(user_profile)

        return state

    def _execute_sequence(
        self,
        tool_sequence: ToolSequence,
        initial_state: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """
        Execute tool sequence and return final state.

        Reference: AutoForge "execute the tool sequence in a top-down manner"
        """
        # Reset environment with initial state
        self.environment.reset(initial_state)

        execution_trace = []
        tool_results = {}  # Store results for reasoning nodes

        for node in tool_sequence.topological_order():
            if node.node_type == "tool":
                # Prepare parameters
                params = self._prepare_tool_params(
                    node, tool_results, self.environment.state
                )

                try:
                    # Execute tool
                    result = self.environment.use_tool(node.name, **params)
                    tool_results[node.id] = result

                    execution_trace.append({
                        "type": "tool",
                        "name": node.name,
                        "params": params,
                        "result": result,
                        "success": True,
                    })
                except Exception as e:
                    execution_trace.append({
                        "type": "tool",
                        "name": node.name,
                        "params": params,
                        "error": str(e),
                        "success": False,
                    })

            elif node.node_type == "reasoning":
                # Execute reasoning node
                inputs = {}
                for dep_id in node.depends_on:
                    if dep_id in tool_results:
                        inputs[dep_id] = tool_results[dep_id]

                # Simple reasoning execution
                result = self._execute_reasoning(node.name, inputs, node.parameters)
                tool_results[node.id] = result

                execution_trace.append({
                    "type": "reasoning",
                    "operation": node.name,
                    "inputs": list(inputs.keys()),
                    "result": result,
                })

        return self.environment.get_state_snapshot(), execution_trace

    def _prepare_tool_params(
        self,
        node: ToolSequenceNode,
        tool_results: Dict[str, Any],
        current_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Prepare parameters for tool execution"""
        params = dict(node.parameters)

        # Try to infer parameters from state and previous results
        tool = self.environment.tools.get(node.name)
        if tool:
            schema = tool.parameters
            required = schema.get("required", [])
            properties = schema.get("properties", {})

            for param_name in required:
                if param_name not in params:
                    # Try to infer from state
                    inferred = self._infer_param_value(
                        param_name, properties.get(param_name, {}),
                        current_state, tool_results
                    )
                    if inferred is not None:
                        params[param_name] = inferred

        return params

    def _infer_param_value(
        self,
        param_name: str,
        param_schema: Dict[str, Any],
        state: Dict[str, Any],
        results: Dict[str, Any],
    ) -> Any:
        """Attempt to infer parameter value from context"""
        # Common patterns
        if param_name == "user_id":
            return state.get("user_id")
        elif param_name.endswith("_id"):
            entity_type = param_name.replace("_id", "") + "s"
            if entity_type in state and state[entity_type]:
                entities = state[entity_type]
                if isinstance(entities, dict):
                    return list(entities.keys())[0]
                elif isinstance(entities, list):
                    return entities[0].get("id") if entities else None

        # Try to find in previous results
        for result in results.values():
            if isinstance(result, dict) and param_name in result:
                return result[param_name]

        return None

    def _execute_reasoning(
        self,
        operation: str,
        inputs: Dict[str, Any],
        parameters: Dict[str, Any],
    ) -> Any:
        """Execute a reasoning operation"""
        op = parameters.get("operation", operation)

        values = []
        for val in inputs.values():
            if isinstance(val, (int, float)):
                values.append(val)
            elif isinstance(val, dict):
                for v in val.values():
                    if isinstance(v, (int, float)):
                        values.append(v)

        if op == "sum":
            return sum(values) if values else 0
        elif op == "avg":
            return sum(values) / len(values) if values else 0
        elif op == "max":
            return max(values) if values else None
        elif op == "min":
            return min(values) if values else None
        elif op == "count":
            return len(values)
        else:
            return inputs

    def _generate_description(
        self,
        initial_state: Dict[str, Any],
        tool_sequence: ToolSequence,
        expected_state: Dict[str, Any],
        user_profile: Optional[Dict[str, Any]],
    ) -> str:
        """
        Generate natural language task description.

        Reference: AutoForge "refine them into RL data"
        """
        if self.llm_client:
            return self._llm_generate_description(
                initial_state, tool_sequence, expected_state, user_profile
            )
        else:
            return self._template_generate_description(tool_sequence)

    def _llm_generate_description(
        self,
        initial_state: Dict[str, Any],
        tool_sequence: ToolSequence,
        expected_state: Dict[str, Any],
        user_profile: Optional[Dict[str, Any]],
    ) -> str:
        """Use LLM to generate natural task description"""
        # Summarize state
        state_summary = self._summarize_state(initial_state)

        # Get tool names
        tools = [n.name for n in tool_sequence.nodes if n.node_type == "tool"]

        # Summarize outcome
        outcome = self._summarize_state_diff(initial_state, expected_state)

        prompt = self.TASK_DESCRIPTION_PROMPT.format(
            initial_state_summary=state_summary,
            tool_sequence=", ".join(tools),
            expected_outcome=outcome,
        )

        response = self.llm_client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
        )

        return response.choices[0].message.content.strip()

    def _template_generate_description(self, tool_sequence: ToolSequence) -> str:
        """Generate description from templates (no LLM)"""
        tools = [n.name for n in tool_sequence.nodes if n.node_type == "tool"]

        if not tools:
            return "Help me complete a task."

        # Map tools to task templates
        task_templates = {
            "search": "I want to search for {object}",
            "create_order": "I want to place an order",
            "pay": "I want to pay for my order",
            "cancel": "I want to cancel my order",
            "get": "I want to check {information}",
        }

        descriptions = []
        for tool in tools:
            for key, template in task_templates.items():
                if key in tool.lower():
                    descriptions.append(template.format(
                        object="items",
                        information="information"
                    ))
                    break

        if descriptions:
            return " and ".join(descriptions) + "."
        return f"Help me complete a task involving: {', '.join(tools)}"

    def _refine_description(
        self,
        description: str,
        user_profile: Optional[Dict[str, Any]],
    ) -> str:
        """Refine description to be more natural"""
        if not self.llm_client:
            return description

        prompt = self.REFINEMENT_PROMPT.format(
            description=description,
            domain=self.environment.name,
            user_profile=json.dumps(user_profile) if user_profile else "General user",
            available_actions=", ".join(list(self.environment.tools.keys())[:10]),
        )

        response = self.llm_client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.6,
        )

        return response.choices[0].message.content.strip()

    def _get_state_structure_description(self) -> str:
        """Get description of state structure"""
        structure = self.environment.state_structure
        lines = []

        for name, entity in structure.entities.items():
            lines.append(f"{name}:")
            for attr in entity.attributes:
                lines.append(f"  - {attr.name}: {attr.type} ({attr.description})")

        return "\n".join(lines)

    def _summarize_state(self, state: Dict[str, Any]) -> str:
        """Create human-readable state summary"""
        summary = []

        if "user_id" in state:
            summary.append(f"User ID: {state['user_id']}")

        if "stores" in state:
            num_stores = len(state["stores"])
            summary.append(f"{num_stores} available stores")

        if "products" in state:
            num_products = len(state["products"])
            summary.append(f"{num_products} available products")

        if "orders" in state:
            num_orders = len(state["orders"])
            summary.append(f"{num_orders} existing orders")

        return "; ".join(summary) if summary else "Initial state"

    def _summarize_state_diff(
        self,
        initial: Dict[str, Any],
        final: Dict[str, Any],
    ) -> str:
        """Summarize differences between states"""
        diffs = []

        # Check for new orders
        initial_orders = set(initial.get("orders", {}).keys())
        final_orders = set(final.get("orders", {}).keys())
        new_orders = final_orders - initial_orders

        if new_orders:
            diffs.append(f"Created {len(new_orders)} new order(s)")

        # Check for balance changes
        if "users" in initial and "users" in final:
            for user_id in initial["users"]:
                if user_id in final["users"]:
                    initial_balance = initial["users"][user_id].get("balance", 0)
                    final_balance = final["users"][user_id].get("balance", 0)
                    if initial_balance != final_balance:
                        diff = final_balance - initial_balance
                        diffs.append(f"Balance changed by {diff:+.2f}")

        return "; ".join(diffs) if diffs else "State updated"

    def _extract_json(self, text: str) -> str:
        """Extract JSON from text"""
        import re
        match = re.search(r'\{[\s\S]*\}', text)
        if match:
            return match.group(0)
        return "{}"


def save_tasks(tasks: List[TrainingTask], filepath: str) -> None:
    """Save tasks to JSON file"""
    data = [task.to_dict() for task in tasks]
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_tasks(filepath: str) -> List[TrainingTask]:
    """Load tasks from JSON file"""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return [TrainingTask.from_dict(d) for d in data]
