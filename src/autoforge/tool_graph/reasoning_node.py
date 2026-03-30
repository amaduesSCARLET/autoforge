"""
Reasoning Node Module

Implements reasoning nodes that perform computation on tool outputs.

Reference: AutoForge Section 3.2
"insert reasoning nodes that perform reasoning on the outputs of their
predecessor nodes"

Examples:
- Aggregating results (sum, count, average)
- Comparing values (find max, min)
- Making decisions based on conditions
"""

from typing import Dict, List, Any, Callable, Optional
from dataclasses import dataclass, field
from enum import Enum


class ReasoningType(str, Enum):
    """Types of reasoning operations"""
    AGGREGATE = "aggregate"  # Sum, count, average
    COMPARE = "compare"      # Max, min, sort
    FILTER = "filter"        # Filter based on conditions
    EXTRACT = "extract"      # Extract specific fields
    CALCULATE = "calculate"  # Custom calculations
    DECIDE = "decide"        # Decision making


@dataclass
class ReasoningNode:
    """
    A reasoning node that processes tool outputs.

    This is inserted between tool calls to perform intermediate computation.
    """
    id: str
    reasoning_type: ReasoningType
    description: str
    input_fields: List[str]  # Which outputs to use as input
    output_field: str  # Name of the output
    operation: Optional[Callable] = None  # Custom operation function
    parameters: Dict[str, Any] = field(default_factory=dict)

    def execute(self, inputs: Dict[str, Any]) -> Any:
        """Execute the reasoning operation on inputs"""
        if self.operation:
            return self.operation(inputs, **self.parameters)

        # Default implementations for common operations
        if self.reasoning_type == ReasoningType.AGGREGATE:
            return self._aggregate(inputs)
        elif self.reasoning_type == ReasoningType.COMPARE:
            return self._compare(inputs)
        elif self.reasoning_type == ReasoningType.FILTER:
            return self._filter(inputs)
        elif self.reasoning_type == ReasoningType.EXTRACT:
            return self._extract(inputs)
        else:
            return inputs

    def _aggregate(self, inputs: Dict[str, Any]) -> Any:
        """Aggregate values"""
        operation = self.parameters.get("operation", "sum")
        values = []

        for field in self.input_fields:
            if field in inputs:
                val = inputs[field]
                if isinstance(val, (int, float)):
                    values.append(val)
                elif isinstance(val, list):
                    values.extend(v for v in val if isinstance(v, (int, float)))

        if not values:
            return None

        if operation == "sum":
            return sum(values)
        elif operation == "count":
            return len(values)
        elif operation == "avg":
            return sum(values) / len(values)
        elif operation == "max":
            return max(values)
        elif operation == "min":
            return min(values)
        else:
            return values

    def _compare(self, inputs: Dict[str, Any]) -> Any:
        """Compare values"""
        operation = self.parameters.get("operation", "max")
        key_field = self.parameters.get("key_field")

        items = []
        for field in self.input_fields:
            if field in inputs:
                val = inputs[field]
                if isinstance(val, list):
                    items.extend(val)
                else:
                    items.append(val)

        if not items:
            return None

        if key_field:
            key_func = lambda x: x.get(key_field, 0) if isinstance(x, dict) else x
        else:
            key_func = lambda x: x

        if operation == "max":
            return max(items, key=key_func)
        elif operation == "min":
            return min(items, key=key_func)
        elif operation == "sort":
            return sorted(items, key=key_func)
        else:
            return items

    def _filter(self, inputs: Dict[str, Any]) -> Any:
        """Filter values based on conditions"""
        condition = self.parameters.get("condition", {})

        items = []
        for field in self.input_fields:
            if field in inputs:
                val = inputs[field]
                if isinstance(val, list):
                    items.extend(val)
                else:
                    items.append(val)

        result = []
        for item in items:
            if self._match_condition(item, condition):
                result.append(item)

        return result

    def _match_condition(self, item: Any, condition: Dict) -> bool:
        """Check if item matches condition"""
        if not condition:
            return True

        for key, expected in condition.items():
            if isinstance(item, dict):
                actual = item.get(key)
            else:
                actual = item

            if isinstance(expected, dict):
                # Operators: $gt, $lt, $eq, $contains
                for op, val in expected.items():
                    if op == "$gt" and not (actual > val):
                        return False
                    elif op == "$lt" and not (actual < val):
                        return False
                    elif op == "$eq" and not (actual == val):
                        return False
                    elif op == "$contains" and val not in str(actual):
                        return False
            else:
                if actual != expected:
                    return False

        return True

    def _extract(self, inputs: Dict[str, Any]) -> Any:
        """Extract specific fields"""
        fields_to_extract = self.parameters.get("fields", [])

        result = {}
        for field in self.input_fields:
            if field in inputs:
                val = inputs[field]
                if isinstance(val, dict):
                    for f in fields_to_extract:
                        if f in val:
                            result[f"{field}.{f}"] = val[f]
                else:
                    result[field] = val

        return result


class ReasoningNodeIntegrator:
    """
    Integrates reasoning nodes into tool sequences.

    Automatically determines where reasoning is needed based on
    tool outputs and task requirements.
    """

    def __init__(self, llm_client=None, model_name: str = "qwen3-thinking"):
        self.llm_client = llm_client
        self.model_name = model_name
        self._node_counter = 0

    def analyze_and_insert(
        self,
        tool_sequence: List[str],
        tool_outputs: Dict[str, Any],
        task_goal: str,
    ) -> List[ReasoningNode]:
        """
        Analyze tool sequence and determine needed reasoning nodes.

        Args:
            tool_sequence: List of tool names
            tool_outputs: Schema of each tool's output
            task_goal: Natural language description of the goal

        Returns:
            List of ReasoningNode to insert
        """
        if self.llm_client:
            return self._llm_analyze(tool_sequence, tool_outputs, task_goal)
        else:
            return self._heuristic_analyze(tool_sequence, tool_outputs)

    def _llm_analyze(
        self,
        tool_sequence: List[str],
        tool_outputs: Dict[str, Any],
        task_goal: str,
    ) -> List[ReasoningNode]:
        """Use LLM to determine reasoning nodes"""
        import json

        prompt = f"""Analyze this tool sequence and determine where reasoning nodes are needed.

Tool Sequence: {tool_sequence}
Tool Output Schemas: {json.dumps(tool_outputs, indent=2)}
Task Goal: {task_goal}

For each reasoning node needed, specify:
1. Position (after which tool index, 0-based)
2. Type: aggregate, compare, filter, extract, calculate, decide
3. What inputs it uses (tool indices)
4. What it produces

Output as JSON array:
[
    {{
        "position": 2,
        "type": "aggregate",
        "description": "Calculate total price",
        "input_fields": ["tool_1_output", "tool_2_output"],
        "output_field": "total_price",
        "parameters": {{"operation": "sum"}}
    }}
]
"""

        response = self.llm_client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5,
        )

        result = response.choices[0].message.content

        try:
            import re
            match = re.search(r'\[[\s\S]*\]', result)
            if match:
                specs = json.loads(match.group(0))
            else:
                return []
        except json.JSONDecodeError:
            return []

        nodes = []
        for spec in specs:
            self._node_counter += 1
            node = ReasoningNode(
                id=f"reasoning_{self._node_counter}",
                reasoning_type=ReasoningType(spec.get("type", "aggregate")),
                description=spec.get("description", ""),
                input_fields=spec.get("input_fields", []),
                output_field=spec.get("output_field", "result"),
                parameters=spec.get("parameters", {}),
            )
            nodes.append(node)

        return nodes

    def _heuristic_analyze(
        self,
        tool_sequence: List[str],
        tool_outputs: Dict[str, Any],
    ) -> List[ReasoningNode]:
        """Use heuristics to determine reasoning nodes"""
        nodes = []

        # Look for patterns that suggest reasoning is needed
        numeric_outputs = []

        for i, tool in enumerate(tool_sequence):
            output = tool_outputs.get(tool, {})
            if isinstance(output, dict):
                # Check for numeric fields
                for key, val_type in output.items():
                    if val_type in ("int", "float", "number"):
                        numeric_outputs.append((i, tool, key))

        # Add aggregation after multiple numeric outputs
        if len(numeric_outputs) >= 2:
            self._node_counter += 1
            node = ReasoningNode(
                id=f"reasoning_{self._node_counter}",
                reasoning_type=ReasoningType.AGGREGATE,
                description="Aggregate numeric results",
                input_fields=[f"tool_{i}_output" for i, _, _ in numeric_outputs],
                output_field="aggregated_result",
                parameters={"operation": "sum"},
            )
            nodes.append(node)

        return nodes

    def create_aggregation_node(
        self,
        input_fields: List[str],
        operation: str = "sum",
        output_field: str = "aggregated",
    ) -> ReasoningNode:
        """Create an aggregation reasoning node"""
        self._node_counter += 1
        return ReasoningNode(
            id=f"reasoning_{self._node_counter}",
            reasoning_type=ReasoningType.AGGREGATE,
            description=f"Aggregate values using {operation}",
            input_fields=input_fields,
            output_field=output_field,
            parameters={"operation": operation},
        )

    def create_comparison_node(
        self,
        input_fields: List[str],
        operation: str = "max",
        key_field: Optional[str] = None,
    ) -> ReasoningNode:
        """Create a comparison reasoning node"""
        self._node_counter += 1
        return ReasoningNode(
            id=f"reasoning_{self._node_counter}",
            reasoning_type=ReasoningType.COMPARE,
            description=f"Compare values to find {operation}",
            input_fields=input_fields,
            output_field=f"{operation}_value",
            parameters={"operation": operation, "key_field": key_field},
        )

    def create_filter_node(
        self,
        input_fields: List[str],
        condition: Dict[str, Any],
    ) -> ReasoningNode:
        """Create a filter reasoning node"""
        self._node_counter += 1
        return ReasoningNode(
            id=f"reasoning_{self._node_counter}",
            reasoning_type=ReasoningType.FILTER,
            description=f"Filter items matching condition",
            input_fields=input_fields,
            output_field="filtered_items",
            parameters={"condition": condition},
        )
