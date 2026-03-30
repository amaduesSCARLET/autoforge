"""
Environment Synthesizer

Main class that orchestrates the entire environment synthesis process.
Combines state structure generation and function set generation.

Reference: AutoForge Section 3.1
"""

import json
import copy
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field

from .state_generator import StateStructureGenerator, StateStructure
from .function_generator import FunctionSetGenerator, ToolSpec, ToolType


@dataclass
class SynthesizedEnvironment:
    """
    A complete synthesized environment.

    Following AutoForge's definition: ε = (S, F)
    - S: State (database)
    - F: Function set (tools)
    """
    name: str
    state_structure: StateStructure
    tools: Dict[str, ToolSpec]
    state: Dict[str, Any] = field(default_factory=dict)  # Current state values
    metadata: Dict[str, Any] = field(default_factory=dict)

    def use_tool(self, tool_name: str, **kwargs) -> Any:
        """Execute a tool and return the result"""
        tool = self.tools.get(tool_name)
        if not tool:
            raise ValueError(f"Tool {tool_name} not found")

        if tool.compiled_func is None:
            raise ValueError(f"Tool {tool_name} has no compiled function")

        # Create context with current state
        class ToolContext:
            def __init__(self, state):
                self.state = state

        ctx = ToolContext(self.state)
        result = tool.compiled_func(ctx, **kwargs)

        # Update state for write operations
        if tool.tool_type == ToolType.WRITE:
            self.state = ctx.state

        return result

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        """Get OpenAI-compatible tool schemas"""
        schemas = []
        for tool in self.tools.values():
            schemas.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            })
        return schemas

    def reset(self, initial_state: Optional[Dict] = None) -> None:
        """Reset environment to initial state"""
        if initial_state:
            self.state = copy.deepcopy(initial_state)
        else:
            self.state = {}

    def get_state_snapshot(self) -> Dict[str, Any]:
        """Get a deep copy of current state"""
        return copy.deepcopy(self.state)

    def compare_states(self, expected_state: Dict[str, Any]) -> bool:
        """
        Compare current state with expected state.
        Used for reward computation in ERPO.
        """
        return self._deep_compare(self.state, expected_state)

    def _deep_compare(self, state1: Any, state2: Any) -> bool:
        """Deep comparison of two states"""
        if type(state1) != type(state2):
            return False

        if isinstance(state1, dict):
            if set(state1.keys()) != set(state2.keys()):
                return False
            return all(
                self._deep_compare(state1[k], state2[k])
                for k in state1.keys()
            )
        elif isinstance(state1, list):
            if len(state1) != len(state2):
                return False
            return all(
                self._deep_compare(v1, v2)
                for v1, v2 in zip(state1, state2)
            )
        else:
            return state1 == state2


class EnvironmentSynthesizer:
    """
    Main synthesizer that creates complete environments from tool documentation.

    Pipeline:
    1. Parse tool documentation
    2. Generate state structure
    3. Generate tool implementations
    4. Create synthesized environment
    """

    def __init__(self, llm_client=None, model_name: str = "qwen3-thinking"):
        """
        Args:
            llm_client: LLM client for generation
            model_name: Model to use for generation
        """
        self.llm_client = llm_client
        self.model_name = model_name
        self.state_generator = StateStructureGenerator(llm_client, model_name)
        self.function_generator = FunctionSetGenerator(llm_client, model_name)

    def synthesize_from_docs(
        self,
        tool_docs: str,
        env_name: str = "synthesized_env",
    ) -> SynthesizedEnvironment:
        """
        Synthesize a complete environment from tool documentation.

        Args:
            tool_docs: Tool documentation (text or JSON)
            env_name: Name for the environment

        Returns:
            SynthesizedEnvironment: Complete environment ready for use
        """
        # Step 1: Generate state structure
        state_structure = self.state_generator.generate_from_docs(tool_docs)

        # Step 2: Parse tool specs from documentation
        tool_specs = self._parse_tool_specs(tool_docs)

        # Step 3: Generate tool implementations
        tools = {}
        state_desc = self._state_structure_to_description(state_structure)

        for spec in tool_specs:
            tool = self.function_generator.generate_tool_from_spec(
                name=spec["name"],
                description=spec["description"],
                parameters=spec["parameters"],
                return_type=spec.get("return_type", "Any"),
                tool_type=ToolType(spec.get("type", "generic")),
                state_structure=state_desc,
            )
            tools[tool.name] = tool

        return SynthesizedEnvironment(
            name=env_name,
            state_structure=state_structure,
            tools=tools,
            metadata={"source": "llm_generated"},
        )

    def synthesize_from_vitabench(
        self,
        domain: str,
    ) -> SynthesizedEnvironment:
        """
        Create environment using VitaBench domain as template.

        This allows using VitaBench's well-defined tools and state
        while applying AutoForge's training methodology.
        """
        try:
            from vita.registry import registry
            from vita.environment.db import DB
        except ImportError:
            raise ImportError(
                "VitaBench not installed. Run: pip install -e vitabench_repo"
            )

        # Get VitaBench environment
        env_getter = registry.get_domain(domain)
        vita_env = env_getter()

        # Extract state structure from VitaBench DB
        state_structure = self._extract_vitabench_state_structure(domain)

        # Extract tools from VitaBench
        tools = {}
        for tool in vita_env.tools.get_tools():
            tool_spec = ToolSpec(
                name=tool.name,
                description=tool.description,
                parameters=tool.parameters_schema,
                return_type="str",  # VitaBench tools return strings
                tool_type=self._map_tool_type(tool.tool_type),
                compiled_func=tool.func,
            )
            tools[tool.name] = tool_spec

        return SynthesizedEnvironment(
            name=f"vitabench_{domain}",
            state_structure=state_structure,
            tools=tools,
            metadata={
                "source": "vitabench",
                "domain": domain,
            },
        )

    def _parse_tool_specs(self, tool_docs: str) -> List[Dict[str, Any]]:
        """Parse tool specifications from documentation"""
        # Try to parse as JSON first
        try:
            data = json.loads(tool_docs)
            if isinstance(data, list):
                return data
            elif isinstance(data, dict) and "tools" in data:
                return data["tools"]
        except json.JSONDecodeError:
            pass

        # Use LLM to extract tool specs from natural language
        prompt = f"""Extract tool specifications from the following documentation.

Documentation:
{tool_docs}

Output a JSON array of tool specs:
[
    {{
        "name": "tool_name",
        "description": "What the tool does",
        "parameters": {{
            "type": "object",
            "properties": {{
                "param1": {{"type": "string", "description": "..."}},
                ...
            }},
            "required": ["param1", ...]
        }},
        "return_type": "str",
        "type": "read"  // or "write", "generic"
    }},
    ...
]
"""
        response = self.llm_client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )

        result = response.choices[0].message.content
        return json.loads(self._extract_json_array(result))

    def _extract_json_array(self, text: str) -> str:
        """Extract JSON array from text"""
        import re
        match = re.search(r'\[[\s\S]*\]', text)
        if match:
            return match.group(0)
        raise ValueError("No JSON array found")

    def _state_structure_to_description(
        self, state_structure: StateStructure
    ) -> str:
        """Convert state structure to natural language description"""
        lines = ["Available state entities:"]
        for name, entity in state_structure.entities.items():
            lines.append(f"\n- {name}: {entity.description}")
            lines.append("  Attributes:")
            for attr in entity.attributes:
                lines.append(f"    - {attr.name} ({attr.type}): {attr.description}")
        return "\n".join(lines)

    def _extract_vitabench_state_structure(self, domain: str) -> StateStructure:
        """Extract state structure from VitaBench domain"""
        from .state_generator import (
            StateStructure,
            EntitySchema,
            AttributeSchema,
            DELIVERY_STATE_STRUCTURE,
        )

        # Use predefined structures for known domains
        if domain == "delivery":
            return DELIVERY_STATE_STRUCTURE

        # For other domains, create basic structure
        return StateStructure(
            entities={},
            metadata={"domain": domain, "source": "vitabench"},
        )

    def _map_tool_type(self, vita_tool_type) -> ToolType:
        """Map VitaBench tool type to AutoForge tool type"""
        type_map = {
            "read": ToolType.READ,
            "write": ToolType.WRITE,
            "think": ToolType.THINK,
            "generic": ToolType.GENERIC,
        }
        return type_map.get(str(vita_tool_type).lower(), ToolType.GENERIC)


# Example usage and factory functions
def create_delivery_environment(llm_client=None) -> SynthesizedEnvironment:
    """Create a delivery domain environment"""
    synthesizer = EnvironmentSynthesizer(llm_client)

    # Try VitaBench first, fallback to predefined
    try:
        return synthesizer.synthesize_from_vitabench("delivery")
    except ImportError:
        # Use predefined environment
        from .state_generator import DELIVERY_STATE_STRUCTURE
        from .function_generator import COMMON_TOOLS

        return SynthesizedEnvironment(
            name="delivery",
            state_structure=DELIVERY_STATE_STRUCTURE,
            tools=COMMON_TOOLS,
        )
