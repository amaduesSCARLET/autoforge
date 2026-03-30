"""
Function Set Generator

Generates executable Python tool implementations from tool documentation.

Reference: AutoForge Section 3.1 - Environment Synthesis
"By generating corresponding code using the LLM, the functions can be executed
with extremely low execution cost, high concurrency, and strong stability,
surpassing most existing simulated environments."
"""

import json
import inspect
from typing import Dict, List, Any, Callable, Optional, Type
from dataclasses import dataclass, field
from enum import Enum


class ToolType(str, Enum):
    """Tool types following VitaBench's convention"""
    READ = "read"      # Read operations (queries)
    WRITE = "write"    # Write operations (mutations)
    THINK = "think"    # Reasoning operations
    GENERIC = "generic"  # General utilities


@dataclass
class ToolSpec:
    """Specification for a tool"""
    name: str
    description: str
    parameters: Dict[str, Any]  # JSON Schema format
    return_type: str
    tool_type: ToolType
    implementation: Optional[str] = None  # Python code string
    compiled_func: Optional[Callable] = None


class FunctionSetGenerator:
    """
    Generates executable tool implementations from specifications.

    The generator can:
    1. Generate tool code from natural language descriptions using LLM
    2. Compile and validate generated code
    3. Create tool registry for runtime execution
    """

    TOOL_GENERATION_PROMPT = """You are an expert Python programmer.

Generate a Python function implementation for the following tool specification.

Tool Name: {name}
Description: {description}
Parameters: {parameters}
Return Type: {return_type}

State Structure (available via self.state):
{state_structure}

Requirements:
1. The function should be a method of a class (use 'self')
2. Access state via self.state (a dict-like object)
3. Modify state in-place for WRITE operations
4. Return appropriate values based on the description
5. Handle edge cases gracefully
6. Include proper type hints

Example format:
```python
def {name}(self, {param_signature}) -> {return_type}:
    \"\"\"
    {description}
    \"\"\"
    # Implementation here
    pass
```

Output ONLY the Python function code, no explanations.
"""

    def __init__(self, llm_client=None, model_name: str = "qwen3-thinking"):
        """
        Args:
            llm_client: Optional LLM client for code generation
            model_name: Model name to use
        """
        self.llm_client = llm_client
        self.model_name = model_name
        self.tools: Dict[str, ToolSpec] = {}

    def generate_tool_from_spec(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        return_type: str,
        tool_type: ToolType,
        state_structure: str,
    ) -> ToolSpec:
        """
        Generate a tool implementation from specification using LLM.

        Args:
            name: Tool name
            description: Natural language description
            parameters: JSON Schema for parameters
            return_type: Return type annotation
            tool_type: Type of tool (READ/WRITE/etc.)
            state_structure: Description of available state

        Returns:
            ToolSpec with generated implementation
        """
        if self.llm_client is None:
            raise ValueError("LLM client required for code generation")

        # Build parameter signature
        param_signature = self._build_param_signature(parameters)

        prompt = self.TOOL_GENERATION_PROMPT.format(
            name=name,
            description=description,
            parameters=json.dumps(parameters, indent=2),
            return_type=return_type,
            state_structure=state_structure,
            param_signature=param_signature,
        )

        response = self.llm_client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,  # Lower temperature for code generation
        )

        code = self._extract_code(response.choices[0].message.content)

        tool_spec = ToolSpec(
            name=name,
            description=description,
            parameters=parameters,
            return_type=return_type,
            tool_type=tool_type,
            implementation=code,
        )

        # Compile and validate
        tool_spec.compiled_func = self._compile_tool(code, name)

        self.tools[name] = tool_spec
        return tool_spec

    def register_tool(self, tool_spec: ToolSpec) -> None:
        """Register a pre-defined tool"""
        self.tools[tool_spec.name] = tool_spec

    def register_from_vitabench(self, tool_class: Type) -> None:
        """
        Register tools from a VitaBench ToolKit class.

        This extracts tool definitions from VitaBench's decorator-based
        tool registration system.
        """
        # Extract tools marked with @is_tool decorator
        for name, method in inspect.getmembers(tool_class, predicate=inspect.isfunction):
            if hasattr(method, "_tool_type"):
                # Get tool metadata
                tool_type = getattr(method, "_tool_type", ToolType.GENERIC)
                doc = method.__doc__ or ""

                # Get parameter schema from type hints
                sig = inspect.signature(method)
                parameters = self._extract_parameters_from_signature(sig)

                # Get return type
                return_type = "Any"
                if sig.return_annotation != inspect.Signature.empty:
                    return_type = str(sig.return_annotation)

                tool_spec = ToolSpec(
                    name=name,
                    description=doc,
                    parameters=parameters,
                    return_type=return_type,
                    tool_type=tool_type,
                    compiled_func=method,
                )

                self.tools[name] = tool_spec

    def get_tool_openai_schema(self, name: str) -> Dict[str, Any]:
        """Get OpenAI function calling schema for a tool"""
        tool = self.tools.get(name)
        if not tool:
            raise ValueError(f"Tool {name} not found")

        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }

    def get_all_schemas(self) -> List[Dict[str, Any]]:
        """Get OpenAI schemas for all registered tools"""
        return [self.get_tool_openai_schema(name) for name in self.tools]

    def execute_tool(self, name: str, state: Dict, **kwargs) -> Any:
        """Execute a tool with given state and parameters"""
        tool = self.tools.get(name)
        if not tool:
            raise ValueError(f"Tool {name} not found")

        if tool.compiled_func is None:
            raise ValueError(f"Tool {name} has no compiled function")

        # Create a simple context object
        class ToolContext:
            def __init__(self, state):
                self.state = state

        ctx = ToolContext(state)
        return tool.compiled_func(ctx, **kwargs)

    def _build_param_signature(self, parameters: Dict[str, Any]) -> str:
        """Build Python function parameter signature from JSON Schema"""
        props = parameters.get("properties", {})
        required = set(parameters.get("required", []))

        params = []
        for name, schema in props.items():
            type_hint = self._json_type_to_python(schema.get("type", "Any"))
            if name in required:
                params.append(f"{name}: {type_hint}")
            else:
                default = schema.get("default", "None")
                params.append(f"{name}: {type_hint} = {repr(default)}")

        return ", ".join(params)

    def _json_type_to_python(self, json_type: str) -> str:
        """Convert JSON Schema type to Python type hint"""
        type_map = {
            "string": "str",
            "integer": "int",
            "number": "float",
            "boolean": "bool",
            "array": "List",
            "object": "Dict",
        }
        return type_map.get(json_type, "Any")

    def _extract_code(self, text: str) -> str:
        """Extract Python code from LLM response"""
        import re

        # Try to find code block
        code_match = re.search(r'```(?:python)?\s*([\s\S]*?)```', text)
        if code_match:
            return code_match.group(1).strip()

        # Return raw text if no code block
        return text.strip()

    def _compile_tool(self, code: str, name: str) -> Callable:
        """Compile tool code into callable function"""
        # Create a namespace for execution
        namespace = {
            "List": List,
            "Dict": Dict,
            "Any": Any,
            "Optional": Optional,
        }

        try:
            exec(code, namespace)
            if name in namespace:
                return namespace[name]
            else:
                raise ValueError(f"Function {name} not found in compiled code")
        except Exception as e:
            raise ValueError(f"Failed to compile tool {name}: {e}")

    def _extract_parameters_from_signature(
        self, sig: inspect.Signature
    ) -> Dict[str, Any]:
        """Extract JSON Schema parameters from function signature"""
        properties = {}
        required = []

        for param_name, param in sig.parameters.items():
            if param_name == "self":
                continue

            prop = {"type": "string"}  # Default type

            # Try to get type from annotation
            if param.annotation != inspect.Parameter.empty:
                prop["type"] = self._python_type_to_json(param.annotation)

            properties[param_name] = prop

            # Check if required
            if param.default == inspect.Parameter.empty:
                required.append(param_name)

        return {
            "type": "object",
            "properties": properties,
            "required": required,
        }

    def _python_type_to_json(self, python_type: Type) -> str:
        """Convert Python type to JSON Schema type"""
        type_map = {
            str: "string",
            int: "integer",
            float: "number",
            bool: "boolean",
            list: "array",
            dict: "object",
        }
        return type_map.get(python_type, "string")


# Predefined tools for common operations (similar to VitaBench toolkit_base.py)
COMMON_TOOLS = {
    "get_current_time": ToolSpec(
        name="get_current_time",
        description="Get the current date and time",
        parameters={"type": "object", "properties": {}, "required": []},
        return_type="str",
        tool_type=ToolType.READ,
        implementation="""
def get_current_time(self) -> str:
    return self.state.get("time", "2025-01-01 12:00:00")
""",
    ),
    "get_weather": ToolSpec(
        name="get_weather",
        description="Get weather information for a location",
        parameters={
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "Location name"},
            },
            "required": ["location"],
        },
        return_type="Dict",
        tool_type=ToolType.READ,
        implementation="""
def get_weather(self, location: str) -> Dict:
    weather_data = self.state.get("weather", [])
    for w in weather_data:
        if w.get("location") == location:
            return w
    return {"error": "Location not found"}
""",
    ),
}
