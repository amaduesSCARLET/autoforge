"""
Tool Graph Implementation

Implements the tool dependency graph for AutoForge.
Tools are represented as nodes, and directed edges represent
valid input-output dependencies.

Reference: AutoForge Section 3.2 - Tool-Sequence Generation
"""

import json
import random
from typing import Dict, List, Set, Optional, Any, Tuple
from dataclasses import dataclass, field
from collections import defaultdict


@dataclass
class ToolNode:
    """A node in the tool dependency graph"""
    name: str
    description: str
    input_schema: Dict[str, Any]  # Parameters this tool needs
    output_schema: Dict[str, Any]  # What this tool produces
    tool_type: str = "generic"  # read/write/generic

    def get_input_types(self) -> Set[str]:
        """Get set of input parameter types"""
        types = set()
        props = self.input_schema.get("properties", {})
        for prop in props.values():
            types.add(prop.get("type", "any"))
            # Also add semantic type if available
            if "semantic_type" in prop:
                types.add(prop["semantic_type"])
        return types

    def get_output_types(self) -> Set[str]:
        """Get set of output types"""
        types = set()
        if isinstance(self.output_schema, dict):
            types.add(self.output_schema.get("type", "any"))
            if "semantic_type" in self.output_schema:
                types.add(self.output_schema["semantic_type"])
        return types


@dataclass
class ToolEdge:
    """A directed edge in the tool graph"""
    source: str  # Source tool name
    target: str  # Target tool name
    compatibility_score: float = 1.0  # How well output matches input
    parameter_mapping: Dict[str, str] = field(default_factory=dict)

    def __hash__(self):
        return hash((self.source, self.target))


class ToolGraph:
    """
    Directed graph representing tool dependencies.

    Edges are created when one tool's output can serve as
    another tool's input. This is determined by:
    1. Type compatibility
    2. Semantic compatibility (via LLM judgment)
    """

    def __init__(self, llm_client=None, model_name: str = "qwen3-thinking"):
        self.nodes: Dict[str, ToolNode] = {}
        self.edges: Dict[str, List[ToolEdge]] = defaultdict(list)  # source -> edges
        self.reverse_edges: Dict[str, List[ToolEdge]] = defaultdict(list)  # target -> edges
        self.llm_client = llm_client
        self.model_name = model_name

    def add_node(self, node: ToolNode) -> None:
        """Add a tool node to the graph"""
        self.nodes[node.name] = node

    def add_nodes_from_specs(self, tool_specs: List[Dict[str, Any]]) -> None:
        """Add multiple tools from specification dicts"""
        for spec in tool_specs:
            node = ToolNode(
                name=spec["name"],
                description=spec.get("description", ""),
                input_schema=spec.get("parameters", {}),
                output_schema=spec.get("returns", {}),
                tool_type=spec.get("type", "generic"),
            )
            self.add_node(node)

    def build_edges(self, use_llm: bool = True) -> None:
        """
        Build edges between tools based on input-output compatibility.

        If use_llm is True, uses LLM to judge semantic compatibility.
        Otherwise, uses only type-based heuristics.
        """
        nodes = list(self.nodes.values())

        for source in nodes:
            for target in nodes:
                if source.name == target.name:
                    continue

                compatible, score, mapping = self._check_compatibility(
                    source, target, use_llm
                )

                if compatible:
                    edge = ToolEdge(
                        source=source.name,
                        target=target.name,
                        compatibility_score=score,
                        parameter_mapping=mapping,
                    )
                    self.edges[source.name].append(edge)
                    self.reverse_edges[target.name].append(edge)

    def _check_compatibility(
        self,
        source: ToolNode,
        target: ToolNode,
        use_llm: bool,
    ) -> Tuple[bool, float, Dict[str, str]]:
        """
        Check if source tool's output is compatible with target tool's input.

        Returns: (is_compatible, score, parameter_mapping)
        """
        # Type-based heuristic
        source_outputs = source.get_output_types()
        target_inputs = target.get_input_types()

        type_overlap = source_outputs & target_inputs
        if type_overlap:
            return True, len(type_overlap) / len(target_inputs), {}

        # LLM-based semantic compatibility check
        if use_llm and self.llm_client:
            return self._llm_compatibility_check(source, target)

        return False, 0.0, {}

    def _llm_compatibility_check(
        self,
        source: ToolNode,
        target: ToolNode,
    ) -> Tuple[bool, float, Dict[str, str]]:
        """Use LLM to judge semantic compatibility"""
        prompt = f"""Determine if Tool A's output can be used as input for Tool B.

Tool A: {source.name}
Description: {source.description}
Output: {json.dumps(source.output_schema)}

Tool B: {target.name}
Description: {target.description}
Input: {json.dumps(target.input_schema)}

Questions:
1. Can Tool A's output be meaningfully used as input for Tool B?
2. If yes, what's the compatibility score (0-1)?
3. How should outputs map to inputs?

Respond in JSON:
{{"compatible": true/false, "score": 0.0-1.0, "mapping": {{"source_field": "target_param"}}}}
"""
        response = self.llm_client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )

        result_text = response.choices[0].message.content
        try:
            result = json.loads(self._extract_json(result_text))
            return (
                result.get("compatible", False),
                result.get("score", 0.0),
                result.get("mapping", {}),
            )
        except (json.JSONDecodeError, KeyError):
            return False, 0.0, {}

    def _extract_json(self, text: str) -> str:
        """Extract JSON from text"""
        import re
        match = re.search(r'\{[\s\S]*\}', text)
        if match:
            return match.group(0)
        return "{}"

    def get_neighbors(self, node_name: str) -> List[str]:
        """Get all tools that can follow the given tool"""
        return [edge.target for edge in self.edges.get(node_name, [])]

    def get_predecessors(self, node_name: str) -> List[str]:
        """Get all tools that can precede the given tool"""
        return [edge.source for edge in self.reverse_edges.get(node_name, [])]

    def get_edge(self, source: str, target: str) -> Optional[ToolEdge]:
        """Get edge between two tools if exists"""
        for edge in self.edges.get(source, []):
            if edge.target == target:
                return edge
        return None

    def random_walk(
        self,
        start: Optional[str] = None,
        max_length: int = 10,
        min_length: int = 3,
    ) -> List[str]:
        """
        Perform random walk on the graph to generate tool sequence.

        Args:
            start: Starting node (random if None)
            max_length: Maximum sequence length
            min_length: Minimum sequence length

        Returns:
            List of tool names in sequence
        """
        if not self.nodes:
            return []

        # Choose start node
        if start is None:
            start = random.choice(list(self.nodes.keys()))

        sequence = [start]
        current = start

        while len(sequence) < max_length:
            neighbors = self.get_neighbors(current)
            if not neighbors:
                break

            # Weighted random choice based on compatibility score
            edges = self.edges[current]
            weights = [e.compatibility_score for e in edges]
            total = sum(weights)
            if total == 0:
                break

            r = random.random() * total
            cumsum = 0
            next_node = neighbors[0]
            for edge, weight in zip(edges, weights):
                cumsum += weight
                if r <= cumsum:
                    next_node = edge.target
                    break

            # Avoid cycles in short sequences
            if next_node in sequence and len(sequence) < min_length:
                # Try another neighbor
                other_neighbors = [n for n in neighbors if n not in sequence]
                if other_neighbors:
                    next_node = random.choice(other_neighbors)
                else:
                    break

            sequence.append(next_node)
            current = next_node

        return sequence

    def to_dict(self) -> Dict[str, Any]:
        """Export graph to dictionary"""
        return {
            "nodes": {
                name: {
                    "description": node.description,
                    "input_schema": node.input_schema,
                    "output_schema": node.output_schema,
                    "tool_type": node.tool_type,
                }
                for name, node in self.nodes.items()
            },
            "edges": [
                {
                    "source": edge.source,
                    "target": edge.target,
                    "score": edge.compatibility_score,
                    "mapping": edge.parameter_mapping,
                }
                for edges in self.edges.values()
                for edge in edges
            ],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ToolGraph":
        """Create graph from dictionary"""
        graph = cls()

        for name, node_data in data.get("nodes", {}).items():
            node = ToolNode(
                name=name,
                description=node_data.get("description", ""),
                input_schema=node_data.get("input_schema", {}),
                output_schema=node_data.get("output_schema", {}),
                tool_type=node_data.get("tool_type", "generic"),
            )
            graph.add_node(node)

        for edge_data in data.get("edges", []):
            edge = ToolEdge(
                source=edge_data["source"],
                target=edge_data["target"],
                compatibility_score=edge_data.get("score", 1.0),
                parameter_mapping=edge_data.get("mapping", {}),
            )
            graph.edges[edge.source].append(edge)
            graph.reverse_edges[edge.target].append(edge)

        return graph

    @classmethod
    def from_vitabench_domain(cls, domain: str, llm_client=None) -> "ToolGraph":
        """Create tool graph from VitaBench domain"""
        try:
            from vita.registry import registry
        except ImportError:
            raise ImportError("VitaBench not installed")

        graph = cls(llm_client=llm_client)

        # Get environment
        env_getter = registry.get_domain(domain)
        env = env_getter()

        # Add tools as nodes
        for tool in env.tools.get_tools():
            node = ToolNode(
                name=tool.name,
                description=tool.description,
                input_schema=tool.parameters_schema,
                output_schema={"type": "string"},  # VitaBench returns strings
                tool_type=str(tool.tool_type),
            )
            graph.add_node(node)

        # Build edges
        graph.build_edges(use_llm=llm_client is not None)

        return graph
