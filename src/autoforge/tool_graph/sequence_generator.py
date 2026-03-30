"""
Tool Sequence Generator

Implements tool sequence generation including:
- Random walk sampling
- Sequence merging
- Reasoning node integration
- DAG construction

Reference: AutoForge Section 3.2
"""

import json
import random
from typing import Dict, List, Set, Optional, Any, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import networkx as nx

from .tool_graph import ToolGraph, ToolNode


@dataclass
class ToolSequenceNode:
    """A node in a tool sequence (can be tool or reasoning)"""
    id: str
    node_type: str  # "tool" or "reasoning"
    name: str  # Tool name or reasoning operation
    parameters: Dict[str, Any] = field(default_factory=dict)
    depends_on: List[str] = field(default_factory=list)  # IDs of predecessor nodes


@dataclass
class ToolSequence:
    """
    A sequence/DAG of tool calls.

    Can represent:
    - Linear sequence (simple chain)
    - DAG with parallel and sequential dependencies
    """
    nodes: List[ToolSequenceNode]
    edges: List[Tuple[str, str]]  # (source_id, target_id)

    def to_dag(self) -> nx.DiGraph:
        """Convert to NetworkX DAG for topological operations"""
        G = nx.DiGraph()
        for node in self.nodes:
            G.add_node(node.id, **{"node": node})
        for src, dst in self.edges:
            G.add_edge(src, dst)
        return G

    def topological_order(self) -> List[ToolSequenceNode]:
        """Get nodes in topological order"""
        G = self.to_dag()
        order = list(nx.topological_sort(G))
        return [self.get_node(node_id) for node_id in order]

    def get_node(self, node_id: str) -> Optional[ToolSequenceNode]:
        """Get node by ID"""
        for node in self.nodes:
            if node.id == node_id:
                return node
        return None

    def get_parallel_groups(self) -> List[List[ToolSequenceNode]]:
        """Get groups of nodes that can be executed in parallel"""
        G = self.to_dag()
        generations = list(nx.topological_generations(G))
        return [
            [self.get_node(node_id) for node_id in gen]
            for gen in generations
        ]


class ToolSequenceGenerator:
    """
    Generates tool sequences from a tool graph.

    Implements:
    1. Random walk sampling
    2. Sequence merging
    3. Reasoning node integration
    4. DAG construction
    """

    MERGE_PROMPT = """You are helping merge two tool sequences into one coherent sequence.

Sequence A: {seq_a}
Sequence B: {seq_b}

Task: Merge these sequences, removing redundant tools while preserving
the logical flow. If both sequences need the same intermediate result,
keep only one occurrence.

Output the merged sequence as a JSON array of tool names:
["tool1", "tool2", ...]
"""

    REASONING_PROMPT = """Analyze this tool sequence and identify where reasoning nodes should be inserted.

Tool Sequence: {sequence}
Tool Descriptions: {descriptions}

A reasoning node performs computation on previous tool outputs, such as:
- Aggregating results (sum, count, average)
- Comparing values (find max, min)
- Making decisions based on conditions
- Extracting specific information

For each reasoning node needed, specify:
1. After which tool it should be inserted
2. What reasoning operation it performs
3. Which previous outputs it uses

Output as JSON:
[
    {{
        "after_tool": "tool_name",
        "operation": "description of reasoning",
        "inputs": ["tool1", "tool2"]
    }},
    ...
]
"""

    def __init__(
        self,
        tool_graph: ToolGraph,
        llm_client=None,
        model_name: str = "qwen3-thinking",
    ):
        self.graph = tool_graph
        self.llm_client = llm_client
        self.model_name = model_name
        self._sequence_counter = 0

    def sample_sequence(
        self,
        max_length: int = 10,
        min_length: int = 3,
        start_tool: Optional[str] = None,
    ) -> ToolSequence:
        """
        Sample a tool sequence via random walk.

        Args:
            max_length: Maximum number of tools
            min_length: Minimum number of tools
            start_tool: Optional starting tool

        Returns:
            ToolSequence: Generated sequence
        """
        tool_names = self.graph.random_walk(
            start=start_tool,
            max_length=max_length,
            min_length=min_length,
        )

        # Convert to ToolSequence
        nodes = []
        edges = []
        prev_id = None

        for i, tool_name in enumerate(tool_names):
            node_id = f"tool_{self._sequence_counter}_{i}"
            node = ToolSequenceNode(
                id=node_id,
                node_type="tool",
                name=tool_name,
                depends_on=[prev_id] if prev_id else [],
            )
            nodes.append(node)

            if prev_id:
                edges.append((prev_id, node_id))
            prev_id = node_id

        self._sequence_counter += 1
        return ToolSequence(nodes=nodes, edges=edges)

    def merge_sequences(
        self,
        seq_a: ToolSequence,
        seq_b: ToolSequence,
    ) -> ToolSequence:
        """
        Merge two sequences into one, removing redundancies.

        Reference: AutoForge "merge two sequences Tᵢ and Tⱼ to generate Tₖ'"
        """
        if self.llm_client:
            return self._llm_merge_sequences(seq_a, seq_b)
        else:
            return self._heuristic_merge_sequences(seq_a, seq_b)

    def _llm_merge_sequences(
        self,
        seq_a: ToolSequence,
        seq_b: ToolSequence,
    ) -> ToolSequence:
        """Use LLM to merge sequences intelligently"""
        tools_a = [n.name for n in seq_a.nodes if n.node_type == "tool"]
        tools_b = [n.name for n in seq_b.nodes if n.node_type == "tool"]

        prompt = self.MERGE_PROMPT.format(
            seq_a=json.dumps(tools_a),
            seq_b=json.dumps(tools_b),
        )

        response = self.llm_client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5,
        )

        result = response.choices[0].message.content
        merged_tools = json.loads(self._extract_json_array(result))

        # Build new sequence
        nodes = []
        edges = []
        prev_id = None

        for i, tool_name in enumerate(merged_tools):
            node_id = f"merged_{self._sequence_counter}_{i}"
            node = ToolSequenceNode(
                id=node_id,
                node_type="tool",
                name=tool_name,
                depends_on=[prev_id] if prev_id else [],
            )
            nodes.append(node)
            if prev_id:
                edges.append((prev_id, node_id))
            prev_id = node_id

        self._sequence_counter += 1
        return ToolSequence(nodes=nodes, edges=edges)

    def _heuristic_merge_sequences(
        self,
        seq_a: ToolSequence,
        seq_b: ToolSequence,
    ) -> ToolSequence:
        """Simple heuristic merge: interleave and deduplicate"""
        tools_a = [n.name for n in seq_a.nodes if n.node_type == "tool"]
        tools_b = [n.name for n in seq_b.nodes if n.node_type == "tool"]

        # Simple interleave
        merged = []
        seen = set()
        i, j = 0, 0

        while i < len(tools_a) or j < len(tools_b):
            if i < len(tools_a) and tools_a[i] not in seen:
                merged.append(tools_a[i])
                seen.add(tools_a[i])
            i += 1

            if j < len(tools_b) and tools_b[j] not in seen:
                merged.append(tools_b[j])
                seen.add(tools_b[j])
            j += 1

        # Build sequence
        nodes = []
        edges = []
        prev_id = None

        for k, tool_name in enumerate(merged):
            node_id = f"merged_{self._sequence_counter}_{k}"
            node = ToolSequenceNode(
                id=node_id,
                node_type="tool",
                name=tool_name,
                depends_on=[prev_id] if prev_id else [],
            )
            nodes.append(node)
            if prev_id:
                edges.append((prev_id, node_id))
            prev_id = node_id

        self._sequence_counter += 1
        return ToolSequence(nodes=nodes, edges=edges)

    def add_reasoning_nodes(self, sequence: ToolSequence) -> ToolSequence:
        """
        Add reasoning nodes to a sequence.

        Reference: AutoForge "insert reasoning nodes that perform reasoning
        on the outputs of their predecessor nodes"
        """
        if self.llm_client:
            return self._llm_add_reasoning_nodes(sequence)
        else:
            return self._heuristic_add_reasoning_nodes(sequence)

    def _llm_add_reasoning_nodes(self, sequence: ToolSequence) -> ToolSequence:
        """Use LLM to determine where reasoning nodes are needed"""
        tools = [n.name for n in sequence.nodes if n.node_type == "tool"]
        descriptions = {
            name: self.graph.nodes[name].description
            for name in tools
            if name in self.graph.nodes
        }

        prompt = self.REASONING_PROMPT.format(
            sequence=json.dumps(tools),
            descriptions=json.dumps(descriptions, indent=2),
        )

        response = self.llm_client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5,
        )

        result = response.choices[0].message.content
        try:
            reasoning_specs = json.loads(self._extract_json_array(result))
        except (json.JSONDecodeError, ValueError):
            return sequence  # Return unchanged if parsing fails

        # Insert reasoning nodes
        new_nodes = list(sequence.nodes)
        new_edges = list(sequence.edges)

        for i, spec in enumerate(reasoning_specs):
            after_tool = spec.get("after_tool")
            operation = spec.get("operation", "aggregate")
            inputs = spec.get("inputs", [])

            # Find the node to insert after
            after_node = None
            for node in new_nodes:
                if node.name == after_tool:
                    after_node = node
                    break

            if after_node:
                # Create reasoning node
                reasoning_id = f"reasoning_{self._sequence_counter}_{i}"
                reasoning_node = ToolSequenceNode(
                    id=reasoning_id,
                    node_type="reasoning",
                    name=operation,
                    parameters={"inputs": inputs},
                    depends_on=[after_node.id],
                )

                # Insert reasoning node
                idx = new_nodes.index(after_node) + 1
                new_nodes.insert(idx, reasoning_node)

                # Update edges
                new_edges.append((after_node.id, reasoning_id))

                # Reconnect following nodes
                for j, (src, dst) in enumerate(new_edges):
                    if src == after_node.id and dst != reasoning_id:
                        new_edges[j] = (reasoning_id, dst)

        self._sequence_counter += 1
        return ToolSequence(nodes=new_nodes, edges=new_edges)

    def _heuristic_add_reasoning_nodes(
        self, sequence: ToolSequence
    ) -> ToolSequence:
        """Add reasoning nodes based on heuristics"""
        new_nodes = list(sequence.nodes)
        new_edges = list(sequence.edges)

        # Add reasoning after read operations that might need aggregation
        tool_indices = []
        for i, node in enumerate(new_nodes):
            if node.node_type == "tool":
                tool_name = node.name
                if tool_name in self.graph.nodes:
                    tool_type = self.graph.nodes[tool_name].tool_type
                    if tool_type == "read":
                        tool_indices.append(i)

        # Add aggregation reasoning after every 2-3 read operations
        for i, idx in enumerate(tool_indices[1::2]):  # Every other read
            reasoning_id = f"reasoning_{self._sequence_counter}_{i}"
            after_node = new_nodes[idx]

            reasoning_node = ToolSequenceNode(
                id=reasoning_id,
                node_type="reasoning",
                name="aggregate_results",
                parameters={},
                depends_on=[after_node.id],
            )

            new_nodes.insert(idx + 1, reasoning_node)
            new_edges.append((after_node.id, reasoning_id))

        self._sequence_counter += 1
        return ToolSequence(nodes=new_nodes, edges=new_edges)

    def build_dag(self, sequence: ToolSequence) -> ToolSequence:
        """
        Add parallel edges to create a DAG structure.

        Reference: AutoForge "add directed edges to construct DAG Gₖ = (Tₖ'', Eₖ)"
        """
        # Identify nodes that can be parallelized
        nodes_by_depth = defaultdict(list)
        node_depths = {}

        for node in sequence.topological_order():
            max_dep_depth = -1
            for dep_id in node.depends_on:
                if dep_id in node_depths:
                    max_dep_depth = max(max_dep_depth, node_depths[dep_id])
            node_depths[node.id] = max_dep_depth + 1
            nodes_by_depth[node_depths[node.id]].append(node)

        # Add edges for true data dependencies
        new_edges = list(sequence.edges)

        for depth, nodes in nodes_by_depth.items():
            if len(nodes) > 1:
                # These nodes are at the same depth, can potentially run in parallel
                # Check if they have actual data dependencies
                for i, node_a in enumerate(nodes):
                    for node_b in nodes[i + 1:]:
                        # Check if there's a data dependency via graph
                        if self._has_data_dependency(node_a, node_b):
                            new_edges.append((node_a.id, node_b.id))

        return ToolSequence(nodes=sequence.nodes, edges=new_edges)

    def _has_data_dependency(
        self, node_a: ToolSequenceNode, node_b: ToolSequenceNode
    ) -> bool:
        """Check if node_b depends on node_a's output"""
        if node_a.node_type != "tool" or node_b.node_type != "tool":
            return False

        # Check graph edge
        edge = self.graph.get_edge(node_a.name, node_b.name)
        return edge is not None

    def generate_complex_sequence(
        self,
        num_base_sequences: int = 2,
        max_length: int = 8,
        min_length: int = 3,
        add_reasoning: bool = True,
    ) -> ToolSequence:
        """
        Generate a complex tool sequence by combining multiple walks.

        This implements the full AutoForge sequence generation:
        1. Sample multiple sequences
        2. Merge them
        3. Add reasoning nodes
        4. Construct DAG
        """
        # Sample base sequences
        sequences = []
        for _ in range(num_base_sequences):
            seq = self.sample_sequence(max_length=max_length, min_length=min_length)
            sequences.append(seq)

        # Merge sequences
        result = sequences[0]
        for seq in sequences[1:]:
            result = self.merge_sequences(result, seq)

        # Add reasoning nodes
        if add_reasoning:
            result = self.add_reasoning_nodes(result)

        # Build DAG
        result = self.build_dag(result)

        return result

    def _extract_json_array(self, text: str) -> str:
        """Extract JSON array from text"""
        import re
        match = re.search(r'\[[\s\S]*\]', text)
        if match:
            return match.group(0)
        return "[]"
