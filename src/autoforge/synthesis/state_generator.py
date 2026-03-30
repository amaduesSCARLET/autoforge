"""
State Structure Generator

Generates database schema (state structure) from tool documentation.
The state is represented as key-value pairs: S = [(K₁,V₁), (K₂,V₂), ..., (Kₙ,Vₙ)]

Reference: AutoForge Section 3.1 - Environment Synthesis
"""

import json
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from pydantic import BaseModel, Field


@dataclass
class AttributeSchema:
    """Schema for a single attribute in the state"""
    name: str
    type: str  # "str", "int", "float", "bool", "list", "dict"
    description: str
    nullable: bool = True
    default: Any = None
    constraints: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EntitySchema:
    """Schema for an entity (table) in the state database"""
    name: str
    description: str
    attributes: List[AttributeSchema]
    primary_key: str = "id"


class StateStructure(BaseModel):
    """
    The state structure of a synthesized environment.
    Modeled after VitaBench's DB class.
    """
    entities: Dict[str, EntitySchema] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    class Config:
        arbitrary_types_allowed = True


class StateStructureGenerator:
    """
    Generates state structure from tool documentation using LLM.

    The state structure defines:
    - What entities exist (users, orders, products, etc.)
    - What attributes each entity has
    - Relationships between entities
    """

    STATE_STRUCTURE_PROMPT = """You are an expert database schema designer.

Given the following tool documentation, design a state structure (database schema)
that can support all the tools' operations.

Tool Documentation:
{tool_docs}

Requirements:
1. Identify all entities that need to be tracked (e.g., users, orders, products)
2. For each entity, define its attributes with types
3. Ensure the schema supports all tool operations
4. Include foreign keys for relationships

Output the schema in JSON format:
{{
    "entities": {{
        "entity_name": {{
            "description": "...",
            "attributes": [
                {{"name": "id", "type": "str", "description": "...", "nullable": false}},
                ...
            ],
            "primary_key": "id"
        }},
        ...
    }},
    "metadata": {{
        "domain": "...",
        "version": "1.0"
    }}
}}
"""

    def __init__(self, llm_client, model_name: str = "qwen3-thinking"):
        """
        Args:
            llm_client: LLM client for generation (e.g., OpenAI API compatible)
            model_name: Name of the model to use
        """
        self.llm_client = llm_client
        self.model_name = model_name

    def generate_from_docs(self, tool_docs: str) -> StateStructure:
        """
        Generate state structure from tool documentation.

        Args:
            tool_docs: Tool documentation text or JSON

        Returns:
            StateStructure: The generated state structure
        """
        prompt = self.STATE_STRUCTURE_PROMPT.format(tool_docs=tool_docs)

        response = self.llm_client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
        )

        result_text = response.choices[0].message.content

        # Parse JSON from response
        schema_json = self._extract_json(result_text)

        return self._parse_state_structure(schema_json)

    def generate_from_vitabench_tools(self, domain: str) -> StateStructure:
        """
        Generate state structure from VitaBench domain tools.

        This method extracts tool schemas from VitaBench and uses them
        to generate a state structure.
        """
        # Import VitaBench tools
        from vita.registry import registry

        # Get environment and tools
        env_getter = registry.get_domain(domain)
        env = env_getter()

        # Extract tool documentation
        tool_docs = []
        for tool in env.tools.get_tools():
            tool_docs.append({
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
                "return_type": tool.return_type,
            })

        return self.generate_from_docs(json.dumps(tool_docs, indent=2))

    def _extract_json(self, text: str) -> Dict:
        """Extract JSON from LLM response text"""
        import re

        # Try to find JSON block
        json_match = re.search(r'```(?:json)?\s*([\s\S]*?)```', text)
        if json_match:
            json_str = json_match.group(1)
        else:
            # Try to find raw JSON
            json_match = re.search(r'\{[\s\S]*\}', text)
            if json_match:
                json_str = json_match.group(0)
            else:
                raise ValueError("No JSON found in response")

        return json.loads(json_str)

    def _parse_state_structure(self, schema_json: Dict) -> StateStructure:
        """Parse JSON schema into StateStructure"""
        entities = {}

        for entity_name, entity_data in schema_json.get("entities", {}).items():
            attributes = []
            for attr_data in entity_data.get("attributes", []):
                attr = AttributeSchema(
                    name=attr_data["name"],
                    type=attr_data["type"],
                    description=attr_data.get("description", ""),
                    nullable=attr_data.get("nullable", True),
                    default=attr_data.get("default"),
                    constraints=attr_data.get("constraints", {}),
                )
                attributes.append(attr)

            entity = EntitySchema(
                name=entity_name,
                description=entity_data.get("description", ""),
                attributes=attributes,
                primary_key=entity_data.get("primary_key", "id"),
            )
            entities[entity_name] = entity

        return StateStructure(
            entities=entities,
            metadata=schema_json.get("metadata", {}),
        )


# Predefined state structures for common domains (similar to VitaBench)
DELIVERY_STATE_STRUCTURE = StateStructure(
    entities={
        "users": EntitySchema(
            name="users",
            description="User information",
            attributes=[
                AttributeSchema("id", "str", "User ID", nullable=False),
                AttributeSchema("name", "str", "User name"),
                AttributeSchema("phone", "str", "Phone number"),
                AttributeSchema("address", "str", "Delivery address"),
                AttributeSchema("balance", "float", "Account balance"),
            ],
        ),
        "stores": EntitySchema(
            name="stores",
            description="Store/Restaurant information",
            attributes=[
                AttributeSchema("id", "str", "Store ID", nullable=False),
                AttributeSchema("name", "str", "Store name"),
                AttributeSchema("category", "str", "Food category"),
                AttributeSchema("rating", "float", "Store rating"),
                AttributeSchema("delivery_fee", "float", "Delivery fee"),
                AttributeSchema("min_order", "float", "Minimum order amount"),
                AttributeSchema("location", "dict", "Store location (lat, lng)"),
            ],
        ),
        "products": EntitySchema(
            name="products",
            description="Product/Menu items",
            attributes=[
                AttributeSchema("id", "str", "Product ID", nullable=False),
                AttributeSchema("store_id", "str", "Store ID (foreign key)"),
                AttributeSchema("name", "str", "Product name"),
                AttributeSchema("price", "float", "Product price"),
                AttributeSchema("description", "str", "Product description"),
                AttributeSchema("category", "str", "Product category"),
                AttributeSchema("available", "bool", "Is available"),
            ],
        ),
        "orders": EntitySchema(
            name="orders",
            description="User orders",
            attributes=[
                AttributeSchema("id", "str", "Order ID", nullable=False),
                AttributeSchema("user_id", "str", "User ID (foreign key)"),
                AttributeSchema("store_id", "str", "Store ID (foreign key)"),
                AttributeSchema("products", "list", "List of product IDs"),
                AttributeSchema("total_amount", "float", "Total order amount"),
                AttributeSchema("status", "str", "Order status"),
                AttributeSchema("created_at", "str", "Creation timestamp"),
            ],
        ),
    },
    metadata={"domain": "delivery", "version": "1.0"},
)
