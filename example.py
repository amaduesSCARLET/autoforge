"""
AutoForge Usage Example

This script demonstrates the complete AutoForge pipeline:
1. Environment Synthesis
2. Tool Graph Construction
3. Tool Sequence Generation
4. Task Generation
5. ERPO Training

Usage:
    python example.py --domain delivery --num_tasks 100 --epochs 3
"""

import argparse
import json
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main(args):
    """Main training pipeline"""

    # Optional: Setup LLM client
    llm_client = None
    if args.api_key:
        from openai import OpenAI
        llm_client = OpenAI(
            api_key=args.api_key,
            base_url=args.api_base or "https://api.openai.com/v1",
        )

    # =========================================================================
    # Step 1: Environment Synthesis
    # =========================================================================
    logger.info("Step 1: Synthesizing environment...")

    from autoforge.synthesis import EnvironmentSynthesizer

    synthesizer = EnvironmentSynthesizer(llm_client=llm_client)

    if args.use_vitabench:
        # Use VitaBench as base environment
        try:
            environment = synthesizer.synthesize_from_vitabench(args.domain)
            logger.info(f"Loaded VitaBench environment: {args.domain}")
        except ImportError:
            logger.warning("VitaBench not installed, using template environment")
            environment = synthesizer.synthesize_from_docs(
                get_sample_tool_docs(args.domain)
            )
    else:
        # Generate environment from tool documentation
        tool_docs = get_sample_tool_docs(args.domain)
        environment = synthesizer.synthesize_from_docs(tool_docs)

    logger.info(f"Environment created with {len(environment.tools)} tools")

    # =========================================================================
    # Step 2: Build Tool Dependency Graph
    # =========================================================================
    logger.info("Step 2: Building tool dependency graph...")

    from autoforge.tool_graph import ToolGraph, ToolSequenceGenerator

    tool_graph = ToolGraph(llm_client=llm_client)

    # Add tools to graph
    for name, tool in environment.tools.items():
        from autoforge.tool_graph.tool_graph import ToolNode
        node = ToolNode(
            name=name,
            description=tool.description,
            input_schema=tool.parameters,
            output_schema={"type": "string"},
            tool_type=tool.tool_type.value,
        )
        tool_graph.add_node(node)

    # Build edges based on tool compatibility
    tool_graph.build_edges(use_llm=llm_client is not None)
    logger.info(f"Tool graph built with {len(tool_graph.nodes)} nodes")

    # =========================================================================
    # Step 3: Generate Tool Sequences
    # =========================================================================
    logger.info("Step 3: Generating tool sequences...")

    sequence_generator = ToolSequenceGenerator(
        tool_graph,
        llm_client=llm_client,
    )

    tool_sequences = []
    for i in range(args.num_tasks):
        # Generate complex sequences
        seq = sequence_generator.generate_complex_sequence(
            num_base_sequences=2,
            max_length=args.max_sequence_length,
            min_length=3,
            add_reasoning=True,
        )
        tool_sequences.append(seq)

    logger.info(f"Generated {len(tool_sequences)} tool sequences")

    # =========================================================================
    # Step 4: Generate Training Tasks
    # =========================================================================
    logger.info("Step 4: Generating training tasks...")

    from autoforge.task_gen import TaskGenerator

    task_generator = TaskGenerator(
        environment,
        llm_client=llm_client,
    )

    tasks = task_generator.generate_batch(tool_sequences)
    logger.info(f"Generated {len(tasks)} training tasks")

    # Save tasks
    from autoforge.task_gen.task_generator import save_tasks
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_tasks(tasks, str(output_dir / "tasks.json"))

    # =========================================================================
    # Step 5: ERPO Training
    # =========================================================================
    if args.train:
        logger.info("Step 5: Starting ERPO training...")

        from autoforge.erpo import ERPO, ERPOConfig

        config = ERPOConfig(
            policy_model=args.policy_model,
            user_model=args.user_model,
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            group_size=args.group_size,
            meu_enabled=args.enable_meu,
            interleaved_thinking=args.enable_thinking,
            environment_level_normalization=True,
            output_dir=str(output_dir),
        )

        erpo = ERPO(
            config=config,
            environment=environment,
            llm_client=llm_client,
        )

        # Train
        results = erpo.train(tasks[:args.train_tasks])

        logger.info(f"Training complete: {results}")

        # Evaluate
        eval_results = erpo.evaluate(tasks[args.train_tasks:args.train_tasks + 50])
        logger.info(f"Evaluation results: {eval_results}")

    logger.info("AutoForge pipeline complete!")


def get_sample_tool_docs(domain: str) -> str:
    """Get sample tool documentation for a domain"""

    if domain == "delivery":
        return json.dumps([
            {
                "name": "search_stores",
                "description": "Search for restaurants/stores near a location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query"},
                        "location": {"type": "string", "description": "Location"},
                        "category": {"type": "string", "description": "Food category"},
                    },
                    "required": ["location"],
                },
                "returns": {"type": "array", "items": {"type": "object"}},
                "type": "read",
            },
            {
                "name": "get_store_products",
                "description": "Get products/menu items from a store",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "store_id": {"type": "string", "description": "Store ID"},
                    },
                    "required": ["store_id"],
                },
                "returns": {"type": "array", "items": {"type": "object"}},
                "type": "read",
            },
            {
                "name": "create_order",
                "description": "Create a new delivery order",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "user_id": {"type": "string"},
                        "store_id": {"type": "string"},
                        "product_ids": {"type": "array", "items": {"type": "string"}},
                        "address": {"type": "string"},
                    },
                    "required": ["user_id", "store_id", "product_ids"],
                },
                "returns": {"type": "object"},
                "type": "write",
            },
            {
                "name": "pay_order",
                "description": "Pay for an order",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string"},
                        "payment_method": {"type": "string"},
                    },
                    "required": ["order_id"],
                },
                "returns": {"type": "object"},
                "type": "write",
            },
            {
                "name": "cancel_order",
                "description": "Cancel an existing order",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": ["order_id"],
                },
                "returns": {"type": "object"},
                "type": "write",
            },
            {
                "name": "get_order_status",
                "description": "Get the status of an order",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string"},
                    },
                    "required": ["order_id"],
                },
                "returns": {"type": "object"},
                "type": "read",
            },
        ], indent=2)

    else:
        return json.dumps([
            {
                "name": "search",
                "description": "Search for items",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
                "type": "read",
            },
            {
                "name": "get_details",
                "description": "Get item details",
                "parameters": {"type": "object", "properties": {"id": {"type": "string"}}},
                "type": "read",
            },
            {
                "name": "create",
                "description": "Create a new item",
                "parameters": {"type": "object", "properties": {"data": {"type": "object"}}},
                "type": "write",
            },
        ], indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AutoForge Training Script")

    # Environment settings
    parser.add_argument("--domain", type=str, default="delivery", help="Domain name")
    parser.add_argument("--use-vitabench", action="store_true",
                       help="Use VitaBench environment")

    # Task generation settings
    parser.add_argument("--num-tasks", type=int, default=100,
                       help="Number of tasks to generate")
    parser.add_argument("--max-sequence-length", type=int, default=8,
                       help="Maximum tool sequence length")

    # Training settings
    parser.add_argument("--train", action="store_true", help="Run training")
    parser.add_argument("--train-tasks", type=int, default=80,
                       help="Number of tasks for training")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--group-size", type=int, default=8,
                       help="Samples per task for GRPO")

    # Model settings
    parser.add_argument("--policy-model", type=str,
                       default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--user-model", type=str,
                       default="Qwen/Qwen2.5-7B-Instruct")

    # ERPO features
    parser.add_argument("--enable-meu", action="store_true",
                       help="Enable Masked Erroneous User")
    parser.add_argument("--enable-thinking", action="store_true",
                       help="Enable Interleaved Thinking")

    # API settings
    parser.add_argument("--api-key", type=str, help="LLM API key")
    parser.add_argument("--api-base", type=str, help="LLM API base URL")

    # Output
    parser.add_argument("--output-dir", type=str, default="./outputs",
                       help="Output directory")

    args = parser.parse_args()
    main(args)
