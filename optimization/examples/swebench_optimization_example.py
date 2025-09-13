

```# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Example: GEPA optimization of DSPyTraeAgent on SWE-Bench tasks."""

import json
import logging
from pathlib import Path
from typing import List, Dict, Any

import dspy

from dspy_trae_agent.agent.dspy_trae_agent import DSPyTraeAgent
from dspy_trae_agent.optimization.swebench_metric import SWE_BenchMetric
from dspy_trae_agent.optimization.gepa_optimizer import TraeAgentGEPACompiler


def setup_logging(verbose: bool = True):
    """Set up logging for the optimization process."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def load_swebench_examples(dataset_path: str, num_examples: int = 10) -> List[Dict[str, Any]]:
    """
    Load SWE-Bench examples from dataset file.

    Args:
        dataset_path: Path to SWE-Bench dataset JSON file
        num_examples: Number of examples to load

    Returns:
        List of SWE-Bench examples
    """
    try:
        with open(dataset_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)

        # Take first num_examples examples
        examples = dataset[:num_examples]

        # Convert to format expected by our metric
        formatted_examples = []
        for example in examples:
            formatted_example = {
                "instance_id": example.get("instance_id", f"example_{len(formatted_examples)}"),
                "repo": example.get("repo", ""),
                "base_commit": example.get("base_commit", "main"),
                "problem_statement": example.get("problem_statement", ""),
                "hints": example.get("hints", []),
                "created_at": example.get("created_at", ""),
            }
            formatted_examples.append(formatted_example)

        return formatted_examples

    except Exception as e:
        print(f"Error loading dataset: {e}")
        return []


def create_sample_swebench_examples() -> List[Dict[str, Any]]:
    """
    Create sample SWE-Bench examples for testing.

    Returns:
        List of sample SWE-Bench examples
    """
    return [
        {
            "instance_id": "django__django-12345",
            "repo": "django/django",
            "base_commit": "main",
            "problem_statement": "Fix the bug in Django's ORM where related objects are not properly cached when using select_related() with nested relationships.",
            "hints": [
                "The issue occurs when using select_related() with multiple levels of relationships",
                "The cache is not being properly invalidated when related objects are modified",
                "Look at the QuerySet.select_related() method and related caching logic"
            ],
            "created_at": "2024-01-01T00:00:00Z",
        },
        {
            "instance_id": "matplotlib__matplotlib-67890",
            "repo": "matplotlib/matplotlib",
            "base_commit": "main",
            "problem_statement": "Fix the memory leak in matplotlib's animation module when creating and destroying multiple figure objects.",
            "hints": [
                "The leak occurs in the FuncAnimation class",
                "Event listeners are not being properly cleaned up",
                "Check the __del__ method and cleanup routines"
            ],
            "created_at": "2024-01-02T00:00:00Z",
        },
        {
            "instance_id": "scikit-learn__scikit-learn-54321",
            "repo": "scikit-learn/scikit-learn",
            "base_commit": "main",
            "problem_statement": "Fix the numerical instability in the LogisticRegression class when using L1 regularization with very small regularization parameters.",
            "hints": [
                "The issue is in the coordinate descent algorithm",
                "Numerical precision problems occur when C parameter is very large",
                "Consider adding numerical stability checks and fallbacks"
            ],
            "created_at": "2024-01-03T00:00:00Z",
        },
    ]


def run_basic_optimization_example():
    """Run a basic GEPA optimization example."""
    print("=" * 60)
    print("BASIC GEPA OPTIMIZATION EXAMPLE")
    print("=" * 60)

    # Create sample SWE-Bench examples
    trainset = create_sample_swebench_examples()
    valset = trainset  # Use same data for validation in this example

    print(f"Loaded {len(trainset)} SWE-Bench examples")

    # Initialize base DSPyTraeAgent
    base_agent = DSPyTraeAgent(
        model="gpt-4",  # Replace with your preferred model
        max_steps=15,
        project_path="/tmp/test_project",  # Will be created during evaluation
    )

    print("Created base DSPyTraeAgent")

    # Create SWE-Bench metric
    metric = SWE_BenchMetric(
        test_timeout=120,
        build_timeout=300,
        verbose=True,
    )

    print("Created SWE-Bench metric")

    # Create GEPA compiler
    gepa_compiler = TraeAgentGEPACompiler(
        metric=metric,
        max_rounds=5,  # Reduced for demo
        population_size=3,  # Reduced for demo
        track_stats=True,
        verbose=True,
    )

    print("Created GEPA compiler")

    # Run optimization
    print("\nStarting GEPA optimization...")
    optimized_agent = gepa_compiler.compile(
        student=base_agent,
        trainset=trainset,
        valset=valset,
        target_modules=["system_prompt", "react_agent"],
    )

    print("Optimization completed!")

    # Get and display results
    results = gepa_compiler.get_optimization_results(optimized_agent)

    print("\n" + "=" * 40)
    print("OPTIMIZATION RESULTS")
    print("=" * 40)

    if "optimization_summary" in results:
        summary = results["optimization_summary"]
        print(f"Best Score: {summary['best_score']:.3f}")
        print(f"Total Evaluations: {summary['total_evaluations']}")
        print(f"Rounds Completed: {summary['rounds_completed']}")

    if "performance_analysis" in results:
        analysis = results["performance_analysis"]
        if "total_improvement" in analysis:
            print(f"Total Improvement: {analysis['total_improvement']:.3f}")
        if "convergence_analysis" in analysis:
            conv = analysis["convergence_analysis"]
            print(f"Converged: {conv.get('converged', False)}")
            if conv.get('converged'):
                print(f"Rounds to Plateau: {conv.get('rounds_to_plateau', 'N/A')}")

    # Save results
    output_dir = Path("optimization_results")
    output_dir.mkdir(exist_ok=True)

    results_file = output_dir / "basic_optimization_results.json"
    gepa_compiler.save_optimization_results(optimized_agent, str(results_file))
    print(f"\nResults saved to: {results_file}")

    return optimized_agent, results


def run_advanced_optimization_example():
    """Run an advanced GEPA optimization example with custom configuration."""
    print("\n" + "=" * 60)
    print("ADVANCED GEPA OPTIMIZATION EXAMPLE")
    print("=" * 60)

    # Create larger sample dataset
    trainset = create_sample_swebench_examples() * 2  # Duplicate for more examples
    valset = trainset

    print(f"Loaded {len(trainset)} SWE-Bench examples")

    # Initialize base agent with custom configuration
    base_agent = DSPyTraeAgent(
        model="gpt-4",
        max_steps=20,
        tool_names=["bash", "str_replace_based_edit_tool", "json_edit_tool", "sequentialthinking", "task_done"],
    )

    # Create custom metric with longer timeouts
    metric = SWE_BenchMetric(
        test_timeout=180,
        build_timeout=600,
        verbose=True,
    )

    # Create GEPA compiler with advanced configuration
    gepa_compiler = TraeAgentGEPACompiler(
        metric=metric,
        max_rounds=8,
        population_size=5,
        mutation_rate=0.8,
        crossover_rate=0.4,
        auto_budget=False,
        max_budget=50,  # Limit total evaluations
        track_stats=True,
        verbose=True,
    )

    # Custom instruction templates
    custom_templates = {
        "system_prompt": """You are an expert software engineer specializing in debugging and optimization.

Your mission is to analyze, understand, and fix complex software issues with precision and efficiency.

Core Principles:
1. **Deep Understanding**: Thoroughly analyze the problem statement and codebase
2. **Systematic Approach**: Break down complex problems into manageable steps
3. **Quality Focus**: Ensure all changes are well-tested and documented
4. **Efficiency**: Minimize unnecessary changes while maximizing impact

Available Tools:
- bash: Execute build, test, and analysis commands
- str_replace_based_edit_tool: Make precise file modifications
- json_edit_tool: Handle configuration and data files
- sequentialthinking: Plan complex debugging strategies
- task_done: Confirm task completion after verification

Workflow:
1. **Analyze**: Understand the problem and explore the codebase
2. **Plan**: Use sequential thinking to develop a strategy
3. **Implement**: Make targeted, minimal changes
4. **Verify**: Test thoroughly to ensure correctness
5. **Document**: Provide clear explanations of changes

Remember: Your goal is to produce correct, maintainable solutions that pass all tests.""",

        "react_agent": """You are debugging a complex software issue. Think carefully about each step.

Problem-Solving Strategy:
1. **Reproduce**: First understand and reproduce the issue
2. **Investigate**: Gather information about the codebase and problem
3. **Hypothesize**: Form hypotheses about the root cause
4. **Test**: Verify hypotheses with targeted experiments
5. **Fix**: Implement the minimal necessary changes
6. **Validate**: Ensure the fix resolves the issue without side effects

Tool Usage Guidelines:
- Use bash to run tests and gather system information
- Use edit_tool to examine and modify code
- Use sequentialthinking for complex problem analysis
- Use json_edit_tool for configuration changes
- Use task_done only after thorough verification

Always prioritize:
- Correctness over speed
- Minimal changes over extensive rewrites
- Test coverage over assumptions
- Clear documentation over implicit behavior"""
    }

    print("Starting advanced GEPA optimization...")

    # Run optimization with custom configuration
    optimized_agent = gepa_compiler.compile(
        student=base_agent,
        trainset=trainset,
        valset=valset,
        target_modules=["system_prompt", "react_agent"],
        instruction_templates=custom_templates,
    )

    print("Advanced optimization completed!")

    # Get detailed results
    results = gepa_compiler.get_optimization_results(optimized_agent)

    print("\n" + "=" * 40)
    print("ADVANCED OPTIMIZATION RESULTS")
    print("=" * 40)

    # Display comprehensive results
    if "optimization_summary" in results:
        summary = results["optimization_summary"]
        print(f"Best Score: {summary['best_score']:.3f}")
        print(f"Total Evaluations: {summary['total_evaluations']}")
        print(f"Rounds Completed: {summary['rounds_completed']}")
        print(f"Optimization Time: {summary.get('optimization_time', 'N/A')} seconds")

    if "best_candidate" in results:
        best = results["best_candidate"]
        print(f"\nBest Candidate Modules: {best['modules_optimized']}")
        if "instructions" in best and "system_prompt" in best["instructions"]:
            print(f"\nOptimized System Prompt (first 200 chars):")
            print(best["instructions"]["system_prompt"][:200] + "...")

    if "performance_analysis" in results:
        analysis = results["performance_analysis"]
        if "score_progression" in analysis:
            print(f"\nScore Progression: {[f'{s:.3f}' for s in analysis['score_progression']]}")

    # Save advanced results
    output_dir = Path("optimization_results")
    output_dir.mkdir(exist_ok=True)

    results_file = output_dir / "advanced_optimization_results.json"
    gepa_compiler.save_optimization_results(optimized_agent, str(results_file))
    print(f"\nAdvanced results saved to: {results_file}")

    return optimized_agent, results


def run_benchmark_example():
    """Run a benchmark example with multiple optimization runs."""
    print("\n" + "=" * 60)
    print("BENCHMARK EXAMPLE - MULTIPLE OPTIMIZATION RUNS")
    print("=" * 60)

    # Create sample dataset
    trainset = create_sample_swebench_examples()
    valset = trainset

    print(f"Using {len(trainset)} SWE-Bench examples for benchmarking")

    # Initialize base agent
    base_agent = DSPyTraeAgent(
        model="gpt-4",
        max_steps=15,
    )

    # Create metric and compiler
    metric = SWE_BenchMetric(verbose=False)  # Reduce verbosity for benchmark
    gepa_compiler = TraeAgentGEPACompiler(
        metric=metric,
        max_rounds=3,  # Reduced for benchmark speed
        population_size=3,
        track_stats=True,
        verbose=False,  # Reduce verbosity
    )

    print("Running benchmark with 3 optimization runs...")

    # Run benchmark
    benchmark_results = gepa_compiler.benchmark_optimization(
        student=base_agent,
        trainset=trainset,
        valset=valset,
        num_runs=3,
    )

    print("Benchmark completed!")

    # Display benchmark results
    print("\n" + "=" * 40)
    print("BENCHMARK RESULTS")
    print("=" * 40)

    if "aggregated_results" in benchmark_results:
        agg = benchmark_results["aggregated_results"]

        print("Score Statistics:")
        if "best_score" in agg:
            score_stats = agg["best_score"]
            print(f"  Mean: {score_stats['mean']:.3f}")
            print(f"  Std:  {score_stats['std']:.3f}")
            print(f"  Min:  {score_stats['min']:.3f}")
            print(f"  Max:  {score_stats['max']:.3f}")

        print("\nEvaluation Statistics:")
        if "total_evaluations" in agg:
            eval_stats = agg["total_evaluations"]
            print(f"  Mean: {eval_stats['mean']:.1f}")
            print(f"  Std:  {eval_stats['std']:.1f}")
            print(f"  Min:  {eval_stats['min']}")
            print(f"  Max:  {eval_stats['max']}")

        print("\nImprovement Statistics:")
        if "improvement" in agg:
            imp_stats = agg["improvement"]
            print(f"  Mean: {imp_stats['mean']:.3f}")
            print(f"  Std:  {imp_stats['std']:.3f}")
            print(f"  Min:  {imp_stats['min']:.3f}")
            print(f"  Max:  {imp_stats['max']:.3f}")

        print(f"\nConvergence Rate: {agg.get('convergence_rate', 0):.1%}")

    # Save benchmark results
    output_dir = Path("optimization_results")
    output_dir.mkdir(exist_ok=True)

    results_file = output_dir / "benchmark_results.json"
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(benchmark_results, f, indent=2, default=str)

    print(f"\nBenchmark results saved to: {results_file}")

    return benchmark_results


def main():
    """Main function to run all optimization examples."""
    setup_logging(verbose=True)

    print("DSPy TraeAgent GEPA Optimization Examples")
    print("=" * 60)

    try:
        # Run basic optimization example
        optimized_agent_1, results_1 = run_basic_optimization_example()

        # Run advanced optimization example
        optimized_agent_2, results_2 = run_advanced_optimization_example()

        # Run benchmark example
        benchmark_results = run_benchmark_example()

        print("\n" + "=" * 60)
        print("ALL EXAMPLES COMPLETED SUCCESSFULLY")
        print("=" * 60)
        print("Check the 'optimization_results' directory for detailed results.")

    except Exception as e:
        print(f"Error running examples: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
