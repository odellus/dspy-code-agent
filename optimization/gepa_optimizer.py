
```# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""GEPA optimizer compiler for DSPy TraeAgent on SWE-Bench tasks."""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import dspy
from dspy import GEPA, Prediction

from .swebench_metric import SWE BenchMetric


class TraeAgentGEPACompiler:
    """
    GEPA (Genetic-Pareto Evolution) compiler for optimizing DSPy TraeAgent.

    This compiler uses GEPA to evolve the textual components (prompts, instructions)
    of DSPy TraeAgent to improve performance on SWE-Bench software engineering tasks.
    It leverages rich textual feedback from SWE-Bench evaluation to guide the
    optimization process.
    """

    def __init__(
        self,
        metric: SWE BenchMetric,
        max_rounds: int = 10,
        population_size: int = 5,
        mutation_rate: float = 0.7,
        crossover_rate: float = 0.3,
        auto_budget: bool = True,
        max_budget: Optional[int] = None,
        track_stats: bool = True,
        verbose: bool = False,
    ):
        """
        Initialize the TraeAgent GEPA compiler.

        Args:
            metric: SWE-Bench metric for evaluation
            max_rounds: Maximum number of optimization rounds
            population_size: Size of candidate population in each round
            mutation_rate: Probability of applying mutations
            crossover_rate: Probability of applying crossover operations
            auto_budget: Whether to automatically determine evaluation budget
            max_budget: Maximum number of evaluations (when auto_budget=False)
            track_stats: Whether to track detailed optimization statistics
            verbose: Enable verbose logging
        """
        self.metric = metric
        self.max_rounds = max_rounds
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.auto_budget = auto_budget
        self.max_budget = max_budget
        self.track_stats = track_stats
        self.verbose = verbose

        # Set up logging
        self.logger = logging.getLogger(__name__)
        if verbose:
            self.logger.setLevel(logging.DEBUG)
        else:
            self.logger.setLevel(logging.INFO)

        # Optimization state
        self.optimization_history: List[Dict[str, Any]] = []
        self.best_candidate: Optional[Dict[str, Any]] = None
        self.best_score: float = 0.0

    def compile(
        self,
        student: "DSPyTraeAgent",
        trainset: List[Dict[str, Any]],
        valset: List[Dict[str, Any]],
        target_modules: Optional[List[str]] = None,
        instruction_templates: Optional[Dict[str, str]] = None,
    ) -> "DSPyTraeAgent":
        """
        Compile (optimize) the DSPy TraeAgent using GEPA.

        Args:
            student: Base DSPy TraeAgent to optimize
            trainset: Training examples for optimization
            valset: Validation examples for evaluation
            target_modules: List of modules to optimize (default: ["system_prompt", "react_agent"])
            instruction_templates: Custom instruction templates for optimization

        Returns:
            Optimized DSPy TraeAgent
        """
        if target_modules is None:
            target_modules = ["system_prompt", "react_agent"]

        if instruction_templates is None:
            instruction_templates = self._get_default_instruction_templates()

        self.logger.info("Starting GEPA optimization for DSPyTraeAgent")
        self.logger.info(f"Training set size: {len(trainset)}")
        self.logger.info(f"Validation set size: {len(valset)}")
        self.logger.info(f"Target modules: {target_modules}")
        self.logger.info(f"Max rounds: {self.max_rounds}")

        # Create GEPA optimizer
        gepa = GEPA(
            metric=self.metric,
            max_rounds=self.max_rounds,
            population_size=self.population_size,
            mutation_rate=self.mutation_rate,
            crossover_rate=self.crossover_rate,
            auto_budget=self.auto_budget,
            max_budget=self.max_budget,
            track_stats=self.track_stats,
            verbose=self.verbose,
        )

        # Prepare the student for optimization
        prepared_student = self._prepare_student_for_optimization(
            student, target_modules, instruction_templates
        )

        # Run GEPA optimization
        start_time = time.time()
        optimized_student = gepa.compile(
            student=prepared_student,
            trainset=trainset,
            valset=valset,
        )
        optimization_time = time.time() - start_time

        # Store optimization results
        self._store_optimization_results(
            optimized_student, optimization_time, target_modules
        )

        # Apply optimized instructions back to the agent
        final_agent = self._apply_optimized_instructions(
            student, optimized_student, target_modules
        )

        self.logger.info("GEPA optimization completed successfully")
        self.logger.info(f"Optimization time: {optimization_time:.2f} seconds")

        return final_agent

    def _get_default_instruction_templates(self) -> Dict[str, str]:
        """Get default instruction templates for optimization."""
        return {
            "system_prompt": """You are an AI assistant specialized for software engineering tasks.

Your primary role is to help with code analysis, debugging, refactoring, and development tasks using the available tools.

Core Capabilities:
- Analyze codebases and understand project structure
- Read, write, and edit files with precision
- Run commands and tests to verify changes
- Generate patches and diffs for code changes
- Work with various file formats including JSON, configuration files, and source code
- Use systematic thinking to break down complex problems

Key Guidelines:
1. Always start by understanding the project structure and the specific issue
2. Use the edit tool to make precise, targeted changes
3. Verify your changes by running tests or checking the code
4. Use bash commands to build, test, and validate your work
5. Think step-by-step and use sequential thinking for complex tasks
6. Only mark tasks as complete after thorough verification
7. Generate patches when required by the task

Available Tools:
- bash: Run shell commands for building, testing, and system operations
- str_replace_based_edit_tool: View, create, and edit files with precise string replacement
- json_edit_tool: Manipulate JSON configuration files
- sequentialthinking: Break down complex problems systematically
- task_done: Mark task completion only after verification

Workflow:
1. Understand the task and explore the project structure
2. Analyze the issue and plan your approach
3. Implement changes using appropriate tools
4. Test and verify your implementation
5. Generate patches if required
6. Complete the task with proper documentation

Remember: Quality and correctness are paramount. Always verify your work before finishing.""",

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

    def _prepare_student_for_optimization(
        self,
        student: "DSPyTraeAgent",
        target_modules: List[str],
        instruction_templates: Dict[str, str],
    ) -> Any:
        """
        Prepare the student agent for GEPA optimization.

        Args:
            student: Base DSPy TraeAgent
            target_modules: List of modules to optimize
            instruction_templates: Instruction templates

        Returns:
            Prepared student for optimization
        """
        # Create a wrapper class that GEPA can optimize
        class OptimizableTraeAgent(dspy.Module):
            def __init__(self, base_agent, modules_to_optimize, templates):
                super().__init__()
                self.base_agent = base_agent
                self.modules_to_optimize = modules_to_optimize
                self.templates = templates

                # Store current instructions as optimizable parameters
                for module_name in modules_to_optimize:
                    setattr(self, module_name, templates[module_name])

            def forward(self, task: str, **kwargs) -> Prediction:
                # Apply current instructions to the base agent
                if "system_prompt" in self.modules_to_optimize:
                    self.base_agent.system_prompt = self.system_prompt

                # Execute the task
                execution = self.base_agent.execute_task()

                # Return prediction with patch information
                return Prediction(
                    answer=execution.final_result,
                    patch=self._extract_patch_from_execution(execution),
                    trajectory=getattr(execution, 'trajectory', None),
                    success=execution.success,
                    execution_time=execution.execution_time
                )

            def _extract_patch_from_execution(self, execution) -> Optional[str]:
                """Extract patch content from agent execution."""
                if hasattr(execution, 'final_result') and execution.final_result:
                    result_text = execution.final_result
                    if isinstance(result_text, str):
                        # Look for patch markers
                        if "diff --git" in result_text:
                            lines = result_text.split('\n')
                            diff_lines = []
                            in_diff = False

                            for line in lines:
                                if line.startswith('diff --git'):
                                    in_diff = True
                                    diff_lines.append(line)
                                elif in_diff:
                                    if line.startswith('diff --git') and len(diff_lines) > 1:
                                        break
                                    elif line.startswith('@@') or line.startswith('+') or line.startswith('-') or line.startswith(' '):
                                        diff_lines.append(line)
                                    elif line.strip() == '' and diff_lines:
                                        diff_lines.append(line)
                                    else:
                                        break

                            return '\n'.join(diff_lines)

                return None

        return OptimizableTraeAgent(student, target_modules, instruction_templates)

    def _apply_optimized_instructions(
        self,
        original_agent: "DSPyTraeAgent",
        optimized_student: Any,
        target_modules: List[str],
    ) -> "DSPyTraeAgent":
        """
        Apply optimized instructions back to the original agent.

        Args:
            original_agent: Original DSPy TraeAgent
            optimized_student: Optimized student from GEPA
            target_modules: List of optimized modules

        Returns:
            Agent with optimized instructions applied
        """
        # Create a copy of the original agent
        optimized_agent = type(original_agent)(
            model=original_agent.model,
            max_steps=original_agent.max_steps,
            tool_names=original_agent.tool_names,
            project_path=original_agent.project_path,
            base_commit=original_agent.base_commit,
            must_patch=original_agent.must_patch,
            patch_path=original_agent.patch_path,
        )

        # Apply optimized instructions
        for module_name in target_modules:
            if hasattr(optimized_student, module_name):
                optimized_instruction = getattr(optimized_student, module_name)

                if module_name == "system_prompt":
                    optimized_agent.system_prompt = optimized_instruction
                elif module_name == "react_agent":
                    # Update the ReAct agent's signature instructions
                    if hasattr(optimized_agent, 'react_agent'):
                        signature = optimized_agent.react_agent.signature
                        signature.instructions = optimized_instruction

        return optimized_agent

    def _store_optimization_results(
        self,
        optimized_student: Any,
        optimization_time: float,
        target_modules: List[str],
    ):
        """Store optimization results for later analysis."""
        if hasattr(optimized_student, 'detailed_results'):
            detailed_results = optimized_student.detailed_results

            result_entry = {
                "optimization_time": optimization_time,
                "target_modules": target_modules,
                "detailed_results": detailed_results,
                "timestamp": time.time(),
            }

            self.optimization_history.append(result_entry)

            # Update best candidate information
            if hasattr(detailed_results, 'best_score'):
                best_score = detailed_results.best_score
                if best_score > self.best_score:
                    self.best_score = best_score
                    self.best_candidate = {
                        "score": best_score,
                        "modules_optimized": target_modules,
                        "instructions": {
                            module: getattr(optimized_student, module, None)
                            for module in target_modules
                        },
                        "optimization_time": optimization_time,
                    }

    def get_optimization_results(self, optimized_agent: Any) -> Dict[str, Any]:
        """
        Get comprehensive optimization results.

        Args:
            optimized_agent: The optimized agent from GEPA

        Returns:
            Dictionary with optimization results
        """
        results = {
            "optimization_summary": {
                "best_score": self.best_score,
                "total_evaluations": len(self.optimization_history),
                "rounds_completed": len(self.optimization_history),
                "optimization_time": sum(
                    entry.get("optimization_time", 0)
                    for entry in self.optimization_history
                ),
            },
            "best_candidate": self.best_candidate,
            "optimization_history": self.optimization_history,
        }

        # Add detailed results if available
        if hasattr(optimized_agent, 'detailed_results'):
            detailed_results = optimized_agent.detailed_results

            # Extract performance analysis
            performance_analysis = {}
            if hasattr(detailed_results, 'score_progression'):
                performance_analysis["score_progression"] = detailed_results.score_progression

            if hasattr(detailed_results, 'convergence_analysis'):
                performance_analysis["convergence_analysis"] = {
                    "converged": detailed_results.convergence_analysis.get('converged', False),
                    "rounds_to_plateau": detailed_results.convergence_analysis.get('rounds_to_plateau', None),
                }

            if hasattr(detailed_results, 'candidate_diversity'):
                performance_analysis["candidate_diversity"] = detailed_results.candidate_diversity

            results["performance_analysis"] = performance_analysis

        # Add candidate pool information
        if self.optimization_history:
            latest_results = self.optimization_history[-1]
            if 'detailed_results' in latest_results:
                results["candidate_pool"] = latest_results['detailed_results'].get('candidate_pool', [])

        return results

    def save_optimization_results(self, optimized_agent: Any, output_path: str):
        """
        Save optimization results to a JSON file.

        Args:
            optimized_agent: The optimized agent
            output_path: Path to save the results
        """
        results = self.get_optimization_results(optimized_agent)

        # Convert any non-serializable objects
        def convert_for_json(obj):
            if hasattr(obj, '__dict__'):
                return obj.__dict__
            elif isinstance(obj, (list, tuple)):
                return [convert_for_json(item) for item in obj]
            elif isinstance(obj, dict):
                return {k: convert_for_json(v) for k, v in obj.items()}
            else:
                return str(obj)

        serializable_results = convert_for_json(results)

        # Ensure output directory exists
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(serializable_results, f, indent=2, default=str)

        self.logger.info(f"Optimization results saved to: {output_path}")

    def benchmark_optimization(
        self,
        student: "DSPyTraeAgent",
        trainset: List[Dict[str, Any]],
        valset: List[Dict[str, Any]],
        num_runs: int = 3,
        target_modules: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Run multiple optimization runs for benchmarking.

        Args:
            student: Base DSPy TraeAgent
            trainset: Training examples
            valset: Validation examples
            num_runs: Number of optimization runs
            target_modules: List of modules to optimize

        Returns:
            Dictionary with benchmark results
        """
        self.logger.info(f"Starting benchmark with {num_runs} optimization runs")

        run_results = []

        for run_idx in range(num_runs):
            self.logger.info(f"Running optimization {run_idx + 1}/{num_runs}")

            # Create fresh agent for each run
            fresh_agent = type(student)(
                model=student.model,
                max_steps=student.max_steps,
                tool_names=student.tool_names,
                project_path=student.project_path,
                base_commit=student.base_commit,
                must_patch=student.must_patch,
                patch_path=student.patch_path,
            )

            # Run optimization
            optimized_agent = self.compile(
                student=fresh_agent,
                trainset=trainset,
                valset=valset,
                target_modules=target_modules,
            )

            # Get results
            results = self.get_optimization_results(optimized_agent)
            run_results.append(results)

        # Aggregate results
        aggregated_results = self._aggregate_benchmark_results(run_results)

        self.logger.info("Benchmark completed successfully")

        return {
            "individual_runs": run_results,
            "aggregated_results": aggregated_results,
            "benchmark_config": {
                "num_runs": num_runs,
                "trainset_size": len(trainset),
                "valset_size": len(valset),
                "target_modules": target_modules,
            },
        }

    def _aggregate_benchmark_results(self, run_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate results from multiple optimization runs."""
        if not run_results:
            return {}

        # Extract metrics from each run
        best_scores = []
        total_evaluations = []
        optimization_times = []
        improvements = []
        convergence_rounds = []

        for result in run_results:
            summary = result.get("optimization_summary", {})

            if "best_score" in summary:
                best_scores.append(summary["best_score"])

            if "total_evaluations" in summary:
                total_evaluations.append(summary["total_evaluations"])

            if "optimization_time" in summary:
                optimization_times.append(summary["optimization_time"])

            # Calculate improvement (assuming baseline score of 0)
            if "best_score" in summary:
                improvements.append(summary["best_score"])

            # Check convergence
            perf_analysis = result.get("performance_analysis", {})
            conv_analysis = perf_analysis.get("convergence_analysis", {})
            if conv_analysis.get("converged", False):
                convergence_rounds.append(conv_analysis.get("rounds_to_plateau", 0))

        # Calculate statistics
        def calculate_stats(values):
            if not values:
                return {"mean": 0, "std": 0, "min": 0, "max": 0}

            import statistics
            return {
                "mean": statistics.mean(values),
                "std": statistics.stdev(values) if len(values) > 1 else 0,
                "min": min(values),
                "max": max(values),
                "count": len(values),
            }

        aggregated = {
            "best_score": calculate_stats(best_scores),
            "total_evaluations": calculate_stats(total_evaluations),
            "optimization_time": calculate_stats(optimization_times),
            "improvement": calculate_stats(improvements),
            "convergence_rate": len(convergence_rounds) / len(run_results) if run_results else 0,
        }

        if convergence_rounds:
            aggregated["convergence_rounds"] = calculate_stats(convergence_rounds)

        return aggregated
