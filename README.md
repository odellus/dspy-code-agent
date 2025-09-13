# Install the package
pip install dspy-trae-agent

# Or install from source
git clone https://github.com/your-repo/dspy-trae-agent.git
cd dspy-trae-agent
pip install -e .
```

## Quick Start

### Basic Agent Usage

```python
from dspy_trae_agent import DSPyTraeAgent

# Create agent
agent = DSPyTraeAgent(
    model="gpt-4",
    max_steps=15,
    project_path="/path/to/your/project",
)

# Execute a task
agent.new_task("Fix the memory leak in the animation module")
execution = agent.execute_task()

print(f"Task completed: {execution.success}")
print(f"Result: {execution.final_result}")
```

### GEPA Optimization

```python
from dspy_trae_agent import DSPyTraeAgent, SWE_BenchMetric, TraeAgentGEPACompiler

# Create base agent
base_agent = DSPyTraeAgent(model="gpt-4", max_steps=15)

# Create SWE-Bench metric
metric = SWE_BenchMetric(
    test_timeout=120,
    build_timeout=300,
    verbose=True,
)

# Create GEPA compiler
gepa_compiler = TraeAgentGEPACompiler(
    metric=metric,
    max_rounds=5,
    population_size=3,
    track_stats=True,
    verbose=True,
)

# Load SWE-Bench examples
trainset = load_swebench_examples("swebench_dataset.json", num_examples=10)

# Run optimization
optimized_agent = gepa_compiler.compile(
    student=base_agent,
    trainset=trainset,
    valset=trainset,
)

# Get optimization results
results = gepa_compiler.get_optimization_results(optimized_agent)
print(f"Best score: {results['optimization_summary']['best_score']:.3f}")
```

## Architecture

### Core Components

```
dspy_trae_agent/
├── agent/                      # Agent implementations
│   ├── base_agent.py          # DSPyBaseAgent - Generic agent functionality
│   └── dspy_trae_agent.py     # DSPyTraeAgent - Software engineering specialization
├── tools/                      # Tool implementations
│   ├── bash_tool.py           # Shell command execution
│   ├── edit_tool.py           # File manipulation
│   ├── json_edit_tool.py      # JSON configuration
│   ├── sequential_thinking_tool.py  # Advanced reasoning
│   ├── task_done_tool.py      # Task completion
│   └── dspy_tools.py          # Tool registry and factory
├── utils/                      # Utility classes
│   ├── config.py              # Configuration management
│   ├── trajectory_recorder.py # Execution tracking
│   └── cli_console.py         # CLI interface
└── optimization/              # GEPA optimization components
    ├── swebench_metric.py     # SWE-Bench evaluation metric
    ├── gepa_optimizer.py      # GEPA compiler
    └── examples/              # Usage examples
```

### Design Principles

1. **Native DSPy Integration**: All components are designed as DSPy modules for optimizer compatibility
2. **Type Safety**: Comprehensive type hints throughout the codebase
3. **Error Handling**: Robust error handling with clear, actionable messages
4. **Configurability**: Extensive configuration options for different use cases
5. **Extensibility**: Clean interfaces for customization and extension

## GEPA Optimization

### What is GEPA?

GEPA (Genetic-Pareto Evolution) is a reflective optimizer that evolves textual components (prompts, instructions) of AI systems. It uses rich textual feedback from evaluation to guide improvements, maintaining a Pareto frontier of candidates for robust optimization.

### Key Benefits

- **Reflective Evolution**: Uses LLM-based reflection to generate improvements
- **Rich Feedback**: Leverages detailed textual feedback beyond scalar scores
- **Pareto Optimization**: Maintains diverse candidate strategies
- **Domain Adaptation**: Adapts to specific software engineering challenges

### Optimization Workflow

1. **Initialization**: Create initial candidate population
2. **Evaluation**: Assess candidates on SWE-Bench tasks
3. **Selection**: Choose best candidates using Pareto frontier
4. **Mutation**: Generate new instructions via LLM reflection
5. **Crossover**: Combine successful strategies
6. **Iteration**: Repeat until convergence or budget exhausted

## SWE-Bench Integration

### Metric Features

The `SWE_BenchMetric` provides comprehensive evaluation:

- **Repository Management**: Automatic cloning and checkout
- **Patch Application**: Git-based patch application
- **Test Execution**: Intelligent test command detection
- **Result Analysis**: Detailed pass/fail parsing
- **Feedback Generation**: Rich textual feedback for optimization

### Evaluation Process

```python
# Example evaluation flow
metric = SWE_BenchMetric()

# Agent generates patch
prediction = agent.execute_task()

# Metric evaluates patch
result = metric(example, prediction)

# Result contains:
# - score: Scalar performance score
# - feedback: Detailed textual feedback
# - details: Comprehensive evaluation details
```

## Configuration

### Agent Configuration

```python
from dspy_trae_agent.utils.config import DSPyTraeAgentConfig, ModelConfig

# Detailed configuration
config = DSPyTraeAgentConfig(
    model=ModelConfig(
        model="gpt-4",
        model_provider="openai",
        temperature=0.7,
        max_tokens=4000,
    ),
    max_steps=15,
    tools=["bash", "str_replace_based_edit_tool", "json_edit_tool", "sequentialthinking", "task_done"],
)

agent = DSPyTraeAgent(**config.__dict__)
```

### Optimization Configuration

```python
# Advanced GEPA configuration
gepa_compiler = TraeAgentGEPACompiler(
    metric=metric,
    max_rounds=10,
    population_size=5,
    mutation_rate=0.7,
    crossover_rate=0.3,
    auto_budget=True,
    max_budget=None,
    track_stats=True,
    verbose=True,
)
```

## Examples

### Basic Software Engineering Task

```python
from dspy_trae_agent import DSPyTraeAgent

# Initialize agent
agent = DSPyTraeAgent(
    model="gpt-4",
    max_steps=20,
    project_path="./my-project",
)

# Fix a bug
agent.new_task("Fix the SQL injection vulnerability in the user authentication module")
execution = agent.execute_task()

if execution.success:
    print("Bug fixed successfully!")
    print(f"Changes: {execution.final_result}")
else:
    print("Task failed:", execution.final_result)
```

### Optimized Agent for SWE-Bench

```python
from dspy_trae_agent import DSPyTraeAgent, SWE_BenchMetric, TraeAgentGEPACompiler

# Load SWE-Bench dataset
trainset = load_swebench_examples("swebench_train.json", num_examples=100)
valset = load_swebench_examples("swebench_val.json", num_examples=50)

# Create optimization pipeline
base_agent = DSPyTraeAgent(model="gpt-4", max_steps=15)
metric = SWE_BenchMetric(verbose=True)
compiler = TraeAgentGEPACompiler(metric=metric, max_rounds=8)

# Run optimization
optimized_agent = compiler.compile(
    student=base_agent,
    trainset=trainset,
    valset=valset,
    target_modules=["system_prompt", "react_agent"],
)

# Use optimized agent
results = []
for task in valset[:10]:  # Test on subset
    optimized_agent.new_task(task["problem_statement"])
    execution = optimized_agent.execute_task()
    results.append(execution.success)

print(f"Success rate: {sum(results) / len(results) * 100:.1f}%")
```

## Advanced Usage

### Custom Instruction Templates

```python
# Domain-specific instruction templates
custom_templates = {
    "system_prompt": """You are an expert Django developer specializing in security and performance optimization.

Your mission is to analyze, understand, and fix complex Django issues with precision and efficiency.

Core Principles:
1. **Security First**: Always consider security implications of changes
2. **Performance Focus**: Optimize for both speed and memory usage
3. **Best Practices**: Follow Django conventions and patterns
4. **Testing**: Ensure all changes are properly tested

Available Tools:
- bash: Run Django management commands and tests
- edit_tool: Modify Django models, views, and templates
- json_edit_tool: Handle Django settings and configuration
- sequentialthinking: Plan complex debugging strategies
- task_done: Confirm task completion after verification

Remember: Your goal is to produce secure, performant, and maintainable Django solutions.""",
}

# Use with optimization
optimized_agent = compiler.compile(
    student=base_agent,
    trainset=trainset,
    valset=valset,
    instruction_templates=custom_templates,
)
```

### Benchmarking

```python
# Run multiple optimization runs
benchmark_results = compiler.benchmark_optimization(
    student=base_agent,
    trainset=trainset,
    valset=valset,
    num_runs=5,
)

# Analyze results
aggregated = benchmark_results["aggregated_results"]
print(f"Mean best score: {aggregated['best_score']['mean']:.3f}")
print(f"Convergence rate: {aggregated['convergence_rate']:.1%}")
```

## Performance Tips

### Optimization Best Practices

1. **Start Small**: Begin with small datasets and minimal configurations
2. **Monitor Progress**: Use verbose logging to understand optimization behavior
3. **Adjust Parameters**: Tune mutation rates, population sizes based on convergence
4. **Use Custom Templates**: Domain-specific instructions often yield better results
5. **Benchmark Systematically**: Run multiple optimizations for statistical significance

### Resource Management

```python
# Memory-efficient configuration
gepa_compiler = TraeAgentGEPACompiler(
    metric=metric,
    max_rounds=5,        # Fewer rounds
    population_size=3,   # Smaller population
    auto_budget=False,
    max_budget=15,       # Limit evaluations
    verbose=False,       # Reduce logging overhead
)
```

## Troubleshooting

### Common Issues

**Repository Cloning Failures**
```python
# Ensure git is available and check network
import subprocess
subprocess.run(["git", "--version"], check=True)
```

**Test Timeouts**
```python
# Increase timeouts for complex projects
metric = SWE_BenchMetric(
    test_timeout=600,    # 10 minutes
    build_timeout=1200,  # 20 minutes
)
```

**Memory Issues**
```python
# Reduce population size
gepa_compiler = TraeAgentGEPACompiler(
    metric=metric,
    max_rounds=3,
    population_size=2,  # Minimal population
)
```

### Debug Mode

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# Enable detailed logging
gepa_compiler = TraeAgentGEPACompiler(
    metric=metric,
    verbose=True,
    track_stats=True,
)
```

## Contributing

We welcome contributions! Please see our contributing guidelines for details.

### Development Setup

```bash
# Clone the repository
git clone https://github.com/your-repo/dspy-trae-agent.git
cd dspy-trae-agent

# Install in development mode
pip install -e ".[dev]"

# Run tests
python -m pytest tests/

# Run optimization examples
python optimization/examples/swebench_optimization_example.py
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use DSPy TraeAgent in your research, please cite:

```bibtex
@software{dspy_trae_agent,
  title={DSPy TraeAgent: A DSPy-based Implementation for Software Engineering Tasks},
  author={Your Name},
  year={2024},
  url={https://github.com/your-repo/dspy-trae-agent},
}
```

## Acknowledgments

- [DSPy](https://github.com/stanfordnlp/dspy) for the powerful optimization framework
- [SWE-Bench](https://swebench.com/) for the software engineering benchmark
- [GEPA](https://github.com/gepa-ai/gepa) for the reflective optimization algorithm
- The original trae-agent for inspiration and architectural guidance

## Support

- **Documentation**: [Full Documentation](https://dspy-trae-agent.readthedocs.io/)
- **Issues**: [GitHub Issues](https://github.com/your-repo/dspy-trae-agent/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-repo/dspy-trae-agent/discussions)

---

DSPy TraeAgent - Bringing the power of DSPy optimization to software engineering agents.