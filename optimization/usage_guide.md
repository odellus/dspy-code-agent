from dspy_trae_agent.agent.dspy_trae_agent import DSPyTraeAgent
from dspy_trae_agent.optimization.gepa_optimizer import TraeAgentGEPACompiler
from dspy_trae_agent.optimization.swebench_metric import SWE_BenchMetric

# Create base agent
base_agent = DSPyTraeAgent(
    model="gpt-4",
    max_steps=15,
)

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
    valset=trainset,  # Use same data for validation
)

# Get results
results = gepa_compiler.get_optimization_results(optimized_agent)
print(f"Best score: {results['optimization_summary']['best_score']}")
```

### 2. Advanced Configuration

```python
# Custom instruction templates
custom_templates = {
    "system_prompt": """You are an expert software engineer specializing in debugging and optimization.
Your mission is to analyze, understand, and fix complex software issues with precision and efficiency.""",

    "react_agent": """You are debugging a complex software issue. Think carefully about each step.
Problem-Solving Strategy:
1. **Reproduce**: First understand and reproduce the issue
2. **Investigate**: Gather information about the codebase and problem
3. **Hypothesize**: Form hypotheses about the root cause
4. **Test**: Verify hypotheses with targeted experiments
5. **Fix**: Implement the minimal necessary changes
6. **Validate**: Ensure the fix resolves the issue without side effects"""
}

# Advanced GEPA configuration
gepa_compiler = TraeAgentGEPACompiler(
    metric=metric,
    max_rounds=10,
    population_size=5,
    mutation_rate=0.8,
    crossover_rate=0.4,
    auto_budget=False,
    max_budget=100,
    track_stats=True,
    verbose=True,
)

# Run optimization with custom configuration
optimized_agent = gepa_compiler.compile(
    student=base_agent,
    trainset=trainset,
    valset=valset,
    target_modules=["system_prompt", "react_agent"],
    instruction_templates=custom_templates,
)
```

## Detailed Configuration

### SWE-Bench Metric Configuration

The `SWE_BenchMetric` class provides comprehensive evaluation:

```python
metric = SWE_BenchMetric(
    swebench_path="/path/to/swebench/scripts",  # Optional: custom SWE-Bench path
    test_timeout=300,          # Timeout for test execution (seconds)
    build_timeout=600,         # Timeout for build commands (seconds)
    verbose=True,             # Enable detailed logging
)
```

**Key Features:**
- **Repository Setup**: Automatically clones and checks out repositories
- **Patch Application**: Applies generated patches using git
- **Test Execution**: Runs appropriate test commands based on project structure
- **Result Parsing**: Extracts pass/fail counts from test output
- **Feedback Generation**: Creates detailed textual feedback for optimization

### GEPA Compiler Configuration

The `TraeAgentGEPACompiler` offers extensive configuration options:

```python
gepa_compiler = TraeAgentGEPACompiler(
    metric=metric,                    # SWE-Bench metric instance
    max_rounds=10,                   # Maximum optimization rounds
    population_size=5,               # Size of candidate population
    mutation_rate=0.7,               # Probability of mutation
    crossover_rate=0.3,              # Probability of crossover
    auto_budget=True,                # Automatically determine budget
    max_budget=None,                 # Manual budget limit
    track_stats=True,                # Track detailed statistics
    verbose=True,                    # Enable verbose logging
)
```

**Optimization Parameters:**
- `max_rounds`: Number of evolutionary iterations
- `population_size`: Number of candidates in each generation
- `mutation_rate`: Probability of applying mutations
- `crossover_rate`: Probability of crossover operations
- `auto_budget`: Whether to automatically determine evaluation budget
- `max_budget`: Maximum number of evaluations (when auto_budget=False)

### Target Modules

Specify which components of the agent to optimize:

```python
target_modules = [
    "system_prompt",     # Overall agent instructions
    "react_agent",       # Reasoning and tool usage strategies
    # Add more modules as needed
]
```

**Available Modules:**
- `system_prompt`: High-level agent instructions and guidelines
- `react_agent`: Tool selection, reasoning strategies, and step planning

## Data Preparation

### SWE-Bench Dataset Format

The optimization system expects SWE-Bench examples in this format:

```python
example = {
    "instance_id": "django__django-12345",      # Unique identifier
    "repo": "django/django",                    # GitHub repository
    "base_commit": "main",                      # Base commit hash
    "problem_statement": "Fix the bug in Django's ORM...",  # Task description
    "hints": [                                  # Optional hints
        "The issue occurs when using select_related()",
        "Look at the QuerySet.select_related() method"
    ],
    "created_at": "2024-01-01T00:00:00Z",       # Creation timestamp
}
```

### Loading Data

#### From JSON File

```python
import json

def load_swebench_examples(dataset_path: str, num_examples: int = 10) -> List[Dict]:
    with open(dataset_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    examples = dataset[:num_examples]

    # Format for optimization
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

# Usage
trainset = load_swebench_examples("swebench_dataset.json", num_examples=50)
valset = load_swebench_examples("swebench_val.json", num_examples=20)
```

#### Creating Sample Data

```python
def create_sample_examples() -> List[Dict]:
    return [
        {
            "instance_id": "django__django-12345",
            "repo": "django/django",
            "base_commit": "main",
            "problem_statement": "Fix the bug in Django's ORM where related objects are not properly cached when using select_related() with nested relationships.",
            "hints": [
                "The issue occurs when using select_related() with multiple levels of relationships",
                "The cache is not being properly invalidated when related objects are modified"
            ],
            "created_at": "2024-01-01T00:00:00Z",
        },
        # Add more examples...
    ]
```

## Optimization Process

### Understanding the Optimization Flow

1. **Initialization**: GEPA creates initial candidate population
2. **Evaluation**: Each candidate is evaluated on SWE-Bench tasks
3. **Selection**: Best candidates selected based on Pareto frontier
4. **Mutation**: LLM-based reflection generates new instructions
5. **Crossover**: Combines successful strategies from different candidates
6. **Iteration**: Process repeats until budget exhausted or convergence

### Monitoring Progress

The optimization process provides detailed feedback:

```python
# During optimization, you'll see output like:
"""
Starting GEPA optimization for DSPyTraeAgent
Training set size: 10
Validation set size: 10
Target modules: ['system_prompt', 'react_agent']
Max rounds: 5

Round 1/5:
  Evaluating 5 candidates...
  Candidate 1/5: Score 0.250
  Candidate 2/5: Score 0.400
  Candidate 3/5: Score 0.350
  Candidate 4/5: Score 0.450
  Candidate 5/5: Score 0.300
  Best score this round: 0.450

Round 2/5:
  Applying mutations to best candidates...
  Evaluating 5 candidates...
  Candidate 1/5: Score 0.500
  Candidate 2/5: Score 0.475
  Candidate 3/5: Score 0.525
  Candidate 4/5: Score 0.450
  Candidate 5/5: Score 0.400
  Best score this round: 0.525

...
"""
```

### Accessing Detailed Results

```python
# Get comprehensive optimization results
results = gepa_compiler.get_optimization_results(optimized_agent)

# Access different result categories
optimization_summary = results["optimization_summary"]
best_candidate = results["best_candidate"]
performance_analysis = results["performance_analysis"]
candidate_pool = results["candidate_pool"]

# Print key metrics
print(f"Best Score: {optimization_summary['best_score']:.3f}")
print(f"Total Evaluations: {optimization_summary['total_evaluations']}")
print(f"Rounds Completed: {optimization_summary['rounds_completed']}")
print(f"Optimization Time: {optimization_summary.get('optimization_time', 'N/A')} seconds")

# Analyze performance progression
if "score_progression" in performance_analysis:
    print(f"Score progression: {performance_analysis['score_progression']}")

# Check convergence
if "convergence_analysis" in performance_analysis:
    conv_analysis = performance_analysis["convergence_analysis"]
    print(f"Converged: {conv_analysis.get('converged', False)}")
    if conv_analysis.get('converged'):
        print(f"Rounds to Plateau: {conv_analysis.get('rounds_to_plateau')}")
```

## Advanced Usage

### Custom Instruction Templates

Create domain-specific instruction templates:

```python
custom_templates = {
    "system_prompt": """You are an expert {domain} engineer specializing in {specialization}.

Your mission is to {primary_goal} with precision and efficiency.

Core Principles:
1. **{principle_1}**: {principle_1_description}
2. **{principle_2}**: {principle_2_description}
3. **{principle_3}**: {principle_3_description}

Available Tools:
- {tool_1}: {tool_1_description}
- {tool_2}: {tool_2_description}
- {tool_3}: {tool_3_description}

Workflow:
1. **{step_1}**: {step_1_description}
2. **{step_2}**: {step_2_description}
3. **{step_3}**: {step_3_description}
4. **{step_4}**: {step_4_description}
5. **{step_5}**: {step_5_description}

Remember: {closing_reminder}""",

    "react_agent": """You are solving a {problem_type} problem. Think carefully about each step.

{problem_solving_strategy}

Tool Usage Guidelines:
- {tool_1_guideline}
- {tool_2_guideline}
- {tool_3_guideline}

Always prioritize:
- {priority_1}
- {priority_2}
- {priority_3}
- {priority_4}"""
}

# Use with domain-specific parameters
domain_specific_templates = {
    "system_prompt": custom_templates["system_prompt"].format(
        domain="web development",
        specialization="Django framework",
        primary_goal="debug and fix web application issues",
        principle_1="Deep Understanding",
        principle_1_description="Thoroughly analyze the problem and codebase",
        principle_2="Systematic Approach",
        principle_2_description="Break down complex problems into manageable steps",
        principle_3="Quality Focus",
        principle_3_description="Ensure all changes are well-tested and documented",
        tool_1="bash",
        tool_1_description="Execute Django management commands and tests",
        tool_2="edit_tool",
        tool_2_description="Modify Django models, views, and templates",
        tool_3="json_edit_tool",
        tool_3_description="Handle Django settings and configuration",
        step_1="Analyze",
        step_1_description="Understand the Django issue and explore the codebase",
        step_2="Plan",
        step_2_description="Use sequential thinking to develop a debugging strategy",
        step_3="Implement",
        step_3_description="Make targeted changes to Django code",
        step_4="Test",
        step_4_description="Run Django tests to verify the fix",
        step_5="Document",
        step_5_description="Provide clear explanations of the changes made",
        closing_reminder="Your goal is to produce correct, maintainable Django solutions that pass all tests."
    ),
    # ... format react_agent template similarly
}
```

### Benchmarking Multiple Runs

```python
# Run multiple optimization runs for statistical analysis
benchmark_results = gepa_compiler.benchmark_optimization(
    student=base_agent,
    trainset=trainset,
    valset=valset,
    num_runs=5,  # Number of optimization runs
)

# Access aggregated statistics
aggregated_results = benchmark_results["aggregated_results"]

# Print benchmark summary
print("Benchmark Results:")
print(f"Mean Best Score: {aggregated_results['best_score']['mean']:.3f}")
print(f"Score Std Dev: {aggregated_results['best_score']['std']:.3f}")
print(f"Mean Evaluations: {aggregated_results['total_evaluations']['mean']:.1f}")
print(f"Convergence Rate: {aggregated_results['convergence_rate']:.1%}")
```

### Working with Real SWE-Bench Data

For production use with actual SWE-Bench datasets:

```python
# Download SWE-Bench dataset (example)
import requests

def download_swebench_dataset(split: str = "dev") -> str:
    """Download SWE-Bench dataset from Hugging Face."""
    url = f"https://huggingface.co/datasets/princeton-nlp/SWE-Bench/resolve/main/swebench_{split}.json"
    response = requests.get(url)
    response.raise_for_status()
    
    dataset_path = f"swebench_{split}.json"
    with open(dataset_path, 'w', encoding='utf-8') as f:
        f.write(response.text)
    
    return dataset_path

# Load and process real dataset
dataset_path = download_swebench_dataset("dev")
trainset = load_swebench_examples(dataset_path, num_examples=100)

# For validation, use a different split
val_path = download_swebench_dataset("test")
valset = load_swebench_examples(val_path, num_examples=50)
```

## Troubleshooting

### Common Issues

#### 1. Repository Cloning Failures
```python
# Ensure git is available and network connectivity
import subprocess
subprocess.run(["git", "--version"], check=True)

# Test repository access
repo_url = "https://github.com/django/django.git"
result = subprocess.run(["git", "ls-remote", repo_url], capture_output=True, text=True)
if result.returncode != 0:
    print(f"Repository access failed: {result.stderr}")
```

#### 2. Test Execution Timeouts
```python
# Increase timeouts for complex projects
metric = SWE_BenchMetric(
    test_timeout=600,    # 10 minutes
    build_timeout=1200,  # 20 minutes
    verbose=True,
)
```

#### 3. Memory Issues
```python
# Reduce population size for memory-constrained environments
gepa_compiler = TraeAgentGEPACompiler(
    metric=metric,
    max_rounds=5,
    population_size=3,  # Smaller population
    track_stats=True,
    verbose=True,
)
```

#### 4. Optimization Convergence Issues
```python
# Adjust mutation and crossover rates
gepa_compiler = TraeAgentGEPACompiler(
    metric=metric,
    max_rounds=15,        # More rounds
    population_size=7,   # Larger population
    mutation_rate=0.8,   # Higher mutation rate
    crossover_rate=0.5,  # Higher crossover rate
    track_stats=True,
    verbose=True,
)
```

### Debugging Optimization

Enable detailed logging and save intermediate results:

```python
import logging

# Set up detailed logging
logging.basicConfig(level=logging.DEBUG)

# Create compiler with detailed tracking
gepa_compiler = TraeAgentGEPACompiler(
    metric=metric,
    max_rounds=5,
    population_size=3,
    track_stats=True,
    verbose=True,
)

# Run optimization and save all results
optimized_agent = gepa_compiler.compile(
    student=base_agent,
    trainset=trainset,
    valset=valset,
)

# Save comprehensive results
results = gepa_compiler.get_optimization_results(optimized_agent)
gepa_compiler.save_optimization_results(optimized_agent, "detailed_optimization_results.json")
```

## Performance Tips

### 1. Dataset Selection
- Use diverse examples covering different types of software issues
- Balance between simple and complex tasks
- Include examples from different programming languages and frameworks

### 2. Resource Management
- Monitor memory usage during optimization
- Use appropriate timeouts based on project complexity
- Consider parallel evaluation if resources allow

### 3. Optimization Strategy
- Start with smaller datasets for quick iteration
- Gradually increase complexity and dataset size
- Monitor convergence and adjust parameters accordingly

### 4. Result Analysis
- Analyze failed optimizations to understand patterns
- Use benchmarking to establish baseline performance
- Track improvements over multiple optimization runs

## Integration with Existing Workflows

### 1. Continuous Integration
```python
# Integrate optimization into CI/CD pipeline
def run_ci_optimization():
    base_agent = DSPyTraeAgent(model="gpt-4", max_steps=10)
    metric = SWE_BenchMetric(verbose=False)
    
    gepa_compiler = TraeAgentGEPACompiler(
        metric=metric,
        max_rounds=3,  # Quick optimization for CI
        population_size=3,
        verbose=False,
    )
    
    # Use small, fast-evaluating dataset
    trainset = load_swebench_examples("ci_dataset.json", num_examples=5)
    
    optimized_agent = gepa_compiler.compile(
        student=base_agent,
        trainset=trainset,
        valset=trainset,
    )
    
    return optimized_agent
```

### 2. Model Deployment
```python
# Save optimized agent for deployment
def save_optimized_agent(optimized_agent, path: str):
    """Save optimized agent configuration."""
    import pickle
    
    agent_config = {
        "system_prompt": optimized_agent.system_prompt,
        "model": optimized_agent.model,
        "max_steps": optimized_agent.max_steps,
        "tool_names": optimized_agent.tool_names,
    }
    
    with open(path, 'wb') as f:
        pickle.dump(agent_config, f)

# Load optimized agent
def load_optimized_agent(path: str) -> DSPyTraeAgent:
    """Load optimized agent configuration."""
    import pickle
    
    with open(path, 'rb') as f:
        config = pickle.load(f)
    
    return DSPyTraeAgent(**config)
```

## Best Practices

### 1. Start Small
- Begin with simple examples and small datasets
- Gradually increase complexity as you understand the system
- Use the provided examples as starting points

### 2. Monitor Progress
- Enable verbose logging during development
- Save and analyze optimization results
- Track performance metrics over time

### 3. Iterate and Improve
- Use benchmarking to compare different configurations
- Analyze failed optimizations to identify patterns
- Continuously refine instruction templates and parameters

### 4. Document Everything
- Keep track of optimization configurations and results
- Document successful strategies and patterns
- Share findings with your team

## Conclusion

The GEPA optimization system for DSPy TraeAgent provides a powerful framework for improving agent performance on SWE-Bench software engineering tasks. By leveraging reflective prompt evolution and rich textual feedback, the system can discover effective instruction strategies that significantly enhance agent capabilities.

Key takeaways:
- **Start with the basic examples** to understand the workflow
- **Use custom instruction templates** for domain-specific optimization
- **Monitor and analyze results** to guide improvements
- **Benchmark systematically** to measure progress
- **Iterate continuously** to achieve optimal performance

With proper configuration and usage, the GEPA optimizer can substantially improve your DSPy TraeAgent's performance on real-world software engineering tasks.