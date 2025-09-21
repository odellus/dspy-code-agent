"""Test module for DSPy trae-agent optimization components."""

import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

from dspy import Prediction

from ..agent.dspy_trae_agent import DSPyTraeAgent
from .gepa_optimizer import TraeAgentGEPACompiler
from .swebench_metric import SWE_BenchMetric


class MockPrediction:
    """Mock prediction for testing purposes."""
    
    def __init__(self):
        self.patch = '''
diff --git a/django/urls/resolvers.py b/django/urls/resolvers.py
index abc123..def456 644
--- a/django/urls/resolvers.py
+++ b/django/urls/resolvers.py
@@ -123,7 +123,7 @@ class URLPattern:
         """
         Match the given path against this pattern.
         """
-        if path.endswith('/'):
+        if path.endswith('/') and not self.pattern.endswith('/'):
             path = path.rstrip('/')

         try:
'''


def create_test_swebench_examples() -> List[Dict[str, Any]]:
    """Create test SWE-Bench examples."""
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
        {
            "instance_id": "matplotlib__matplotlib-67890",
            "repo": "matplotlib/matplotlib",
            "base_commit": "main",
            "problem_statement": "Fix the memory leak in matplotlib's animation module when creating and destroying multiple figure objects.",
            "hints": [
                "The leak occurs in the FuncAnimation class",
                "Event listeners are not being properly cleaned up"
            ],
            "created_at": "2024-01-02T00:00:00Z",
        },
    ]


def test_swebench_metric():
    """Test the SWE-Bench metric functionality."""
    print("Testing SWE-Bench Metric...")

    # Create metric
    metric = SWE_BenchMetric(
        test_timeout=60,
        build_timeout=120,
        verbose=False,  # Reduce verbosity for testing
    )

    # Create test examples
    examples = create_test_swebench_examples()

    # Create mock prediction
    mock_prediction = MockPrediction()

    # Test metric evaluation
    try:
        result = metric(examples[0], mock_prediction)
        print(f"✅ Metric evaluation successful")
        print(f"   Score: {result.score}")
        print(f"   Feedback length: {len(result.feedback)} characters")
        return True
    except Exception as e:
        print(f"❌ Metric evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_gepa_compiler():
    """Test the GEPA compiler functionality."""
    print("\nTesting GEPA Compiler...")

    # Create test data
    trainset = create_test_swebench_examples()
    valset = trainset

    # Create base agent
    base_agent = DSPyTraeAgent(
        model="gpt-4",  # This will use the default model
        max_steps=5,    # Reduced for testing
        project_path="/tmp/test_project",
    )

    # Create metric
    metric = SWE_BenchMetric(
        test_timeout=30,
        build_timeout=60,
        verbose=False,  # Reduce verbosity for testing
    )

    # Create GEPA compiler with minimal configuration for testing
    gepa_compiler = TraeAgentGEPACompiler(
        metric=metric,
        max_rounds=2,        # Minimal rounds for testing
        population_size=2,   # Minimal population for testing
        mutation_rate=0.5,
        crossover_rate=0.3,
        auto_budget=False,
        max_budget=4,       # Limit evaluations for testing
        track_stats=True,
        verbose=True,
    )

    try:
        # Test optimization preparation
        print("   Testing optimization preparation...")
        prepared_student = gepa_compiler._prepare_student_for_optimization(
            base_agent,
            ["system_prompt"],
            gepa_compiler._get_default_instruction_templates()
        )
        print("   ✅ Optimization preparation successful")

        # Test instruction application
        print("   Testing instruction application...")
        test_agent = gepa_compiler._apply_optimized_instructions(
            base_agent,
            prepared_student,
            ["system_prompt"]
        )
        print("   ✅ Instruction application successful")

        # Test results structure
        print("   Testing results structure...")
        mock_results = gepa_compiler.get_optimization_results(base_agent)
        required_keys = ["optimization_summary", "best_candidate", "performance_analysis"]
        for key in required_keys:
            if key not in mock_results:
                print(f"   ❌ Missing required key: {key}")
                return False
        print("   ✅ Results structure valid")

        return True

    except Exception as e:
        print(f"   ❌ GEPA compiler test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_benchmark_functionality():
    """Test the benchmark functionality."""
    print("\nTesting Benchmark Functionality...")

    # Create test data
    trainset = create_test_swebench_examples()
    valset = trainset

    # Create base agent
    base_agent = DSPyTraeAgent(
        model="gpt-4",
        max_steps=3,    # Very minimal for testing
    )

    # Create metric
    metric = SWE_BenchMetric(
        test_timeout=15,
        build_timeout=30,
        verbose=False,
    )

    # Create GEPA compiler
    gepa_compiler = TraeAgentGEPACompiler(
        metric=metric,
        max_rounds=1,        # Single round for testing
        population_size=2,   # Small population
        track_stats=True,
        verbose=False,
    )

    try:
        # Test benchmark aggregation
        print("   Testing benchmark aggregation...")
        mock_run_results = [
            {
                "optimization_summary": {
                    "best_score": 0.5,
                    "total_evaluations": 4,
                    "optimization_time": 30.0,
                }
            },
            {
                "optimization_summary": {
                    "best_score": 0.7,
                    "total_evaluations": 4,
                    "optimization_time": 35.0,
                }
            },
        ]

        aggregated = gepa_compiler._aggregate_benchmark_results(mock_run_results)

        # Check aggregation results
        if "best_score" not in aggregated:
            print("   ❌ Missing best_score in aggregated results")
            return False

        score_stats = aggregated["best_score"]
        if abs(score_stats["mean"] - 0.6) > 0.01:  # (0.5 + 0.7) / 2 = 0.6
            print(f"   ❌ Incorrect mean score: {score_stats['mean']}")
            return False

        print("   ✅ Benchmark aggregation successful")
        return True

    except Exception as e:
        print(f"   ❌ Benchmark test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_file_operations():
    """Test file save/load operations."""
    print("\nTesting File Operations...")

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)

        # Create test components
        base_agent = DSPyTraeAgent(
            model="gpt-4",
            max_steps=3,
        )

        metric = SWE_BenchMetric(verbose=False)

        gepa_compiler = TraeAgentGEPACompiler(
            metric=metric,
            max_rounds=1,
            population_size=2,
            verbose=False,
        )

        try:
            # Test results saving
            print("   Testing results saving...")
            results_file = temp_path / "test_results.json"
            gepa_compiler.save_optimization_results(base_agent, str(results_file))

            if not results_file.exists():
                print("   ❌ Results file not created")
                return False

            # Test file content
            with open(results_file, 'r', encoding='utf-8') as f:
                saved_data = json.load(f)

            if "optimization_summary" not in saved_data:
                print("   ❌ Missing optimization_summary in saved data")
                return False

            print("   ✅ File operations successful")
            return True

        except Exception as e:
            print(f"   ❌ File operations test failed: {e}")
            import traceback
            traceback.print_exc()
            return False


def run_all_tests():
    """Run all optimization component tests."""
    print("=" * 60)
    print("DSPY TRAE-AGENT OPTIMIZATION COMPONENT TESTS")
    print("=" * 60)

    tests = [
        ("SWE-Bench Metric", test_swebench_metric),
        ("GEPA Compiler", test_gepa_compiler),
        ("Benchmark Functionality", test_benchmark_functionality),
        ("File Operations", test_file_operations),
    ]

    results = {}
    total_start_time = time.time()

    for test_name, test_func in tests:
        start_time = time.time()
        try:
            success = test_func()
            duration = time.time() - start_time
            results[test_name] = {"success": success, "duration": duration}

            if success:
                print(f"   ✅ {test_name} passed ({duration:.2f}s)")
            else:
                print(f"   ❌ {test_name} failed ({duration:.2f}s)")

        except Exception as e:
            duration = time.time() - start_time
            results[test_name] = {"success": False, "duration": duration, "error": str(e)}
            print(f"   ❌ {test_name} crashed ({duration:.2f}s): {e}")

    total_duration = time.time() - total_start_time

    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)

    passed = sum(1 for r in results.values() if r["success"])
    total = len(results)

    print(f"Total Tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")
    print(f"Success Rate: {passed/total*100:.1f}%")
    print(f"Total Duration: {total_duration:.2f}s")

    if passed == total:
        print("\n🎉 All tests passed! Optimization components are working correctly.")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please check the implementation.")

    # Detailed results
    print("\nDetailed Results:")
    for test_name, result in results.items():
        status = "✅ PASS" if result["success"] else "❌ FAIL"
        print(f"  {status} {test_name}: {result['duration']:.2f}s")
        if not result["success"] and "error" in result:
            print(f"       Error: {result['error']}")

    return passed == total


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)