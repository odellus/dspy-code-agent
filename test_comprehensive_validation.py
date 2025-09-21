#!/usr/bin/env python3

"""
Comprehensive test script to validate the DSPy Trae-Agent fixes.
This script tests both the enhanced prompts and end-to-end functionality.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import traceback
from typing import Dict, Any


def test_enhanced_swe_prompts():
    """Test the enhanced SWE prompts and signatures."""
    print("🧪 Testing Enhanced SWE Prompts...")

    try:
        from agent.enhanced_swe_prompts import (
            SWEReasoningSignature,
            SWEReflectionSignature,
            SWEPatchGenerationSignature,
            validate_swe_prompt_completeness,
            get_swe_prompt_summary
        )

        # Test prompt completeness validation
        validation = validate_swe_prompt_completeness()
        print(f"   ✅ Prompt validation: {validation}")

        if not validation["overall_complete"]:
            print("   ❌ Some prompts are missing or incomplete")
            return False

        # Test prompt summary
        summary = get_swe_prompt_summary()
        print(f"   ✅ Prompt summary available: {len(summary)} prompt types")

        # Test that signatures are properly defined
        assert SWEReasoningSignature, "Reasoning signature not defined"
        assert SWEReflectionSignature, "Reflection signature not defined"
        assert SWEPatchGenerationSignature, "Patch generation signature not defined"

        print("   ✅ All SWE signatures properly defined")
        return True

    except Exception as e:
        print(f"   ❌ Enhanced prompts test failed: {e}")
        traceback.print_exc()
        return False


def test_enhanced_agent_creation():
    """Test creating an agent with enhanced SWE prompts."""
    print("🧪 Testing Enhanced Agent Creation...")

    try:
        from agent.trae_react_agent import TraeReactAgent
        from agent.enhanced_swe_prompts import SWEReasoningModule, SWEReflectionModule, SWEPatchGeneratorModule

        # Create agent with enhanced modules
        agent = TraeReactAgent(tools=[])  # Empty tools to avoid bash issues

        # Check that enhanced modules are used
        assert hasattr(agent, 'reason'), "Agent missing reason module"
        assert hasattr(agent, 'reflect'), "Agent missing reflection module"
        assert hasattr(agent, 'patch_generator'), "Agent missing patch generator"

        # Check module types
        assert isinstance(agent.reason, SWEReasoningModule), "Reason module not enhanced"
        assert isinstance(agent.reflect, SWEReflectionModule), "Reflection module not enhanced"
        assert isinstance(agent.patch_generator, SWEPatchGeneratorModule), "Patch generator not enhanced"

        print("   ✅ Enhanced agent created successfully")
        return True

    except Exception as e:
        print(f"   ❌ Enhanced agent creation failed: {e}")
        traceback.print_exc()
        return False


def test_agent_forward_signature():
    """Test that the agent forward method works correctly."""
    print("🧪 Testing Agent Forward Method...")

    try:
        from agent.trae_react_agent import TraeReactAgent

        # Create agent
        agent = TraeReactAgent(tools=[])

        # Test forward method signature
        import inspect
        sig = inspect.signature(agent(task="", base_commit=""))
        params = list(sig.parameters.keys())

        assert "task" in params, "Forward method missing 'task' parameter"
        assert "base_commit" in params, "Forward method missing 'base_commit' parameter"

        print("   ✅ Forward method signature correct")
        return True

    except Exception as e:
        print(f"   ❌ Forward method test failed: {e}")
        traceback.print_exc()
        return False


def test_patch_validation():
    """Test patch validation functionality."""
    print("🧪 Testing Patch Validation...")

    try:
        from agent.trae_react_agent import TraeReactAgent

        agent = TraeReactAgent(tools=[])

        # Test valid patch
        valid_patch = '''diff --git a/test.py b/test.py
index abc123..def456 100644
--- a/test.py
+++ b/test.py
@@ -1 +1,2 @@
 print("Hello")
+print("World")
'''

        validation_result = agent._validate_patch(valid_patch)
        print(f"   ✅ Valid patch result: {validation_result}")

        # Test invalid patch (empty)
        empty_result = agent._validate_patch("")
        print(f"   ✅ Empty patch result: {empty_result}")

        # Test invalid patch (contains test modifications)
        test_patch = '''diff --git a/test_file.py b/test_file.py
index abc123..def456 100644
--- a/test_file.py
+++ b/test_file.py
@@ -1 +1,2 @@
 print("test")
+import unittest
'''

        test_result = agent._validate_patch(test_patch)
        print(f"   ✅ Test patch result: {test_result}")

        # Assertions
        assert validation_result == True, "Valid patch should return True"
        assert empty_result == False, "Empty patch should return False"
        assert test_result == False, "Test-modified patch should return False"

        print("   ✅ All patch validation tests passed")
        return True

    except Exception as e:
        print(f"   ❌ Patch validation test failed: {e}")
        traceback.print_exc()
        return False


def test_project_context():
    """Test project context functionality."""
    print("🧪 Testing Project Context...")

    try:
        from agent.trae_react_agent import TraeReactAgent

        agent = TraeReactAgent(tools=[])

        # Test project context generation
        context = agent._get_project_context("main")

        assert isinstance(context, str), "Context should be a string"
        assert len(context) > 0, "Context should not be empty"
        assert "Base commit: main" in context, "Context should contain base commit"

        print(f"   ✅ Project context generated: {len(context)} characters")
        return True

    except Exception as e:
        print(f"   ❌ Project context test failed: {e}")
        traceback.print_exc()
        return False


def test_end_to_end_tester():
    """Test the end-to-end testing framework."""
    print("🧪 Testing End-to-End Tester Framework...")

    try:
        from agent.end_to_end_tester import SWEEndToEndTester, create_test_suite

        # Create test suite
        tester = create_test_suite()

        # Check that test cases are loaded
        assert len(tester.test_dataset) > 0, "Test dataset should not be empty"

        # Check first test case
        first_test = tester.test_dataset[0]
        assert hasattr(first_test, 'instance_id'), "Test case should have instance_id"
        assert hasattr(first_test, 'problem_statement'), "Test case should have problem_statement"

        # Test quick validation
        patch_valid = tester._validate_patch("diff --git a/test.py b/test.py\n--- a/test.py\n+++ b/test.py\n@@ -1 +1 @@\n-print(\"old\")\n+print(\"new\")")
        print(f"   ✅ Quick validation test: {patch_valid}")

        print("   ✅ End-to-end tester framework working")
        return True

    except Exception as e:
        print(f"   ❌ End-to-end tester test failed: {e}")
        traceback.print_exc()
        return False


def run_comprehensive_validation():
    """Run comprehensive validation of all fixes."""
    print("=" * 60)
    print("DSPY TRAE-AGENT COMPREHENSIVE VALIDATION")
    print("=" * 60)

    tests = [
        ("Enhanced SWE Prompts", test_enhanced_swe_prompts),
        ("Enhanced Agent Creation", test_enhanced_agent_creation),
        ("Agent Forward Method", test_agent_forward_signature),
        ("Patch Validation", test_patch_validation),
        ("Project Context", test_project_context),
        ("End-to-End Tester", test_end_to_end_tester),
    ]

    results = {}

    for test_name, test_func in tests:
        print(f"\n🧪 Running {test_name}...")
        try:
            success = test_func()
            results[test_name] = success

            if success:
                print(f"   ✅ {test_name} passed")
            else:
                print(f"   ❌ {test_name} failed")

        except Exception as e:
            print(f"   ❌ {test_name} crashed: {e}")
            results[test_name] = False
            traceback.print_exc()

    # Summary
    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)

    passed = sum(1 for r in results.values() if r)
    total = len(results)

    print(f"Total Tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")
    print(f"Success Rate: {passed/total*100:.1f}%")

    if passed == total:
        print("\n🎉 All validation tests passed!")
        print("✅ DSPy Trae-Agent fixes are working correctly!")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed.")

        print("\nDetailed Results:")
        for test_name, result in results.items():
            status = "✅ PASS" if result else "❌ FAIL"
            print(f"  {status} {test_name}")

    return passed == total


if __name__ == "__main__":
    success = run_comprehensive_validation()
    exit(0 if success else 1)
