"""Integration tests for DSPy trae-agent full pipeline."""

import os
import tempfile
from pathlib import Path

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent import TraeReactAgent
from tools import get_dspy_tools


def test_trae_react_agent_initialization():
    """Test TraeReactAgent initialization."""
    print("Testing TraeReactAgent initialization...")
    
    # Test with default tools
    agent = TraeReactAgent()
    assert len(agent.tools) > 0
    assert agent.max_steps == 20
    assert "bash" in agent.tools_dict
    assert "str_replace_based_edit_tool" in agent.tools_dict
    
    print("✅ TraeReactAgent initialization successful")
    return True


def test_trae_react_agent_with_custom_tools():
    """Test TraeReactAgent with custom tools."""
    print("Testing TraeReactAgent with custom tools...")
    
    # Get specific tools
    tools = get_dspy_tools(["bash", "str_replace_based_edit_tool"])
    agent = TraeReactAgent(tools=tools, max_steps=10)
    
    assert len(agent.tools) == 2
    assert agent.max_steps == 10
    assert "bash" in agent.tools_dict
    assert "str_replace_based_edit_tool" in agent.tools_dict
    assert "sequentialthinking" not in agent.tools_dict
    
    print("✅ TraeReactAgent with custom tools successful")
    return True


def test_trae_react_agent_project_context():
    """Test project context functionality."""
    print("Testing TraeReactAgent project context...")
    
    agent = TraeReactAgent()
    
    # Test with different base commits
    context_main = agent._get_project_context("main")
    context_dev = agent._get_project_context("dev")
    
    assert "Base commit: main" in context_main
    assert "Base commit: dev" in context_dev
    assert len(context_main) > 0
    assert len(context_dev) > 0
    
    print("✅ TraeReactAgent project context successful")
    return True


def test_trae_react_agent_tool_execution():
    """Test tool execution functionality."""
    print("Testing TraeReactAgent tool execution...")
    
    agent = TraeReactAgent()
    
    # Test bash tool execution
    tool_calls = [
        {
            "name": "bash",
            "parameters": {"command": "echo 'Hello, World!'"}
        }
    ]
    
    results = agent._execute_tools(tool_calls)
    
    print(f"Tool execution results: {results}")
    
    assert len(results) == 1
    assert results[0]["tool"] == "bash"
    assert results[0]["success"] is True
    assert results[0]["output"] is not None
    
    # Test non-existent tool
    tool_calls_invalid = [
        {
            "name": "nonexistent_tool",
            "parameters": {}
        }
    ]
    
    results_invalid = agent._execute_tools(tool_calls_invalid)
    
    assert len(results_invalid) == 1
    assert results_invalid[0]["tool"] == "nonexistent_tool"
    assert results_invalid[0]["success"] is False
    assert "Tool not found" in results_invalid[0]["error"]
    
    print("✅ TraeReactAgent tool execution successful")
    return True


def test_trae_react_agent_patch_validation():
    """Test patch validation functionality."""
    print("Testing TraeReactAgent patch validation...")
    
    agent = TraeReactAgent()
    
    # Test valid patch
    valid_patch = '''
diff --git a/test.py b/test.py
index abc123..def456 100644
--- a/test.py
+++ b/test.py
@@ -1 +1,2 @@
 print("Hello")
+print("World")
'''
    
    print(f"Valid patch: {repr(valid_patch)}")
    validation_result = agent._validate_patch(valid_patch)
    print(f"Validation result: {validation_result}")
    assert validation_result is True
    
    # Test empty patch
    assert agent._validate_patch("") is False
    assert agent._validate_patch("   ") is False
    
    # Test invalid patch (no diff header)
    invalid_patch = '''
This is not a valid patch
It doesn't have git diff headers
'''
    
    assert agent._validate_patch(invalid_patch) is False
    
    # Test patch with test modifications (should be invalid for SWE-bench)
    test_patch = '''
diff --git a/test_file.py b/test_file.py
index abc123..def456 100644
--- a/test_file.py
+++ b/test_file.py
@@ -1 +1,2 @@
 print("test")
+import unittest
'''
    
    assert agent._validate_patch(test_patch) is False
    
    print("✅ TraeReactAgent patch validation successful")
    return True


def test_trae_react_agent_forward_signature():
    """Test that forward method has correct signature."""
    print("Testing TraeReactAgent forward method signature...")
    
    agent = TraeReactAgent()
    
    # Test that forward method accepts task and base_commit
    try:
        # This should not raise an error for signature checking
        # (actual execution would require LLM calls)
        import inspect
        sig = inspect.signature(agent.forward)
        params = list(sig.parameters.keys())
        
        assert "task" in params
        assert "base_commit" in params
        
        print("✅ TraeReactAgent forward method signature correct")
        return True
        
    except Exception as e:
        print(f"❌ Forward method signature test failed: {e}")
        return False


def test_trae_react_agent_swe_bench_compatibility():
    """Test SWE-bench compatibility features."""
    print("Testing TraeReactAgent SWE-bench compatibility...")
    
    agent = TraeReactAgent(max_steps=5)  # Reduced for testing
    
    # Test that agent has required SWE-bench components
    assert hasattr(agent, 'reason')
    assert hasattr(agent, 'reflect')
    assert hasattr(agent, 'patch_generator')
    assert hasattr(agent, '_validate_patch')
    assert hasattr(agent, '_contains_test_modifications')
    
    # Test test modification detection
    test_modifications = [
        "/test/file.py",
        "/tests/test_main.py", 
        "test_helper.py",
        "tox.ini",
        "pytest.ini"
    ]
    
    for test_file in test_modifications:
        patch = f'''
diff --git a/{test_file} b/{test_file}
index abc123..def456 100644
--- a/{test_file}
+++ b/{test_file}
@@ -1 +1,2 @@
 old
+new
'''
        assert agent._contains_test_modifications(patch) is True
    
    # Test non-test files
    non_test_files = [
        "/src/main.py",
        "/lib/utils.py",
        "/README.md"
    ]
    
    for non_test_file in non_test_files:
        patch = f'''
diff --git a/{non_test_file} b/{non_test_file}
index abc123..def456 100644
--- a/{non_test_file}
+++ b/{non_test_file}
@@ -1 +1,2 @@
 old
+new
'''
        assert agent._contains_test_modifications(patch) is False
    
    print("✅ TraeReactAgent SWE-bench compatibility successful")
    return True


def run_integration_tests():
    """Run all integration tests."""
    print("=" * 60)
    print("DSPY TRAE-AGENT INTEGRATION TESTS")
    print("=" * 60)
    
    tests = [
        ("TraeReactAgent Initialization", test_trae_react_agent_initialization),
        ("Custom Tools", test_trae_react_agent_with_custom_tools),
        ("Project Context", test_trae_react_agent_project_context),
        ("Tool Execution", test_trae_react_agent_tool_execution),
        ("Patch Validation", test_trae_react_agent_patch_validation),
        ("Forward Method Signature", test_trae_react_agent_forward_signature),
        ("SWE-bench Compatibility", test_trae_react_agent_swe_bench_compatibility),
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
            import traceback
            traceback.print_exc()
    
    # Summary
    print("\n" + "=" * 60)
    print("INTEGRATION TEST SUMMARY")
    print("=" * 60)
    
    passed = sum(1 for r in results.values() if r)
    total = len(results)
    
    print(f"Total Tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")
    print(f"Success Rate: {passed/total*100:.1f}%")
    
    if passed == total:
        print("\n🎉 All integration tests passed!")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed.")
        
        print("\nDetailed Results:")
        for test_name, result in results.items():
            status = "✅ PASS" if result else "❌ FAIL"
            print(f"  {status} {test_name}")
    
    return passed == total


if __name__ == "__main__":
    success = run_integration_tests()
    exit(0 if success else 1)