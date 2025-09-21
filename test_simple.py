#!/usr/bin/env python3

"""Simple test script to check if the basic agent functionality works."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

def test_basic_functionality():
    """Test basic agent functionality without tools."""
    print("Testing basic agent functionality...")
    
    try:
        # Test basic imports
        from agent.trae_react_agent import TraeReactAgent
        print("✅ Import successful")
        
        # Create agent with no tools
        agent = TraeReactAgent(tools=[])
        print("✅ Agent creation successful")
        
        # Test project context
        context = agent._get_project_context("main")
        print(f"✅ Project context: {context[:100]}...")
        
        # Test patch validation
        valid_patch = '''diff --git a/test.py b/test.py
index abc123..def456 100644
--- a/test.py
+++ b/test.py
@@ -1 +1,2 @@
 print("Hello")
+print("World")
'''
        
        validation_result = agent._validate_patch(valid_patch)
        print(f"✅ Patch validation: {validation_result}")
        
        print("🎉 All basic tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_basic_functionality()
    exit(0 if success else 1)