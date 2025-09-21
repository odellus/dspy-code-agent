#!/usr/bin/env python3

"""Minimal test script to check basic Python functionality."""

print("Testing basic Python functionality...")

try:
    import sys
    print(f"Python version: {sys.version}")
    
    import os
    print(f"Current directory: {os.getcwd()}")
    
    print("✅ Basic Python functionality works!")
    
except Exception as e:
    print(f"❌ Test failed: {e}")
    import traceback
    traceback.print_exc()
    exit(1)