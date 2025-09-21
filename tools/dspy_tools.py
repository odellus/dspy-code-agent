# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""DSPy tools registry and factory functions for trae-agent."""

from typing import List, Optional

import dspy

from .bash_tool import bash_tool, get_bash_tool  # Comment out for testing
from .edit_tool import edit_tool, get_edit_tool
from .json_edit_tool import json_edit_tool, get_json_edit_tool
from .sequential_thinking_tool import sequential_thinking_tool, get_sequential_thinking_tool
from .task_done_tool import task_done_tool, get_task_done_tool


def get_dspy_tools(tool_names: Optional[List[str]] = None) -> List[dspy.Tool]:
    """
    Get DSPy Tool instances for the specified tool names.

    Args:
        tool_names: List of tool names to include. If None, returns all tools.

    Returns:
        List of DSPy Tool instances

    Example:
        tools = get_dspy_tools(["bash", "str_replace_based_edit_tool"])
        tools = get_dspy_tools()  # Get all tools
    """
    # Define all available tools with their DSPy Tool instances
    all_tools = {
        # "bash": get_bash_tool(),  # Comment out for testing
        "str_replace_based_edit_tool": get_edit_tool(),
        "json_edit_tool": get_json_edit_tool(),
        "sequentialthinking": get_sequential_thinking_tool(),
        "task_done": get_task_done_tool(),
    }

    # Filter tools if tool_names is specified
    if tool_names:
        tools_to_include = []
        for name in tool_names:
            if name in all_tools:
                tools_to_include.append(all_tools[name])
            else:
                print(f"Warning: Tool '{name}' not found. Available tools: {list(all_tools.keys())}")
        return tools_to_include
    else:
        return list(all_tools.values())


def get_tool_functions(tool_names: Optional[List[str]] = None):
    """
    Get the raw tool functions for the specified tool names.

    Args:
        tool_names: List of tool names to include. If None, returns all tools.

    Returns:
        Dictionary mapping tool names to their functions

    Example:
        functions = get_tool_functions(["bash", "edit_tool"])
        result = functions["bash"]("ls -la")
    """
    # Define all available tool functions
    all_functions = {
        "bash": bash_tool,
        "str_replace_based_edit_tool": edit_tool,
        "json_edit_tool": json_edit_tool,
        "sequentialthinking": sequential_thinking_tool,
        "task_done": task_done_tool,
    }

    # Filter functions if tool_names is specified
    if tool_names:
        functions_to_include = {}
        for name in tool_names:
            if name in all_functions:
                functions_to_include[name] = all_functions[name]
            else:
                print(f"Warning: Tool '{name}' not found. Available tools: {list(all_functions.keys())}")
        return functions_to_include
    else:
        return all_functions


# Default tool names for trae-agent
TRAE_AGENT_TOOL_NAMES = [
    "bash",
    "str_replace_based_edit_tool",
    "json_edit_tool",
    "sequentialthinking",
    "task_done",
]


def get_trae_agent_tools() -> List[dspy.Tool]:
    """
    Get the default set of DSPy tools for trae-agent.

    Returns:
        List of DSPy Tool instances for trae-agent
    """
    return get_dspy_tools(TRAE_AGENT_TOOL_NAMES)
