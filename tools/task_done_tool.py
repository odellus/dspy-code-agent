# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""DSPy task done tool implementation for trae-agent."""

from typing import Optional

import dspy


def task_done_tool(summary: Optional[str] = None, conclusion: Optional[str] = None) -> str:
    """
    Report the completion of the task. Note that you cannot call this tool before any verification is done.
    You can write reproduce / test script to verify your solution.

    This tool should be called when you have completed the task and verified that your solution works.
    Before calling this tool, you should ensure that:
    - All required changes have been implemented
    - The solution has been tested and verified
    - Any edge cases have been considered
    - The code follows best practices

    Args:
        summary: Optional summary of the task completion
        conclusion: Optional conclusion message

    Returns:
        Task completion confirmation

    Example:
        result = task_done_tool(
            summary="Successfully implemented the feature",
            conclusion="All tests passing and code reviewed"
        )
    """
    response = "✅ Task completed successfully!"

    if summary:
        response += f"\n\nSummary: {summary}"

    if conclusion:
        response += f"\n\nConclusion: {conclusion}"

    return response


# Create DSPy Tool instance
def get_task_done_tool() -> dspy.Tool:
    """Get DSPy Tool instance for task done."""
    return dspy.Tool(
        func=task_done_tool,
        name="task_done",
        desc=task_done_tool.__doc__
    )
