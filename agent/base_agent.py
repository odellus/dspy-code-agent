
# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""DSPy base agent implementation for trae-agent."""

import asyncio
import time
from typing import Any, Dict, List, Optional, Union

import dspy
from dspy.predict.react import ReAct

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from tools import get_dspy_tools, TRAE_AGENT_TOOL_NAMES
from utils.config import DSPyTraeAgentConfig, get_default_config
from .trae_react_agent import TraeReactAgent


class AgentExecution:
    """Represents the execution of an agent task."""

    def __init__(self, task: str, steps: Optional[List[Dict[str, Any]]] = None):
        self.task = task
        self.steps = steps or []
        self.success = False
        self.final_result: Optional[str] = None
        self.execution_time: float = 0.0
        self.total_tokens: Optional[int] = None
        self.agent_state = "RUNNING"

    def add_step(self, step: Dict[str, Any]):
        """Add a step to the execution."""
        self.steps.append(step)

    def complete(self, result: str):
        """Mark the execution as completed."""
        self.success = True
        self.final_result = result
        self.agent_state = "COMPLETED"

    def fail(self, error: str):
        """Mark the execution as failed."""
        self.success = False
        self.final_result = error
        self.agent_state = "ERROR"


class DSPyBaseAgent:
    """Base DSPy agent class that provides common functionality for trae-agent."""

    def __init__(
        self,
        config: Optional[DSPyTraeAgentConfig] = None,
        model: Optional[str] = None,
        max_steps: Optional[int] = None,
        tool_names: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize the DSPy base agent.

        Args:
            config: Configuration object. If provided, other parameters are ignored.
            model: The model to use (e.g., "gpt-4", "claude-3-sonnet")
            max_steps: Maximum number of steps the agent can take
            tool_names: List of tool names to include. If None, uses default trae-agent tools
            system_prompt: Optional system prompt to use
            **kwargs: Additional configuration parameters
        """
        # Handle configuration
        if config is None:
            config = get_default_config()

            # Override with provided parameters
            if model is not None:
                config.model.model = model
            if max_steps is not None:
                config.max_steps = max_steps
            if tool_names is not None:
                config.tools = tool_names
            if system_prompt is not None:
                config.system_prompt = system_prompt

            # Apply any additional kwargs
            config = config.copy_with_updates(**kwargs)

        # Validate configuration
        validation_errors = config.validate()
        if validation_errors:
            raise ValueError(f"Configuration validation failed: {'; '.join(validation_errors)}")

        self.config = config
        self.model = config.model.model
        self.max_steps = config.max_steps
        self.tool_names = config.tools
        self.system_prompt = config.system_prompt
        self.task: Optional[str] = None
        self.trajectory_recorder: Optional[Any] = None
        self.cli_console: Optional[Any] = None

        # Configure DSPy if not already configured
        if not hasattr(dspy.settings, 'lm') or dspy.settings.lm is None:
            config.configure_dspy()

        # Get DSPy tools
        self.tools = get_dspy_tools(self.tool_names)

        # Create TraeReactAgent instead of ReAct
        self._create_trae_react_agent()

    def _create_trae_react_agent(self):
        """Create the TraeReactAgent with the appropriate configuration."""
        # Create TraeReactAgent with the current tools and configuration
        self.trae_react_agent = TraeReactAgent(
            tools=self.tools,
            max_steps=self.max_steps
        )

    def _create_react_agent(self):
        """Create the ReAct agent with the appropriate signature."""
        # Define the signature for the agent
        signature = dspy.Signature(
            "task -> answer",
            instructions=self.system_prompt or self._get_default_system_prompt(),
        )

        # Create ReAct agent with tools
        self.react_agent = ReAct(signature, self.tools, max_iters=self.max_steps)

    def _get_default_system_prompt(self) -> str:
        """Get the default system prompt for the agent."""
        return """You are an AI assistant that helps with software engineering tasks.
You have access to various tools that can help you analyze, edit, and manage code.
Use the tools available to you to complete the given task effectively.

Key guidelines:
1. Think step by step before taking actions
2. Use the appropriate tools for each task
3. Verify your work before marking tasks as complete
4. Provide clear explanations of your actions
5. Handle errors gracefully and try alternative approaches

Available tools will help you with:
- Running bash commands
- Viewing and editing files
- Working with JSON files
- Sequential thinking and planning
- Marking tasks as complete

Always ensure your solution is correct and tested before finishing."""

    def set_trajectory_recorder(self, recorder: Any):
        """Set the trajectory recorder for this agent."""
        self.trajectory_recorder = recorder

    def set_cli_console(self, console: Any):
        """Set the CLI console for this agent."""
        self.cli_console = console

    def new_task(self, task: str, extra_args: Optional[Dict[str, Any]] = None):
        """
        Create a new task for the agent.

        Args:
            task: The task description
            extra_args: Additional arguments for the task
        """
        self.task = task

        # Start trajectory recording if available
        if self.trajectory_recorder:
            self.trajectory_recorder.start_recording(
                task=task,
                provider="dspy",
                model=self.model or "default",
                max_steps=self.max_steps,
            )

        # Update CLI console if available
        if self.cli_console:
            self.cli_console.update_status(task=task)

    def execute_task(self) -> AgentExecution:
        """
        Execute the current task.

        Returns:
            AgentExecution object with the results
        """
        if not self.task:
            execution = AgentExecution("No task provided")
            execution.fail("No task provided")
            return execution

        start_time = time.time()
        execution = AgentExecution(self.task)

        try:
            # Execute the task using TraeReactAgent
            result = self.trae_react_agent(task=self.task, base_commit=getattr(self, 'base_commit', 'main'))

            # Process the result
            if hasattr(result, 'patch') and result.patch:
                execution.complete(f"Task completed successfully. Generated patch:\n{result.patch}")
            elif hasattr(result, 'trajectory') and result.trajectory:
                execution.complete(f"Task completed successfully. Trajectory: {len(result.trajectory)} steps.")
            else:
                execution.complete("Task completed successfully")

            # Add trajectory information if available
            if hasattr(result, 'trajectory'):
                execution.trajectory = result.trajectory

        except Exception as e:
            execution.fail(f"Task execution failed: {str(e)}")

        execution.execution_time = time.time() - start_time

        # Finalize trajectory recording if available
        if self.trajectory_recorder:
            self.trajectory_recorder.finalize_recording(
                success=execution.success,
                final_result=execution.final_result,
            )

        # Update CLI console if available
        if self.cli_console:
            self.cli_console.update_status(execution=execution)

        return execution

    async def aexecute_task(self) -> AgentExecution:
        """
        Execute the current task asynchronously.

        Returns:
            AgentExecution object with the results
        """
        if not self.task:
            execution = AgentExecution("No task provided")
            execution.fail("No task provided")
            return execution

        start_time = time.time()
        execution = AgentExecution(self.task)

        try:
            # Execute the task using TraeReactAgent asynchronously
            result = await self.trae_react_agent.forward(task=self.task, base_commit=getattr(self, 'base_commit', 'main'))

            # Process the result
            if hasattr(result, 'patch') and result.patch:
                execution.complete(f"Task completed successfully. Generated patch:\n{result.patch}")
            elif hasattr(result, 'trajectory') and result.trajectory:
                execution.complete(f"Task completed successfully. Trajectory: {len(result.trajectory)} steps.")
            else:
                execution.complete("Task completed successfully")

            # Add trajectory information if available
            if hasattr(result, 'trajectory'):
                execution.trajectory = result.trajectory

        except Exception as e:
            execution.fail(f"Task execution failed: {str(e)}")

        execution.execution_time = time.time() - start_time

        # Finalize trajectory recording if available
        if self.trajectory_recorder:
            self.trajectory_recorder.finalize_recording(
                success=execution.success,
                final_result=execution.final_result,
            )

        # Update CLI console if available
        if self.cli_console:
            self.cli_console.update_status(execution=execution)

        return execution

    def reflect_on_result(self, tool_results: List[Any]) -> Optional[str]:
        """
        Reflect on tool execution results. Override for custom reflection logic.

        Args:
            tool_results: List of tool execution results

        Returns:
            Optional reflection message
        """
        if not tool_results:
            return None

        # Check for errors in tool results
        errors = []
        for result in tool_results:
            if isinstance(result, str) and result.startswith("Error:"):
                errors.append(result)

        if errors:
            return f"Some tools encountered errors: {'; '.join(errors)}. Consider trying a different approach."

        return None

    def llm_indicates_task_completed(self, response: Any) -> bool:
        """
        Check if the LLM indicates that the task is completed.
        Override for custom logic.

        Args:
            response: The LLM response

        Returns:
            True if the task appears to be completed
        """
        if not response:
            return False

        # Check for completion indicators in the response
        completion_indicators = [
            "task completed",
            "task finished",
            "done",
            "completed successfully",
            "finished successfully",
            "task done",
        ]

        response_text = str(response).lower()
        return any(indicator in response_text for indicator in completion_indicators)

    def get_available_tools(self) -> List[str]:
        """
        Get the list of available tool names.

        Returns:
            List of tool names
        """
        return self.tool_names

    def add_tool(self, tool_name: str, tool_func: Any):
        """
        Add a new tool to the agent.

        Args:
            tool_name: Name of the tool
            tool_func: Tool function
        """
        import dspy

        # Create DSPy Tool
        dspy_tool = dspy.Tool(func=tool_func, name=tool_name, desc=tool_func.__doc__ or f"Tool: {tool_name}")

        # Add to tools list
        self.tools.append(dspy_tool)
        self.tool_names.append(tool_name)

        # Recreate TraeReact agent with new tools
        self._create_trae_react_agent()

    def remove_tool(self, tool_name: str):
        """
        Remove a tool from the agent.

        Args:
            tool_name: Name of the tool to remove
        """
        if tool_name in self.tool_names:
            self.tool_names.remove(tool_name)
            self.tools = [tool for tool in self.tools if tool.name != tool_name]

            # Recreate TraeReact agent with updated tools
            self._create_trae_react_agent()

    def set_model(self, model: str):
        """
        Set the model for the agent.

        Args:
            model: The model name to use
        """
        self.model = model
        self.config.model.model = model
        self.config.configure_dspy()

    def set_max_steps(self, max_steps: int):
        """
        Set the maximum number of steps for the agent.

        Args:
            max_steps: Maximum number of steps
        """
        self.max_steps = max_steps
        self.config.max_steps = max_steps
        # Recreate TraeReact agent with new max steps
        self._create_trae_react_agent()

    def get_config(self) -> DSPyTraeAgentConfig:
        """Get the current configuration."""
        return self.config

    def update_config(self, **kwargs):
        """Update configuration with new values."""
        self.config = self.config.copy_with_updates(**kwargs)

        # Update instance variables
        self.model = self.config.model.model
        self.max_steps = self.config.max_steps
        self.tool_names = self.config.tools
        self.system_prompt = self.config.system_prompt

        # Reconfigure DSPy and recreate agent
        self.config.configure_dspy()
        self._create_trae_react_agent()
