# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""DSPy-based TraeAgent implementation using proper DSPy Module."""

import time
from typing import Any, Dict, List, Optional, Union

import dspy

from .trae_module import TraeDSPyModule
from ..utils.config import DSPyTraeAgentConfig, get_default_config


class TraeDSPyAgent:
    """
    DSPy-based TraeAgent that uses a proper DSPy Module for execution.

    This agent implements trae-agent functionality as a first-class DSPy program
    with the TraeDSPyModule handling the complete execution logic in its forward method.
    """

    def __init__(
        self,
        config: Optional[DSPyTraeAgentConfig] = None,
        model: Optional[str] = None,
        max_steps: Optional[int] = None,
        tool_names: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
        project_path: Optional[str] = None,
        base_commit: Optional[str] = None,
        must_patch: str = "false",
        patch_path: Optional[str] = None,
        mcp_servers_config: Optional[Dict[str, Any]] = None,
        allow_mcp_servers: Optional[List[str]] = None,
        **kwargs
    ):
        """
        Initialize the DSPy TraeAgent.

        Args:
            config: Configuration object. If provided, other parameters are ignored.
            model: The model to use (e.g., "gpt-4", "claude-3-sonnet")
            max_steps: Maximum number of steps the agent can take
            tool_names: List of tool names to include. If None, uses default trae-agent tools
            system_prompt: Optional system prompt to use
            project_path: Path to the project root directory
            base_commit: Base commit for diff generation
            must_patch: Whether a patch is required ("true" or "false")
            patch_path: Path to save the generated patch
            mcp_servers_config: MCP server configuration
            allow_mcp_servers: List of allowed MCP server names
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
            if project_path is not None:
                config.project_path = project_path
            if base_commit is not None:
                config.base_commit = base_commit
            if must_patch is not None:
                config.must_patch = must_patch
            if patch_path is not None:
                config.patch_path = patch_path
            if mcp_servers_config is not None:
                config.mcp_servers_config = mcp_servers_config
            if allow_mcp_servers is not None:
                config.allow_mcp_servers = allow_mcp_servers

            # Apply any additional kwargs
            config = config.copy_with_updates(**kwargs)

        # Validate configuration
        validation_errors = config.validate()
        if validation_errors:
            raise ValueError(f"Configuration validation failed: {'; '.join(validation_errors)}")

        self.config = config

        # Configure DSPy if not already configured
        if not hasattr(dspy.settings, 'lm') or dspy.settings.lm is None:
            config.configure_dspy()

        # Create the DSPy module
        self.module = TraeDSPyModule(
            config=config,
            max_steps=config.max_steps,
            tool_names=config.tools
        )

        # Agent state
        self.current_task: Optional[str] = None
        self.last_execution: Optional[Dict[str, Any]] = None

    def new_task(self, task: str, extra_args: Optional[Dict[str, Any]] = None):
        """
        Create a new task for the agent.

        Args:
            task: The task description
            extra_args: Additional arguments including project_path, issue, etc.
        """
        self.current_task = task

        # Update module configuration from extra_args if provided
        if extra_args:
            if "project_path" in extra_args:
                self.config.project_path = extra_args["project_path"]
            if "base_commit" in extra_args:
                self.config.base_commit = extra_args["base_commit"]
            if "must_patch" in extra_args:
                self.config.must_patch = extra_args["must_patch"]
            if "patch_path" in extra_args:
                self.config.patch_path = extra_args["patch_path"]

    def execute_task(self) -> Dict[str, Any]:
        """
        Execute the current task using the DSPy module.

        Returns:
            Dictionary with execution results
        """
        if not self.current_task:
            return {
                "success": False,
                "result": "No task provided",
                "steps_taken": 0,
                "execution_summary": "No task to execute"
            }

        start_time = time.time()

        try:
            # Execute the task using the DSPy module
            prediction = self.module(
                task=self.current_task,
                project_path=self.config.project_path,
                base_commit=self.config.base_commit,
                must_patch=self.config.must_patch.lower() == "true",
                max_steps=self.config.max_steps
            )

            # Build execution result
            execution_result = {
                "task": self.current_task,
                "success": getattr(prediction, 'success', False),
                "result": getattr(prediction, 'result', 'No result'),
                "steps_taken": getattr(prediction, 'steps_taken', 0),
                "execution_summary": getattr(prediction, 'execution_summary', ''),
                "execution_history": getattr(prediction, 'execution_history', []),
                "patch_generated": getattr(prediction, 'patch_generated', None),
                "project_path": getattr(prediction, 'project_path', self.config.project_path),
                "base_commit": getattr(prediction, 'base_commit', self.config.base_commit),
                "execution_time": time.time() - start_time,
                "model": self.config.model.model,
                "max_steps": self.config.max_steps
            }

            self.last_execution = execution_result
            return execution_result

        except Exception as e:
            error_result = {
                "task": self.current_task,
                "success": False,
                "result": f"Task execution failed: {str(e)}",
                "steps_taken": 0,
                "execution_summary": f"Error: {str(e)}",
                "execution_time": time.time() - start_time,
                "model": self.config.model.model,
                "max_steps": self.config.max_steps
            }

            self.last_execution = error_result
            return error_result

    async def aexecute_task(self) -> Dict[str, Any]:
        """
        Execute the current task asynchronously.

        Returns:
            Dictionary with execution results
        """
        # For now, delegate to synchronous execution
        # In a full implementation, this would use async DSPy capabilities
        return self.execute_task()

    def get_project_info(self) -> Dict[str, Any]:
        """
        Get information about the current project configuration.

        Returns:
            Dictionary with project information
        """
        return {
            "project_path": self.config.project_path,
            "base_commit": self.config.base_commit,
            "must_patch": self.config.must_patch.lower() == "true",
            "patch_path": self.config.patch_path,
            "model": self.config.model.model,
            "max_steps": self.config.max_steps,
            "available_tools": self.config.tools,
            "current_task": self.current_task,
            "last_execution_success": self.last_execution.get("success", None) if self.last_execution else None
        }

    def set_project_path(self, project_path: str):
        """
        Set the project path for the agent.

        Args:
            project_path: Path to the project root directory
        """
        self.config.project_path = project_path

    def set_base_commit(self, base_commit: str):
        """
        Set the base commit for diff generation.

        Args:
            base_commit: Git commit hash or reference
        """
        self.config.base_commit = base_commit

    def set_patch_requirements(self, must_patch: bool, patch_path: Optional[str] = None):
        """
        Set patch generation requirements.

        Args:
            must_patch: Whether a patch is required
            patch_path: Path to save the generated patch
        """
        self.config.must_patch = "true" if must_patch else "false"
        if patch_path:
            self.config.patch_path = patch_path

    def set_model(self, model: str):
        """
        Set the model for the agent.

        Args:
            model: The model name to use
        """
        self.config.model.model = model
        self.config.configure_dspy()

    def set_max_steps(self, max_steps: int):
        """
        Set the maximum number of steps for the agent.

        Args:
            max_steps: Maximum number of steps
        """
        self.config.max_steps = max_steps
        # Update the module
        self.module.max_steps = max_steps

    def get_config(self) -> DSPyTraeAgentConfig:
        """Get the current configuration."""
        return self.config

    def update_config(self, **kwargs):
        """Update configuration with new values."""
        self.config = self.config.copy_with_updates(**kwargs)
        self.config.configure_dspy()

        # Recreate the module with new configuration
        self.module = TraeDSPyModule(
            config=self.config,
            max_steps=self.config.max_steps,
            tool_names=self.config.tools
        )

    def __str__(self) -> str:
        """String representation of the TraeDSPyAgent."""
        return f"TraeDSPyAgent(model={self.config.model.model}, project_path={self.config.project_path}, max_steps={self.config.max_steps})"

    def __repr__(self) -> str:
        """Detailed representation of the TraeDSPyAgent."""
        return (
            f"TraeDSPyAgent("
            f"model={self.config.model.model!r}, "
            f"project_path={self.config.project_path!r}, "
            f"base_commit={self.config.base_commit!r}, "
            f"must_patch={self.config.must_patch!r}, "
            f"max_steps={self.config.max_steps}, "
            f"tools={len(self.config.tools)})"
        )
