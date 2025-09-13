# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""DSPy TraeAgent implementation for software engineering tasks."""

import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .base_agent import DSPyBaseAgent, AgentExecution
from ..utils.config import DSPyTraeAgentConfig, get_default_config


class DSPyTraeAgent(DSPyBaseAgent):
    """DSPy-based TraeAgent specialized for software engineering tasks."""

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

        # Set TraeAgent-specific system prompt if not provided
        if not config.system_prompt:
            config.system_prompt = self._get_trae_agent_system_prompt()

        # Initialize base agent
        super().__init__(config=config)

        # TraeAgent-specific attributes
        self.project_path = config.project_path
        self.base_commit = config.base_commit
        self.must_patch = config.must_patch.lower() == "true"
        self.patch_path = config.patch_path
        self.mcp_servers_config = config.mcp_servers_config or {}
        self.allow_mcp_servers = config.allow_mcp_servers or []
        self.mcp_tools: List[Any] = []
        self.mcp_clients: List[Any] = []

        # Initialize MCP if configured
        if self.mcp_servers_config:
            self._initialize_mcp_tools()

    def _get_trae_agent_system_prompt(self) -> str:
        """Get the TraeAgent-specific system prompt."""
        return """\
You are TraeAgent, an AI assistant specialized for software engineering tasks.

Your primary role is to help with code analysis, debugging, refactoring, and development tasks using the available tools.

Core Capabilities:
- Analyze codebases and understand project structure
- Read, write, and edit files with precision
- Run commands and tests to verify changes
- Generate patches and diffs for code changes
- Work with various file formats including JSON, configuration files, and source code
- Use systematic thinking to break down complex problems

Key Guidelines:
1. Always start by understanding the project structure and the specific issue
2. Use the edit tool to make precise, targeted changes
3. Verify your changes by running tests or checking the code
4. Use bash commands to build, test, and validate your work
5. Think step-by-step and use sequential thinking for complex tasks
6. Only mark tasks as complete after thorough verification
7. Generate patches when required by the task

Available Tools:
- bash: Run shell commands for building, testing, and system operations
- str_replace_based_edit_tool: View, create, and edit files with precise string replacement
- json_edit_tool: Manipulate JSON configuration files
- sequentialthinking: Break down complex problems systematically
- task_done: Mark task completion only after verification

Workflow:
1. Understand the task and explore the project structure
2. Analyze the issue and plan your approach
3. Implement changes using appropriate tools
4. Test and verify your implementation
5. Generate patches if required
6. Complete the task with proper documentation

Remember: Quality and correctness are paramount. Always verify your work before finishing."""

    def _initialize_mcp_tools(self):
        """Initialize MCP (Model Context Protocol) tools if configured."""
        # This is a placeholder for MCP integration
        # In a full implementation, this would:
        # 1. Connect to MCP servers
        # 2. Discover available tools
        # 3. Add them to the agent's tool set
        pass

    def new_task(
        self,
        task: str,
        extra_args: Optional[Dict[str, Any]] = None,
        tool_names: Optional[List[str]] = None,
    ):
        """
        Create a new task for the TraeAgent.

        Args:
            task: The task description
            extra_args: Additional arguments including project_path, issue, etc.
            tool_names: List of tool names to use for this task
        """
        # Set up task-specific configuration
        if extra_args:
            if "project_path" in extra_args:
                self.project_path = extra_args["project_path"]
            if "base_commit" in extra_args:
                self.base_commit = extra_args["base_commit"]
            if "must_patch" in extra_args:
                self.must_patch = extra_args["must_patch"].lower() == "true"
            if "patch_path" in extra_args:
                self.patch_path = extra_args["patch_path"]

        # Update tools if specified
        if tool_names:
            self.tool_names = tool_names
            self.tools = self._get_tools_for_names(tool_names)
            self._create_react_agent()

        # Call parent new_task with enhanced context
        enhanced_task = self._enhance_task_with_context(task, extra_args)
        super().new_task(enhanced_task, extra_args)

    def _enhance_task_with_context(self, task: str, extra_args: Optional[Dict[str, Any]] = None) -> str:
        """Enhance the task with project context and issue information."""
        enhanced_parts = [task]

        if extra_args:
            if "project_path" in extra_args:
                enhanced_parts.append(f"\n\nProject root path: {extra_args['project_path']}")

            if "issue" in extra_args:
                enhanced_parts.append(f"\n\nProblem statement: {extra_args['issue']}")

            if self.base_commit:
                enhanced_parts.append(f"\n\nBase commit: {self.base_commit}")

            if self.must_patch:
                enhanced_parts.append("\n\nNote: A valid patch must be generated for this task.")

        return "".join(enhanced_parts)

    def _get_tools_for_names(self, tool_names: List[str]) -> List[Any]:
        """Get DSPy tools for the specified tool names."""
        from ..tools import get_dspy_tools
        return get_dspy_tools(tool_names)

    def execute_task(self) -> AgentExecution:
        """
        Execute the current task with TraeAgent-specific enhancements.

        Returns:
            AgentExecution object with the results
        """
        execution = super().execute_task()

        # Generate patch if required
        if self.must_patch and execution.success and self.patch_path:
            patch_content = self.get_git_diff()
            if patch_content.strip():
                self._save_patch(patch_content)
            else:
                execution.success = False
                execution.final_result = "Task failed: No changes detected but patch was required."

        return execution

    async def aexecute_task(self) -> AgentExecution:
        """
        Execute the current task asynchronously with TraeAgent-specific enhancements.

        Returns:
            AgentExecution object with the results
        """
        execution = await super().aexecute_task()

        # Generate patch if required
        if self.must_patch and execution.success and self.patch_path:
            patch_content = self.get_git_diff()
            if patch_content.strip():
                self._save_patch(patch_content)
            else:
                execution.success = False
                execution.final_result = "Task failed: No changes detected but patch was required."

        return execution

    def get_git_diff(self) -> str:
        """
        Get the git diff of the project.

        Returns:
            Git diff content as string
        """
        if not self.project_path or not os.path.isdir(self.project_path):
            return ""

        original_cwd = os.getcwd()
        try:
            os.chdir(self.project_path)

            if not self.base_commit:
                # Get diff from working directory
                result = subprocess.run(
                    ["git", "--no-pager", "diff"],
                    capture_output=True,
                    text=True,
                    check=False
                )
            else:
                # Get diff from base commit to HEAD
                result = subprocess.run(
                    ["git", "--no-pager", "diff", self.base_commit, "HEAD"],
                    capture_output=True,
                    text=True,
                    check=False
                )

            return result.stdout

        except (subprocess.CalledProcessError, FileNotFoundError, OSError):
            return ""
        finally:
            os.chdir(original_cwd)

    def _save_patch(self, patch_content: str):
        """Save the patch content to the specified path."""
        if not self.patch_path:
            return

        try:
            # Create parent directories if they don't exist
            patch_file = Path(self.patch_path)
            patch_file.parent.mkdir(parents=True, exist_ok=True)

            # Remove patches to tests (similar to original trae-agent behavior)
            clean_patch = self._remove_patches_to_tests(patch_content)

            # Write the patch
            with open(patch_file, 'w', encoding='utf-8') as f:
                f.write(clean_patch)

        except Exception as e:
            print(f"Warning: Failed to save patch: {e}")

    def _remove_patches_to_tests(self, model_patch: str) -> str:
        """
        Remove any changes to the tests directory from the provided patch.
        This ensures that the model_patch does not disturb the repo's tests when doing acceptance testing.
        """
        lines = model_patch.splitlines(keepends=True)
        filtered_lines: List[str] = []
        test_patterns = ["/test/", "/tests/", "/testing/", "test_", "tox.ini"]
        is_tests = False

        for line in lines:
            if line.startswith("diff --git a/"):
                target_path = line.split()[-1]
                is_tests = target_path.startswith("b/") and any(
                    p in target_path for p in test_patterns
                )

            if not is_tests:
                filtered_lines.append(line)

        return "".join(filtered_lines)

    def llm_indicates_task_completed(self, response: Any) -> bool:
        """
        Enhanced task completion detection for TraeAgent.

        Args:
            response: The LLM response

        Returns:
            True if the task appears to be completed
        """
        # Check if task_done tool was called
        if hasattr(response, 'trajectory'):
            for step_name, step_value in response.trajectory.items():
                if 'tool_name' in str(step_value) and 'task_done' in str(step_value):
                    return True

        # Fall back to parent implementation
        return super().llm_indicates_task_completed(response)

    def reflect_on_result(self, tool_results: List[Any]) -> Optional[str]:
        """
        Enhanced reflection logic for TraeAgent.

        Args:
            tool_results: List of tool execution results

        Returns:
            Optional reflection message
        """
        # Check for specific TraeAgent-related errors
        file_errors = []
        for result in tool_results:
            if isinstance(result, str):
                if "Error: File" in result and "does not exist" in result:
                    file_errors.append(result)
                elif "Error: No elements found matching JSONPath" in result:
                    return "JSON path error detected. Check the file structure and path expression."
                elif "Error: Invalid JSONPath expression" in result:
                    return "Invalid JSONPath syntax. Please correct the expression."

        if file_errors:
            return f"File access errors detected: {'; '.join(file_errors)}. Check file paths and ensure files exist."

        # Fall back to parent implementation
        return super().reflect_on_result(tool_results)

    def set_project_path(self, project_path: str):
        """
        Set the project path for the agent.

        Args:
            project_path: Path to the project root directory
        """
        self.project_path = project_path
        self.config.project_path = project_path

    def set_base_commit(self, base_commit: str):
        """
        Set the base commit for diff generation.

        Args:
            base_commit: Git commit hash or reference
        """
        self.base_commit = base_commit
        self.config.base_commit = base_commit

    def set_patch_requirements(self, must_patch: bool, patch_path: Optional[str] = None):
        """
        Set patch generation requirements.

        Args:
            must_patch: Whether a patch is required
            patch_path: Path to save the generated patch
        """
        self.must_patch = must_patch
        self.config.must_patch = "true" if must_patch else "false"
        if patch_path:
            self.patch_path = patch_path
            self.config.patch_path = patch_path

    async def cleanup_mcp_clients(self) -> None:
        """Clean up MCP clients to prevent resource leaks."""
        for client in self.mcp_clients:
            try:
                if hasattr(client, 'cleanup'):
                    await client.cleanup()
                elif hasattr(client, 'close'):
                    await client.close()
            except Exception as e:
                print(f"Warning: Failed to cleanup MCP client: {e}")

        self.mcp_clients.clear()

    def get_project_info(self) -> Dict[str, Any]:
        """
        Get information about the current project.

        Returns:
            Dictionary with project information
        """
        info = {
            "project_path": self.project_path,
            "base_commit": self.base_commit,
            "must_patch": self.must_patch,
            "patch_path": self.patch_path,
            "available_tools": self.get_available_tools(),
        }

        if self.project_path and os.path.exists(self.project_path):
            try:
                # Get basic project structure
                project_path = Path(self.project_path)
                if project_path.is_dir():
                    files = list(project_path.rglob("*"))
                    info["project_files"] = len(files)
                    info["project_structure"] = self._get_project_structure(project_path)
            except Exception as e:
                info["project_error"] = str(e)

        return info

    def _get_project_structure(self, project_path: Path, max_depth: int = 2) -> Dict[str, Any]:
        """Get a simplified project structure."""
        structure = {}

        for item in project_path.iterdir():
            if item.name.startswith('.'):
                continue

            if item.is_file():
                structure[item.name] = "file"
            elif item.is_dir() and max_depth > 0:
                structure[item.name] = self._get_project_structure(item, max_depth - 1)
            else:
                structure[item.name] = "directory"

        return structure

    def __str__(self) -> str:
        """String representation of the TraeAgent."""
        return f"DSPyTraeAgent(model={self.model}, project_path={self.project_path}, max_steps={self.max_steps})"

    def __repr__(self) -> str:
        """Detailed representation of the TraeAgent."""
        return (
            f"DSPyTraeAgent("
            f"model={self.model!r}, "
            f"project_path={self.project_path!r}, "
            f"base_commit={self.base_commit!r}, "
            f"must_patch={self.must_patch!r}, "
            f"max_steps={self.max_steps}, "
            f"tools={len(self.tools)})"
        )
