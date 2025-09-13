# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CLI console utilities for DSPy trae-agent."""

import sys
import time
from typing import Any, Dict, List, Optional, Union

from .trajectory_recorder import DSPyTrajectoryRecorder


class DSPyCLIConsole:
    """CLI console for displaying agent execution status and progress."""

    def __init__(
        self,
        enable_colors: bool = True,
        enable_progress: bool = True,
        enable_animation: bool = True,
        output_stream=None,
        max_display_length: int = 1000,
    ):
        """
        Initialize the CLI console.

        Args:
            enable_colors: Whether to use colored output
            enable_progress: Whether to show progress indicators
            enable_animation: Whether to enable animated elements
            output_stream: Output stream to use (defaults to sys.stdout)
            max_display_length: Maximum length for displayed content
        """
        self.enable_colors = enable_colors and self._supports_color()
        self.enable_progress = enable_progress
        self.enable_animation = enable_animation
        self.output_stream = output_stream or sys.stdout
        self.max_display_length = max_display_length

        self.current_step = 0
        self.total_steps = 0
        self.start_time = None
        self.last_update_time = 0
        self.animation_frame = 0
        self.animation_chars = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

        # Color codes
        self.colors = {
            'reset': '\033[0m',
            'bold': '\033[1m',
            'red': '\033[91m',
            'green': '\033[92m',
            'yellow': '\033[93m',
            'blue': '\033[94m',
            'magenta': '\033[95m',
            'cyan': '\033[96m',
            'white': '\033[97m',
            'gray': '\033[90m',
        } if self.enable_colors else {}

    def _supports_color(self) -> bool:
        """Check if the terminal supports color output."""
        # Check if we're running in a terminal
        if not hasattr(self.output_stream, 'isatty') or not self.output_stream.isatty():
            return False

        # Check common environment variables
        import os
        if os.environ.get('NO_COLOR'):
            return False
        if os.environ.get('TERM') in ['dumb', 'unknown']:
            return False

        return True

    def _colorize(self, text: str, color: str) -> str:
        """Apply color to text if colors are enabled."""
        if color in self.colors:
            return f"{self.colors[color]}{text}{self.colors['reset']}"
        return text

    def _truncate(self, text: str, max_length: Optional[int] = None) -> str:
        """Truncate text to maximum length."""
        max_len = max_length or self.max_display_length
        if len(text) <= max_len:
            return text
        return text[:max_len - 3] + "..."

    def write(self, text: str, color: Optional[str] = None, end: str = "\n"):
        """Write text to the output stream."""
        if color:
            text = self._colorize(text, color)
        print(text, end=end, file=self.output_stream, flush=True)

    def write_line(self, text: str, color: Optional[str] = None):
        """Write a line of text to the output stream."""
        self.write(text, color, end="\n")

    def write_error(self, text: str):
        """Write an error message."""
        self.write_line(f"❌ {text}", "red")

    def write_success(self, text: str):
        """Write a success message."""
        self.write_line(f"✅ {text}", "green")

    def write_warning(self, text: str):
        """Write a warning message."""
        self.writec_line(f"⚠️l  {text}", "yellow")

    def write_info(self, text: str):
        """Write an info message."""
        self.write_line(f"ℹ️  {text}", "cyan")

    def write_debug(self, text: str):
        """Write a debug message."""
        self.write_line(f"🔍 {text}", "gray")

    def update_status(
        self,
        step: Optional[Any] = None,
        agent_execution: Optional[Any] = None,
        task: Optional[str] = None,
    ):
        """Update the status display."""
        current_time = time.time()

        # Update timing
        if agent_execution and hasattr(agent_execution, 'execution_time'):
            execution_time = agent_execution.execution_time
        else:
            execution_time = current_time - self.start_time if self.start_time else 0

        # Update step information
        if step and hasattr(step, 'step_number'):
            self.current_step = step.step_number
        elif agent_execution and hasattr(agent_execution, 'steps'):
            self.current_step = len(agent_execution.steps)

        if agent_execution and hasattr(agent_execution, 'max_steps'):
            self.total_steps = agent_execution.max_steps

        # Only update if enough time has passed (to avoid flickering)
        if current_time - self.last_update_time < 0.1 and self.enable_animation:
            return

        self.last_update_time = current_time

        # Clear the current line
        if self.enable_progress:
            self._clear_line()

        # Build status line
        status_parts = []

        # Add progress indicator
        if self.enable_progress and self.total_steps > 0:
            progress = self.current_step / self.total_steps
            progress_bar = self._create_progress_bar(progress, width=20)
            status_parts.append(f"[{progress_bar}]")

        # Add step counter
        if self.total_steps > 0:
            status_parts.append(f"Step {self.current_step}/{self.total_steps}")
        else:
            status_parts.append(f"Step {self.current_step}")

        # Add execution time
        status_parts.append(f"({execution_time:.1f}s)")

        # Add animation
        if self.enable_animation:
            self.animation_frame = (self.animation_frame + 1) % len(self.animation_chars)
            status_parts.append(self.animation_chars[self.animation_frame])

        # Add step state
        if step and hasattr(step, 'state'):
            state = step.state.upper()
            if state == "ERROR":
                status_color = "red"
            elif state == "COMPLETED":
                status_color = "green"
            elif state == "THINKING":
                status_color = "blue"
            elif state == "CALLING_TOOL":
                status_color = "yellow"
            else:
                status_color = "white"
            status_parts.append(f"[{self._colorize(state, status_color)}]")

        # Write status line
        status_line = " ".join(status_parts)
        self.write(status_line, end="\r")

        # Write step details if available
        if step and hasattr(step, 'llm_response') and step.llm_response:
            self._write_step_details(step)

    def _clear_line(self):
        """Clear the current line."""
        self.write("\r\033[K", end="")

    def _create_progress_bar(self, progress: float, width: int = 20) -> str:
        """Create a progress bar string."""
        filled = int(progress * width)
        bar = "█" * filled + "░" * (width - filled)
        color = "green" if progress >= 1.0 else "yellow" if progress >= 0.5 else "red"
        return self._colorize(bar, color)

    def _write_step_details(self, step: Any):
        """Write detailed information about the current step."""
        # Write LLM response if available
        if hasattr(step, 'llm_response') and step.llm_response:
            response_text = str(step.llm_response)
            if response_text and response_text != "None":
                truncated = self._truncate(response_text, 80)
                self.write_debug(f"LLM: {truncated}")

        # Write tool calls if available
        if hasattr(step, 'tool_calls') and step.tool_calls:
            for tool_call in step.tool_calls:
                tool_name = getattr(tool_call, 'name', 'unknown')
                self.write_info(f"Tool: {tool_name}")

        # Write tool results if available
        if hasattr(step, 'tool_results') and step.tool_results:
            for result in step.tool_results:
                if hasattr(result, 'success') and not result.success:
                    error_msg = getattr(result, 'error', 'Unknown error')
                    self.write_error(f"Tool failed: {error_msg}")

        # Write reflection if available
        if hasattr(step, 'reflection') and step.reflection:
            self.write_info(f"Reflection: {step.reflection}")

        # Write error if available
        if hasattr(step, 'error') and step.error:
            self.write_error(f"Error: {step.error}")

    def start_task(self, task: str, max_steps: int = 10):
        """Start a new task."""
        self.start_time = time.time()
        self.current_step = 0
        self.total_steps = max_steps
        self.animation_frame = 0

        self.write_line("=" * 60, "blue")
        self.write_line(f"🚀 Starting Task", "bold")
        self.write_line(f"Task: {self._truncate(task, 100)}", "cyan")
        self.write_line(f"Max Steps: {max_steps}", "white")
        self.write_line("=" * 60, "blue")

    def complete_task(self, success: bool, result: str, execution_time: float):
        """Complete the current task."""
        self._clear_line()  # Clear any status line

        if success:
            self.write_success("Task Completed Successfully!")
        else:
            self.write_error("Task Failed!")

        self.write_line(f"Result: {self._truncate(result, 200)}", "white")
        self.write_line(f"Execution Time: {execution_time:.2f}s", "cyan")
        self.write_line("=" * 60, "blue")

    def show_tool_execution(self, tool_name: str, arguments: Dict[str, Any], result: str):
        """Show tool execution details."""
        self.write_info(f"Executing: {tool_name}")

        # Show arguments (sanitized)
        if arguments:
            args_str = ", ".join(f"{k}={v}" for k, v in arguments.items())
            self.write_debug(f"Arguments: {self._truncate(args_str, 100)}")

        # Show result
        if result:
            if result.startswith("Error:"):
                self.write_error(f"Result: {self._truncate(result, 200)}")
            else:
                self.write_success(f"Result: {self._truncate(result, 200)}")

    def show_trajectory_summary(self, trajectory_recorder: DSPyTrajectoryRecorder):
        """Show a summary of the recorded trajectory."""
        if not trajectory_recorder.current_trajectory:
            return

        stats = trajectory_recorder.get_statistics()

        self.write_line("\n📊 Trajectory Summary", "bold")
        self.write_line(f"Total Steps: {stats.get('total_steps', 0)}", "white")
        self.write_line(f"Total Tool Calls: {stats.get('total_tool_calls', 0)}", "white")
        self.write_line(f"Total Errors: {stats.get('total_errors', 0)}", "white")
        self.write_line(f"Execution Time: {stats.get('execution_time', 0):.2f}s", "cyan")
        self.write_line(f"Success: {'✅ Yes' if stats.get('success', False) else '❌ No'}",
                       "green" if stats.get('success', False) else "red")

        # Show tool usage
        tool_usage = stats.get('tool_usage', {})
        if tool_usage:
            self.write_line("\n🔧 Tool Usage:", "bold")
            for tool, count in tool_usage.items():
                self.write_line(f"  {tool}: {count}", "white")

    def show_help(self):
        """Show help information."""
        help_text = """
🤖 DSPy TraeAgent CLI Console

Status Indicators:
  ✅  Success
  ❌  Error
  ⚠️  Warning
  ℹ️  Info
  🔍  Debug

Progress Bar:
  [████████░░░░░░] - Green: Complete, Yellow: In Progress, Red: Early Stage

Step States:
  [THINKING]     - Agent is reasoning
  [CALLING_TOOL] - Agent is executing tools
  [COMPLETED]    - Step completed successfully
  [ERROR]        - Step failed

Keyboard Shortcuts:
  Ctrl+C - Cancel current task
  Ctrl+L - Clear screen
"""
        self.write_line(help_text, "cyan")

    def clear_screen(self):
        """Clear the terminal screen."""
        import os
        os.system('cls' if os.name == 'nt' else 'clear')

    def prompt_user(self, prompt: str, default: Optional[str] = None) -> str:
        """Prompt the user for input."""
        if default:
            prompt_text = f"{prompt} [{default}]: "
        else:
            prompt_text = f"{prompt}: "

        try:
            response = input(prompt_text).strip()
            return response if response else default
        except (KeyboardInterrupt, EOFError):
            self.write_line("\nOperation cancelled by user.", "yellow")
            return ""

    def confirm(self, prompt: str, default: bool = True) -> bool:
        """Ask user for confirmation."""
        default_str = "Y/n" if default else "y/N"
        prompt_text = f"{prompt} ({default_str}): "

        while True:
            try:
                response = input(prompt_text).strip().lower()
                if not response:
                    return default
                elif response in ['y', 'yes']:
                    return True
                elif response in ['n', 'no']:
                    return False
                else:
                    self.write_error("Please enter 'y' or 'n'")
            except (KeyboardInterrupt, EOFError):
                self.write_line("\nOperation cancelled by user.", "yellow")
                return False

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        # Clear any remaining status line
        self._clear_line()
        if exc_type:
            self.write_error(f"Exception occurred: {exc_val}")
