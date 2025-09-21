# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Trajectory recording utilities for DSPy trae-agent."""

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


class DSPyTrajectoryRecorder:
    """Records agent execution trajectories for analysis and debugging."""

    def __init__(
        self,
        output_path: Optional[str] = None,
        max_trajectory_length: int = 1000,
        include_tool_results: bool = True,
        include_llm_calls: bool = True,
        compress_long_outputs: bool = True,
        max_output_length: int = 1000,
    ):
        """
        Initialize the trajectory recorder.

        Args:
            output_path: Path to save trajectory files. If None, uses current directory
            max_trajectory_length: Maximum number of steps to record
            include_tool_results: Whether to include tool execution results
            include_llm_calls: Whether to include LLM call details
            compress_long_outputs: Whether to compress long outputs
            max_output_length: Maximum length for compressed outputs
        """
        self.output_path = Path(output_path) if output_path else Path.cwd()
        self.max_trajectory_length = max_trajectory_length
        self.include_tool_results = include_tool_results
        self.include_llm_calls = include_llm_calls
        self.compress_long_outputs = compress_long_outputs
        self.max_output_length = max_output_length

        self.current_trajectory: Optional[Dict[str, Any]] = None
        self.start_time: Optional[float] = None
        self.step_count = 0

    def start_recording(
        self,
        task: str,
        provider: str = "dspy",
        model: str = "default",
        max_steps: int = 10,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        Start recording a new trajectory.

        Args:
            task: The task being executed
            provider: The LLM provider
            model: The model being used
            max_steps: Maximum steps for the task
            metadata: Additional metadata to include
        """
        self.current_trajectory = {
            "task": task,
            "provider": provider,
            "model": model,
            "max_steps": max_steps,
            "metadata": metadata or {},
            "start_time": datetime.utcnow().isoformat(),
            "steps": [],
            "status": "running",
        }
        self.start_time = time.time()
        self.step_count = 0

    def record_agent_step(
        self,
        step_number: int,
        state: str,
        llm_messages: Optional[List[Any]] = None,
        llm_response: Optional[Any] = None,
        tool_calls: Optional[List[Any]] = None,
        tool_results: Optional[List[Any]] = None,
        reflection: Optional[str] = None,
        error: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        Record an agent step in the trajectory.

        Args:
            step_number: The step number
            state: The state of the step (e.g., "thinking", "calling_tool")
            llm_messages: LLM messages sent
            llm_response: LLM response received
            tool_calls: Tool calls made
            tool_results: Tool execution results
            reflection: Agent reflection on results
            error: Any error that occurred
            metadata: Additional metadata for the step
        """
        if not self.current_trajectory:
            raise RuntimeError("Trajectory recording not started. Call start_recording() first.")

        step_data = {
            "step_number": step_number,
            "state": state,
            "timestamp": datetime.utcnow().isoformat(),
            "metadata": metadata or {},
        }

        # Add LLM information if enabled
        if self.include_llm_calls:
            if llm_messages:
                step_data["llm_messages"] = self._process_messages(llm_messages)
            if llm_response:
                step_data["llm_response"] = self._process_response(llm_response)

        # Add tool information
        if tool_calls:
            step_data["tool_calls"] = self._process_tool_calls(tool_calls)
        if tool_results and self.include_tool_results:
            step_data["tool_results"] = self._process_tool_results(tool_results)

        # Add reflection and error information
        if reflection:
            step_data["reflection"] = reflection
        if error:
            step_data["error"] = error

        # Add step to trajectory
        self.current_trajectory["steps"].append(step_data)
        self.step_count += 1

        # Check trajectory length limit
        if len(self.current_trajectory["steps"]) > self.max_trajectory_length:
            self.current_trajectory["steps"].pop(0)

    def record_tool_call(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        result: Any,
        execution_time: float,
        error: Optional[str] = None,
    ):
        """
        Record a tool call in the current step.

        Args:
            tool_name: Name of the tool called
            arguments: Arguments passed to the tool
            result: Result of the tool execution
            execution_time: Time taken for execution
            error: Any error that occurred
        """
        if not self.current_trajectory or not self.current_trajectory["steps"]:
            return

        current_step = self.current_trajectory["steps"][-1]

        if "tool_calls" not in current_step:
            current_step["tool_calls"] = []

        tool_call_data = {
            "tool_name": tool_name,
            "arguments": self._sanitize_arguments(arguments),
            "result": self._process_result(result),
            "execution_time": execution_time,
            "timestamp": datetime.utcnow().isoformat(),
        }

        if error:
            tool_call_data["error"] = error

        current_step["tool_calls"].append(tool_call_data)

    def record_llm_call(
        self,
        prompt: str,
        response: str,
        execution_time: float,
        tokens_used: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        Record an LLM call in the current step.

        Args:
            prompt: The prompt sent to the LLM
            response: The response from the LLM
            tokens_used: Number of tokens used
            execution_time: Time taken for the call
            metadata: Additional metadata
        """
        if not self.current_trajectory or not self.current_trajectory["steps"]:
            return

        current_step = self.current_trajectory["steps"][-1]

        if self.include_llm_calls:
            current_step["llm_call"] = {
                "prompt": self._compress_output(prompt) if self.compress_long_outputs else prompt,
                "response": self._compress_output(response) if self.compress_long_outputs else response,
                "tokens_used": tokens_used,
                "execution_time": execution_time,
                "timestamp": datetime.utcnow().isoformat(),
                "metadata": metadata or {},
            }

    def finalize_recording(self, success: bool, final_result: Optional[str] = None):
        """
        Finalize the trajectory recording.

        Args:
            success: Whether the task was successful
            final_result: The final result of the task
        """
        if not self.current_trajectory:
            raise RuntimeError("Trajectory recording not started. Call start_recording() first.")

        end_time = time.time()
        execution_time = end_time - self.start_time if self.start_time else 0

        self.current_trajectory.update({
            "end_time": datetime.utcnow().isoformat(),
            "execution_time": execution_time,
            "success": success,
            "final_result": final_result,
            "status": "completed",
            "total_steps": len(self.current_trajectory["steps"]),
        })

        # Save the trajectory
        self._save_trajectory()

    def _save_trajectory(self):
        """Save the current trajectory to a file."""
        if not self.current_trajectory:
            return

        # Create output directory if it doesn't exist
        self.output_path.mkdir(parents=True, exist_ok=True)

        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"trajectory_{timestamp}.json"
        filepath = self.output_path / filename

        # Save trajectory
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.current_trajectory, f, indent=2, ensure_ascii=False, default=str)

        print(f"Trajectory saved to: {filepath}")

    def _process_messages(self, messages: List[Any]) -> List[Dict[str, Any]]:
        """Process LLM messages for recording."""
        processed = []
        for msg in messages:
            if hasattr(msg, '__dict__'):
                msg_dict = {}
                for key, value in msg.__dict__.items():
                    if not key.startswith('_'):
                        msg_dict[key] = self._process_value(value)
                processed.append(msg_dict)
            else:
                processed.append(self._process_value(msg))
        return processed

    def _process_response(self, response: Any) -> Dict[str, Any]:
        """Process LLM response for recording."""
        if hasattr(response, '__dict__'):
            response_dict = {}
            for key, value in response.__dict__.items():
                if not key.startswith('_'):
                    response_dict[key] = self._process_value(value)
            return response_dict
        return self._process_value(response)

    def _process_tool_calls(self, tool_calls: List[Any]) -> List[Dict[str, Any]]:
        """Process tool calls for recording."""
        processed = []
        for call in tool_calls:
            if hasattr(call, '__dict__'):
                call_dict = {}
                for key, value in call.__dict__.items():
                    if not key.startswith('_'):
                        call_dict[key] = self._process_value(value)
                processed.append(call_dict)
            else:
                processed.append(self._process_value(call))
        return processed

    def _process_tool_results(self, tool_results: List[Any]) -> List[Dict[str, Any]]:
        """Process tool results for recording."""
        processed = []
        for result in tool_results:
            if hasattr(result, '__dict__'):
                result_dict = {}
                for key, value in result.__dict__.items():
                    if not key.startswith('_'):
                        result_dict[key] = self._process_value(value)
                processed.append(result_dict)
            else:
                processed.append(self._process_value(result))
        return processed

    def _process_value(self, value: Any) -> Any:
        """Process a value for recording."""
        if isinstance(value, (str, int, float, bool)):
            if isinstance(value, str) and self.compress_long_outputs:
                return self._compress_output(value)
            return value
        elif isinstance(value, (list, tuple)):
            return [self._process_value(item) for item in value]
        elif isinstance(value, dict):
            return {k: self._process_value(v) for k, v in value.items()}
        else:
            return str(value)

    def _process_result(self, result: Any) -> Any:
        """Process a tool result for recording."""
        if isinstance(result, str):
            return self._compress_output(result) if self.compress_long_outputs else result
        return self._process_value(result)

    def _sanitize_arguments(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitize tool arguments for recording."""
        sanitized = {}
        for key, value in arguments.items():
            # Remove sensitive information
            if key.lower() in ['password', 'token', 'secret', 'key']:
                sanitized[key] = "***REDACTED***"
            else:
                sanitized[key] = self._process_value(value)
        return sanitized

    def _compress_output(self, output: str) -> str:
        """Compress long outputs."""
        if len(output) <= self.max_output_length:
            return output
        return output[:self.max_output_length] + f"... [truncated {len(output) - self.max_output_length} characters]"

    def get_current_trajectory(self) -> Optional[Dict[str, Any]]:
        """Get the current trajectory data."""
        return self.current_trajectory

    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the current trajectory."""
        if not self.current_trajectory:
            return {}

        steps = self.current_trajectory.get("steps", [])
        total_tool_calls = sum(len(step.get("tool_calls", [])) for step in steps)
        total_errors = sum(1 for step in steps if "error" in step)

        return {
            "total_steps": len(steps),
            "total_tool_calls": total_tool_calls,
            "total_errors": total_errors,
            "execution_time": self.current_trajectory.get("execution_time", 0),
            "success": self.current_trajectory.get("success", False),
            "status": self.current_trajectory.get("status", "unknown"),
        }

    def clear(self):
        """Clear the current trajectory."""
        self.current_trajectory = None
        self.start_time = None
        self.step_count = 0


class TrajectoryAnalyzer:
    """Analyze recorded trajectories for insights and debugging."""

    @staticmethod
    def load_trajectory(file_path: str) -> Dict[str, Any]:
        """Load a trajectory from a JSON file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    @staticmethod
    def analyze_trajectory(trajectory: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze a trajectory and return insights."""
        steps = trajectory.get("steps", [])

        analysis = {
            "total_steps": len(steps),
            "execution_time": trajectory.get("execution_time", 0),
            "success": trajectory.get("success", False),
            "tool_usage": {},
            "error_analysis": {},
            "step_distribution": {},
            "llm_call_analysis": {},
        }

        # Analyze tool usage
        for step in steps:
            tool_calls = step.get("tool_calls", [])
            for call in tool_calls:
                tool_name = call.get("tool_name", "unknown")
                analysis["tool_usage"][tool_name] = analysis["tool_usage"].get(tool_name, 0) + 1

            # Analyze step states
            state = step.get("state", "unknown")
            analysis["step_distribution"][state] = analysis["step_distribution"].get(state, 0) + 1

            # Analyze errors
            if "error" in step:
                error_msg = step["error"]
                error_type = error_msg.split(":")[0] if ":" in error_msg else "unknown"
                analysis["error_analysis"][error_type] = analysis["error_analysis"].get(error_type, 0) + 1

            # Analyze LLM calls
            if "llm_call" in step:
                llm_call = step["llm_call"]
                tokens = llm_call.get("tokens_used", 0)
                if tokens > 0:
                    analysis["llm_call_analysis"]["total_tokens"] = analysis["llm_call_analysis"].get("total_tokens", 0) + tokens
                    analysis["llm_call_analysis"]["total_calls"] = analysis["llm_call_analysis"].get("total_calls", 0) + 1

        return analysis

    @staticmethod
    def compare_trajectories(trajectory1: Dict[str, Any], trajectory2: Dict[str, Any]) -> Dict[str, Any]:
        """Compare two trajectories and return differences."""
        analysis1 = TrajectoryAnalyzer.analyze_trajectory(trajectory1)
        analysis2 = TrajectoryAnalyzer.analyze_trajectory(trajectory2)

        comparison = {
            "execution_time_diff": analysis2["execution_time"] - analysis1["execution_time"],
            "steps_diff": analysis2["total_steps"] - analysis1["total_steps"],
            "success_changed": analysis1["success"] != analysis2["success"],
            "tool_usage_diff": {},
            "error_diff": {},
        }

        # Compare tool usage
        all_tools = set(analysis1["tool_usage"].keys()) | set(analysis2["tool_usage"].keys())
        for tool in all_tools:
            count1 = analysis1["tool_usage"].get(tool, 0)
            count2 = analysis2["tool_usage"].get(tool, 0)
            if count1 != count2:
                comparison["tool_usage_diff"][tool] = count2 - count1

        # Compare errors
        all_errors = set(analysis1["error_analysis"].keys()) | set(analysis2["error_analysis"].keys())
        for error_type in all_errors:
            count1 = analysis1["error_analysis"].get(error_type, 0)
            count2 = analysis2["error_analysis"].get(error_type, 0)
            if count1 != count2:
                comparison["error_diff"][error_type] = count2 - count1

        return comparison
