# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""DSPy edit tool implementation for trae-agent."""

import os
import subprocess
from pathlib import Path
from typing import List, Optional

import dspy


def edit_tool(
    command: str,
    path: str,
    file_text: Optional[str] = None,
    old_str: Optional[str] = None,
    new_str: Optional[str] = None,
    insert_line: Optional[int] = None,
    view_range: Optional[List[int]] = None,
) -> str:
    """
    Custom editing tool for viewing, creating and editing files with persistent state.

    * State is persistent across command calls and discussions with the user
    * If `path` is a file, `view` displays the result of applying `cat -n`. If `path` is a directory, `view` lists non-hidden files and directories up to 2 levels deep
    * The `create` command cannot be used if the specified `path` already exists as a file !!! If you know that the `path` already exists, please remove it first and then perform the `create` operation!
    * If a `command` generates a long output, it will be truncated and marked with `<response clipped>`

    Notes for using the `str_replace` command:
    * The `old_str` parameter should match EXACTLY one or more consecutive lines from the original file. Be mindful of whitespaces!
    * If the `old_str` parameter is not unique in the file, the replacement will not be performed. Make sure to include enough context in `old_str` to make it unique
    * The `new_str` parameter should contain the edited lines that should replace the `old_str`

    Args:
        command: The command to run (view, create, str_replace, insert)
        path: Absolute path to file or directory
        file_text: Required for create command - content of the file to create
        old_str: Required for str_replace - string to replace
        new_str: Optional for str_replace, required for insert - replacement string
        insert_line: Required for insert - line number after which to insert
        view_range: Optional for view - line range [start, end] to display

    Returns:
        Operation result or error message

    Example:
        result = edit_tool("view", path="/repo/file.py")
        result = edit_tool("create", path="/repo/new.py", file_text="print('hello')")
        result = edit_tool("str_replace", path="/repo/file.py", old_str="old", new_str="new")
    """
    try:
        # Validate path
        if not os.path.isabs(path):
            return f"Error: Path {path} is not absolute. It should start with '/'."

        path_obj = Path(path)

        # Validate command
        valid_commands = ["view", "create", "str_replace", "insert"]
        if command not in valid_commands:
            return f"Error: Invalid command '{command}'. Valid commands are: {', '.join(valid_commands)}"

        # Handle different commands
        if command == "view":
            return _handle_view(path_obj, view_range)
        elif command == "create":
            return _handle_create(path_obj, file_text)
        elif command == "str_replace":
            return _handle_str_replace(path_obj, old_str, new_str)
        elif command == "insert":
            return _handle_insert(path_obj, insert_line, new_str)

    except Exception as e:
        return f"Error in edit operation: {str(e)}"


def _handle_view(path_obj: Path, view_range: Optional[List[int]]) -> str:
    """Handle the view command."""
    if path_obj.is_dir():
        if view_range:
            return "Error: view_range parameter is not allowed when path points to a directory."

        try:
            result = subprocess.run(
                ["find", str(path_obj), "-maxdepth", "2", "-not", "-path", "*/\\.*"],
                capture_output=True,
                text=True,
                check=True
            )
            output = result.stdout
            return f"Here's the files and directories up to 2 levels deep in {path_obj}, excluding hidden items:\n{output}\n"
        except subprocess.CalledProcessError as e:
            return f"Error listing directory: {e.stderr}"

    # File viewing
    if not path_obj.exists():
        return f"Error: File {path_obj} does not exist."

    try:
        with open(path_obj, 'r', encoding='utf-8') as f:
            content = f.read()
    except Exception as e:
        return f"Error reading file: {str(e)}"

    # Handle view range
    if view_range:
        if len(view_range) != 2 or not all(isinstance(i, int) for i in view_range):
            return "Error: Invalid view_range. It should be a list of two integers."

        lines = content.split('\n')
        n_lines = len(lines)
        start_line, end_line = view_range

        if start_line < 1 or start_line > n_lines:
            return f"Error: Invalid view_range start line {start_line}. File has {n_lines} lines."

        if end_line != -1 and end_line > n_lines:
            return f"Error: Invalid view_range end line {end_line}. File has {n_lines} lines."

        if end_line != -1 and end_line < start_line:
            return f"Error: Invalid view_range: end line {end_line} is less than start line {start_line}."

        if end_line == -1:
            content = '\n'.join(lines[start_line - 1:])
        else:
            content = '\n'.join(lines[start_line - 1:end_line])

    # Format with line numbers
    lines = content.split('\n')
    numbered_lines = [f"{i+1:4d}: {line}" for i, line in enumerate(lines)]
    return '\n'.join(numbered_lines)


def _handle_create(path_obj: Path, file_text: Optional[str]) -> str:
    """Handle the create command."""
    if file_text is None:
        return "Error: file_text parameter is required for create command."

    if path_obj.exists():
        return f"Error: File already exists at {path_obj}. Cannot overwrite files using create command."

    try:
        # Create parent directories if they don't exist
        path_obj.parent.mkdir(parents=True, exist_ok=True)

        with open(path_obj, 'w', encoding='utf-8') as f:
            f.write(file_text)

        return f"File created successfully at {path_obj}"
    except Exception as e:
        return f"Error creating file: {str(e)}"


def _handle_str_replace(path_obj: Path, old_str: Optional[str], new_str: Optional[str]) -> str:
    """Handle the str_replace command."""
    if old_str is None:
        return "Error: old_str parameter is required for str_replace command."

    if not path_obj.exists():
        return f"Error: File {path_obj} does not exist."

    try:
        with open(path_obj, 'r', encoding='utf-8') as f:
            content = f.read()

        # Check if old_str exists
        if old_str not in content:
            return f"Error: The string to replace was not found in the file. Make sure it matches exactly."

        # Count occurrences
        occurrences = content.count(old_str)
        if occurrences > 1:
            return f"Error: The string to replace appears {occurrences} times. Please provide more context to make it unique."

        # Perform replacement
        new_content = content.replace(old_str, new_str or "")

        with open(path_obj, 'w', encoding='utf-8') as f:
            f.write(new_content)

        return "String replacement completed successfully."

    except Exception as e:
        return f"Error in string replacement: {str(e)}"


def _handle_insert(path_obj: Path, insert_line: Optional[int], new_str: Optional[str]) -> str:
    """Handle the insert command."""
    if insert_line is None:
        return "Error: insert_line parameter is required for insert command."

    if new_str is None:
        return "Error: new_str parameter is required for insert command."

    if not path_obj.exists():
        return f"Error: File {path_obj} does not exist."

    try:
        with open(path_obj, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        if insert_line < 0 or insert_line > len(lines):
            return f"Error: insert_line {insert_line} is out of range. File has {len(lines)} lines."

        # Insert after the specified line
        lines.insert(insert_line, new_str + '\n')

        with open(path_obj, 'w', encoding='utf-8') as f:
            f.writelines(lines)

        return "String insertion completed successfully."

    except Exception as e:
        return f"Error in string insertion: {str(e)}"


# Create DSPy Tool instance
def get_edit_tool() -> dspy.Tool:
    """Get DSPy Tool instance for edit."""
    return dspy.Tool(
        func=edit_tool,
        name="str_replace_based_edit_tool",
        desc=edit_tool.__doc__
    )
