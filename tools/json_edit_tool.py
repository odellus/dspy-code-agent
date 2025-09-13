# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""DSPy JSON edit tool implementation for trae-agent."""

import json
import os
from typing import Any, Optional

import dspy


def json_edit_tool(
    path: str,
    json_path: str,
    new_value: Any,
    operation: str = "replace",
    name: Optional[str] = None,
) -> str:
    """
    Edit JSON files using JSONPath expressions.

    This tool allows you to manipulate JSON files by targeting specific elements
    using JSONPath expressions. You can replace, add, or remove elements in
    the JSON structure.

    Args:
        path: Path to the JSON file (must be absolute)
        json_path: JSONPath expression to target element (e.g., "$.database.port")
        new_value: New value to set (can be any JSON-serializable type)
        operation: Operation type ("replace", "add", or "remove")
        name: Optional name for the edit operation (for logging purposes)

    Returns:
        Operation result or error message

    Examples:
        # Replace a value
        result = json_edit_tool("/repo/config.json", "$.database.port", 5432)

        # Add to an array
        result = json_edit_tool("/repo/data.json", "$.users", {"name": "Alice"}, "add")

        # Remove a property
        result = json_edit_tool("/repo/config.json", "$.debug", None, "remove")
    """
    try:
        # Validate path
        if not os.path.isabs(path):
            return f"Error: Path {path} is not absolute. It should start with '/'."

        if not os.path.exists(path):
            return f"Error: File {path} does not exist."

        # Read JSON file
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            return f"Error: Invalid JSON in file {path}: {str(e)}"
        except Exception as e:
            return f"Error reading file {path}: {str(e)}"

        # Parse and apply JSONPath
        try:
            result = _apply_jsonpath_operation(data, json_path, new_value, operation)
            if result.startswith("Error"):
                return result
        except Exception as e:
            return f"Error applying JSONPath operation: {str(e)}"

        # Write back to file
        try:
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            return f"Error writing to file {path}: {str(e)}"

        # Prepare success message
        operation_name = operation.title()
        if name:
            return f"JSON {operation_name} operation '{name}' completed successfully."
        else:
            return f"JSON {operation_name} operation completed successfully."

    except Exception as e:
        return f"Error in JSON edit operation: {str(e)}"


def _apply_jsonpath_operation(data: Any, json_path: str, new_value: Any, operation: str) -> str:
    """Apply JSONPath operation to the data."""
    try:
        from jsonpath_ng import parse
        from jsonpath_ng.exceptions import JsonPathParserError
    except ImportError:
        return "Error: jsonpath-ng library is required for JSON editing. Install with: pip install jsonpath-ng"

    # Parse JSONPath
    try:
        jsonpath_expr = parse(json_path)
    except JsonPathParserError as e:
        return f"Error: Invalid JSONPath expression '{json_path}': {str(e)}"

    # Find matches
    matches = jsonpath_expr.find(data)

    if not matches:
        return f"Error: No elements found matching JSONPath '{json_path}'."

    # Apply operation based on type
    if operation == "replace":
        for match in matches:
            match.value = new_value
        return "success"

    elif operation == "add":
        if len(matches) == 1:
            match = matches[0]
            parent = match.context.value
            field = match.path.fields[-1] if match.path.fields else None

            if isinstance(parent, list):
                if field is not None and isinstance(field, int):
                    # Insert at specific index
                    parent.insert(field, new_value)
                else:
                    # Append to list
                    parent.append(new_value)
            elif isinstance(parent, dict):
                if field is not None:
                    # Add/replace dictionary field
                    parent[field] = new_value
                else:
                    return "Error: Cannot determine field name for add operation."
            else:
                return "Error: Cannot add to non-container type."
        else:
            return f"Error: Add operation requires exactly one match, found {len(matches)}."

    elif operation == "remove":
        for match in matches:
            parent = match.context.value
            field = match.path.fields[-1] if match.path.fields else None

            if isinstance(parent, list):
                if field is not None and isinstance(field, int) and 0 <= field < len(parent):
                    parent.pop(field)
                else:
                    # Try to remove by value
                    try:
                        parent.remove(match.value)
                    except ValueError:
                        return f"Error: Value {match.value} not found in list."
            elif isinstance(parent, dict):
                if field is not None and field in parent:
                    del parent[field]
                else:
                    return f"Error: Field '{field}' not found in dictionary."
            else:
                return "Error: Cannot remove from non-container type."
        return "success"

    else:
        return f"Error: Invalid operation '{operation}'. Valid operations are: replace, add, remove."


# Create DSPy Tool instance
def get_json_edit_tool() -> dspy.Tool:
    """Get DSPy Tool instance for JSON edit."""
    return dspy.Tool(
        func=json_edit_tool,
        name="json_edit_tool",
        desc=json_edit_tool.__doc__
    )
