# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Configuration utilities for DSPy trae-agent."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ModelConfig:
    """Configuration for the language model."""

    model: str = "gpt-4"
    model_provider: str = "openai"
    temperature: float = 0.7
    max_tokens: int = 4000
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0


@dataclass
class MCPServerConfig:
    """Configuration for MCP (Model Context Protocol) servers."""

    command: str
    args: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)


@dataclass
class DSPyTraeAgentConfig:
    """Configuration for DSPy TraeAgent."""

    # Model configuration
    model: ModelConfig = field(default_factory=ModelConfig)

    # Agent behavior
    max_steps: int = 10
    system_prompt: Optional[str] = None

    # Tool configuration
    tools: List[str] = field(default_factory=lambda: [
        "bash",
        "str_replace_based_edit_tool",
        "json_edit_tool",
        "sequentialthinking",
        "task_done"
    ])

    # Project configuration
    project_path: Optional[str] = None
    base_commit: Optional[str] = None
    must_patch: bool = False
    patch_path: Optional[str] = None

    # MCP configuration
    mcp_servers: Dict[str, MCPServerConfig] = field(default_factory=dict)
    allow_mcp_servers: List[str] = field(default_factory=list)

    # Execution configuration
    enable_trajectory_recording: bool = False
    enable_cli_console: bool = False
    parallel_tool_calls: bool = True

    # Advanced configuration
    timeout: float = 120.0
    retry_attempts: int = 3
    verbose: bool = False

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "DSPyTraeAgentConfig":
        """Create configuration from a dictionary."""
        # Handle model config
        model_config_dict = config_dict.pop("model", {})
        model_config = ModelConfig(**model_config_dict)

        # Handle MCP servers
        mcp_servers_dict = config_dict.pop("mcp_servers", {})
        mcp_servers = {
            name: MCPServerConfig(**server_config)
            for name, server_config in mcp_servers_dict.items()
        }

        # Create main config
        return cls(
            model=model_config,
            mcp_servers=mcp_servers,
            **config_dict
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to a dictionary."""
        result = {
            "model": self.model.__dict__,
            "max_steps": self.max_steps,
            "system_prompt": self.system_prompt,
            "tools": self.tools,
            "project_path": self.project_path,
            "base_commit": self.base_commit,
            "must_patch": self.must_patch,
            "patch_path": self.patch_path,
            "mcp_servers": {
                name: server.__dict__
                for name, server in self.mcp_servers.items()
            },
            "allow_mcp_servers": self.allow_mcp_servers,
            "enable_trajectory_recording": self.enable_trajectory_recording,
            "enable_cli_console": self.enable_cli_console,
            "parallel_tool_calls": self.parallel_tool_calls,
            "timeout": self.timeout,
            "retry_attempts": self.retry_attempts,
            "verbose": self.verbose,
        }

        # Remove None values
        return {k: v for k, v in result.items() if v is not None}

    def validate(self) -> List[str]:
        """Validate the configuration and return a list of errors."""
        errors = []

        # Validate model config
        if not self.model.model:
            errors.append("Model name is required")

        if self.model.temperature < 0 or self.model.temperature > 2:
            errors.append("Temperature must be between 0 and 2")

        if self.max_steps <= 0:
            errors.append("Max steps must be positive")

        if self.must_patch and not self.patch_path:
            errors.append("Patch path is required when must_patch is True")

        if self.project_path and not self.project_path.startswith('/'):
            errors.append("Project path must be absolute")

        # Validate tool names
        valid_tools = {
            "bash",
            "str_replace_based_edit_tool",
            "json_edit_tool",
            "sequentialthinking",
            "task_done"
        }

        for tool in self.tools:
            if tool not in valid_tools:
                errors.append(f"Unknown tool: {tool}")

        # Validate MCP servers
        for server_name in self.allow_mcp_servers:
            if server_name not in self.mcp_servers:
                errors.append(f"MCP server '{server_name}' is allowed but not configured")

        return errors

    def is_valid(self) -> bool:
        """Check if the configuration is valid."""
        return len(self.validate()) == 0

    def get_effective_tools(self) -> List[str]:
        """Get the effective list of tools to use."""
        if not self.allow_mcp_servers:
            return self.tools

        # Start with base tools
        effective_tools = self.tools.copy()

        # Add MCP tools for allowed servers
        for server_name in self.allow_mcp_servers:
            if server_name in self.mcp_servers:
                # In a real implementation, we would discover tools from MCP
                # For now, we'll just add a placeholder
                effective_tools.append(f"mcp_{server_name}")

        return effective_tools


def load_config_from_file(file_path: str) -> DSPyTraeAgentConfig:
    """Load configuration from a JSON or YAML file."""
    import json
    import yaml
    from pathlib import Path

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")

    with open(path, 'r', encoding='utf-8') as f:
        if path.suffix.lower() in ['.yaml', '.yml']:
            config_dict = yaml.safe_load(f)
        elif path.suffix.lower() == '.json':
            config_dict = json.load(f)
        else:
            raise ValueError(f"Unsupported configuration file format: {path.suffix}")

    return DSPyTraeAgentConfig.from_dict(config_dict)


def save_config_to_file(config: DSPyTraeAgentConfig, file_path: str):
    """Save configuration to a JSON or YAML file."""
    import json
    import yaml
    from pathlib import Path

    path = Path(file_path)
    config_dict = config.to_dict()

    # Create parent directories if they don't exist
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, 'w', encoding='utf-8') as f:
        if path.suffix.lower() in ['.yaml', '.yml']:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)
        elif path.suffix.lower() == '.json':
            json.dump(config_dict, f, indent=2)
        else:
            raise ValueError(f"Unsupported configuration file format: {path.suffix}")


def create_default_config() -> DSPyTraeAgentConfig:
    """Create a default configuration for development/testing."""
    return DSPyTraeAgentConfig(
        model=ModelConfig(
            model="gpt-4",
            temperature=0.1,
            max_tokens=4000
        ),
        max_steps=15,
        tools=["bash", "str_replace_based_edit_tool", "sequentialthinking", "task_done"],
        enable_trajectory_recording=True,
        enable_cli_console=True,
        verbose=True
    )


def create_production_config() -> DSPyTraeAgentConfig:
    """Create a production-ready configuration."""
    return DSPyTraeAgentConfig(
        model=ModelConfig(
            model="gpt-4-turbo",
            temperature=0.0,
            max_tokens=8000
        ),
        max_steps=50,
        timeout=300.0,
        retry_attempts=5,
        enable_trajectory_recording=True,
        verbose=False
    )
