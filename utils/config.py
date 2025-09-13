
```# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Configuration utilities for DSPy trae-agent with DSPy provider integration."""

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import dspy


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

    def to_dspy_lm(self) -> dspy.LM:
        """Convert to DSPy LM instance."""
        return dspy.LM(
            model=self.model,
            model_type=self.model_provider,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            top_p=self.top_p,
            frequency_penalty=self.frequency_penalty,
            presence_penalty=self.presence_penalty,
        )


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
    must_patch: str = "false"
    patch_path: Optional[str] = None

    # MCP configuration
    mcp_servers_config: Dict[str, MCPServerConfig] = field(default_factory=dict)
    allow_mcp_servers: Optional[List[str]] = None

    # Optimization configuration
    optimization: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "DSPyTraeAgentConfig":
        """Create configuration from environment variables."""
        config = cls()

        # Model configuration from environment
        config.model.model = os.getenv("DSPY_MODEL", config.model.model)
        config.model.model_provider = os.getenv("DSPY_MODEL_PROVIDER", config.model.model_provider)
        config.model.temperature = float(os.getenv("DSPY_TEMPERATURE", config.model.temperature))
        config.model.max_tokens = int(os.getenv("DSPY_MAX_TOKENS", config.model.max_tokens))
        config.model.top_p = float(os.getenv("DSPY_TOP_P", config.model.top_p))
        config.model.frequency_penalty = float(os.getenv("DSPY_FREQUENCY_PENALTY", config.model.frequency_penalty))
        config.model.presence_penalty = float(os.getenv("DSPY_PRESENCE_PENALTY", config.model.presence_penalty))

        # Agent configuration from environment
        config.max_steps = int(os.getenv("TRAE_MAX_STEPS", config.max_steps))
        config.project_path = os.getenv("TRAE_PROJECT_PATH", config.project_path)
        config.base_commit = os.getenv("TRAE_BASE_COMMIT", config.base_commit)
        config.must_patch = os.getenv("TRAE_MUST_PATCH", config.must_patch)
        config.patch_path = os.getenv("TRAE_PATCH_PATH", config.patch_path)

        # Tools configuration
        tools_env = os.getenv("TRAE_TOOLS")
        if tools_env:
            config.tools = [tool.strip() for tool in tools_env.split(",")]

        return config

    @classmethod
    def from_dspy_settings(cls) -> "DSPyTraeAgentConfig":
        """Create configuration from DSPy settings."""
        config = cls()

        # Get DSPy LM configuration
        if hasattr(dspy.settings, 'lm') and dspy.settings.lm is not None:
            lm = dspy.settings.lm
            config.model.model = getattr(lm, 'model', config.model.model)
            config.model.model_provider = getattr(lm, 'model_type', config.model.model_provider)
            config.model.temperature = getattr(lm, 'temperature', config.model.temperature)
            config.model.max_tokens = getattr(lm, 'max_tokens', config.model.max_tokens)
            config.model.top_p = getattr(lm, 'top_p', config.model.top_p)
            config.model.frequency_penalty = getattr(lm, 'frequency_penalty', config.model.frequency_penalty)
            config.model.presence_penalty = getattr(lm, 'presence_penalty', config.model.presence_penalty)

        return config

    def configure_dspy(self) -> None:
        """Configure DSPy settings with this configuration."""
        # Set up the language model
        lm = self.model.to_dspy_lm()
        dspy.settings.configure(lm=lm)

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        from dataclasses import asdict
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DSPyTraeAgentConfig":
        """Create configuration from dictionary."""
        # Handle nested dataclasses
        if 'model' in data and isinstance(data['model'], dict):
            data['model'] = ModelConfig(**data['model'])

        if 'mcp_servers_config' in data:
            servers = {}
            for name, server_data in data['mcp_servers_config'].items():
                if isinstance(server_data, dict):
                    servers[name] = MCPServerConfig(**server_data)
            data['mcp_servers_config'] = servers

        return cls(**data)

    @classmethod
    def load_from_file(cls, file_path: str) -> "DSPyTraeAgentConfig":
        """Load configuration from JSON or YAML file."""
        import json
        from pathlib import Path

        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {file_path}")

        with open(path, 'r', encoding='utf-8') as f:
            if path.suffix.lower() in ['.yaml', '.yml']:
                import yaml
                data = yaml.safe_load(f)
            else:
                data = json.load(f)

        return cls.from_dict(data)

    def save_to_file(self, file_path: str) -> None:
        """Save configuration to JSON or YAML file."""
        import json
        from pathlib import Path

        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = self.to_dict()

        with open(path, 'w', encoding='utf-8') as f:
            if path.suffix.lower() in ['.yaml', '.yml']:
                import yaml
                yaml.dump(data, f, default_flow_style=False, indent=2)
            else:
                json.dump(data, f, indent=2)

    def validate(self) -> List[str]:
        """Validate configuration and return list of errors."""
        errors = []

        # Validate model configuration
        if not self.model.model:
            errors.append("Model name is required")

        if not self.model.model_provider:
            errors.append("Model provider is required")

        if not 0.0 <= self.model.temperature <= 2.0:
            errors.append("Temperature must be between 0.0 and 2.0")

        if self.model.max_tokens <= 0:
            errors.append("Max tokens must be positive")

        if not 0.0 <= self.model.top_p <= 1.0:
            errors.append("Top-p must be between 0.0 and 1.0")

        # Validate agent configuration
        if self.max_steps <= 0:
            errors.append("Max steps must be positive")

        # Validate project configuration
        if self.must_patch.lower() not in ["true", "false"]:
            errors.append("Must patch must be 'true' or 'false'")

        # Validate tools
        valid_tools = {
            "bash", "str_replace_based_edit_tool", "json_edit_tool",
            "sequentialthinking", "task_done"
        }
        for tool in self.tools:
            if tool not in valid_tools:
                errors.append(f"Invalid tool: {tool}")

        return errors

    def copy_with_updates(self, **updates) -> "DSPyTraeAgentConfig":
        """Create a copy of the configuration with updates."""
        data = self.to_dict()
        data.update(updates)
        return self.from_dict(data)


def configure_dspy_from_env() -> None:
    """Configure DSPy from environment variables using trae-agent config."""
    config = DSPyTraeAgentConfig.from_env()
    config.configure_dspy()


def configure_dspy_from_file(file_path: str) -> None:
    """Configure DSPy from configuration file."""
    config = DSPyTraeAgentConfig.load_from_file(file_path)
    config.configure_dspy()


def get_default_config() -> DSPyTraeAgentConfig:
    """Get default configuration with sensible defaults."""
    return DSPyTraeAgentConfig(
        model=ModelConfig(
            model="gpt-4",
            model_provider="openai",
            temperature=0.7,
            max_tokens=4000,
        ),
        max_steps=15,
        tools=["bash", "str_replace_based_edit_tool", "json_edit_tool", "sequentialthinking", "task_done"],
    )


# Convenience functions for common providers
def configure_openai(
    model: str = "gpt-4",
    api_key: Optional[str] = None,
    **kwargs
) -> DSPyTraeAgentConfig:
    """Create configuration for OpenAI models."""
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key

    return DSPyTraeAgentConfig(
        model=ModelConfig(
            model=model,
            model_provider="openai",
            **kwargs
        )
    )


def configure_anthropic(
    model: str = "claude-3-sonnet-20240229",
    api_key: Optional[str] = None,
    **kwargs
) -> DSPyTraeAgentConfig:
    """Create configuration for Anthropic models."""
    if api_key:
        os.environ["ANTHROPIC_API_KEY"] = api_key

    return DSPyTraeAgentConfig(
        model=ModelConfig(
            model=model,
            model_provider="anthropic",
            **kwargs
        )
    )


def configure_google(
    model: str = "gemini-pro",
    api_key: Optional[str] = None,
    **kwargs
) -> DSPyTraeAgentConfig:
    """Create configuration for Google models."""
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key

    return DSPyTraeAgentConfig(
        model=ModelConfig(
            model=model,
            model_provider="google",
            **kwargs
        )
    )
