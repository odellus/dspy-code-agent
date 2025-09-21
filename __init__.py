# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""DSPy-based implementation of trae-agent."""

from .agent.base_agent import DSPyBaseAgent
from .agent.dspy_trae_agent import DSPyTraeAgent
from .agent.trae_module import TraeDSPyModule
from .agent.trae_dspy_agent import TraeDSPyAgent
from .tools.dspy_tools import get_dspy_tools
from .optimization import SWE_BenchMetric, TraeAgentGEPACompiler

__all__ = [
    "DSPyBaseAgent",
    "DSPyTraeAgent",
    "TraeDSPyModule",
    "TraeDSPyAgent",
    "get_dspy_tools",
    "SWE_BenchMetric",
    "TraeAgentGEPACompiler"
]
