

```# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Example scripts for GEPA optimization of DSPy TraeAgent."""

from .swebench_optimization_example import (
    setup_logging,
    load_swebench_examples,
    create_sample_swebench_examples,
    run_basic_optimization_example,
    run_advanced_optimization_example,
    run_benchmark_example,
    main,
)

__all__ = [
    "setup_logging",
    "load_swebench_examples",
    "create_sample_swebench_examples",
    "run_basic_optimization_example",
    "run_advanced_optimization_example",
    "run_benchmark_example",
    "main",
]
