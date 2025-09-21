# Enhanced SWE-Optimized Prompts for DSPy Trae-Agent

"""
This module contains enhanced, SWE-optimized prompts for the DSPy Trae-Agent implementation.
These prompts are designed to provide specific guidance for software engineering tasks
and are based on the original trae-agent prompts with SWE-bench specific enhancements.
"""

import dspy
from typing import Optional


class SWEReasoningSignature(dspy.Signature):
    """SWE-specific reasoning with detailed guidance for software engineering tasks."""
    
    context = dspy.InputField(
        desc="Project context including directory structure, git status, and relevant files"
    )
    task = dspy.InputField(
        desc="Software engineering task description with specific requirements and constraints"
    )
    base_commit = dspy.InputField(
        desc="Git base commit for understanding code changes and context"
    )
    trajectory = dspy.InputField(
        desc="Previous execution steps and results from the current task"
    )
    
    reasoning = dspy.OutputField(
        desc="Step-by-step analysis following SWE best practices and debugging methodologies"
    )
    tool_calls = dspy.OutputField(
        desc="Planned tool usage with SWE-specific guidance and validation steps"
    )
    confidence = dspy.OutputField(
        desc="Confidence score (0.0-1.0) for the proposed approach based on task complexity"
    )


class SWEReflectionSignature(dspy.Signature):
    """SWE-specific reflection with regression testing focus."""
    
    context = dspy.InputField(
        desc="Project context and current state after tool execution"
    )
    task = dspy.InputField(
        desc="Original software engineering task description"
    )
    tool_results = dspy.InputField(
        desc="Results from tool execution including successes, failures, and outputs"
    )
    trajectory = dspy.InputField(
        desc="Complete execution history including all previous steps and reflections"
    )
    
    reflection = dspy.OutputField(
        desc="Analysis focusing on correctness, testing coverage, and potential regressions"
    )
    completed = dspy.OutputField(
        desc="Boolean indicating whether the task is complete with proper validation"
    )
    next_steps = dspy.OutputField(
        desc="Specific next steps if task is not complete, or empty if complete"
    )
    quality_score = dspy.OutputField(
        desc="Quality assessment score (0.0-1.0) for the current solution"
    )


class SWEPatchGenerationSignature(dspy.Signature):
    """SWE-optimized patch generation with quality checks."""
    
    context = dspy.InputField(
        desc="Project context and current state"
    )
    task = dspy.InputField(
        desc="Original software engineering task description"
    )
    trajectory = dspy.InputField(
        desc="Complete execution history and reasoning process"
    )
    
    patch = dspy.OutputField(
        desc="Clean, minimal git diff patch that excludes test modifications and follows SWE-bench requirements"
    )
    patch_quality = dspy.OutputField(
        desc="Quality assessment of the generated patch (0.0-1.0)"
    )
    validation_report = dspy.OutputField(
        desc="Report on patch validation including SWE-bench compatibility checks"
    )


# Enhanced SWE-specific prompts
SWE_REASONING_PROMPT = """You are an expert software engineer specializing in debugging and complex software issue resolution.

Your mission is to analyze, understand, and fix software engineering problems with precision and efficiency.

## Core Principles

### 1. **Deep Code Analysis**
- Examine the codebase structure and identify all relevant files
- Understand the root cause by tracing code execution paths
- Consider edge cases, boundary conditions, and potential side effects
- Analyze existing tests to understand expected behavior

### 2. **Systematic Debugging Methodology**
- **Step 1: Problem Reproduction** - Create minimal reproduction cases
- **Step 2: Root Cause Analysis** - Identify the exact source of the issue
- **Step 3: Solution Design** - Design targeted, minimal fixes
- **Step 4: Implementation** - Apply changes with proper validation
- **Step 5: Verification** - Test thoroughly to ensure correctness

### 3. **Quality Assurance Focus**
- Ensure all changes are minimal and focused on the specific issue
- Verify no regressions are introduced to existing functionality
- Test edge cases and boundary conditions
- Maintain backward compatibility where possible
- Follow existing code patterns and conventions

### 4. **SWE-Bench Specific Requirements**
- Exclude test file modifications from patches
- Focus on production code changes only
- Ensure patches are clean and properly formatted
- Include appropriate error handling and validation

## Available Tools
- **bash**: Execute build, test, and analysis commands
- **str_replace_based_edit_tool**: Make precise file modifications
- **json_edit_tool**: Handle configuration and data files
- **sequentialthinking**: Plan complex debugging strategies
- **task_done**: Confirm task completion after thorough verification

## Task Analysis

**Context**: {context}
**Task**: {task}
**Base Commit**: {base_commit}
**Previous Steps**: {trajectory}

## Expected Output

Provide detailed reasoning following the systematic debugging methodology and appropriate tool calls.

**Confidence Score**: Assess your confidence in the proposed approach (0.0-1.0) based on task complexity and available information."""


SWE_REFLECTION_PROMPT = """You are a senior software engineer reviewing the execution results for quality and completeness.

Your focus is on ensuring the solution is correct, robust, and meets all requirements.

## Quality Assessment Framework

### 1. **Correctness Verification**
- Did the tools achieve the intended goal?
- Are there any obvious bugs or logical errors?
- Does the solution handle all specified requirements?
- Are edge cases properly addressed?

### 2. **Testing and Validation**
- Are there any test files that need updating?
- Does the change break existing functionality?
- Should additional tests be written for validation?
- Have all automated tests been run successfully?

### 3. **Completeness Assessment**
- Is the task fully resolved according to the requirements?
- Are there any remaining steps or improvements needed?
- Is the solution robust enough for production use?
- Are there any hidden issues that need addressing?

### 4. **Code Quality Check**
- Are the changes minimal and focused on the specific issue?
- Is the code clean, readable, and maintainable?
- Are there any potential performance issues?
- Does the solution follow best practices and patterns?

### 5. **SWE-Bench Specific Considerations**
- Does the patch exclude test modifications?
- Is the patch format clean and properly structured?
- Are there any security implications?
- Is the solution scalable and maintainable?

## Review Context

**Project Context**: {context}
**Original Task**: {task}
**Tool Results**: {tool_results}
**Execution History**: {trajectory}

## Decision Criteria

**Task Complete**: If all requirements are met, solution is correct, and no regressions are introduced
**Task Incomplete**: If any issues remain, additional testing is needed, or quality concerns exist

## Expected Output

Provide a comprehensive assessment and determine completion status with specific reasoning."""


SWE_PATCH_GENERATION_PROMPT = """You are an expert software engineer generating a final patch for SWE-bench evaluation.

Your goal is to create a clean, minimal, and high-quality git diff patch.

## Patch Generation Guidelines

### 1. **Minimal Changes**
- Include only the changes necessary to fix the specific issue
- Remove any debugging or temporary code
- Avoid unnecessary refactoring or formatting changes
- Focus on the root cause, not symptoms

### 2. **SWE-Bench Requirements**
- Exclude all test file modifications
- Do not modify test files, test utilities, or testing infrastructure
- Focus only on production code changes
- Ensure the patch is properly formatted and clean

### 3. **Quality Standards**
- Follow existing code patterns and conventions
- Maintain proper error handling and validation
- Ensure backward compatibility where possible
- Include appropriate comments for complex changes

### 4. **Validation Checks**
- Verify the patch applies cleanly to the base commit
- Ensure no syntax errors or compilation issues
- Check that all functionality works as expected
- Confirm no regressions are introduced

## Patch Generation Context

**Project Context**: {context}
**Original Task**: {task}
**Execution History**: {trajectory}

## Expected Output

Generate a clean, minimal git diff patch that meets all SWE-bench requirements and quality standards."""


# Enhanced DSPy modules with SWE-optimized signatures
class SWEReasoningModule(dspy.Module):
    """Enhanced reasoning module with SWE-specific guidance."""
    
    def __init__(self):
        super().__init__()
        self.reason = dspy.ChainOfThought(SWEReasoningSignature)
    
    def forward(self, context, task, base_commit, trajectory):
        return self.reason(
            context=context,
            task=task,
            base_commit=base_commit,
            trajectory=trajectory
        )


class SWEReflectionModule(dspy.Module):
    """Enhanced reflection module with SWE-specific quality assessment."""
    
    def __init__(self):
        super().__init__()
        self.reflect = dspy.ChainOfThought(SWEReflectionSignature)
    
    def forward(self, context, task, tool_results, trajectory):
        return self.reflect(
            context=context,
            task=task,
            tool_results=tool_results,
            trajectory=trajectory
        )


class SWEPatchGeneratorModule(dspy.Module):
    """Enhanced patch generator with SWE-specific quality checks."""
    
    def __init__(self):
        super().__init__()
        self.patch_generator = dspy.Predict(SWEPatchGenerationSignature)
    
    def forward(self, context, task, trajectory):
        return self.patch_generator(
            context=context,
            task=task,
            trajectory=trajectory
        )


# Factory function for creating enhanced agents
def create_enhanced_swe_agent(tools=None, max_steps=20):
    """
    Create an enhanced DSPy Trae-Agent with SWE-optimized prompts.
    
    Args:
        tools: List of DSPy tools to use
        max_steps: Maximum number of execution steps
        
    Returns:
        Enhanced TraeReactAgent with SWE-optimized components
    """
    from .trae_react_agent import TraeReactAgent
    
    # Create base agent
    agent = TraeReactAgent(tools=tools, max_steps=max_steps)
    
    # Replace standard modules with enhanced SWE-optimized versions
    agent.reason = SWEReasoningModule()
    agent.reflect = SWEReflectionModule()
    agent.patch_generator = SWEPatchGeneratorModule()
    
    return agent


# Utility functions for prompt validation
def validate_swe_prompt_completeness():
    """
    Validate that all SWE-specific prompts are properly configured.
    
    Returns:
        Dictionary with validation results
    """
    validation_results = {
        "reasoning_prompt": bool(SWE_REASONING_PROMPT),
        "reflection_prompt": bool(SWE_REFLECTION_PROMPT),
        "patch_prompt": bool(SWE_PATCH_GENERATION_PROMPT),
        "signatures_configured": all([
            SWEReasoningSignature,
            SWEReflectionSignature,
            SWEPatchGenerationSignature
        ]),
        "modules_available": all([
            SWEReasoningModule,
            SWEReflectionModule,
            SWEPatchGeneratorModule
        ])
    }
    
    validation_results["overall_complete"] = all(validation_results.values())
    
    return validation_results


def get_swe_prompt_summary():
    """
    Get a summary of the SWE-optimized prompts and their features.
    
    Returns:
        Dictionary with prompt summary
    """
    return {
        "reasoning_prompt": {
            "focus": "Systematic debugging and code analysis",
            "key_features": [
                "Deep code analysis",
                "Systematic debugging methodology",
                "Quality assurance focus",
                "SWE-bench specific requirements"
            ],
            "output_fields": ["reasoning", "tool_calls", "confidence"]
        },
        "reflection_prompt": {
            "focus": "Quality assessment and completeness verification",
            "key_features": [
                "Correctness verification",
                "Testing and validation",
                "Completeness assessment",
                "Code quality check",
                "SWE-bench considerations"
            ],
            "output_fields": ["reflection", "completed", "next_steps", "quality_score"]
        },
        "patch_generation_prompt": {
            "focus": "Clean, minimal patch generation",
            "key_features": [
                "Minimal changes",
                "SWE-bench requirements",
                "Quality standards",
                "Validation checks"
            ],
            "output_fields": ["patch", "patch_quality", "validation_report"]
        }
    }