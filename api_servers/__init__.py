"""
LLM-Expert-Ensemble: Retrosynthesis Agent

An intelligent LangChain-powered agent that coordinates multiple local 
retrosynthesis models for multi-step synthesis planning.
"""

__version__ = "0.2.0"
__author__ = "ChemLLM Team"

# Core imports
from .retrosynthesis_agent import (
    LLMRetrosynthesisAgent,
    RetrosynthesisToolkit,
    LocalRetrosynthesisModel,
    SyntheseusModelWrapper,
    ToolResult,
    MultiStepPlan,
    ModelCapability,
    ModelType,
    RetrosynthesisResearchAnalyzer,
    ResearchAnalysis,
)


__all__ = [
    # Core agent classes
    "LLMRetrosynthesisAgent",
    "RetrosynthesisToolkit",
    "LocalRetrosynthesisModel",
    "SyntheseusModelWrapper",
    
    # Data structures
    "ToolResult",
    "MultiStepPlan",
    "ModelCapability",
    "ModelType",
    
    # Research analysis
    "RetrosynthesisResearchAnalyzer",
    "ResearchAnalysis",
] 