"""
Retrosynthesis Gym Environment

A gym-style environment for retrosynthesis planning that interfaces with 
FastAPI model servers for single-step retrosynthesis prediction.
"""

from .env import RetrosynthesisEnv, EnvironmentConfig
from .tree import MoleculeNode, ReactionNode, RetrosynthesisTree
from .action_space import RetrosynthesisActionSpace, ActionType
from .observation_space import RetrosynthesisObservationSpace
from .reward import SCScoreReward, SparseReward

__version__ = "0.1.0"
__all__ = [
    "RetrosynthesisEnv",
    "MoleculeNode", 
    "ReactionNode",
    "RetrosynthesisTree",
    "RetrosynthesisActionSpace",
    "ActionType",
    "RetrosynthesisObservationSpace", 
    "SCScoreReward",
    "SparseReward",
    "EnvironmentConfig",
] 