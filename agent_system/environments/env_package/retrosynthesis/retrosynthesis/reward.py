"""
Reward System for Retrosynthesis Gym Environment

Defines reward functions and evaluation metrics for the retrosynthesis planning task.
"""

from typing import Dict, Any, List, Optional, Tuple, Callable
import numpy as np
from dataclasses import dataclass
from enum import Enum
import os as _os

from .tree import RetrosynthesisTree, MoleculeNode, ReactionNode, NodeStatus
from .action_space import RetrosynthesisAction, ActionType
from .scscorer import SCScorer

_PACKAGE_DIR = _os.path.dirname(_os.path.abspath(__file__))



@dataclass
class RewardConfig:
    """Configuration for reward calculation"""

    # Reward weights
    solution_weight: float = 100.0
    progress_weight: float = 10.0
    efficiency_weight: float = 5.0
    diversity_weight: float = 2.0
    confidence_weight: float = 1.0

    # Penalty weights
    invalid_action_penalty: float = 10.0
    timeout_penalty: float = 50.0
    cycle_penalty: float = 20.0
    depth_penalty_rate: float = 1.0  # Penalty per depth level

    # Progress parameters
    progress_decay: float = 0.9  # Decay factor for repeated progress
    min_confidence_threshold: float = 0.1  # Minimum confidence to avoid penalty

    # Efficiency parameters
    efficiency_bonus_threshold: int = 50  # Steps below which efficiency bonus applies
    max_steps: int = 200  # Maximum allowed steps


class SparseReward:
    """Simple sparse reward - only reward when solution is found"""

    def __init__(self, solution_reward: float = 1.0, step_penalty: float = 0.0):
        self.solution_reward = solution_reward
        self.step_penalty = step_penalty

    def calculate_reward(
        self,
        tree: RetrosynthesisTree,
        action: RetrosynthesisAction,
        action_result: Dict[str, Any],
        step_count: int,
        is_terminal: bool = False,  # passed from self.done in env
    ) -> Tuple[float, Dict[str, Any]]:
        """Calculate sparse reward"""
        if action.action_type == ActionType.TERMINATE:
            # only give reward when terminate
            if tree.is_solved:
                return self.solution_reward - (step_count * self.step_penalty), {
                    "solution_found": True
                }
            elif is_terminal:
                return -(step_count * self.step_penalty), {"solution_found": False}
            elif action_result["success"] == False:
                return 0, {"solution_found": False}  # penalize for invalid actions
            else:
                return 0, {"solution_found": False}
        else:
            return 0, {"solution_found": tree.is_solved}

    def reset(self, target_smiles: str):
        """Reset state (no state to reset for sparse reward)"""
        pass


# min(scscore) - min(scscore_prior) / \min (min(scscore expanded with other ssr) - min(scscore_prior))
# min(scscore/retro* value) - min(scscore_prior)
# self-play enhanced with terminated molecules
# final * cosine_scale - invalid_penalty


class SCScoreReward:
    """Reward based on SCScore"""

    def __init__(self, solution_reward: float = 25.0, step_penalty: float = 0.0):
        self.solution_reward = solution_reward
        self.step_penalty = step_penalty
        self.scscorer = SCScorer()
        self.scscorer.restore(
            _os.path.join(_PACKAGE_DIR, "model.ckpt-10654.as_numpy-2.pickle"),
            FP_len=2048,
        )
        self.mol2scscore = {}
        self.minSCScore = np.inf
        self.minSCScorePrior = np.inf

    def update_minSCScore(self, tree: RetrosynthesisTree):
        """Update the minimum SCScore of the tree"""
        self.minSCScorePrior = self.minSCScore
        for node in tree.get_expandable_molecules():
            if node.smiles not in self.mol2scscore:
                _, self.mol2scscore[node.smiles] = self.scscorer.get_score_from_smi(
                    node.smiles
                )
                self.minSCScore = min(self.minSCScore, self.mol2scscore[node.smiles])

    def calculate_reward(
        self,
        tree: RetrosynthesisTree,
        action: RetrosynthesisAction,
        action_result: Dict[str, Any],
        step_count: int,
        is_terminal: bool = False,  # passed from self.done in env
    ) -> Tuple[float, Dict[str, Any]]:
        if action.action_type == ActionType.TERMINATE:
            """Calculate reward when terminate"""
            if tree.is_solved:
                return self.solution_reward - (step_count * self.step_penalty), {
                    "solution_found": True
                }
            elif is_terminal:
                return -(step_count * self.step_penalty), {"solution_found": False}
            elif action_result["success"] == False:
                return 0, {"solution_found": False}  # penalize for invalid actions
            else:
                return 0, {"solution_found": False}
        elif action.action_type == ActionType.EXPAND_MOLECULE:
            # calculate reward based on scscore
            # calculate scscore of the expanded molecule
            self.update_minSCScore(tree)
            # print(self.minSCScore, self.minSCScorePrior)
            # calculate reward based on scscore
            reward = max(0, self.minSCScorePrior - self.minSCScore) / 4
            # print(reward)
            return reward, {"solution_found": False}
        else:
            # invalid action
            return -1, {"solution_found": False}

    def reset(self, target_smiles: str):
        """Reset state"""
        _, score = self.scscorer.get_score_from_smi(target_smiles)
        self.minSCScorePrior = score
        self.minSCScore = score
        self.mol2scscore = {target_smiles: score}
