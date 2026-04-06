"""
Observation Space for Retrosynthesis Gym Environment

Defines the state representation and observation space for the retrosynthesis environment.
Optimized for LLM agent RL with text-based state representation.
"""

import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, List, Optional, Tuple, TYPE_CHECKING
import numpy as np
from dataclasses import dataclass

if TYPE_CHECKING:
    from .tree import RetrosynthesisTree, MoleculeNode

@dataclass
class RetrosynthesisObservation:
    """Represents an observation/state in the retrosynthesis environment for LLM agents"""

    # Tree access - the core component for LLM agents
    tree: "RetrosynthesisTree"

    # Tree-level information
    target_smiles: str
    is_solved: bool
    is_complete: bool
    total_molecules: int
    total_reactions: int
    max_depth: int

    # Current focus/selection
    current_molecule: Optional[str] = None
    last_model_selected: Optional[str] = None
    last_action_result: Optional[str] = None

    # Molecule-level information
    expandable_molecules: List[Dict[str, Any]] = None
    leaf_molecules: List[Dict[str, Any]] = None
    solved_molecules: List[Dict[str, Any]] = None
    unsolved_leaf_molecules: List[Dict[str, Any]] = None
    
    # Available actions context
    available_models: List[str] = None

    # Search progress
    step_count: int = 0
    search_budget_remaining: int = 100
    sort_by_scscore: bool = False
    # Reward/evaluation context
    current_reward: float = 0.0
    cumulative_reward: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert observation to dictionary"""
        # print("Action result in Observation", self.last_action_result)
        return {
            "tree": self.tree,
            "target_smiles": self.target_smiles,
            "is_solved": self.is_solved,
            "is_complete": self.is_complete,
            "total_molecules": self.total_molecules,
            "total_reactions": self.total_reactions,
            "max_depth": self.max_depth,
            "current_molecule": self.current_molecule,
            "last_model_selected": self.last_model_selected,
            "last_action_result": self.last_action_result,
            "expandable_molecules": self.expandable_molecules or [],
            "leaf_molecules": self.leaf_molecules or [],
            "solved_molecules": self.solved_molecules or [],
            "unsolved_leaf_molecules": self.unsolved_leaf_molecules or [],
            "available_models": self.available_models or [],
            "step_count": self.step_count,
            "search_budget_remaining": self.search_budget_remaining,
            "current_reward": self.current_reward,
            "cumulative_reward": self.cumulative_reward,
            "textual_description": self.to_text(),
        }

    def to_text(self) -> str:
        """Convert observation to text representation for LLM agents"""
        text_parts = []

        # Header
        text_parts.append(f"=== RETROSYNTHESIS STATE (Step {self.step_count}) ===")
        text_parts.append(f"Target: {self.target_smiles}")
        text_parts.append(f"Status: {'SOLVED' if self.is_solved else 'UNSOLVED'}")
        text_parts.append(
            f"Tree stats: {self.total_molecules} molecules, {self.total_reactions} reactions, depth {self.max_depth}"
        )
        text_parts.append(f"Budget remaining: {self.search_budget_remaining}")
        text_parts.append("")

        # Expandable molecules - group by unique SMILES
        if self.expandable_molecules:
            text_parts.append("EXPANDABLE MOLECULES:")
            # Group molecules by SMILES to show unique expandable SMILES
            smiles_groups = {}
            for mol in self.expandable_molecules:
                smiles = mol["smiles"]
                if smiles not in smiles_groups:
                    smiles_groups[smiles] = []
                smiles_groups[smiles].append(mol)
            if self.sort_by_scscore:
                # print("sorting by scscore")
                smiles_groups = dict(sorted(
                    smiles_groups.items(),
                    key=lambda x: x[1][0]['value'],
                    reverse=False,
                ))  # sort by value in ascending order
                # hence if the value is scscore, it's from easier to harder
                # if the value is retro* value fn, it's from easier to harder also
                # print(smiles_groups)
            for i, (smiles, mols) in enumerate(smiles_groups.items()):
                node_count = len(mols)
                depth_info = f"depth={mols[0]['depth']}"
                visits_info = f"visits={sum(mol.get('visit_count', 0) for mol in mols)}"
                if i > 20:
                    # only show 20 molecules to save token spaces
                    text_parts.append("  ... and more")
                    break
                if node_count > 1:
                    text_parts.append(
                        f"  {i}. {smiles} ({node_count} nodes, {depth_info}, {visits_info})"
                    )
                else:
                    text_parts.append(f"  {i}. {smiles} ({depth_info}, {visits_info})")
        else:
            text_parts.append("EXPANDABLE MOLECULES: None")
        text_parts.append("")

        # Unsolved leaf molecules
        if self.unsolved_leaf_molecules and not self.expandable_molecules:
            # only append them when no expandable_molecules is given as they tend to overlap
            text_parts.append("UNSOLVED LEAF MOLECULES:")
            for i, mol in enumerate(self.unsolved_leaf_molecules):
                if i > 50:
                    # only show 50 molecules to save time
                    text_parts.append("  ... and more")
                    break
                purchasable_status = (
                    "purchasable"
                    if mol.get("is_purchasable", False)
                    else "not_purchasable"
                )
                text_parts.append(
                    f"  {i}. {mol['smiles']} ({purchasable_status}, depth={mol['depth']})"
                )
        else:
            text_parts.append("UNSOLVED LEAF MOLECULES: None")
        text_parts.append("")

        # Solved molecules
        if self.solved_molecules:
            text_parts.append(f"SOLVED MOLECULES: {len(self.solved_molecules)} total")
            # Show only a few examples to avoid too much text
            for i, mol in enumerate(self.solved_molecules[:3]):
                text_parts.append(f"  {i}. {mol['smiles']} (depth={mol['depth']})")
            if len(self.solved_molecules) > 3:
                text_parts.append(f"  ... and {len(self.solved_molecules) - 3} more")
        else:
            text_parts.append("SOLVED MOLECULES: None")
        text_parts.append("")

        # if self.last_model_selected and self.current_molecule:
        #     if self.last_model_selected.upper() == "TERMINATE":
        #         text_parts.append(f"LAST ACTION: TERMINATE search")
        #     else:
        #         text_parts.append(f"LAST ACTION: Expanding {self.current_molecule} with {self.last_model_selected}")
        #         text_parts.append("")
        # # Recent action result
        # if self.last_action_result:
        #     text_parts.append(f"LAST ACTION RESULT: {self.last_action_result}")
        #     text_parts.append("")

        # Current reward
        text_parts.append(f"CURRENT REWARD: {self.current_reward:.3f}")
        text_parts.append(f"CUMULATIVE REWARD: {self.cumulative_reward:.3f}")

        return "\n".join(text_parts)

    def get_tree_dict(self) -> Dict[str, Any]:
        """Get the tree as a dictionary representation"""
        return self.tree.to_dict()


class TreeStateObservationSpace:
    """Tree-focused observation space optimized for LLM agents"""

    def __init__(
        self, max_molecules: int = 100, max_depth: int = 10, max_steps: int = 1000, sort_by_scscore: bool = False
    ):
        """
        Initialize the tree state observation space

        Args:
            max_molecules: Maximum number of molecules to track
            max_depth: Maximum tree depth
            max_steps: Maximum number of steps
        """
        self.max_molecules = max_molecules
        self.max_depth = max_depth
        self.max_steps = max_steps
        self.sort_by_scscore = sort_by_scscore
        # For LLM agents, we don't need a strict gym observation space
        # since they work with text. But we define one for compatibility.
        self.observation_space = spaces.Dict(
            {
                # Tree-level scalars (simplified for LLM agents)
                "is_solved": spaces.Discrete(2),
                "total_molecules": spaces.Discrete(max_molecules + 1),
                "max_depth": spaces.Discrete(max_depth + 1),
                "step_count": spaces.Discrete(max_steps + 1),
                "num_expandable": spaces.Discrete(max_molecules + 1),
                "num_unsolved_leaves": spaces.Discrete(max_molecules + 1),
                "reward": spaces.Box(
                    low=-100.0, high=100.0, shape=(1,), dtype=np.float32
                ),
            }
        )

    def extract_observation(
        self, tree: "RetrosynthesisTree", **kwargs
    ) -> RetrosynthesisObservation:
        """
        Extract observation from the current tree state

        Args:
            tree: Current retrosynthesis tree
            **kwargs: Additional context (step_count, budget, etc.)

        Returns:
            RetrosynthesisObservation object with tree access
        """
        # Get tree statistics
        stats = tree.get_tree_statistics()

        # Get molecule information
        expandable_molecules = tree.get_expandable_molecules()
        leaf_molecules = tree.get_leaf_molecules()
        solved_molecules = tree.get_solved_leaves()

        # Get unsolved leaves specifically
        unsolved_leaves = tree.get_unsolved_leaves()

        # Convert molecule nodes to dictionaries
        expandable_dicts = [self._molecule_to_dict(mol) for mol in expandable_molecules]
        leaf_dicts = [self._molecule_to_dict(mol) for mol in leaf_molecules]
        solved_dicts = [self._molecule_to_dict(mol) for mol in solved_molecules]
        unsolved_dicts = [self._molecule_to_dict(mol) for mol in unsolved_leaves]

        # Create observation
        observation = RetrosynthesisObservation(
            tree=tree,
            target_smiles=tree.target_smiles,
            is_solved=tree.is_solved,
            is_complete=tree.is_complete,
            total_molecules=stats["total_molecules"],
            total_reactions=stats["total_reactions"],
            max_depth=stats["max_depth"],
            expandable_molecules=expandable_dicts,
            leaf_molecules=leaf_dicts,
            solved_molecules=solved_dicts,
            unsolved_leaf_molecules=unsolved_dicts,
            last_model_selected=kwargs.get("last_model_selected", None),
            last_action_result=kwargs.get("last_action_result", None),
            current_molecule=kwargs.get("current_molecule", None),
            available_models=list(kwargs.get("available_models", [])),
            step_count=kwargs.get("step_count", 0),
            search_budget_remaining=kwargs.get("search_budget_remaining", 100),
            current_reward=kwargs.get("current_reward", 0.0),
            cumulative_reward=kwargs.get("cumulative_reward", 0.0),
            sort_by_scscore=self.sort_by_scscore,
        )

        return observation

    def observation_to_gym_format(
        self, observation: RetrosynthesisObservation
    ) -> Dict[str, np.ndarray]:
        """
        Convert RetrosynthesisObservation to gym-compatible format

        Note: For LLM agents, this is mainly for compatibility.
        The text representation is more useful.
        """
        return {
            "is_solved": np.array([1 if observation.is_solved else 0], dtype=np.int32),
            "total_molecules": np.array(
                [min(observation.total_molecules, self.max_molecules)], dtype=np.int32
            ),
            "max_depth": np.array(
                [min(observation.max_depth, self.max_depth)], dtype=np.int32
            ),
            "step_count": np.array(
                [min(observation.step_count, self.max_steps)], dtype=np.int32
            ),
            "num_expandable": np.array(
                [len(observation.expandable_molecules or [])], dtype=np.int32
            ),
            "num_unsolved_leaves": np.array(
                [len(observation.unsolved_leaf_molecules or [])], dtype=np.int32
            ),
            "reward": np.array([observation.current_reward], dtype=np.float32),
        }

    def _molecule_to_dict(self, molecule: "MoleculeNode") -> Dict[str, Any]:
        """Convert MoleculeNode to dictionary representation"""
        return {
            "id": molecule.id,
            "smiles": molecule.smiles,
            "is_purchasable": molecule.is_purchasable,
            "is_solved": molecule.is_solved(),
            "is_leaf": molecule.is_leaf(),
            "depth": molecule.depth,
            "status": molecule.status.value,
            "num_child_reactions": len(molecule.child_reactions),
            "value": molecule.value,
            "visit_count": molecule.visit_count,
        }

    def get_text_state(self, observation: RetrosynthesisObservation) -> str:
        """Get text representation of the state for LLM agents"""
        return observation.to_text()

    def get_observation_info(self) -> Dict[str, Any]:
        """Get information about the observation space"""
        return {
            "max_molecules": self.max_molecules,
            "max_depth": self.max_depth,
            "max_steps": self.max_steps,
            "observation_space": self.observation_space,
            "tree_access": True,
            "text_based": True,
            "llm_optimized": True,
        }


# For backward compatibility - TreeState is the main observer for LLM agents
RetrosynthesisObservationSpace = TreeStateObservationSpace
