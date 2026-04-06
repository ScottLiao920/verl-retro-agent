"""
Action Space for Retrosynthesis Gym Environment

Defines the possible actions that can be taken in the retrosynthesis environment.
Optimized for LLM agent RL with text-based action representation.
"""

import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, List, Union, Optional, Tuple
from enum import Enum
from dataclasses import dataclass
import numpy as np
from .tree import is_valid_smiles


class ActionType(Enum):
    """Types of actions available in the retrosynthesis environment"""
    EXPAND_MOLECULE = "expand_molecule"  # Call single-step model on a molecule
    # CHECK_PURCHASABLE = "check_purchasable"  # Check if molecules are purchasable
    TERMINATE = "terminate"  # Terminate the search
    INVALID = "invalid"  # Invalid action


@dataclass
class RetrosynthesisAction:
    """Represents an action in the retrosynthesis environment"""
    action_type: ActionType
    molecule_smiles: Optional[str] = None  # SMILES of molecule to act on
    model_name: Optional[str] = None  # Model to use for expansion
    num_predictions: int = 5  # Number of predictions to request
    parameters: Optional[Dict[str, Any]] = None  # Additional parameters
    
    def to_text(self) -> str:
        """Convert action to text representation for LLM agents"""
        if self.action_type == ActionType.EXPAND_MOLECULE:
            return f"EXPAND {self.molecule_smiles} using {self.model_name} (predictions={self.num_predictions})"
        # elif self.action_type == ActionType.CHECK_PURCHASABLE:
        #     return "CHECK_PURCHASABLE all_leaf_molecules"
        elif self.action_type == ActionType.TERMINATE:
            return "TERMINATE search"
        elif self.action_type == ActionType.INVALID:
            return f"INVALID_ACTION {self.molecule_smiles}" # invalid action use molecule_smiles to store the raw action text
        else:
            return f"UNKNOWN_ACTION {self.action_type}"
    
    @classmethod
    def from_text(cls, text: str) -> 'RetrosynthesisAction':
        """Parse action from text representation"""
        text = text.strip()
        
        if text.upper().startswith("EXPAND"):
            # Parse: "EXPAND CCO using chemformer (predictions=5)"
            parts = text.split()
            if len(parts) >= 4:
                smiles = parts[1]
                # Validate SMILES before creating action
                if not is_valid_smiles(smiles):
                    # Invalid SMILES, return invalid action
                    return cls(ActionType.INVALID, molecule_smiles=f"{smiles} is not a valid SMILES")
                    
                model_name = parts[3] if len(parts) > 3 else "chemformer"
                num_pred = 5
                if "predictions=" in text:
                    pred_part = text.split("predictions=")[1].split(")")[0]
                    try:
                        num_pred = min(int(pred_part), 10)  # Cap at 10 to prevent excessive predictions
                    except ValueError:
                        num_pred = 5
                # num_pred = 50
                return cls(ActionType.EXPAND_MOLECULE, smiles, model_name, num_pred)
            else:
                # Malformed expand action, return invalid
                return cls(ActionType.INVALID, molecule_smiles=f"{text} is a malformed expand action")
        
        # elif text.upper().startswith("CHECK_PURCHASABLE"):
        #     return cls(ActionType.CHECK_PURCHASABLE)
            
        elif text.upper().startswith("TERMINATE"):
            return cls(ActionType.TERMINATE)
            
        else:
            # Default to invalid if parsing fails
            return cls(ActionType.INVALID, molecule_smiles=f"{text if len(text) < 128 else text[:128]+'...'} is an invalid action string")


class LLMRetrosynthesisActionSpace:
    """Multi-discrete action space optimized for LLM agents"""
    
    # Available model servers
    AVAILABLE_MODELS = {
        "chemformer": 8002,
        "graph2edits": 8003,
        "localretro": 8004,
        "editretro": 8005,
        "megan": 8006,
        "retroknn": 8007,
        "root_aligned": 8008,
        # "mhnreact": 8009,
        # "inventory": 8011
    }
    
    def __init__(
        self,
        max_unique_smiles: int = 50,
        max_predictions: int = 10,
        available_models: Optional[Union[Dict[str, Any], List[str], Tuple[str, ...]]] = None,
    ):
        """
        Initialize the LLM-optimized action space
        
        Args:
            max_unique_smiles: Maximum number of unique SMILES to track for indexing
            max_predictions: Maximum number of predictions per expansion
            available_models: Configured SSR subset. May be a model-server dict or a
                simple ordered list/tuple of model names.
        """
        self.max_unique_smiles = max_unique_smiles
        self.max_predictions = max_predictions
        if available_models is None:
            self.models = list(self.AVAILABLE_MODELS.keys())
        elif isinstance(available_models, dict):
            self.models = list(available_models.keys())
        else:
            self.models = list(available_models)
        if not self.models:
            raise ValueError("LLMRetrosynthesisActionSpace requires at least one available model")
        
        # Multi-discrete action space: [action_type, smiles_index, model_index, num_predictions]
        # Note: smiles_index is for gym compatibility, but actions primarily use SMILES strings
        self.action_space = spaces.MultiDiscrete([
            len(ActionType),  # Action type (3 actions)
            max_unique_smiles,    # SMILES index (for gym compatibility)
            len(self.models),  # Model index (which model to use)
            max_predictions + 1,  # Number of predictions (1 to max_predictions)
        ])
        
        # Create mappings
        self.action_types = list(ActionType)
        
        # Dynamic SMILES mapping (updated each time we need to encode/decode)
        self.current_smiles_to_index = {}
        self.current_index_to_smiles = {}
        
    def update_smiles_mapping(self, available_smiles: List[str]):
        """Update the SMILES to index mapping based on current state"""
        self.current_smiles_to_index = {}
        self.current_index_to_smiles = {}
        
        for i, smiles in enumerate(available_smiles[:self.max_unique_smiles]):
            self.current_smiles_to_index[smiles] = i
            self.current_index_to_smiles[i] = smiles
        
    def sample(self, valid_mask: Optional[np.ndarray] = None) -> RetrosynthesisAction:
        """Sample a random valid action"""
        if valid_mask is not None:
            # Sample only from valid actions
            valid_indices = np.where(valid_mask)[0]
            if len(valid_indices) == 0:
                # Fallback to terminate if no valid actions
                return RetrosynthesisAction(ActionType.TERMINATE)
            
            # Convert flat index back to multi-discrete
            flat_idx = np.random.choice(valid_indices)
            multi_idx = self._flat_to_multi_index(flat_idx)
        else:
            multi_idx = self.action_space.sample()
            
        return self.decode_action(multi_idx)
    
    def encode_action(self, action: RetrosynthesisAction) -> np.ndarray:
        """Encode RetrosynthesisAction to multi-discrete format"""
        action_type_idx = self.action_types.index(action.action_type)
        model_idx = self.models.index(action.model_name) if action.model_name in self.models else 0
        
        # Get SMILES index (0 if not found or not applicable)
        smiles_idx = 0
        if action.molecule_smiles and action.molecule_smiles in self.current_smiles_to_index:
            smiles_idx = self.current_smiles_to_index[action.molecule_smiles]
        
        return np.array([
            action_type_idx,
            smiles_idx,
            model_idx,
            min(action.num_predictions, self.max_predictions)
        ], dtype=np.int32)
    
    def decode_action(self, encoded_action: np.ndarray) -> RetrosynthesisAction:
        """Decode multi-discrete action to RetrosynthesisAction"""
        action_type_idx, smiles_idx, model_idx, num_pred = encoded_action
        
        action_type = self.action_types[action_type_idx]
        model_name = self.models[model_idx] if action_type == ActionType.EXPAND_MOLECULE else None
        
        # Get SMILES from index (None if not applicable or not found)
        molecule_smiles = None
        if action_type == ActionType.EXPAND_MOLECULE and smiles_idx in self.current_index_to_smiles:
            molecule_smiles = self.current_index_to_smiles[smiles_idx]
        
        return RetrosynthesisAction(
            action_type=action_type,
            molecule_smiles=molecule_smiles,
            model_name=model_name,
            num_predictions=int(num_pred) if int(num_pred) > 0 else 1
        )
    
    def get_valid_actions(self, tree_state: Dict[str, Any]) -> List[RetrosynthesisAction]:
        """Get all valid actions given current tree state"""
        valid_actions = []
        
        # Always allow termination
        valid_actions.append(RetrosynthesisAction(ActionType.TERMINATE))
        
        # Expand molecule actions - get unique SMILES from expandable molecules
        expandable_molecules = tree_state.get("expandable_molecules", [])
        # Filter out invalid molecules - only include molecules with is_valid=True
        valid_expandable_molecules = [mol for mol in expandable_molecules if mol.get("is_valid", True)]
        unique_expandable_smiles = list(set(mol["smiles"] for mol in valid_expandable_molecules))
        
        # Update SMILES mapping for current state
        self.update_smiles_mapping(unique_expandable_smiles)
        
        for idx, smiles in enumerate(unique_expandable_smiles):
            if idx > 50:
                # only add 50 molecules to the action space to save time
                break
            for model_name in self.models:
                if model_name != "inventory":  # Inventory is not for expansion
                    for num_pred in [1, 3, 5, 10]:
                        if num_pred > self.max_predictions:
                            continue
                        action = RetrosynthesisAction(
                            ActionType.EXPAND_MOLECULE,
                            molecule_smiles=smiles,
                            model_name=model_name,
                            num_predictions=num_pred
                        )
                        valid_actions.append(action)
        
        # Check purchasable action
        # unsolved_leaves = tree_state.get("unsolved_leaf_molecules", [])
        # if unsolved_leaves:
        #     valid_actions.append(RetrosynthesisAction(ActionType.CHECK_PURCHASABLE))
        
        return valid_actions
    
    def get_action_mask(self, tree_state: Dict[str, Any]) -> np.ndarray:
        """Get boolean mask for valid actions"""
        valid_actions = self.get_valid_actions(tree_state)
        total_actions = np.prod(self.action_space.nvec)
        mask = np.zeros(total_actions, dtype=bool)
        
        for action in valid_actions:
            encoded = self.encode_action(action)
            flat_idx = self._multi_to_flat_index(encoded)
            if 0 <= flat_idx < total_actions:
                mask[flat_idx] = True
        
        return mask
    
    def get_text_action_space(self, tree_state: Dict[str, Any]) -> List[str]:
        """Get text representation of all valid actions for LLM agents"""
        valid_actions = self.get_valid_actions(tree_state)
        return [action.to_text() for action in valid_actions]
    
    def _multi_to_flat_index(self, multi_index: np.ndarray) -> int:
        """Convert multi-discrete index to flat index"""
        flat_idx = 0
        multiplier = 1
        for i in reversed(range(len(multi_index))):
            flat_idx += multi_index[i] * multiplier
            multiplier *= self.action_space.nvec[i]
        return flat_idx
    
    def _flat_to_multi_index(self, flat_index: int) -> np.ndarray:
        """Convert flat index to multi-discrete index"""
        multi_idx = np.zeros(len(self.action_space.nvec), dtype=np.int32)
        for i in reversed(range(len(self.action_space.nvec))):
            multi_idx[i] = flat_index % self.action_space.nvec[i]
            flat_index = flat_index // self.action_space.nvec[i]
        return multi_idx
    
    def action_to_string(self, action: RetrosynthesisAction) -> str:
        """Convert action to human-readable string"""
        return action.to_text()
    
    def string_to_action(self, text: str) -> RetrosynthesisAction:
        """Parse action from text string"""
        return RetrosynthesisAction.from_text(text)

# Backward compatibility alias
RetrosynthesisActionSpace = LLMRetrosynthesisActionSpace 
