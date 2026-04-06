"""
Retrosynthesis Tree Structures

Classes for representing retrosynthesis trees with molecule and reaction nodes.
"""

import uuid
from typing import List, Optional, Dict, Any, Set, Tuple
from dataclasses import dataclass, field
from enum import Enum
import logging

logger = logging.getLogger(__name__)

# from .scscorer import SCScorer
# scscorer = SCScorer()
# scscorer.restore(
#     "./agent_system/environments/env_package/retrosynthesis/retrosynthesis/model.ckpt-10654.as_numpy-2.pickle",
#     FP_len=2048,
# )
# def get_scscore(smiles: str) -> float:
#     """Get SCScore for a molecule"""
#     return scscorer.get_score_from_smi(smiles)[1]

# from .value_function import ValueMLPNumpy,smiles_to_fp, np
# value_mlp_numpy = ValueMLPNumpy()
# value_mlp_numpy.load_vars('./agent_system/environments/env_package/retrosynthesis/retrosynthesis/valueMLP_dict.pkl')
# def get_value(smiles: str) -> float:
#     """Get value for a molecule"""
#     fp = smiles_to_fp(smiles, 2048)
#     if fp is None:
#         return np.inf # invalid molecule, should be filtered out hence set to inf
#     return value_mlp_numpy([fp])[0]


def is_valid_smiles(smiles: str) -> bool:
    """Check if a SMILES string is valid using RDKit"""
    try:
        from rdkit import Chem
        # Try to parse the SMILES
        mol = Chem.MolFromSmiles(smiles)
        # Valid if parsing succeeds and molecule is not None
        return mol is not None
    except ImportError:
        # Fallback if RDKit is not available - basic validation
        logger.warning("RDKit not available, using basic SMILES validation")
        if not smiles or not isinstance(smiles, str):
            return False
        # Basic checks: must not be empty, no control characters
        return len(smiles.strip()) > 0 and all(ord(c) >= 32 for c in smiles)
    except Exception as e:
        logger.error(f"Error validating SMILES '{smiles}': {e}")
        return False


class NodeStatus(Enum):
    """Status of nodes in the retrosynthesis tree"""
    UNEXPLORED = "unexplored"
    EXPANDING = "expanding"
    EXPANDED = "expanded"
    SOLVED = "solved"
    FAILED = "failed"


@dataclass
class PredictionResult:
    """Result from a single-step retrosynthesis prediction"""
    precursors: List[str]
    confidence: float
    model_name: str
    metadata: Optional[Dict[str, Any]] = None


class MoleculeNode:
    """Node representing a molecule in the retrosynthesis tree"""
    
    def __init__(
        self, 
        smiles: str, 
        parent_reaction: Optional['ReactionNode'] = None,
        is_target: bool = False,
        is_purchasable: bool = False
    ):
        self.id = str(uuid.uuid4())
        self.smiles = smiles
        self.parent_reaction = parent_reaction
        self.child_reactions: List['ReactionNode'] = []
        self.is_target = is_target
        self.is_purchasable = is_purchasable
        # Check SMILES validity
        self.is_valid = is_valid_smiles(smiles)
        # Invalid molecules cannot be solved or expanded
        if not self.is_valid:
            self.status = NodeStatus.FAILED
            # logger.warning(f"Invalid SMILES detected: {smiles}")
        else:
            self.status = NodeStatus.SOLVED if is_purchasable else NodeStatus.UNEXPLORED
        self.depth = 0 if is_target else (parent_reaction.depth if parent_reaction else None)
            
        # Evaluation metrics
        self.value = 0.0  # get_scscore(smiles) for scscore, get_value(smiles) for valueMLP, Value function estimate, can be scscore, valueMLP from retro*, or constant 0.0
        self.visit_count = 0
        self.total_reward = 0.0
        
        # Metadata
        self.metadata: Dict[str, Any] = {}
        self.creation_time = None
        
    def add_child_reaction(self, reaction: 'ReactionNode') -> None:
        """Add a child reaction to this molecule"""
        if reaction not in self.child_reactions:
            self.child_reactions.append(reaction)
            reaction.parent_molecule = self
            
    def remove_child_reaction(self, reaction: 'ReactionNode') -> None:
        """Remove a child reaction from this molecule"""
        if reaction in self.child_reactions:
            self.child_reactions.remove(reaction)
            
    def is_solved(self) -> bool:
        """Check if this molecule node is solved (purchasable or has valid synthesis route)"""
        # Invalid molecules cannot be solved
        if not self.is_valid:
            return False
        if self.is_purchasable:
            return True
        return any(reaction.is_solved() for reaction in self.child_reactions)
    
    def is_leaf(self) -> bool:
        """Check if this is a leaf node (no child reactions)"""
        return len(self.child_reactions) == 0
        
    def get_ancestors(self) -> Set[str]:
        """Get SMILES of all ancestor molecules to avoid cycles"""
        ancestors = {self.smiles}
        if self.parent_reaction and self.parent_reaction.parent_molecule:
            ancestors.update(self.parent_reaction.parent_molecule.get_ancestors())
        return ancestors
        
    def update_status(self) -> None:
        """Update status based on current state"""
        # Invalid molecules are always failed
        if not self.is_valid:
            self.status = NodeStatus.FAILED
            return
            
        if self.is_purchasable:
            self.status = NodeStatus.SOLVED
        elif any(reaction.is_solved() for reaction in self.child_reactions):
            self.status = NodeStatus.SOLVED
        elif any(reaction.status == NodeStatus.EXPANDING for reaction in self.child_reactions):
            self.status = NodeStatus.EXPANDING
        elif len(self.child_reactions) > 0:
            self.status = NodeStatus.EXPANDED
        else:
            self.status = NodeStatus.UNEXPLORED
            
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation"""
        return {
            "id": self.id,
            "smiles": self.smiles,
            "is_target": self.is_target,
            "is_purchasable": self.is_purchasable,
            "is_valid": self.is_valid,
            "status": self.status.value,
            "depth": self.depth,
            "value": self.value,
            "visit_count": self.visit_count,
            "num_child_reactions": len(self.child_reactions),
            "is_solved": self.is_solved(),
            "is_leaf": self.is_leaf(),
            "metadata": self.metadata
        }


class ReactionNode:
    """Node representing a reaction in the retrosynthesis tree"""
    
    def __init__(
        self,
        parent_molecule: MoleculeNode,
        precursors: List[str],
        model_name: str,
        confidence: float,
        metadata: Optional[Dict[str, Any]] = None
    ):
        self.id = str(uuid.uuid4())
        self.parent_molecule = parent_molecule
        self.precursor_molecules: List[MoleculeNode] = []
        self.model_name = model_name
        self.confidence = confidence
        self.depth = parent_molecule.depth + 1
        self.status = NodeStatus.UNEXPLORED
        self.metadata = metadata or {}
        
        # Create precursor molecule nodes
        for precursor_smiles in precursors:
            precursor_node = MoleculeNode(
                smiles=precursor_smiles,
                parent_reaction=self,
            )
            # Only add valid precursors
            # if precursor_node.is_valid:
            #     self.precursor_molecules.append(precursor_node)
            # add all precursors, including invalid ones
            self.precursor_molecules.append(precursor_node)
            # else:
            #     logger.warning(f"Skipping invalid precursor SMILES: {precursor_smiles}")
            
        # Evaluation metrics
        self.value = 0.0
        self.visit_count = 0
        self.total_reward = 0.0
        
        # Add this reaction to parent molecule
        parent_molecule.add_child_reaction(self)
        
    def is_solved(self) -> bool:
        """Check if this reaction is solved (all precursors are solved)"""
        return self.precursor_molecules and all(precursor.is_solved() for precursor in self.precursor_molecules)
        
    def num_solved_precursors(self) -> int:
        """Count number of solved precursors"""
        return sum(1 for precursor in self.precursor_molecules if precursor.is_solved())
        
    def num_unsolved_precursors(self) -> int:
        """Count number of unsolved precursors"""
        return len(self.precursor_molecules) - self.num_solved_precursors()
        
    def get_unsolved_precursors(self) -> List[MoleculeNode]:
        """Get list of unsolved precursor molecules"""
        return [precursor for precursor in self.precursor_molecules if not precursor.is_solved()]
        
    def update_status(self) -> None:
        """Update status based on precursor states"""
        if self.is_solved():
            self.status = NodeStatus.SOLVED
        elif any(precursor.status == NodeStatus.EXPANDING for precursor in self.precursor_molecules):
            self.status = NodeStatus.EXPANDING
        else:
            self.status = NodeStatus.EXPANDED
            
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation"""
        return {
            "id": self.id,
            "parent_molecule": self.parent_molecule.smiles,
            "precursors": [mol.smiles for mol in self.precursor_molecules],
            "model_name": self.model_name,
            "confidence": self.confidence,
            "depth": self.depth,
            "status": self.status.value,
            "is_solved": self.is_solved(),
            "num_solved_precursors": self.num_solved_precursors(),
            "num_unsolved_precursors": self.num_unsolved_precursors(),
            "value": self.value,
            "visit_count": self.visit_count,
            "metadata": self.metadata
        }


class RetrosynthesisTree:
    """Complete retrosynthesis tree with utilities for search and analysis"""
    
    def __init__(self, target_smiles: Optional[str] = None, limitations: Optional[dict] = None):
        self.target_smiles = target_smiles
        # Create root node
        self.root = MoleculeNode(
            smiles=target_smiles,
            is_target=True,
        )
        
        # Tree Limitations
        self.limitations = limitations
        self.max_depth_allowed = limitations.get("max_tree_depth", 20)
        self.max_unique_smiles_allowed = limitations.get("max_unique_smiles", 1000)
        self.max_predictions_allowed = limitations.get("max_predictions", 10)

        # Tree statistics
        self.total_nodes = 1
        self.total_reactions = 0
        self.max_depth = 0
        
        # Indexing for fast lookup
        self.molecule_nodes: Dict[str, List[MoleculeNode]] = {target_smiles: [self.root]}
        self.reaction_nodes: List[ReactionNode] = []
        
        # Tree state
        self.is_solved = False
        self.is_complete = False  # Complete when all leaves are purchasable
        
    def add_predictions(
        self, 
        molecule_node: MoleculeNode, 
        predictions: List[PredictionResult]
    ) -> List[ReactionNode]:
        """Add prediction results as child reactions to a molecule node"""
        new_reactions = []
        
        for prediction in predictions[:self.max_predictions_allowed]: # limit the number of predictions to avoid overflow
            # Check for cycles
            ancestors = molecule_node.get_ancestors()
            if any(precursor in ancestors for precursor in prediction.precursors):
                # logger.warning(f"Skipping prediction due to cycle: {prediction.precursors}")
                continue
                
            # Create reaction node
            reaction = ReactionNode(
                parent_molecule=molecule_node,
                precursors=prediction.precursors,
                model_name=prediction.model_name,
                confidence=prediction.confidence,
                metadata=prediction.metadata
            )

            if not reaction.precursor_molecules:
                # no valid precursors, skip
                continue
            
            # Check if precursors are purchasable
            # for precursor_mol in reaction.precursor_molecules:
            #     if precursor_mol.smiles in self.purchasable_molecules:
            #         precursor_mol.is_purchasable = True
            #         precursor_mol.status = NodeStatus.SOLVED
                    
            new_reactions.append(reaction)
            self.reaction_nodes.append(reaction)
            
            # Update indexing
            for precursor_mol in reaction.precursor_molecules:
                if precursor_mol.smiles not in self.molecule_nodes:
                    self.molecule_nodes[precursor_mol.smiles] = []
                self.molecule_nodes[precursor_mol.smiles].append(precursor_mol)
            if len(self.molecule_nodes) >= self.max_unique_smiles_allowed:
                break
            # Update statistics
            self.total_reactions += 1
            self.total_nodes += len(reaction.precursor_molecules)
            self.max_depth = max(self.max_depth, reaction.depth + 1)
            
        # Update node status
        molecule_node.update_status()
        # self._update_tree_state()
        
        return new_reactions

    def get_expandable_molecules(self) -> List[MoleculeNode]:
        """Get molecules that can be expanded (valid, not solved and not expanding)"""
        expandable = []
        
        def traverse(node: MoleculeNode):
            if (node.is_valid and  # Only valid molecules can be expanded
                node.status == NodeStatus.UNEXPLORED and  # set those explored molecules to be expandable
                not node.is_purchasable and 
                not node.is_solved() and 
                node.depth is not None and
                node.depth <= self.max_depth_allowed):
                expandable.append(node)
            
            for reaction in node.child_reactions:
                for precursor in reaction.precursor_molecules:
                    traverse(precursor)
                    
        traverse(self.root)
        return expandable
        
    def get_leaf_molecules(self) -> List[MoleculeNode]:
        """Get all leaf molecules (no child reactions)"""
        leaves = []
        
        def traverse(node: MoleculeNode):
            if node.is_leaf():
                leaves.append(node)
            else:
                for reaction in node.child_reactions:
                    for precursor in reaction.precursor_molecules:
                        traverse(precursor)
                        
        traverse(self.root)
        return leaves
        
    def get_unsolved_leaves(self) -> List[MoleculeNode]:
        """Get unsolved leaf molecules"""
        return [leaf for leaf in self.get_leaf_molecules() if not leaf.is_solved()]
        
    def get_solved_leaves(self) -> List[MoleculeNode]:
        """Get solved leaf molecules"""
        return [leaf for leaf in self.get_leaf_molecules() if leaf.is_solved()]
        
    def find_molecule_nodes(self, smiles: str) -> List[MoleculeNode]:
        """Find all nodes with given SMILES"""
        return self.molecule_nodes.get(smiles, [])
        
    def _update_tree_state(self) -> None:
        """Update overall tree state"""
        # Update node statuses from bottom up
        def update_node_recursive(node: MoleculeNode):
            for reaction in node.child_reactions:
                for precursor in reaction.precursor_molecules:
                    update_node_recursive(precursor)
                reaction.update_status()
            node.update_status()
            
        update_node_recursive(self.root)
        
        # Update tree-level state
        self.is_solved = self.root.is_solved()
        
        # Tree is complete when all leaves are purchasable
        unsolved_leaves = self.get_unsolved_leaves()
        self.is_complete = len(unsolved_leaves) == 0
        
    def get_synthesis_routes(self) -> List[List[ReactionNode]]:
        """Extract complete synthesis routes from root to purchasable molecules"""
        if not self.is_solved:
            return []
            
        routes = []
        
        def extract_routes(node: MoleculeNode, current_route: List[ReactionNode]):
            if node.is_purchasable:
                routes.append(current_route.copy())
                return
                
            for reaction in node.child_reactions:
                if reaction.is_solved():
                    current_route.append(reaction)
                    
                    # For each precursor, extract routes
                    def extract_precursor_routes(precursor_idx: int, route_combinations: List[List[ReactionNode]]):
                        if precursor_idx >= len(reaction.precursor_molecules):
                            # All precursors processed, add combinations
                            for combination in route_combinations:
                                routes.append(current_route + combination)
                            return
                            
                        precursor = reaction.precursor_molecules[precursor_idx]
                        precursor_routes = []
                        extract_routes(precursor, [])
                        
                        # Continue with next precursor
                        extract_precursor_routes(precursor_idx + 1, route_combinations)
                    
                    # Start precursor route extraction
                    extract_precursor_routes(0, [[]])
                    current_route.pop()
                    
        extract_routes(self.root, [])
        return routes
        
    def get_tree_statistics(self) -> Dict[str, Any]:
        """Get comprehensive tree statistics"""
        leaves = self.get_leaf_molecules()
        solved_leaves = self.get_solved_leaves()
        unsolved_leaves = self.get_unsolved_leaves()
        expandable = self.get_expandable_molecules()
        
        # Model usage statistics
        model_usage = {}
        for reaction in self.reaction_nodes:
            model_usage[reaction.model_name] = model_usage.get(reaction.model_name, 0) + 1
            
        return {
            "target_smiles": self.target_smiles,
            "is_solved": self.is_solved,
            "is_complete": self.is_complete,
            "total_molecules": self.total_nodes,
            "total_reactions": self.total_reactions,
            "max_depth": self.max_depth,
            "total_leaves": len(leaves),
            "solved_leaves": len(solved_leaves),
            "unsolved_leaves": len(unsolved_leaves),
            "expandable_molecules": len(expandable),
            "model_usage": model_usage,
        }
        
    def to_dict(self) -> Dict[str, Any]:
        """Convert entire tree to dictionary representation"""
        def node_to_dict(node: MoleculeNode) -> Dict[str, Any]:
            node_dict = node.to_dict()
            node_dict["child_reactions"] = []
            
            for reaction in node.child_reactions:
                reaction_dict = reaction.to_dict()
                reaction_dict["precursor_molecules"] = []
                
                for precursor in reaction.precursor_molecules:
                    reaction_dict["precursor_molecules"].append(node_to_dict(precursor))
                    
                node_dict["child_reactions"].append(reaction_dict)
                
            return node_dict
            
        return {
            "tree_statistics": self.get_tree_statistics(),
            "root": node_to_dict(self.root)
        } 