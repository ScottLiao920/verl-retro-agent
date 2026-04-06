"""
Main Retrosynthesis Gym Environment

Implements the gym.Env interface for retrosynthesis planning using model servers.
Optimized for LLM agent RL with text-based actions and states.
"""

import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, List, Optional, Tuple, Union, Set
import numpy as np
import requests
import json
import logging
import time
from dataclasses import dataclass
from contextlib import nullcontext
import asyncio
import aiohttp
from rdkit import Chem
from rdkit import RDLogger

# Suppress RDKit warnings
RDLogger.DisableLog("rdApp.*")

import os
import uuid
from agent_system.profiling_utils import add_metric, profile_time
from .tree import (
    RetrosynthesisTree,
    MoleculeNode,
    ReactionNode,
    PredictionResult,
    NodeStatus,
)
from .action_space import LLMRetrosynthesisActionSpace, RetrosynthesisAction, ActionType
from .observation_space import TreeStateObservationSpace, RetrosynthesisObservation
from .reward import (
    RewardFunction,
    SparseReward,
    SCScoreReward,
)
# from .scscorer import SCScorer

logger = logging.getLogger(__name__)
logger.setLevel(logging.WARNING)


@dataclass
class ModelServerConfig:
    """Configuration for model servers"""
    model_servers: Dict[str, str] = None
    inventory_server: Union[str, Set[str]] = None
    request_timeout: float = 60.0
    max_retries: int = 3


@dataclass
class EnvironmentLimits:
    """Environment limits and constraints"""
    max_steps: int = 200
    max_tree_depth: int = 20
    max_unique_smiles: int = 1000
    max_predictions: int = 10


@dataclass
class RewardSettings:
    """Reward configuration settings"""
    reward_type: str = "sparse"  # "dense", "sparse", "shaped"
    reward_config: Optional[RewardConfig] = None


@dataclass
class LLMAgentSettings:
    """LLM agent specific settings"""
    use_text_interface: bool = False  # Use text-based actions/observations
    max_text_length: int = 4096  # Maximum text length for LLM
    use_think: bool = True


@dataclass
class SearchSettings:
    """Search algorithm settings"""
    default_num_predictions: int = 5
    purchasable_check_batch_size: int = 10
    sort_by_scscore: bool = False


@dataclass
class RenderSettings:
    """Rendering configuration"""
    render_width: int = 3840
    render_height: int = 2160
    render_dpi: int = 300


@dataclass
class RedisSettings:
    """Redis database settings"""
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0


@dataclass
class EnvironmentConfig:
    """Configuration for the retrosynthesis environment"""
    
    # Nested configuration objects
    model_server_config: ModelServerConfig = None
    env_limits: EnvironmentLimits = None
    reward_settings: RewardSettings = None
    llm_agent_settings: LLMAgentSettings = None
    search_settings: SearchSettings = None
    render_settings: RenderSettings = None
    redis_settings: RedisSettings = None
    
    # Legacy parameters for backward compatibility
    reward_type: str = None
    model_servers: Dict[str, str] = None
    active_models: List[str] = None
    max_steps: int = None
    max_tree_depth: int = None
    use_text_interface: bool = None
    use_think: bool = None
    default_num_predictions: int = None
    purchasable_check_batch_size: int = None
    inventory_server: Union[str, Set[str]] = None
    max_unique_smiles: int = None
    max_predictions: int = None
    max_text_length: int = None
    sort_by_scscore: bool = None
    render_width: int = None
    render_height: int = None
    render_dpi: int = None
    redis_host: str = None
    redis_port: int = None
    redis_db: int = None
    request_timeout: float = None
    max_retries: int = None

    def __post_init__(self):
        """Parse legacy parameters into nested structure and set defaults"""
        import os
        default_model_servers = {
            "A": os.environ.get("MODEL_SERVER_A", "http://localhost:8002"),
            "B": os.environ.get("MODEL_SERVER_B", "http://localhost:8003"),
            "C": os.environ.get("MODEL_SERVER_C", "http://localhost:8004"),
            "D": os.environ.get("MODEL_SERVER_D", "http://localhost:8005"),
            "E": os.environ.get("MODEL_SERVER_E", "http://localhost:8006"),
            "F": os.environ.get("MODEL_SERVER_F", "http://localhost:8007"),
            "G": os.environ.get("MODEL_SERVER_G", "http://localhost:8008"),
        }

        def subset_model_servers(model_servers: Dict[str, str], active_models: Optional[List[str]]) -> Dict[str, str]:
            if active_models is None:
                return dict(model_servers)
            missing_models = [name for name in active_models if name not in model_servers]
            if missing_models:
                raise ValueError(f"Unknown active_models entries: {missing_models}")
            subset = {name: model_servers[name] for name in active_models}
            if not subset:
                raise ValueError("active_models produced an empty SSR toolset")
            return subset

        # Parse legacy parameters into nested structure
        if self.reward_type is not None or self.reward_settings is None:
            self.reward_settings = RewardSettings(
                reward_type=self.reward_type or "sparse",
                reward_config=None
            )
        
        if any(param is not None for param in [self.max_steps, self.max_tree_depth, self.max_unique_smiles, self.max_predictions]) or self.env_limits is None:
            self.env_limits = EnvironmentLimits(
                max_steps=self.max_steps or 200,
                max_tree_depth=self.max_tree_depth or 20,
                max_unique_smiles=self.max_unique_smiles or 1000,
                max_predictions=self.max_predictions or 10
            )
        
        if any(param is not None for param in [self.use_text_interface, self.use_think, self.max_text_length]) or self.llm_agent_settings is None:
            self.llm_agent_settings = LLMAgentSettings(
                use_text_interface=self.use_text_interface if self.use_text_interface is not None else False,
                max_text_length=self.max_text_length or 4096,
                use_think=self.use_think if self.use_think is not None else True
            )
        
        if any(param is not None for param in [self.default_num_predictions, self.purchasable_check_batch_size, self.sort_by_scscore]) or self.search_settings is None:
            self.search_settings = SearchSettings(
                default_num_predictions=self.default_num_predictions or 5,
                purchasable_check_batch_size=self.purchasable_check_batch_size or 10,
                sort_by_scscore=self.sort_by_scscore if self.sort_by_scscore is not None else False
            )
        
        if any(param is not None for param in [self.render_width, self.render_height, self.render_dpi]) or self.render_settings is None:
            self.render_settings = RenderSettings(
                render_width=self.render_width or 3840,
                render_height=self.render_height or 2160,
                render_dpi=self.render_dpi or 300
            )
        
        if any(param is not None for param in [self.redis_host, self.redis_port, self.redis_db]) or self.redis_settings is None:
            self.redis_settings = RedisSettings(
                redis_host=self.redis_host or "localhost",
                redis_port=self.redis_port or 6379,
                redis_db=self.redis_db or 0
            )
        
        # Handle model servers and inventory
        if self.model_server_config is None:
            configured_model_servers = self.model_servers or default_model_servers
            self.model_server_config = ModelServerConfig(
                model_servers=subset_model_servers(configured_model_servers, self.active_models),
                inventory_server=self.inventory_server or os.environ.get("INVENTORY_SERVER", "http://localhost:8011"),
                request_timeout=self.request_timeout or 60.0,
                max_retries=self.max_retries or 3
            )
        else:
            if self.model_servers is not None:
                self.model_server_config.model_servers = dict(self.model_servers)
            if self.active_models is not None:
                self.model_server_config.model_servers = subset_model_servers(
                    self.model_server_config.model_servers, self.active_models
                )
            if self.inventory_server is not None:
                self.model_server_config.inventory_server = self.inventory_server
            if self.request_timeout is not None:
                self.model_server_config.request_timeout = self.request_timeout
            if self.max_retries is not None:
                self.model_server_config.max_retries = self.max_retries


class RetrosynthesisEnv(gym.Env):
    """
    Gym environment for retrosynthesis planning optimized for LLM agents

    This environment maintains a retrosynthesis tree and allows actions like:
    - Expanding molecules using single-step models
    - Checking molecule purchasability
    - Selecting specific reaction paths

    Supports both traditional gym interface and LLM text-based interface.
    """

    metadata = {"render.modes": ["human", "rgb_array", "text"]}

    def __init__(
        self,
        config: Optional[EnvironmentConfig] = None,
    ):
        """
        Initialize the retrosynthesis environment

        Args:
            config: Environment configuration
        """
        super().__init__()
        self.config = config or EnvironmentConfig()

        # Initialize components
        self._initialize_action_space()
        self._initialize_observation_space()
        self._initialize_reward_system()

        # Environment state
        self.tree: Optional[RetrosynthesisTree] = None
        self.current_observation: Optional[RetrosynthesisObservation] = None
        self.step_count = 0
        self.done = False
        # self.scscorer = SCScorer()
        # self.scscorer.restore(
        #     "./agent_system/environments/env_package/retrosynthesis/retrosynthesis/model.ckpt-10654.as_numpy-2.pickle",
        #     FP_len=2048,
        # )
        # self.mol2scscore = {}
        # self.minSCScore = np.inf
        # self.minSCScorePrior = np.inf
        # Action tracking
        self.last_action: Optional[RetrosynthesisAction] = None
        self.last_action_result: Optional[Dict[str, Any]] = None

        # Worker identification for database coordination
        self.worker_id = str(uuid.uuid4())[:8]  # Short unique ID
        self._active_profile: Optional[Dict[str, float]] = None

        # Statistics
        self.episode_stats = {
            "total_steps": 0,
            "model_calls": {},
            "molecules_explored": 0,
            "solutions_found": 0,
            "won": 0,  # 1 if the episode is won, 0 otherwise
            "valid_actions": self.get_valid_actions_text(),
        }

    def _initialize_action_space(self):
        """Initialize LLM-optimized multi-discrete action space"""
        self.action_space_manager = LLMRetrosynthesisActionSpace(
            max_unique_smiles=self.config.env_limits.max_unique_smiles,  # Reasonable limit for LLM context
            max_predictions=self.config.env_limits.max_predictions,
            available_models=list(self.config.model_server_config.model_servers.keys()),
        )
        self.action_space = self.action_space_manager.action_space

    def _initialize_observation_space(self):
        """Initialize tree state observation space for LLM agents"""
        self.observation_space_manager = TreeStateObservationSpace(
            max_molecules=50,  # Reasonable limit for LLM context
            max_depth=self.config.env_limits.max_tree_depth,
            max_steps=self.config.env_limits.max_steps,
            sort_by_scscore=self.config.search_settings.sort_by_scscore,
        )
        self.observation_space = self.observation_space_manager.observation_space

    def _initialize_reward_system(self):
        """Initialize reward system based on configuration"""
        if self.config.reward_settings.reward_type == "sparse":
            self.reward_calculator = SparseReward()
        elif self.config.reward_settings.reward_type == "scscore":
            self.reward_calculator = SCScoreReward(config=self.config.reward_settings.reward_config)
        else:
            raise ValueError(f"Unknown reward type: {self.config.reward_settings.reward_type}")

    def update_molecule_purchasability(self, nodes_expanded: Optional[List[str]] = None):
        """Update molecule purchasability of all unsolved nodes in the tree"""
        profile = self._active_profile
        # check if the inventory server is available
        if self.config.model_server_config.inventory_server is None:
            return
        if profile is not None:
            add_metric(profile, "inventory/update_calls", 1)
        with profile_time(profile, "inventory/update_prepare_s") if profile is not None else nullcontext():
            if nodes_expanded is None:
                leaf_molecules = self.tree.get_unsolved_leaves()
                # Extract SMILES to check
                newly_purchasable = 0
                checked_molecules = []
                to_check_smiles = set()
                for mol in leaf_molecules:
                    if not Chem.MolFromSmiles(mol.smiles):
                        checked_molecules.append(
                            {"smiles": mol.smiles, "is_purchasable": False}
                        )
                    else:
                        to_check_smiles.add(mol.smiles)
                to_check_smiles = list(to_check_smiles)
            else:
                newly_purchasable = 0
                checked_molecules = []
                to_check_smiles = nodes_expanded
        # print(f"to_check_smiles: {len(to_check_smiles)}")
        # Process leaf molecules in batches
        batch_size = self.config.search_settings.purchasable_check_batch_size
        for i in range(0, len(to_check_smiles), batch_size):
            batch = to_check_smiles[i : i + batch_size]

            smiles_to_check = []
            for mol in batch:
                nodes = self.tree.find_molecule_nodes(mol)
                if not nodes[0].is_purchasable:
                    smiles_to_check.append(nodes[0].smiles)

            if not smiles_to_check:
                continue

            # Call inventory server for this batch
            if profile is not None:
                add_metric(profile, "inventory/batches", 1)
                add_metric(profile, "inventory/smiles_checked", len(smiles_to_check))
            purchasable_results = self._call_inventory_server(smiles_to_check)

            # Update molecule purchasability for this batch
            with profile_time(profile, "inventory/apply_results_s") if profile is not None else nullcontext():
                for smiles, is_purchasable in purchasable_results.items():
                    checked_molecules.append(
                        {"smiles": smiles, "is_purchasable": is_purchasable}
                    )

                    if is_purchasable:
                        # Update all nodes with this SMILES
                        molecule_nodes = self.tree.find_molecule_nodes(smiles)
                        for node in molecule_nodes:
                            if not node.is_purchasable:
                                node.is_purchasable = True
                                node.status = NodeStatus.SOLVED
                                newly_purchasable += 1

            # Update molecule purchasability
            # checked_molecules.extend(purchasable_results)

        with profile_time(profile, "inventory/apply_duplicate_results_s") if profile is not None else nullcontext():
            for res in checked_molecules:
                if res["is_purchasable"]:
                    # Update all nodes with this SMILES
                    molecule_nodes = self.tree.find_molecule_nodes(res["smiles"])
                    for node in molecule_nodes:
                        if not node.is_purchasable:
                            node.is_purchasable = True
                            node.status = NodeStatus.SOLVED
                            newly_purchasable += 1

        # Update tree state
        with profile_time(profile, "inventory/tree_update_s") if profile is not None else nullcontext():
            self.tree._update_tree_state()
        return

    # def update_minSCScore(self):
    #     """Update the minimum SCScore of the tree"""
    #     self.minSCScorePrior = self.minSCScore
    #     for node in self.tree.get_expandable_molecules():
    #         if node.smiles not in self.mol2scscore:
    #             _, self.mol2scscore[node.smiles] = self.scscorer.get_score_from_smi(
    #                 node.smiles
    #             )
    #         self.minSCScore = min(
    #             self.minSCScore,
    #             self.mol2scscore[node.smiles] / (node.retro_value + 1e-6),
    #         )

    def reset(self, target_smiles: Optional[str] = None) -> Union[str, Dict[str, Any]]:
        """
        Reset the environment to initial state

        Args:
            target_smiles: Target molecule SMILES string
        Returns:
            Initial observation (text if use_text_interface=True, dict otherwise)
        """
        # print("target_smiles in reset at retrosynthesisEnv", target_smiles)
        # Initialize tree
        self.tree = RetrosynthesisTree(target_smiles=target_smiles, limitations=self.config.env_limits.__dict__)
        self.update_molecule_purchasability()
        # Reset state
        self.step_count = 0
        self.done = False
        self.last_action = None
        self.last_action_result = None

        # Reset reward calculator
        self.reward_calculator.reset(target_smiles=target_smiles)
        # self.minSCScore = np.inf
        # self.update_minSCScore()

        # Reset episode statistics
        self.episode_stats = {
            "total_steps": 0,
            "model_calls": {},
            "molecules_explored": 0,
            "solutions_found": 0,
            "won": 0,  # 1 if the episode is won, 0 otherwise
            "valid_actions": self.get_valid_actions_text(),
        }

        # Get initial observation
        self.current_observation = self._get_observation()

        return self._format_observation(self.current_observation), self.episode_stats

    def step(
        self, action: Union[int, np.ndarray, str]
    ) -> Tuple[Any, float, bool, Dict[str, Any]]:
        """
        Execute one step in the environment

        Args:
            action: Action to take (multi-discrete array or text string for LLM agents)

        Returns:
            Tuple of (observation, reward, done, info)
        """

        if self.done:
            # get reward of -1 if the episode is done and still calling actions. This is fine since in reward calculation, only rewards for active (undone) episodes are considered.
            return (
                (
                    self._format_observation(self.current_observation)
                    if self.current_observation
                    else ""
                ),
                -1,
                True,
                {"done": True, "won": self.episode_stats["won"]},
            )

        step_profile: Dict[str, float] = {}
        prev_profile = self._active_profile
        self._active_profile = step_profile
        try:
            # print(f"Input action: {action}")
            # Decode action
            with profile_time(step_profile, "env/decode_action_s"):
                if isinstance(action, str):
                    # Text-based action for LLM agents
                    decoded_action = self.action_space_manager.string_to_action(action)
                elif isinstance(action, (int, np.ndarray)):
                    # Multi-discrete action
                    decoded_action = self.action_space_manager.decode_action(action)
                else:
                    raise ValueError(f"Unsupported action type: {type(action)}")

            self.last_action = decoded_action
            # print(f"Decoded action: {decoded_action}")

            # Execute action with timeout protection
            with profile_time(step_profile, "env/execute_action_s"):
                action_result = self._execute_action(decoded_action)
            self.last_action_result = action_result
            # print(self.last_action_result,action_result)
            # Update step count
            self.step_count += 1

            # Update episode stats
            self.episode_stats["total_steps"] = self.step_count
            if decoded_action.model_name:
                model_calls = self.episode_stats["model_calls"]
                model_calls[decoded_action.model_name] = (
                    model_calls.get(decoded_action.model_name, 0) + 1
                )

            # Check if episode is done
            # update it only if the action is terminate
            if decoded_action.action_type == ActionType.TERMINATE:
                self.done = True
                # self.done = (
                #     self.done or self._is_episode_done()
                # )  # if called terminate or finished, set done to True
                # update episode stats won
                if self.tree and self.tree.is_solved:
                    self.episode_stats["won"] = 1

            # Calculate reward with null checks
            with profile_time(step_profile, "env/reward_calc_s"):
                if self.tree is None:
                    reward = -1.0
                    reward_info = {"error": "Tree is None"}
                    reward_components = None
                else:
                    if self.config.reward_settings.reward_type == "dense":
                        result = self.reward_calculator.calculate_reward(
                            self.tree, decoded_action, action_result, self.step_count, self.done
                        )
                        if len(result) == 3:
                            reward, reward_components, reward_info = result
                        else:
                            reward, reward_info = result
                            reward_components = None
                    else:
                        result = self.reward_calculator.calculate_reward(
                            self.tree, decoded_action, action_result, self.step_count, self.done
                        )
                        if len(result) == 3:
                            reward, reward_components, reward_info = result
                            reward_components = None
                        else:
                            reward, reward_info = result
                            reward_components = None
            # print(reward)
            # Get new observation
            with profile_time(step_profile, "env/build_observation_s"):
                self.current_observation = self._get_observation()
        finally:
            self._active_profile = prev_profile

        # Prepare info dictionary with null checks
        info = {
            "step_count": self.step_count,
            "action": decoded_action.to_text(),
            "action_result": action_result,
            "tree_stats": self.tree.get_tree_statistics() if self.tree else {},
            "reward_info": reward_info,
            "episode_stats": self.episode_stats.copy(),
            "valid_actions": self.get_valid_actions_text(),
            "is_action_valid": action_result["success"],
            "won": self.episode_stats["won"],
            "profile": dict(step_profile),
        }

        if reward_components:
            info["reward_components"] = reward_components

        with profile_time(step_profile, "env/format_observation_s"):
            formatted_observation = (
                self._format_observation(self.current_observation)
                if self.current_observation
                else ""
            )
        info["profile"] = dict(step_profile)

        return (
            formatted_observation,
            reward,
            self.done,
            info,
        )

    def _execute_action(self, action: RetrosynthesisAction) -> Dict[str, Any]:
        """Execute an action and return the result"""
        try:
            if action.action_type == ActionType.EXPAND_MOLECULE:
                return self._expand_molecule_action(action)
            # elif action.action_type == ActionType.CHECK_PURCHASABLE:
            #     return self._check_purchasable_action(action)
            elif action.action_type == ActionType.TERMINATE:
                self.done = True
                return {"success": True, "action_type": "terminate"}
            elif action.action_type == ActionType.INVALID:
                return {
                    "success": False,
                    "error": f"Invalid action: {action.to_text()}",
                }
            else:
                return {
                    "success": False,
                    "error": f"Unknown action type: {action.action_type}",
                }

        except Exception as e:
            import traceback

            logger.error(f"Error executing action {action}: {e}")
            logger.error(traceback.format_exc())
            return {"success": False, "error": str(e)}

    def _expand_molecule_action(self, action: RetrosynthesisAction) -> Dict[str, Any]:
        """Execute molecule expansion action on all nodes with matching SMILES"""
        profile = self._active_profile
        effective_num_predictions = max(
            1,
            min(action.num_predictions, self.config.env_limits.max_predictions),
        )

        if self.done:
            return {
                "success": False,
                "error": "Episode is done. Call reset() to start a new episode.",
            }

        # Get all molecule nodes with the target SMILES
        if not action.molecule_smiles:
            return {
                "success": False,
                "error": "No molecule SMILES specified for expansion",
            }

        if action.model_name not in self.config.model_server_config.model_servers:
            return {
                "success": False,
                "error": f"Unknown model: {action.model_name}",
            }

        if Chem.MolFromSmiles(action.molecule_smiles) is None:
            return {
                "success": False,
                "error": f"Invalid SMILES: {action.molecule_smiles}",
            }

        # Find all nodes with matching SMILES
        matching_nodes = self.tree.find_molecule_nodes(action.molecule_smiles)

        if not matching_nodes:
            return {
                "success": False,
                "error": f"No molecules found with SMILES: {action.molecule_smiles}",
            }

        # Check if any of the matching nodes are expandable, i.e. not solved
        expandable_nodes = [node for node in matching_nodes if not node.is_solved()]

        if not expandable_nodes:
            return {
                "success": False,
                "error": f"No expandable molecules found with SMILES: {action.molecule_smiles}",
            }

        # Set all expandable nodes to expanding status
        for node in expandable_nodes:
            node.status = NodeStatus.EXPANDING

        # Call model server once for this SMILES
        with profile_time(profile, "expand/model_server_total_s") if profile is not None else nullcontext():
            predictions = self._call_model_server(
                action.model_name, action.molecule_smiles, effective_num_predictions
            )

        if not predictions:
            # Reset status on failure
            for node in expandable_nodes:
                node.status = NodeStatus.FAILED
            return {"success": False, "error": "No predictions received from model"}

        effective_predictions = predictions[:effective_num_predictions]

        # Convert to PredictionResult objects
        prediction_results = []
        with profile_time(profile, "expand/build_prediction_results_s") if profile is not None else nullcontext():
            for pred in effective_predictions:
                prediction_results.append(
                    PredictionResult(
                        precursors=pred["precursors"],
                        confidence=pred["confidence"],
                        model_name=action.model_name,
                        metadata=pred.get("metadata"),
                    )
                )

        # Add predictions to all expandable nodes with this SMILES
        total_new_reactions = 0
        nodes_expanded = []
        nodes_to_check_purchasability = []
        with profile_time(profile, "expand/tree_add_predictions_s") if profile is not None else nullcontext():
            for node in expandable_nodes:
                new_reactions = self.tree.add_predictions(node, prediction_results)
                total_new_reactions += len(new_reactions)
                nodes_expanded.append(node.id)
                nodes_to_check_purchasability.extend([tmp.smiles for rxn in new_reactions for tmp in rxn.precursor_molecules])
        with profile_time(profile, "expand/tree_update_state_s") if profile is not None else nullcontext():
            self.tree._update_tree_state()  # move from add_predictions to here to save some time
        with profile_time(profile, "expand/inventory_total_s") if profile is not None else nullcontext():
            self.update_molecule_purchasability(nodes_to_check_purchasability)
        # self.update_minSCScore()
        return {
            "success": True,
            "action_type": "expand_molecule",
            "target_smiles": action.molecule_smiles,
            "model_name": action.model_name,
            "num_predictions": len(effective_predictions),
            "nodes_expanded": len(expandable_nodes),
            "node_ids_expanded": nodes_expanded,
            "total_new_reactions": total_new_reactions,
            "predictions": effective_predictions,
        }

    def _check_purchasable_action(self, action: RetrosynthesisAction) -> Dict[str, Any]:
        """Execute purchasability check action"""
        raise DeprecationWarning(
            "This action is deprecated. There is no need to check purchasability as its done implicitly in other actions."
        )
        if self.done:
            return {
                "success": False,
                "error": "Episode is done. Call reset() to start a new episode.",
            }

        # Get unsolved leaf molecules
        leaf_molecules = self.tree.get_unsolved_leaves()

        if not leaf_molecules:
            return {"success": False, "error": "No unsolved leaf molecules to check"}

        # Extract SMILES to check
        smiles_to_check = []
        for mol in leaf_molecules[: self.config.search_settings.purchasable_check_batch_size]:
            if not mol.is_purchasable:
                smiles_to_check.append(mol.smiles)

        if not smiles_to_check:
            return {"success": True, "newly_purchasable": 0, "checked_molecules": []}

        # Call inventory server
        purchasable_results = self._call_inventory_server(smiles_to_check)

        newly_purchasable = 0
        checked_molecules = []

        # Update molecule purchasability
        for smiles, is_purchasable in purchasable_results.items():
            checked_molecules.append(
                {"smiles": smiles, "is_purchasable": is_purchasable}
            )

            if is_purchasable:
                # Update all nodes with this SMILES
                molecule_nodes = self.tree.find_molecule_nodes(smiles)
                for node in molecule_nodes:
                    if not node.is_purchasable:
                        node.is_purchasable = True
                        node.status = NodeStatus.SOLVED
                        newly_purchasable += 1

        # Update tree state
        self.tree._update_tree_state()

        return {
            "success": True,
            "action_type": "check_purchasable",
            "checked_molecules": checked_molecules,
            "newly_purchasable": newly_purchasable,
        }

    def _call_model_server(
        self, model_name: str, smiles: str, num_predictions: int
    ) -> List[Dict[str, Any]]:
        """Call model server for predictions, with database caching"""
        profile = self._active_profile
        num_predictions = max(
            1,
            min(num_predictions, self.config.env_limits.max_predictions),
        )
        if model_name not in self.config.model_server_config.model_servers:
            logger.error(f"Unknown model: {model_name}")
            return []

        # If no cached results, call the model server
        server_url = self.config.model_server_config.model_servers[model_name]

        try:
            if profile is not None:
                add_metric(profile, "model_server/http_calls", 1)
                add_metric(profile, f"model_server/{model_name}/http_calls", 1)
            with profile_time(profile, "model_server/http_s") if profile is not None else nullcontext():
                with profile_time(profile, f"model_server/{model_name}/http_s") if profile is not None else nullcontext():
                    response = requests.post(
                        f"{server_url}/predict",
                        json={"smiles": smiles, "top_n": num_predictions},
                        timeout=self.config.model_server_config.request_timeout,
                    )
            response.raise_for_status()
            results = response.json()

            return results

        except requests.exceptions.RequestException as e:
            logger.error(f"Error calling {model_name} server: {e}")
            return []

    def _call_inventory_server(self, smiles_list: List[str]) -> Dict[str, bool]:
        """Call inventory server to check purchasability"""
        profile = self._active_profile
        if self.config.model_server_config.inventory_server is None:
            # Fallback: check against local purchasable set
            return {}
        if type(self.config.model_server_config.inventory_server) == str:
            # use the server url directly
            server_url = self.config.model_server_config.inventory_server

            try:
                if profile is not None:
                    add_metric(profile, "inventory/http_calls", 1)
                    add_metric(profile, "inventory/smiles_sent", len(smiles_list))
                with profile_time(profile, "inventory/http_s") if profile is not None else nullcontext():
                    response = requests.post(
                        f"{server_url}/check_purchasable",
                        json={"smiles_list": smiles_list},
                        timeout=self.config.model_server_config.request_timeout,
                    )
                response.raise_for_status()
                logger.info(f"Inventory server response: {response.json()}")
                return response.json()

            except requests.exceptions.RequestException as e:
                logger.error(f"Error calling inventory server: {e}")
                # Fallback to local check [DEPRECATED]
                return {}
        elif type(self.config.model_server_config.inventory_server) == set:
            # use the set of purchasable molecules
            with profile_time(profile, "inventory/local_lookup_s") if profile is not None else nullcontext():
                return {smiles: smiles in self.config.model_server_config.inventory_server for smiles in smiles_list}
        else:
            raise ValueError(f"Unknown inventory server type: {type(self.config.model_server_config.inventory_server)}")

    def _is_episode_done(self) -> bool:
        """Check if episode is done"""
        # Done if solved
        if self.tree.is_solved:
            return True

        # Done if step limit reached
        if self.step_count >= self.config.env_limits.max_steps:
            return True

        # Done if no more expandable molecules and no unsolved leaves to check
        expandable = self.tree.get_expandable_molecules()
        unsolved_leaves = self.tree.get_unsolved_leaves()

        # Check if there are unchecked molecules (not purchasable status determined)
        unchecked_molecules = [mol for mol in unsolved_leaves if not mol.is_purchasable]

        if not expandable and not unchecked_molecules:
            return True

        return False

    def _get_observation(self) -> RetrosynthesisObservation:
        # print(self.last_action, self.last_action_result)
        """Get current observation"""
        if not self.last_action:
            # init observation, do not include those
            return self.observation_space_manager.extract_observation(
                self.tree,
                step_count=self.step_count,
                search_budget_remaining=self.config.env_limits.max_steps - self.step_count,
                current_reward=getattr(self, "_last_reward", 0.0),
                cumulative_reward=getattr(self, "_cumulative_reward", 0.0),
                available_models=list(self.config.model_server_config.model_servers.keys()),
            )
        return self.observation_space_manager.extract_observation(
            self.tree,
            last_model_selected=(
                self.last_action.model_name
                if self.last_action.model_name
                else "TERMINATE"
            ),
            current_molecule=(
                self.last_action.molecule_smiles
                if self.last_action.molecule_smiles
                else "the entire search"
            ),
            last_action_result=self.last_action_result,
            step_count=self.step_count,
            search_budget_remaining=self.config.env_limits.max_steps - self.step_count,
            current_reward=getattr(self, "_last_reward", 0.0),
            cumulative_reward=getattr(self, "_cumulative_reward", 0.0),
            available_models=list(self.config.model_server_config.model_servers.keys()),
        )

    def _format_observation(
        self, observation: RetrosynthesisObservation
    ) -> Union[str, Dict[str, Any]]:
        """Format observation for return (text for LLM agents, dict otherwise)"""
        if self.config.llm_agent_settings.use_text_interface:
            return observation.to_text()
        else:
            return observation.to_dict()

    def _generate_random_target(self) -> str:
        """Generate a random target SMILES for testing"""
        # Simple examples for testing
        test_targets = [
            "CCO",  # Ethanol
            "CC(=O)O",  # Acetic acid
            "c1ccccc1",  # Benzene
            "CC(C)O",  # Isopropanol
            "CCN",  # Ethylamine
        ]
        import random

        return random.choice(test_targets)

    def get_valid_actions_text(self) -> List[str]:
        """Get valid actions as text list for LLM agents"""
        tree_state = (
            self.current_observation.to_dict() if self.current_observation else {}
        )
        return self.action_space_manager.get_text_action_space(tree_state)

    def get_expansion_info(self, molecule_smiles: str) -> Dict[str, Any]:
        """Get expansion information for a molecule from database"""
        return {
            "available_models": [],
            "recent_attempts": [],
            "has_cached_data": False,
        }

    def get_state_text(self) -> str:
        """Get current state as text for LLM agents"""
        if self.current_observation:
            return self.current_observation.to_text()
        return "No observation available"

    def execute_text_action(
        self, text_action: str
    ) -> Tuple[str, float, bool, Dict[str, Any]]:
        """Execute action from text and return text observation"""
        obs, reward, done, info = self.step(text_action)
        return obs, reward, done, info

    def render(self):
        """Render the retrosynthesis tree using Graphviz visualization"""
        return self.render_image()

    def render_graphml(self):
        """Render the retrosynthesis tree as GraphML XML format"""
        if not self.tree:
            return None

        try:
            from queue import Queue
            import xml.etree.ElementTree as ET
            from xml.dom import minidom
        except ImportError:
            print("xml.etree.ElementTree required for GraphML generation")
            return None

        # Create GraphML root element
        graphml = ET.Element("graphml", xmlns="http://graphml.graphdrawing.org/xmlns")

        # Define keys for node and edge attributes
        node_keys = {
            "label": {"attr.name": "label", "attr.type": "string"},
            "color": {"attr.name": "color", "attr.type": "string"},
            "shape": {"attr.name": "shape", "attr.type": "string"},
            "status": {"attr.name": "status", "attr.type": "string"},
            "type": {"attr.name": "type", "attr.type": "string"},
            "is_target": {"attr.name": "is_target", "attr.type": "boolean"},
            "is_purchasable": {"attr.name": "is_purchasable", "attr.type": "boolean"},
            "is_valid": {"attr.name": "is_valid", "attr.type": "boolean"},
            "confidence": {"attr.name": "confidence", "attr.type": "double"},
            "model_name": {"attr.name": "model_name", "attr.type": "string"},
            "recently_expanded": {
                "attr.name": "recently_expanded",
                "attr.type": "boolean",
            },
        }

        edge_keys = {"type": {"attr.name": "type", "attr.type": "string"}}

        # Add key definitions
        for key_id, attrs in node_keys.items():
            key_elem = ET.SubElement(graphml, "key", id=key_id, **{"for": "node"})
            key_elem.set("attr.name", attrs["attr.name"])
            key_elem.set("attr.type", attrs["attr.type"])

        for key_id, attrs in edge_keys.items():
            key_elem = ET.SubElement(graphml, "key", id=key_id, **{"for": "edge"})
            key_elem.set("attr.name", attrs["attr.name"])
            key_elem.set("attr.type", attrs["attr.type"])

        # Create graph element
        graph = ET.SubElement(
            graphml, "graph", id="retrosynthesis_tree", edgedefault="directed"
        )

        # Color mapping for node status
        status_colors = {
            "UNEXPLORED": "lightblue",
            "EXPANDING": "yellow",
            "SOLVED": "lightgreen",
            "FAILED": "lightcoral",
        }

        # Node mapping and counter
        node_names = {}
        node_counter = 0

        # Get recently expanded node IDs from last action result
        recently_expanded_node_ids = set()
        if (
            self.last_action_result
            and self.last_action_result.get("success")
            and "node_ids_expanded" in self.last_action_result
        ):
            recently_expanded_node_ids = set(
                self.last_action_result["node_ids_expanded"]
            )

        # Queue-based traversal
        node_queue = Queue()
        node_queue.put((self.tree.root, None, "mol"))  # (node, parent_name, type)
        edges_to_add = []  # Store edges to add after all nodes are created

        while not node_queue.empty():
            current_node, parent_name, node_type = node_queue.get()

            if node_type == "mol":
                # Create molecule node
                mol_name = f"mol_{node_counter}"
                node_names[id(current_node)] = mol_name
                node_counter += 1

                # Create node element
                node_elem = ET.SubElement(graph, "node", id=mol_name)

                # Format molecule label
                display_smiles = (
                    current_node.smiles[:20] + "..."
                    if len(current_node.smiles) > 20
                    else current_node.smiles
                )

                # Add status and special properties to label
                label_parts = [display_smiles]
                if current_node.is_target:
                    label_parts.append("(TARGET)")
                if current_node.is_purchasable:
                    label_parts.append("(PURCHASABLE)")
                if not current_node.is_valid:
                    label_parts.append("(INVALID)")

                mol_label = "\\n".join(label_parts)

                # Determine color and recently expanded status
                color = status_colors.get(current_node.status.value, "white")
                is_recently_expanded = current_node.id in recently_expanded_node_ids

                # Override color for recently expanded nodes
                if is_recently_expanded:
                    color = "yellow"

                # Special color handling for different node types
                if not current_node.is_valid:
                    color = "red"
                elif current_node.is_target and current_node.is_purchasable:
                    color = "yellow" if is_recently_expanded else "lightgreen"
                elif current_node.is_target:
                    color = color  # Keep status color but will have special styling
                elif current_node.is_purchasable:
                    color = "yellow" if is_recently_expanded else "lightgreen"

                # Add node data
                node_data = {
                    "label": mol_label,
                    "color": color,
                    "shape": "box",
                    "status": current_node.status.value,
                    "type": "molecule",
                    "is_target": str(current_node.is_target).lower(),
                    "is_purchasable": str(current_node.is_purchasable).lower(),
                    "is_valid": str(current_node.is_valid).lower(),
                    "recently_expanded": str(is_recently_expanded).lower(),
                }

                for key, value in node_data.items():
                    data_elem = ET.SubElement(node_elem, "data", key=key)
                    data_elem.text = value

                # Store edge for later addition
                if parent_name:
                    edges_to_add.append((parent_name, mol_name, "reaction_to_molecule"))

                # Add child reactions to queue
                for reaction in current_node.child_reactions:
                    node_queue.put((reaction, mol_name, "rxn"))

            elif node_type == "rxn":
                # Create reaction node
                rxn_name = f"rxn_{node_counter}"
                node_names[id(current_node)] = rxn_name
                node_counter += 1

                # Create node element
                node_elem = ET.SubElement(graph, "node", id=rxn_name)

                # Format reaction label
                rxn_label = f"Reaction\\nConf: {current_node.confidence:.3f}\\nModel: {current_node.model_name or 'Unknown'}"

                # Add node data
                node_data = {
                    "label": rxn_label,
                    "color": "lightgray",
                    "shape": "diamond",
                    "status": "reaction",
                    "type": "reaction",
                    "confidence": str(current_node.confidence),
                    "model_name": current_node.model_name or "Unknown",
                    "is_target": "false",
                    "is_purchasable": "false",
                    "is_valid": "true",
                    "recently_expanded": "false",
                }

                for key, value in node_data.items():
                    data_elem = ET.SubElement(node_elem, "data", key=key)
                    data_elem.text = value

                # Store edge for later addition
                if parent_name:
                    edges_to_add.append((parent_name, rxn_name, "molecule_to_reaction"))

                # Add precursor molecules to queue
                for precursor in current_node.precursor_molecules:
                    node_queue.put((precursor, rxn_name, "mol"))

        # Add all edges
        for source, target, edge_type in edges_to_add:
            edge_elem = ET.SubElement(graph, "edge", source=source, target=target)
            data_elem = ET.SubElement(edge_elem, "data", key="type")
            data_elem.text = edge_type

        # Convert to pretty XML string
        rough_string = ET.tostring(graphml, encoding="unicode")
        reparsed = minidom.parseString(rough_string)
        return reparsed.toprettyxml(indent="  ")

    def render_image(self):
        """Render the retrosynthesis tree using Graphviz visualization"""
        if not self.tree:
            print("No tree to render")
            return

        try:
            from graphviz import Digraph
            from queue import Queue
            import tempfile
            import os
            from PIL import Image
        except ImportError:
            print("Graphviz, PIL required for visualization")
            return

        # Create directed graph
        G = Digraph("RetrosynthesisTree")
        G.attr(
            "graph", rankdir="TB", splines="ortho", ranksep="1.5", nodesep="1.0"
        )  # Top-to-bottom layout with spacing
        G.attr("node", shape="box", style="filled", fontsize="10")
        G.format = "png"  # Render as PNG instead of PDF

        # Set fixed image size and DPI for consistent output
        # Convert pixels to inches for Graphviz (DPI = pixels/inches)
        width_inches = self.config.render_settings.render_width / self.config.render_settings.render_dpi
        height_inches = self.config.render_settings.render_height / self.config.render_settings.render_dpi
        G.attr(
            "graph",
            size=f"{width_inches},{height_inches}!",
            dpi=str(self.config.render_settings.render_dpi),
        )

        # Color mapping for node status
        status_colors = {
            "UNEXPLORED": "lightblue",
            "EXPANDING": "yellow",
            "SOLVED": "lightgreen",
            "FAILED": "lightcoral",
        }

        # Node mapping to track molecules and reactions
        node_names = {}
        node_counter = 0

        # Get recently expanded node IDs from last action result
        recently_expanded_node_ids = set()
        if (
            self.last_action_result
            and self.last_action_result.get("success")
            and "node_ids_expanded" in self.last_action_result
        ):
            recently_expanded_node_ids = set(
                self.last_action_result["node_ids_expanded"]
            )

        # Queue-based traversal similar to the provided code
        node_queue = Queue()
        node_queue.put((self.tree.root, None, "mol"))  # (node, parent_name, type)

        while not node_queue.empty():
            current_node, parent_name, node_type = node_queue.get()

            if node_type == "mol":
                # Create molecule node
                mol_name = f"mol_{node_counter}"
                node_names[id(current_node)] = mol_name
                node_counter += 1

                # Format molecule label
                display_smiles = (
                    current_node.smiles[:20] + "..."
                    if len(current_node.smiles) > 20
                    else current_node.smiles
                )

                # Add status and special properties to label
                label_parts = [display_smiles]
                if current_node.is_target:
                    label_parts.append("(TARGET)")
                if current_node.is_purchasable:
                    label_parts.append("(PURCHASABLE)")
                if not current_node.is_valid:
                    label_parts.append("(INVALID)")

                mol_label = "\\n".join(label_parts)

                # Set node color and style
                color = status_colors.get(current_node.status.value, "white")

                # Check if this node was recently expanded
                is_recently_expanded = current_node.id in recently_expanded_node_ids

                # Override color for recently expanded nodes
                if is_recently_expanded:
                    color = "yellow"

                # Special styling for invalid, target and purchasable molecules
                if not current_node.is_valid:
                    # Invalid molecules - red background with striped pattern
                    G.node(
                        mol_name,
                        label=mol_label,
                        fillcolor="red",
                        penwidth="3",
                        color="darkred",
                        style="filled,diagonals",  # Diagonal stripes for invalid molecules
                    )
                elif current_node.is_target and current_node.is_purchasable:
                    # Both target and purchasable - use gradient-like effect with double border
                    G.node(
                        mol_name,
                        label=mol_label,
                        fillcolor=(
                            "lightgreen:red"
                            if not is_recently_expanded
                            else "yellow:red"
                        ),
                        penwidth="4",
                        color="red",
                        style="filled,bold",
                    )
                elif current_node.is_target:
                    # Target only - red border with status-based fill
                    G.node(
                        mol_name,
                        label=mol_label,
                        fillcolor=color,
                        penwidth="3",
                        color="red",
                        style="filled,bold",
                    )
                elif current_node.is_purchasable:
                    # Purchasable only - green box (or yellow if recently expanded)
                    fill_color = "yellow" if is_recently_expanded else "lightgreen"
                    G.node(
                        mol_name,
                        label=mol_label,
                        fillcolor=fill_color,
                        penwidth="2",
                        color="darkgreen",
                        style="filled",
                    )
                else:
                    # Regular molecule - status-based color only (or yellow if recently expanded)
                    G.node(mol_name, label=mol_label, fillcolor=color, style="filled")

                # Connect to parent reaction if exists
                if parent_name:
                    G.edge(
                        parent_name,
                        mol_name,
                        color="black",
                        arrowhead="normal",
                    )

                # Add child reactions to queue
                for reaction in current_node.child_reactions:
                    node_queue.put((reaction, mol_name, "rxn"))

            elif node_type == "rxn":
                # Create reaction node
                rxn_name = f"rxn_{node_counter}"
                node_names[id(current_node)] = rxn_name
                node_counter += 1

                # Format reaction label
                rxn_label = f"Reaction\\nConf: {current_node.confidence:.3f}\\nModel: {current_node.model_name or 'Unknown'}"

                G.node(
                    rxn_name, label=rxn_label, fillcolor="lightgray", shape="diamond"
                )

                # Connect to parent molecule
                if parent_name:
                    G.edge(parent_name, rxn_name, color="black", arrowhead="normal")

                # Add precursor molecules to queue
                for precursor in current_node.precursor_molecules:
                    node_queue.put((precursor, rxn_name, "mol"))

        # Render to temporary file and return as image
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_file = os.path.join(temp_dir, "retro_tree")

            try:
                # Render the graph
                G.render(temp_file, cleanup=True)

                # Load the generated PNG file
                png_file = temp_file + ".png"
                if os.path.exists(png_file):
                    original_image = Image.open(png_file)

                    # Create fixed-size image with white background
                    fixed_image = Image.new(
                        "RGB",
                        (self.config.render_settings.render_width, self.config.render_settings.render_height),
                        "white",
                    )

                    # Calculate position to center horizontally and align to top
                    # This keeps the root node at top-middle position
                    if original_image.width <= self.config.render_settings.render_width:
                        # Center horizontally
                        x_offset = (
                            self.config.render_settings.render_width - original_image.width
                        ) // 2
                    else:
                        # If original is wider, crop from center
                        crop_left = (
                            original_image.width - self.config.render_settings.render_width
                        ) // 2
                        crop_right = crop_left + self.config.render_settings.render_width
                        original_image = original_image.crop(
                            (crop_left, 0, crop_right, original_image.height)
                        )
                        x_offset = 0

                    if original_image.height <= self.config.render_settings.render_height:
                        # Align to top (root node at top)
                        y_offset = 0
                    else:
                        # If original is taller, crop from bottom (keep top part with root)
                        original_image = original_image.crop(
                            (0, 0, original_image.width, self.config.render_settings.render_height)
                        )
                        y_offset = 0

                    # Paste the original image onto the fixed-size canvas
                    fixed_image.paste(original_image, (x_offset, y_offset))

                    return fixed_image
                else:
                    print("Failed to generate PNG file")
                    return None

            except Exception as e:
                print(f"Error rendering graph: {e}")
                return None

    def _render_human(self):
        """Print human-readable state"""
        if self.current_observation:
            print(self.current_observation.to_text())
            print(f"\nValid actions: {self.get_valid_actions_text()}")
        else:
            print("No current observation")

    def close(self):
        """Clean up environment"""
        pass
