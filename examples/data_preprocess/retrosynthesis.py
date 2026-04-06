"""
Convert syntheseus and-or graph routes to VERL-compatible LLM trajectories

This script processes routes extracted from syntheseus and-or graphs and converts them
into realistic trajectories using the actual retrosynthesis environment's reward manager
and environment manager. This produces trajectories with proper textual observations
that LLMs can be fine-tuned on.
"""

import os
import sys
import json
import pickle
import logging
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from tqdm import tqdm

logger = logging.getLogger(__name__)

# Add the project root to path for imports
project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.append(project_root)

from syntheseus import Molecule
from syntheseus.search.analysis.route_extraction import (
    iter_routes_time_order,
    iter_routes_cost_order,
)
from syntheseus.search.graph.and_or import AndNode, OrNode

# Import VERL retrosynthesis components
from agent_system.environments.env_package.retrosynthesis.retrosynthesis.env import (
    RetrosynthesisEnv,
    EnvironmentConfig,
)
from agent_system.environments.env_package.retrosynthesis.retrosynthesis.tree import (
    PredictionResult,
)
from agent_system.environments.env_package.retrosynthesis.retrosynthesis.action_space import (
    RetrosynthesisAction,
    ActionType,
)
from agent_system.environments.env_package.retrosynthesis.retrosynthesis.observation_space import (
    RetrosynthesisObservation,
)
from agent_system.environments.env_manager import build_retrosynthesis_text_obs


@dataclass
class LLMTrajectoryStep:
    """Single step in an LLM trajectory"""

    text_observation: str  # Text observation for LLM
    action: str  # Text action taken
    reward: float  # Reward received
    info: Dict[str, Any]  # Additional information
    next_text_observation: Optional[str] = None  # Next text observation (if available)
    next_obs_dict: Optional[Dict[str, Any]] = None  # Next observation dictionary (if available)

class SyntheusToVERLConverter:
    """Convert syntheseus routes to VERL LLM trajectories using actual environment"""

    def __init__(self, env_kwargs: Optional[Dict[str, Any]] = None):
        """Initialize the converter with actual VERL environment

        Args:
            env_kwargs: Configuration for the retrosynthesis environment
        """
        self.use_think = env_kwargs.pop("use_think", True)
        # Create environment configuration
        config_dict = env_kwargs or {
            "max_steps": 100,
            "max_predictions": 10,
            "reward_type": "sparse",
            "use_text_interface": False,  # We'll format observations manually using env manager
        }

        self.config = EnvironmentConfig(**config_dict)
        self.env = RetrosynthesisEnv(self.config)

        # History buffer like the environment manager
        self.history_buffer = []

    def extract_route_from_nodes(
        self, route_nodes: List[Any], all_graph_nodes: List[Any] = None
    ) -> List[Dict[str, Any]]:
        """Extract ordered sequence of actions from route nodes, including alternative reactions"""
        actions = []

        # Group nodes by type and order them by creation time
        and_nodes = [node for node in route_nodes if isinstance(node, AndNode)]
        or_nodes = [node for node in route_nodes if isinstance(node, OrNode)]

        # print(f"      Found {len(and_nodes)} AndNodes and {len(or_nodes)} OrNodes in route")

        # Sort by creation time to get chronological order
        and_nodes.sort(key=lambda x: x.creation_time)

        # If we have access to all graph nodes, we can find alternatives
        all_and_nodes = []
        if all_graph_nodes:
            all_and_nodes = [
                node for node in all_graph_nodes if isinstance(node, AndNode)
            ]

        for and_node in and_nodes:
            # Extract reaction information for the selected reaction
            reaction = and_node.reaction

            # Get model information from metadata
            model_name = "unknown"
            probability = 0.5
            if hasattr(reaction, "metadata") and reaction.metadata:
                # Handle different metadata types (dict, Bag, etc.)
                try:
                    # First try direct attribute access
                    if "model_source" in reaction.metadata:
                        model_name = reaction.metadata["model_source"]
                    elif "source" in reaction.metadata:
                        model_name = reaction.metadata["source"]
                    elif "model_type" in reaction.metadata:
                        model_name = reaction.metadata["model_type"]
                    else:
                        model_name = "unknown"

                    if ":" in model_name:
                        port2name = {
                            "8002": "chemformer",
                            "8003": "graph2edits",
                            "8004": "localretro",
                            "8005": "editretro",
                            "8006": "megan",
                            "8007": "retroknn",
                            "8008": "root_aligned",
                            "8009": "mhnreact",
                        }
                        model_name = port2name[model_name.split(":")[1]]

                    if "probability" in reaction.metadata:
                        probability = reaction.metadata["probability"]
                    else:
                        probability = 0.5

                    # If that doesn't work, try dict-style access for regular dicts
                    if model_name == "unknown" and hasattr(reaction.metadata, "get"):
                        model_name = reaction.metadata.get("model_source", "unknown")
                        probability = reaction.metadata.get("probability", 0.5)

                except Exception as e:
                    print(
                        f"Warning: Could not access metadata: {e}, type: {type(reaction.metadata)}"
                    )
                    # Use defaults
                    pass

            # Handle Bag objects - convert to list if needed
            try:
                # Get products and reactants, handling Bag objects
                products_list = (
                    list(reaction.products)
                    if hasattr(reaction.products, "__iter__")
                    else [reaction.products]
                )
                reactants_list = (
                    list(reaction.reactants)
                    if hasattr(reaction.reactants, "__iter__")
                    else [reaction.reactants]
                )

                target_smiles = products_list[0].smiles if products_list else "unknown"

                # Find alternative reactions for the same target molecule and model
                alternative_reactions = []
                if (
                    all_and_nodes
                    and target_smiles != "unknown"
                    and model_name != "unknown"
                ):
                    for alt_node in all_and_nodes:
                        if alt_node == and_node:  # Skip the selected reaction
                            continue

                        try:
                            alt_reaction = alt_node.reaction

                            # Check if it's the same target molecule
                            alt_products = (
                                list(alt_reaction.products)
                                if hasattr(alt_reaction.products, "__iter__")
                                else [alt_reaction.products]
                            )
                            if (
                                not alt_products
                                or alt_products[0].smiles != target_smiles
                            ):
                                continue

                            # Check if it's the same model
                            alt_model_name = "unknown"
                            alt_probability = 0.5
                            if (
                                hasattr(alt_reaction, "metadata")
                                and alt_reaction.metadata
                            ):
                                try:
                                    if hasattr(alt_reaction.metadata, "model_source"):
                                        alt_model_name = getattr(
                                            alt_reaction.metadata,
                                            "model_source",
                                            "unknown",
                                        )
                                    if hasattr(alt_reaction.metadata, "probability"):
                                        alt_probability = getattr(
                                            alt_reaction.metadata, "probability", 0.5
                                        )

                                    if alt_model_name == "unknown" and hasattr(
                                        alt_reaction.metadata, "get"
                                    ):
                                        alt_model_name = alt_reaction.metadata.get(
                                            "model_source", "unknown"
                                        )
                                        alt_probability = alt_reaction.metadata.get(
                                            "probability", 0.5
                                        )
                                except:
                                    pass

                            if alt_model_name != model_name:
                                continue

                            # Check if creation times are close (within a reasonable window, e.g., 10 seconds)
                            time_diff = abs(
                                (
                                    alt_node.creation_time - and_node.creation_time
                                ).total_seconds()
                            )
                            if (
                                time_diff > 10
                            ):  # More than 10 seconds apart, likely different calls
                                continue

                            # This is an alternative reaction from the same model call
                            alt_reactants = (
                                list(alt_reaction.reactants)
                                if hasattr(alt_reaction.reactants, "__iter__")
                                else [alt_reaction.reactants]
                            )

                            alternative_reactions.append(
                                {
                                    "reactants": [
                                        reactant.smiles for reactant in alt_reactants
                                    ],
                                    "products": [
                                        product.smiles for product in alt_products
                                    ],
                                    "probability": alt_probability,
                                    "selected": False,  # This was not the selected reaction
                                }
                            )

                        except Exception as e:
                            # Skip problematic alternative reactions
                            continue
                
                current_predictions = PredictionResult(
                    precursors=[reactant.smiles for reactant in reactants_list],
                    confidence=probability,
                    model_name=model_name,
                    metadata=None,
                )
                # Create action representation
                action_info = {
                    "action_type": "expand_molecule",
                    "molecule_smiles": target_smiles,  # Target molecule
                    "model_name": model_name,
                    "reactants": [reactant.smiles for reactant in reactants_list],
                    "products": [product.smiles for product in products_list],
                    "probability": probability,
                    "depth": and_node.depth,
                    "creation_time": and_node.creation_time.isoformat(),
                    "selected": True,  # This was the selected reaction
                    "alternative_reactions": alternative_reactions,  # All other reactions from same model call
                    "total_predictions": len(alternative_reactions) + 1,  # Total number of predictions
                    "predictions": [current_predictions] + [
                        PredictionResult(
                            precursors=reaction["reactants"],
                            confidence=reaction["probability"],
                            model_name=model_name,
                            metadata=None,
                        ) for reaction in alternative_reactions
                    ],
                }
            except Exception as e:
                print(f"Error processing reaction: {e}")
                continue
            actions.append(action_info)

        return actions



    def create_trajectory_from_route(
        self,
        target_smiles: str,
        route_nodes: List[Any],
        all_graph_nodes: List[Any] = None,
    ) -> List[LLMTrajectoryStep]:
        """Create a trajectory from a route using actual VERL environment"""
        # Extract actions from route
        route_actions = self.extract_route_from_nodes(route_nodes, all_graph_nodes)

        if not route_actions:
            return []

        try:            
            trajectory = []
            for i in range(1, len(route_actions)-1):
                actions = route_actions[i:]
                # Reset environment with target molecule and clear history buffer
                initial_obs, initial_info = self.env.reset(target_smiles=actions[0]['molecule_smiles'])
                self.history_buffer = []  # Clear history buffer for new trajectory
                
                for i, action_info in enumerate(route_actions):
                    # Get current text observation using environment manager's function
                    current_text_obs, current_obs_dict = self._format_observation_to_text(
                        initial_obs, initial_info, init=bool(i == 0)
                    )

                    # Create action text
                    action_text = f"EXPAND {action_info['molecule_smiles']} using {action_info['model_name']} (predictions=5)"

                    # Parse action using environment's action space manager
                    try:
                        decoded_action = self.env.action_space_manager.string_to_action(action_text)
                        
                        # Manually execute the action with syntheseus predictions
                        action_result = self._execute_action_with_syntheseus_data(decoded_action, action_info)
                        
                        # Update environment state
                        self.env.last_action = decoded_action
                        self.env.last_action_result = action_result
                        self.env.step_count += 1
                        
                        # Update episode stats
                        self.env.episode_stats["total_steps"] = self.env.step_count
                        if decoded_action.model_name:
                            model_calls = self.env.episode_stats["model_calls"]
                            model_calls[decoded_action.model_name] = (
                                model_calls.get(decoded_action.model_name, 0) + 1
                            )
                        
                        # Check if episode is done
                        done = self.env._is_episode_done()
                        self.env.done = done
                        
                        # update episode stats won
                        if self.env.tree.is_solved:
                            self.env.episode_stats["won"] = 1

                        # Calculate reward using environment's reward system
                        if self.env.config.reward_type == "dense":
                            reward, reward_components, reward_info = (
                                self.env.reward_calculator.calculate_reward(
                                    self.env.tree, decoded_action, action_result, self.env.step_count, done
                                )
                            )
                        else:
                            reward, reward_info = self.env.reward_calculator.calculate_reward(
                                self.env.tree, decoded_action, action_result, self.env.step_count, done
                            )
                            reward_components = None

                        # Get new observation
                        self.env.current_observation = self.env._get_observation()
                        obs = self.env._format_observation(self.env.current_observation)

                        # Prepare info dictionary like the environment does
                        info = {
                            "step_count": self.env.step_count,
                            "action": decoded_action.to_text(),
                            "action_result": action_result,
                            "tree_stats": self.env.tree.get_tree_statistics(),
                            "reward_info": reward_info,
                            "episode_stats": self.env.episode_stats.copy(),
                            "valid_actions": self.env.get_valid_actions_text(),
                            "is_action_valid": action_result["success"],
                            "won": self.env.episode_stats["won"],
                        }

                        if reward_components:
                            info["reward_components"] = reward_components
                        current_obs_dict["last_action_result"] = action_result
                    
                        # Save current step to history buffer (like environment manager does)
                        self._save_to_history_buffer(current_obs_dict, action_text, reward, action_info)

                        # Get next text observation 
                        next_text_obs, next_obs_dict = self._format_observation_to_text(
                            obs, info, init=False
                        )

                        # Create trajectory step
                        step = LLMTrajectoryStep(
                            text_observation=current_text_obs,
                            action=action_text,
                            reward=reward,
                            info={
                                "step_count": info.get("step_count", i + 1),
                                "action_successful": info.get("is_action_valid", True),
                                "model_name": action_info["model_name"],
                                "probability": action_info["probability"],
                                "depth": action_info["depth"],
                                "reactants": action_info["reactants"],
                                "products": action_info["products"],
                                "won": info.get("won", False),
                                "done": done,
                                "alternative_reactions": action_info.get(
                                    "alternative_reactions", []
                                ),
                                "total_predictions": action_info.get(
                                    "total_predictions", 1
                                ),
                            },
                            next_text_observation=next_text_obs,
                            next_obs_dict=next_obs_dict,
                        )
                        trajectory.append(step)
                        
                        # Update for next iteration
                        initial_obs = obs
                        initial_info = info
                        
                        # If environment is done, break
                        if done:
                            break

                    except Exception as e:
                        print(f"Error taking step with action '{action_text}': {e}")
                        import traceback
                        traceback.print_exc()
                        break

            return trajectory

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Error creating trajectory: {e}")
            return []

    def _execute_action_with_syntheseus_data(self, action, action_info: Dict[str, Any]) -> Dict[str, Any]:
        """Execute an action using syntheseus data instead of calling model servers"""
        from agent_system.environments.env_package.retrosynthesis.retrosynthesis.action_space import ActionType
        from agent_system.environments.env_package.retrosynthesis.retrosynthesis.tree import NodeStatus
        
        try:
            if action.action_type == ActionType.EXPAND_MOLECULE:
                # Find all molecule nodes with the target SMILES
                if not action.molecule_smiles:
                    return {
                        "success": False,
                        "error": "No molecule SMILES specified for expansion",
                    }

                # Find all nodes with matching SMILES
                matching_nodes = self.env.tree.find_molecule_nodes(action.molecule_smiles)

                if not matching_nodes:
                    return {
                        "success": False,
                        "error": f"No molecules found with SMILES: {action.molecule_smiles}",
                    }

                # Check if any of the matching nodes are expandable
                expandable_nodes = [node for node in matching_nodes if not node.is_solved()]

                if not expandable_nodes:
                    return {
                        "success": False,
                        "error": f"No expandable molecules found with SMILES: {action.molecule_smiles}",
                    }

                # Set all expandable nodes to expanding status
                for node in expandable_nodes:
                    node.status = NodeStatus.EXPANDING

                # Use syntheseus predictions instead of calling model server
                predictions = action_info["predictions"]
                
                # Convert to environment format
                env_predictions = []
                for pred in predictions[:5]: # only use the top 5 predictions
                    env_predictions.append({
                        "precursors": pred.precursors,
                        "confidence": pred.confidence,
                        "metadata": pred.metadata
                    })

                # Convert to PredictionResult objects
                from agent_system.environments.env_package.retrosynthesis.retrosynthesis.tree import PredictionResult
                prediction_results = []
                for pred in env_predictions:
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

                for node in expandable_nodes:
                    new_reactions = self.env.tree.add_predictions(node, prediction_results)
                    total_new_reactions += len(new_reactions)
                    nodes_expanded.append(node.id)

                # Update molecule purchasability
                self.env.update_molecule_purchasability()

                return {
                    "success": True,
                    "action_type": "expand_molecule",
                    "target_smiles": action.molecule_smiles,
                    "model_name": action.model_name,
                    "num_predictions": len(env_predictions),
                    # "nodes_expanded": len(expandable_nodes),
                    # "node_ids_expanded": nodes_expanded,  # not used in history buffer
                    # "total_new_reactions": total_new_reactions,
                    "predictions": env_predictions,
                }

            elif action.action_type == ActionType.TERMINATE:
                self.env.done = True
                return {"success": True, "action_type": "terminate"}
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

    def _format_observation_to_text(
        self, obs, info, init=False, last_action_info=None, history_length=1
    ) -> Tuple[str, str]:
        """Format observation to text using the environment manager's standalone function"""
        # Convert obs to dict format if needed
        if hasattr(obs, "to_dict"):
            obs_dict = obs.to_dict()
        elif isinstance(obs, dict):
            obs_dict = obs
        else:
            obs_dict = {"textual_description": str(obs)}

        # The build_retrosynthesis_text_obs function expects lists of obs and infos
        # since it's designed for multiple environments, so we wrap in lists and extract the result
        obs_list = [obs_dict]
        info_list = [info]
        history_buffer_list = [self.history_buffer] if self.history_buffer else [[]]

        text_obs_list = build_retrosynthesis_text_obs(
            obs_list, info_list, history_buffer_list, init, history_length, self.use_think
        )
        return text_obs_list[0], obs_dict # Extract the single result

    def _save_to_history_buffer(self, obs_dict, action, reward, action_info):
        """Save observation and action to history buffer like environment manager"""
        predictions = action_info.get("predictions", [])
        pred_str = ""
        for prediction in predictions:
            pred_str += f"  {'.'.join(prediction.precursors)} (prob: {prediction.confidence:.3f})\n"

        self.history_buffer.append(
            {
                "text_obs": obs_dict.get("textual_description", ""),
                "action": action,
                "reward": reward,
                "result": obs_dict.get("last_action_result", {
                    "success": True,
                    "action_type": "expand_molecule",
                    "target_smiles": action_info["molecule_smiles"],
                    "model_name": action_info["model_name"],
                    "num_predictions": 5,
                    "total_new_reactions": 5,
                    "predictions": pred_str,
                }),
            }
        )

    def _convert_to_conversation_format(
        self, trajectory: List[LLMTrajectoryStep]
    ) -> List[Dict[str, str]]:
        """Convert trajectory to conversation format for LLM fine-tuning"""
        conversation = []

        for i, step in enumerate(trajectory):
            # Add user message (observation)
            conversation.append({"role": "user", "content": step.text_observation})

            # Add assistant message (action)
            conversation.append({"role": "assistant", "content": step.action})

            # Add system message with reward feedback (optional)
            if step.reward != 0:
                feedback = f"Action received reward: {step.reward:.3f}"
                if step.info.get("won", False):
                    feedback += " - Target synthesis completed successfully!"
                elif step.info.get("done", False):
                    feedback += " - Episode terminated."

                conversation.append({"role": "system", "content": feedback})

        return conversation



    def close(self):
        """Clean up resources"""
        try:
            if hasattr(self, "env"):
                self.env.close()
            if hasattr(self, "history_buffer"):
                self.history_buffer.clear()
        except Exception as e:
            print(f"Warning: Error during cleanup: {e}")


def process_syntheseus_data(data_dir: str, output_file: str, max_files: int = -1, use_think: bool = True):
    """Process syntheseus and-or graphs and create VERL LLM trajectories"""

    print("Initializing simple VERL retrosynthesis environment...")
    converter = SyntheusToVERLConverter({"use_think": use_think})
    all_trajectories = {}
    if max_files == -1:
        max_files = float("inf")
    try:
        files_processed = 0
        hard_mols = pickle.load(open("./top_1_percent_mols.pkl", "rb"))
        for filename in tqdm(os.listdir(data_dir)):
            if files_processed >= max_files:
                break

            if not filename.endswith(".pkl") or filename == "combined_results.pkl":
                continue

            try:
                # print(f"Processing {filename}...")
                # Load the and-or graph
                filepath = os.path.join(data_dir, filename)
                output_graph = pickle.load(open(filepath, "rb"))
                # if output_graph.root_mol.smiles not in hard_mols:
                #     continue
                # Extract routes from the graph
                routes = list(iter_routes_time_order(output_graph, max_routes=10))

                if not routes:
                    # print(f"  No routes found for {filename}")
                    continue

                # Get target SMILES
                target_smiles = output_graph.root_mol.smiles
                molecule_name = filename.split(".")[0]

                # print(f"  Found {len(routes)} routes for {target_smiles}")

                molecule_trajectories = []
                for route_idx, route_nodes in enumerate(routes):
                    try:
                        # print(f"    Processing route {route_idx}...")
                        # Get all nodes from the graph to find alternative reactions
                        all_graph_nodes = list(output_graph.nodes())

                        trajectory = converter.create_trajectory_from_route(
                            target_smiles, route_nodes, all_graph_nodes
                        )
                        if trajectory:
                            trajectory_data = {
                                "route_id": route_idx,
                                "target_smiles": target_smiles,
                                "steps": [
                                    {
                                        "text_observation": step.text_observation,
                                        "action": step.action,
                                        "reward": step.reward,
                                        "info": step.info,
                                        "next_text_observation": step.next_text_observation,
                                    }
                                    for step in trajectory
                                ],
                                "total_reward": sum(step.reward for step in trajectory),
                                "num_steps": len(trajectory),
                                "conversation_format": converter._convert_to_conversation_format(
                                    trajectory
                                ),
                            }
                            molecule_trajectories.append(trajectory_data)
                            # print(f"      Created trajectory with {len(trajectory)} steps")
                    except Exception as e:
                        print(f"Error processing route {route_idx} for {filename}: {e}")
                        import traceback

                        traceback.print_exc()
                        continue

                if molecule_trajectories:
                    all_trajectories[molecule_name] = molecule_trajectories
                    files_processed += 1
                    # print(f"  Successfully processed {len(molecule_trajectories)} trajectories")

            except Exception as e:
                print(f"Error processing {filename}: {e}")
                import traceback

                traceback.print_exc()
                continue

    finally:
        # Clean up converter resources
        converter.close()

    # Save trajectories
    print(
        f"Processed {files_processed} molecules with {sum(len(trajs) for trajs in all_trajectories.values())} total trajectories"
    )

    with open(output_file, "w") as f:
        json.dump(all_trajectories, f, indent=2)

    print(f"Saved trajectories to {output_file}")
    return all_trajectories


def analyze_trajectories(trajectories: Dict[str, List[Dict[str, Any]]]):
    """Analyze the generated trajectories"""

    total_trajectories = sum(len(trajs) for trajs in trajectories.values())
    total_molecules = len(trajectories)

    print(f"\n=== Trajectory Analysis ===")
    print(f"Total molecules: {total_molecules}")
    print(f"Total trajectories: {total_trajectories}")
    print(
        f"Average trajectories per molecule: {total_trajectories / total_molecules:.2f}"
    )

    # Analyze trajectory lengths
    all_lengths = []
    all_rewards = []
    for mol_trajs in trajectories.values():
        for traj in mol_trajs:
            all_lengths.append(traj["num_steps"])
            all_rewards.append(traj["total_reward"])

    print(
        f"Average trajectory length: {np.mean(all_lengths):.2f} ± {np.std(all_lengths):.2f}"
    )
    print(
        f"Average total reward: {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}"
    )

    # Analyze model usage
    model_counts = {}
    for mol_trajs in trajectories.values():
        for traj in mol_trajs:
            for step in traj["steps"]:
                model = step["info"].get("model_name", "unknown")
                model_counts[model] = model_counts.get(model, 0) + 1

    print(f"\nModel usage:")
    for model, count in sorted(model_counts.items(), key=lambda x: x[1], reverse=True):
        percentage = 100 * count / sum(model_counts.values())
        print(f"  {model}: {count} ({percentage:.1f}%)")

    # Analyze alternative reactions
    total_alternatives = 0
    steps_with_alternatives = 0
    for mol_trajs in trajectories.values():
        for traj in mol_trajs:
            for step in traj["steps"]:
                alternatives = step["info"].get("alternative_reactions", [])
                if alternatives:
                    steps_with_alternatives += 1
                    total_alternatives += len(alternatives)

    if steps_with_alternatives > 0:
        print(f"\nAlternative reactions captured:")
        print(f"  Steps with alternatives: {steps_with_alternatives}")
        print(f"  Total alternative reactions: {total_alternatives}")
        print(
            f"  Average alternatives per step: {total_alternatives / steps_with_alternatives:.2f}"
        )
    else:
        print(
            f"\nNo alternative reactions found (consider checking time windows or metadata)"
        )


if __name__ == "__main__":
    # Configuration
    DATA_DIR = "./RetroData-Limit10-Testset"
    OUTPUT_FILE = (
        "./retrosynthesis_llm_trajectories_no_think-Limit10-Testset-Subroutes.json"
    )
    MAX_FILES = -1  # Process small subset for testing with actual environment
    USE_THINK = False
    print(
        "Converting syntheseus routes to VERL LLM trajectories using actual environment..."
    )
    print(
        "This will create realistic trajectories with proper text observations and rewards."
    )

    # Process the data
    trajectories = process_syntheseus_data(DATA_DIR, OUTPUT_FILE, MAX_FILES, USE_THINK)

    # Analyze results
    if trajectories:
        analyze_trajectories(trajectories)

        # Show example trajectory
        example_mol = list(trajectories.keys())[0]
        example_traj = trajectories[example_mol][0]

        print(f"\n=== Example Trajectory ===")
        print(f"Molecule: {example_mol}")
        print(f"Target: {example_traj['target_smiles']}")
        print(f"Steps: {example_traj['num_steps']}")
        print(f"Total reward: {example_traj['total_reward']:.2f}")

        print(f"\nFirst few steps:")
        for i, step in enumerate(example_traj["steps"][:3]):
            print(f"  Step {i+1}:")
            print(f"    Action: {step['action']}")
            print(f"    Model: {step['info']['model_name']}")
            print(f"    Reward: {step['reward']:.2f}")

        print(f"\nConversation format (first 2 exchanges):")
        conversation = example_traj["conversation_format"]
        for i, message in enumerate(conversation[:4]):  # Show first 4 messages
            role = message["role"].upper()
            content = (
                message["content"][:100] + "..."
                if len(message["content"]) > 100
                else message["content"]
            )
            print(f"  {role}: {content}")

        # Show alternative reactions if available
        for step in example_traj["steps"]:
            alternatives = step["info"].get("alternative_reactions", [])
            if alternatives:
                print(f"\nExample alternative reactions:")
                print(f"  Step: {step['action']}")
                print(f"  Total predictions: {step['info']['total_predictions']}")
                print(
                    f"  Selected: {step['info']['reactants']} (prob: {step['info']['probability']:.3f})"
                )
                for i, alt in enumerate(alternatives[:3]):  # Show first 3 alternatives
                    print(
                        f"  Alt {i+1}: {alt['reactants']} (prob: {alt['probability']:.3f})"
                    )
                break

    print("\nDone!")
