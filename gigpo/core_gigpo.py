"""
Core functions to implement GiGPO algorithms.
The function implemented in this file should be used by trainer with different distributed strategies to implement GiGPO
"""

import json
import numpy as np
import torch
from collections import defaultdict, Counter
from verl import DataProto
import uuid
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from typing import Any, List, Optional, Set


# ---------------------------------------------------------- #
# --------------- General Functions of GiGPO --------------- #
# ---------------------------------------------------------- #
def to_hashable(x):
    if isinstance(x, (int, float, str, bool)):
        return x
    elif isinstance(x, (np.integer, np.floating)):
        return x.item()
    elif isinstance(x, np.ndarray):
        return tuple(x.flatten())
    elif isinstance(x, (list, tuple)):
        return tuple(to_hashable(e) for e in x)
    elif isinstance(x, dict):
        return tuple(sorted((k, to_hashable(v)) for k, v in x.items()))
    else:
        raise TypeError(f"Unsupported type: {type(x)}")


def _calculate_jaccard_similarity(set1: Set[str], set2: Set[str]) -> float:
    """Calculates the Jaccard similarity between two sets."""
    if not set1 and not set2:
        return 1.0  # Two empty sets are identical

    intersection_size = len(set1.intersection(set2))
    union_size = len(set1.union(set2))

    if union_size == 0:
        return 0.0 # Should not happen if one set is non-empty, but for safety

    return intersection_size / union_size


def _cluster_from_feature_sets(
    feature_sets: List[Set[str]],
    threshold: float,
) -> List[int]:
    """Cluster observations from precomputed feature sets using Jaccard similarity."""
    num_obs = len(feature_sets)
    if num_obs == 0:
        return []
    if num_obs == 1:
        return [0]

    similarity_matrix = np.zeros((num_obs, num_obs))
    for i in range(num_obs):
        for j in range(i, num_obs):
            if i == j:
                similarity_matrix[i][j] = 1.0
            else:
                similarity = _calculate_jaccard_similarity(feature_sets[i], feature_sets[j])
                similarity_matrix[i][j] = similarity
                similarity_matrix[j][i] = similarity

    from sklearn.cluster import AgglomerativeClustering

    distance_matrix = 1 - similarity_matrix
    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=1 - threshold,
        metric="precomputed",
        linkage="average",
    )
    return clustering.fit_predict(distance_matrix).tolist()


def _parse_retrosynthesis_graph_anchor(observation: Any) -> Optional[dict]:
    """Parse canonical retrosynthesis graph anchors emitted by the env manager."""
    if not isinstance(observation, str):
        return None

    observation = observation.strip()
    if not observation.startswith("{"):
        return None

    try:
        payload = json.loads(observation)
    except json.JSONDecodeError:
        return None

    if payload.get("anchor_type") != "retrosynthesis_search_graph_v1":
        return None

    return payload


def _extract_smiles_from_observation(observation: Any) -> List[str]:
    """Extract molecule SMILES from either tab-separated or JSON retrosynthesis anchors."""
    anchor_payload = _parse_retrosynthesis_graph_anchor(observation)
    if anchor_payload is not None:
        smiles = []
        for molecule_entry in anchor_payload.get("molecules", []):
            if not isinstance(molecule_entry, list) or len(molecule_entry) != 7:
                continue
            molecule_smiles = molecule_entry[0]
            if molecule_smiles:
                smiles.append(molecule_smiles)
        return smiles

    if observation is None:
        return []

    return [smiles for smiles in str(observation).split("\t") if smiles]


def _scaffold_feature_set_from_observation(observation: Any) -> Set[str]:
    """Convert either anchor format into a scaffold set."""
    current_scaffold_set = set()
    for smiles in _extract_smiles_from_observation(observation):
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            scaffold_mol = MurckoScaffold.GetScaffoldForMol(mol)
            scaffold_smiles = Chem.MolToSmiles(scaffold_mol)
            if scaffold_smiles:
                current_scaffold_set.add(scaffold_smiles)
    return current_scaffold_set


def _retrosynthesis_graph_feature_set(anchor_payload: dict) -> Set[str]:
    """Convert a serialized retrosynthesis search graph into a similarity feature set."""
    features = set()
    target_smiles = anchor_payload.get("target_smiles")
    if target_smiles:
        features.add(f"target:{target_smiles}")

    for molecule_entry in anchor_payload.get("molecules", []):
        if not isinstance(molecule_entry, list) or len(molecule_entry) != 7:
            continue
        (
            smiles,
            depth,
            status,
            is_purchasable,
            is_target,
            num_child_reactions,
            count,
        ) = molecule_entry
        features.add(
            "mol:"
            f"{smiles}|d:{depth}|s:{status}|p:{int(bool(is_purchasable))}"
            f"|t:{int(bool(is_target))}|r:{num_child_reactions}|c:{count}"
        )

    for reaction_entry in anchor_payload.get("reactions", []):
        if not isinstance(reaction_entry, list) or len(reaction_entry) != 6:
            continue
        parent_smiles, precursors, model_name, depth, status, count = reaction_entry
        precursor_key = ".".join(precursors) if isinstance(precursors, list) else str(precursors)
        features.add(
            "rxn:"
            f"{parent_smiles}>>{precursor_key}|m:{model_name}|d:{depth}|s:{status}|c:{count}"
        )

    return features


def group_by_scaffold_similarity(
    observations: List[Any],
    threshold: float = 0.8
) -> List[int]:
    """
    Groups observations based on the Jaccard similarity of their scaffold sets.

    This function implements a greedy clustering algorithm. It iterates through
    each observation, and if it's not yet clustered, it forms a new cluster
    with it as the representative. It then finds all other unclustered
    observations with a scaffold set similarity above the threshold and adds
    them to this new cluster.

    Args:
        observations: A list of observations in either tab-separated SMILES
                      anchor format or serialized retrosynthesis graph format.
        threshold: A float between 0.0 and 1.0. Observations with a Jaccard
                   similarity score >= threshold will be grouped together.

    Returns:
        A list of integer group indices, one for each observation.
    """
    scaffold_sets = [
        _scaffold_feature_set_from_observation(obs)
        for obs in observations
    ]
    return _cluster_from_feature_sets(scaffold_sets, threshold=threshold)


def group_by_retrosynthesis_graph_similarity(
    observations: List[str],
    threshold: float = 0.95,
) -> List[int]:
    """
    Group retrosynthesis observations using the full serialized search graph.

    Each observation is expected to be a canonical JSON anchor emitted by the
    retrosynthesis environment manager. Similarity is computed over graph-wide
    molecule and reaction features rather than just the currently expandable
    molecules.
    """
    feature_sets = []
    for observation in observations:
        anchor_payload = _parse_retrosynthesis_graph_anchor(observation)
        if anchor_payload is None:
            raise ValueError("Observation is not a serialized retrosynthesis graph anchor.")
        feature_sets.append(_retrosynthesis_graph_feature_set(anchor_payload))

    return _cluster_from_feature_sets(feature_sets, threshold=threshold)


def group_observations_by_similarity(
    observations: List[Any],
    strategy: str = "scaffold",
    threshold: float = 0.95,
) -> List[int]:
    """Group observations with an explicit clustering strategy.

    Supported strategies:
    - ``scaffold``: cluster on Bemis-Murcko scaffold sets, regardless of anchor format.
    - ``graph``: use full retrosynthesis graph clustering when JSON anchors are available,
      otherwise fall back to scaffold clustering.
    - ``auto``: equivalent to ``graph`` for backwards compatibility.
    """
    strategy = str(strategy).lower()
    parsed_graph_anchors = [_parse_retrosynthesis_graph_anchor(obs) for obs in observations]
    if strategy == "scaffold":
        return group_by_scaffold_similarity(observations, threshold=threshold)

    if strategy in ("graph", "auto") and all(anchor is not None for anchor in parsed_graph_anchors):
        feature_sets = [
            _retrosynthesis_graph_feature_set(anchor)
            for anchor in parsed_graph_anchors
        ]
        return _cluster_from_feature_sets(feature_sets, threshold=threshold)

    if strategy in ("graph", "auto"):
        return group_by_scaffold_similarity(observations, threshold=threshold)

    raise ValueError(
        f"Unknown grouping strategy: {strategy}. Expected one of ['scaffold', 'graph', 'auto']."
    )

def summarize_group_size(group_size: list):
    """
    Summarize the dynamics of step-level group.
    Args:
        group_size : List[int]
    """
    counts = Counter(group_size)
    total = sum(counts.values())
    max_size = max(counts)

    summary = {}
    for size in range(1, max_size + 1):
        cnt = counts.get(size, 0)
        prop = cnt / total if total > 0 else 0
        summary[size] = (cnt, prop)

    print("Summary of step-level group sizes:")
    print("Size | Count | Proportion")
    print("-------------------------")
    for size, (cnt, prop) in summary.items():
        if prop:
            print(f"{size:>4} | {cnt:>5} | {prop:>9.2%}")


def compute_step_discounted_returns(batch: DataProto, gamma: float):
    rewards = batch.non_tensor_batch["rewards"].astype(np.float32)
    traj_uids = batch.non_tensor_batch["traj_uid"]
    active_masks = batch.non_tensor_batch["active_masks"].astype(np.float32)
    is_action_valid = batch.non_tensor_batch["is_action_valid"].astype(np.float32)
    episode_rewards = batch.non_tensor_batch["episode_rewards"].astype(np.float32)
    returns_by_traj = {}
    unique_traj_uids = np.unique(traj_uids)
    for uid in unique_traj_uids:
        # Get indices for this trajectory
        traj_indices = np.where(traj_uids == uid)[0]

        # Extract rewards and masks for this trajectory
        traj_rewards = rewards[traj_indices]
        traj_active_masks = active_masks[traj_indices]
        traj_is_action_valid = is_action_valid[traj_indices]
        traj_episode_rewards = episode_rewards[traj_indices]
        assert (
            traj_active_masks.all()
        ), "active_masks should be all 1s for the same trajectory"
        assert [
            tmp == traj_episode_rewards[0] for tmp in traj_episode_rewards
        ], "episode_rewards should be the same for all steps in the same trajectory"
        # Calculate returns
        traj_returns = np.zeros_like(traj_rewards)
        discounted_return = traj_episode_rewards[
            0
        ]  # the episode reward is the same for all steps in the same trajectory

        # Calculate returns from the end to the start
        for t in reversed(range(len(traj_rewards))):
            discounted_return = gamma * discounted_return
            traj_returns[t] = (
                traj_rewards[t] + discounted_return * traj_is_action_valid[t]
            )  # only valid actions gets a share of the discounted return

        # Store the results
        returns_by_traj[uid] = traj_returns

    # Recombine the returns into the original batch order
    all_returns = np.zeros_like(rewards)
    for i, uid in enumerate(traj_uids):
        traj_indices = np.where(traj_uids == uid)[0]
        idx_in_traj = np.where(traj_indices == i)[0][
            0
        ]  # Find position of i in its trajectory
        all_returns[i] = returns_by_traj[uid][idx_in_traj]

    all_returns = torch.tensor(
        all_returns, dtype=torch.float32, device=batch.batch["input_ids"].device
    )
    return all_returns


# ---------------------------------------------------------- #
# ---------------- Core Functions of GiGPO ----------------- #
# ---------------------------------------------------------- #


def compute_gigpo_outcome_advantage(
    token_level_rewards: torch.Tensor,
    step_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    anchor_obs: np.array,
    index: np.array,
    traj_index: np.array,
    epsilon: float = 1e-6,
    step_advantage_w: float = 1.0,
    mode: str = "mean_norm",
    grouping_strategy: str = "scaffold",
    grouping_threshold: float = 0.95,
):

    if mode == "mean_std_norm":
        remove_std = False
    elif mode == "mean_norm":
        remove_std = True
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Compute episode-level group reward
    episode_advantages = episode_norm_reward(
        token_level_rewards, response_mask, index, traj_index, epsilon, remove_std
    )

    # Compute step_group_uids
    step_group_uids = build_step_group(
        anchor_obs,
        index,
        grouping_strategy=grouping_strategy,
        grouping_threshold=grouping_threshold,
    )

    # Compute step-level group reward
    step_advantages = step_norm_reward(
        step_rewards, response_mask, step_group_uids, epsilon, remove_std
    )

    scores = episode_advantages + step_advantage_w * step_advantages
    return scores, scores


def episode_norm_reward(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.array,
    traj_index: np.array,
    epsilon: float = 1e-6,
    remove_std: bool = True,
    compute_mean_std_cross_all_data: bool = True,
):
    """
    Compute episode-level advantage using mean-std normalization for GiGPO.
    (with only one scalar reward for each episode).
    Args:
        token_level_rewards: `(torch.Tensor)`
            shape: (bs, response_length)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)
        index: `(np.array)`
            shape: (bs,)
        traj_index: `(np.array)`
            shape: (bs,)
        epsilon: float
            A small value to avoid division by zero.
        remove_std: bool
            If True, the standard deviation is removed from the normalization.
        compute_mean_std_cross_all_data: bool
            If True (more stable), the mean and std are computed across all data in the batch.
            If False (i.e., standard episode-level adv), the mean and std are computed across N trajectories.

    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        Returns: `(torch.Tensor)`
            shape: (bs, response_length)
    """
    response_length = token_level_rewards.shape[-1]
    scores = token_level_rewards.sum(dim=-1)

    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}
    seen_pairs = set()
    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            if (index[i], traj_index[i]) in seen_pairs:
                continue
            id2score[index[i]].append(scores[i])
            if not compute_mean_std_cross_all_data:
                seen_pairs.add((index[i], traj_index[i]))

        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
                id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.std(torch.tensor([id2score[idx]]))
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            if remove_std:
                scores[i] = scores[i] - id2mean[index[i]]
            else:
                scores[i] = (scores[i] - id2mean[index[i]]) / (
                    id2std[index[i]] + epsilon
                )
        episode_advantages = (
            scores.unsqueeze(-1).tile([1, response_length]) * response_mask
        )

    return episode_advantages


def build_step_group(
    anchor_obs: np.array,
    index: np.array,
    summarize: bool = True,
    grouping_strategy: str = "scaffold",
    grouping_threshold: float = 0.95,
):
    """
    Group observations by index and then cluster similar observations within each index group.
    Assigns a unique step_group_uid (UUID) to each cluster.

    Parameters:
    -----------
    anchor_obs : np.array
        Array of observation strings
    index : np.array
        Array of corresponding indices for each observation
    summarize : bool
        Whether to summarize the group sizes (default: True)

    Returns:
    --------
    np.array
        Array of step_group_uid values corresponding to the original anchor_obs array
    """
    # Initialize the result array with placeholder values
    step_group_uids = np.empty(len(anchor_obs), dtype=object)

    # Get unique indices
    unique_indices = np.unique(index)

    group_size = []
    # Process each unique index
    for idx in unique_indices:
        # Get all observations for this index using np.where
        indices = np.where(index == idx)[0]
        obs_group = anchor_obs[indices]

        group_indices = group_observations_by_similarity(
            obs_group.tolist(),
            strategy=grouping_strategy,
            threshold=grouping_threshold,
        )
        clusters = defaultdict(list)
        for i, group_index in enumerate(group_indices):
            clusters[group_index].append(indices[i])

        # Assign unique step_group_uid to each cluster
        for obs, original_indices in clusters.items():
            # Generate a UUID for this cluster
            uid = str(uuid.uuid4())

            # Assign the same step_group_uid to all elements in this cluster
            group_size.append(len(original_indices))
            for original_idx in original_indices:
                step_group_uids[original_idx] = uid

        # Validate that all elements have been assigned a uid
    if None in step_group_uids or np.any(step_group_uids == None):
        missing_indices = np.where(step_group_uids == None)[0]
        raise ValueError(
            f"Failed to assign UIDs to all observations. Missing at indices: {missing_indices}"
        )
    if summarize:
        summarize_group_size(group_size)
    print(f"Step grouping strategy: {grouping_strategy}, threshold: {grouping_threshold}")
    print(f"Avg size of step-level group: {np.mean(group_size)}")
    return step_group_uids


def step_norm_reward(
    step_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.array,
    epsilon: float = 1e-6,
    remove_std: bool = True,
):
    """
    Compute step-level advantage using mean-std normalization for GiGPO.
    Args:
        step_rewards: `(torch.Tensor)`
            shape: (bs,)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)

    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        Returns: `(torch.Tensor)`
            shape: (bs, response_length)
    """
    response_length = response_mask.shape[-1]
    scores = step_rewards.clone()

    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}

    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2score[index[i]].append(scores[i])

        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.std(torch.tensor([id2score[idx]]))
            else:
                print(f"id2score: {id2score}")
                print(f"len(id2score[idx]): {len(id2score[idx])}")
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            if remove_std:
                scores[i] = scores[i] - id2mean[index[i]]
            else:
                scores[i] = (scores[i] - id2mean[index[i]]) / (
                    id2std[index[i]] + epsilon
                )
        step_advantages = (
            scores.unsqueeze(-1).tile([1, response_length]) * response_mask
        )

    return step_advantages
