import time
import os
import torch
import numpy as np
from collections import defaultdict
from verl import DataProto
from verl.utils.dataset.rl_dataset import collate_fn
from verl.utils.model import compute_position_id_with_mask
import verl.utils.torch_functional as verl_F
from transformers import PreTrainedTokenizer
import uuid
from tensordict import TensorDict
from verl.models.transformers.qwen2_vl import get_rope_index
from agent_system.multi_turn_rollout.utils import (
    adjust_batch,
    numpy_to_torch,
    process_image,
    to_list_of_dict,
    torch_to_numpy,
    filter_group_data,
)
from agent_system.environments import EnvironmentManagerBase
from typing import List, Dict, Tuple
from agent_system.environments.env_package.retrosynthesis.retrosynthesis.migrate_traj_buffer import (
    RedisTrajectoryBuffer,
)
from agent_system.profiling_utils import append_jsonl, summarize_numeric_dicts


class TrajectoryCollector:
    def __init__(self, config, tokenizer: PreTrainedTokenizer, processor=None):
        """
        Initialize the TrajectoryProcessor class.

        Parameters:
            config: Configuration object containing data processing settings
            tokenizer (PreTrainedTokenizer): Tokenizer for text encoding and decoding
            processor: Image processor for multimodal inputs
        """
        self.config = config
        self.tokenizer = tokenizer
        self.processor = processor
        self.redis_traj_buffer = RedisTrajectoryBuffer(
            host="localhost",
            port=6379,
            db=1,
        )
        rollout_profile_dir = self.config.trainer.get("rollout_profile_dir", None)
        if rollout_profile_dir is None:
            rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
            if rollout_data_dir is not None:
                rollout_profile_dir = os.path.join(rollout_data_dir, "rollout_profiles")
        self.rollout_profile_dir = rollout_profile_dir

    def _get_rollout_profile_path(self, is_train: bool) -> str:
        if self.rollout_profile_dir is None:
            return None
        filename = "train_rollout_profile.jsonl" if is_train else "val_rollout_profile.jsonl"
        return os.path.join(self.rollout_profile_dir, filename)

    def _write_rollout_profile_row(self, row: Dict, is_train: bool):
        path = self._get_rollout_profile_path(is_train=is_train)
        if path is None:
            return
        append_jsonl(path, row)

    def preprocess_single_sample(
        self,
        item: int,
        gen_batch: DataProto,
        obs: Dict,
    ):
        """
        Process a single observation sample, organizing environment observations (text and/or images)
        into a format processable by the model.

        Parameters:
            item (int): Sample index in the batch
            gen_batch (DataProto): Batch data containing original prompts
            obs (Dict): Environment observation, may contain 'text', 'image', 'anchor' keys

        Returns:
            dict: Contains processed input data such as input_ids, attention_mask, etc.
        """

        raw_prompt = gen_batch.non_tensor_batch["raw_prompt"][item]
        data_source = gen_batch.non_tensor_batch["data_source"][item]

        # Get observation components
        obs_texts = obs.get("text", None)
        obs_images = obs.get("image", None)
        obs_anchors = obs.get("anchor", None)
        obs_text = obs_texts[item] if obs_texts is not None else None
        obs_image = obs_images[item] if obs_images is not None else None
        obs_anchor = obs_anchors[item] if obs_anchors is not None else None
        is_multi_modal = obs_image is not None

        _obs_anchor = (
            torch_to_numpy(obs_anchor, is_object=True)
            if isinstance(obs_anchor, torch.Tensor)
            else obs_anchor
        )

        # Build chat structure
        # obs_content = raw_prompt[0]['content']
        # if '<image>' in obs_content:
        #     obs_content = obs_content.replace('<image>', '')

        # Build chat structure
        obs_content = ""
        if obs_text is not None:
            obs_content += obs_text
        else:
            print(f"Warning: No text observation found!")

        chat = np.array(
            [
                {
                    "content": obs_content,
                    "role": "user",
                }
            ]
        )

        # Apply chat template
        prompt_with_chat_template = self.tokenizer.apply_chat_template(
            chat, add_generation_prompt=True, tokenize=False
        )

        # Initialize return dict
        row_dict = {}

        # Process multimodal data
        if is_multi_modal:
            # Replace image placeholder with vision tokens
            raw_prompt = prompt_with_chat_template.replace(
                "<image>", "<|vision_start|><|image_pad|><|vision_end|>"
            )
            row_dict["multi_modal_data"] = {"image": [process_image(obs_image)]}
            image_inputs = self.processor.image_processor(
                row_dict["multi_modal_data"]["image"], return_tensors="pt"
            )
            image_grid_thw = image_inputs["image_grid_thw"]
            row_dict["multi_modal_inputs"] = {
                key: val for key, val in image_inputs.items()
            }
            if image_grid_thw is not None:
                merge_length = self.processor.image_processor.merge_size**2
                index = 0
                while "<image>" in prompt_with_chat_template:
                    prompt_with_chat_template = prompt_with_chat_template.replace(
                        "<image>",
                        "<|vision_start|>"
                        + "<|placeholder|>"
                        * (image_grid_thw[index].prod() // merge_length)
                        + "<|vision_end|>",
                        1,
                    )
                    index += 1

                prompt_with_chat_template = prompt_with_chat_template.replace(
                    "<|placeholder|>", self.processor.image_token
                )

        else:
            raw_prompt = prompt_with_chat_template

        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(
            prompt=prompt_with_chat_template,
            tokenizer=self.tokenizer,
            max_length=self.config.data.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.config.data.truncation,
        )

        if is_multi_modal:

            position_ids = get_rope_index(
                self.processor,
                input_ids=input_ids[0],
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask[0],
            )  # (3, seq_len)
        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        # Build final output dict
        row_dict.update(
            {
                "input_ids": input_ids[0],
                "attention_mask": attention_mask[0],
                "position_ids": position_ids[0],
                "raw_prompt_ids": self.tokenizer.encode(
                    raw_prompt, add_special_tokens=False
                ),
                "anchor_obs": _obs_anchor,
                "index": item,
                "data_source": data_source,
            }
        )

        if self.config.data.get("return_raw_chat", False):
            row_dict["raw_prompt"] = chat.tolist()

        if "target_smiles" in gen_batch.non_tensor_batch:
            row_dict["target_smiles"] = gen_batch.non_tensor_batch["target_smiles"][
                item
            ]
        if "offline_actions" in gen_batch.non_tensor_batch:
            row_dict["offline_actions"] = gen_batch.non_tensor_batch["offline_actions"][
                item
            ]
        if "is_success" in gen_batch.non_tensor_batch:
            row_dict["is_success"] = gen_batch.non_tensor_batch["is_success"][item]
        if "online" in gen_batch.non_tensor_batch:
            row_dict["online"] = gen_batch.non_tensor_batch["online"][item]

        return row_dict

    def preprocess_batch(
        self,
        gen_batch: DataProto,
        obs: Dict,
    ) -> DataProto:
        """
        Process a batch of observation samples, converting environment observations into model-processable format.

        Parameters:
            gen_batch (DataProto): Batch data containing original prompts
            obs (Dict): Environment observation dictionary
                - 'text' (None or List[str]): Text observation data
                - 'image' (np.ndarray or torch.Tensor): Image observation data
                - 'anchor' (None or Any): Anchor observation without any histories or additional info. (for GiGPO only).

        Returns:
            DataProto: Contains processed batch data with preserved metadata
        """
        batch_size = len(gen_batch.batch["input_ids"])
        processed_samples = []
        # Process each sample in parallel
        for item in range(batch_size):
            # Extract per-sample observations
            processed = self.preprocess_single_sample(
                item=item,
                gen_batch=gen_batch,
                obs=obs,
            )
            processed_samples.append(processed)
        # Aggregate batch data
        batch = collate_fn(processed_samples)
        # Create DataProto with preserved metadata
        new_batch = DataProto.from_single_dict(
            data=batch, meta_info=gen_batch.meta_info
        )

        return new_batch

    def select_from_offline_buffer_for_single_target(
        self, target_smiles: str, n_samples: int = 1
    ) -> list[str]:
        """
        Select trajectories from offline buffer for a single target_smiles.

        This method handles individual target molecules, allowing different samples
        in a batch to have different target_smiles, unlike the previous implementation
        that required all samples to have the same target.

        Args:
            target_smiles (str): The target molecule SMILES string
            n_samples (int): Number of trajectories to sample for this target

        Returns:
            list[str]: List of sampled trajectories for the target molecule
        """
        all_actions = self.redis_traj_buffer.get_trajectory_data(
            target_smiles=target_smiles
        )
        # Filter trajectories that are longer than max_steps
        if all_actions is not None:
            # Filter success actions
            if "success_actions" in all_actions and all_actions["success_actions"]:
                all_actions["success_actions"] = [
                    traj
                    for traj in all_actions["success_actions"]
                    if len(traj) <= self.config.env.max_steps
                ]

            # Filter failed actions
            if "failed_actions" in all_actions and all_actions["failed_actions"]:
                all_actions["failed_actions"] = [
                    traj
                    for traj in all_actions["failed_actions"]
                    if len(traj) <= self.config.env.max_steps
                ]

        if all_actions is None:
            print(f"No trajectory data found for {target_smiles}")
            return ["TERMINATE search" for _ in range(n_samples)]
        if len(all_actions["success_actions"]) == 0:
            # If no success actions, sample only from failed actions
            all_traj_actions = all_actions["failed_actions"]
            if len(all_traj_actions) == 0:
                # If no trajectories at all, return empty action
                print(f"No trajectory data found for {target_smiles}")
                return ["TERMINATE search" for _ in range(n_samples)]
        else:
            # Ensure at least one success action if available
            sampled_trajs = [
                all_actions["success_actions"][
                    np.random.choice(len(all_actions["success_actions"]))
                ]
            ]

            if n_samples > 1:
                # Sample remaining from all actions
                all_traj_actions = (
                    all_actions["failed_actions"] + all_actions["success_actions"]
                )
                sampled_trajs.extend(
                    [
                        all_traj_actions[i]
                        for i in np.random.choice(
                            len(all_traj_actions), size=n_samples - 1, replace=True
                        )
                    ]
                )
            return sampled_trajs

        # Sample from available trajectories (failed actions only)
        return [
            all_traj_actions[i]
            for i in np.random.choice(
                len(all_traj_actions), size=n_samples, replace=True
            )
        ]

    def save_trajectories_to_buffer(
        self,
        total_batch_list: List[List[Dict]],
        success: Dict[str, np.ndarray],
        target_smiles_list: List,  # Can be List[str] or List[List[str]] for grouped rollouts
    ):
        """
        Save online-generated trajectories to the Redis buffer for future offline sampling.

        Args:
            total_batch_list: List of trajectory data for each environment
            success: Success metrics for each trajectory
            target_smiles_list: List of target SMILES for each trajectory (can be grouped)
        """
        for i, trajectory_steps in enumerate(total_batch_list):
            if len(trajectory_steps) == 0:
                continue

            target_smiles = target_smiles_list[i]

            # Handle both single target_smiles and grouped target_smiles
            targets_to_save = []
            if isinstance(target_smiles, str):
                targets_to_save = [target_smiles]
            elif isinstance(target_smiles, list):
                # For grouped rollouts, save the trajectory for all targets in the group
                targets_to_save = target_smiles
            else:
                print(f"Warning: Unexpected target_smiles type: {type(target_smiles)}")
                continue

            # Extract action sequence from trajectory steps
            action_sequence = []
            for step_data in trajectory_steps:
                if "responses" in step_data and step_data.get("active_masks", True):
                    # Decode the response to get the action text
                    response_ids = step_data["responses"]
                    if hasattr(response_ids, "cpu"):
                        response_ids = response_ids.cpu()
                    action_text = self.tokenizer.decode(
                        response_ids, skip_special_tokens=True
                    )

                    # Extract action from the formatted response (remove <think></think> and <action></action> tags)
                    if "<action>" in action_text and "</action>" in action_text:
                        # should contain such tags, otherwise it's a invalid action
                        action = action_text
                    else:
                        continue

                    action_sequence.append(action)

                    # Stop if this is a termination action
                    if "TERMINATE" in action.upper():
                        action_sequence.append(action)
                        break

            if len(action_sequence) == 0:
                continue

            # Only save trajectories with more than 1 action besides TERMINATE
            non_terminate_actions = [
                action
                for action in action_sequence
                if "TERMINATE" not in action.upper()
            ]
            if len(non_terminate_actions) <= 1:
                continue

            # Determine if trajectory was successful
            is_successful = False
            for success_key, success_values in success.items():
                if i < len(success_values) and success_values[i]:
                    is_successful = True
                    break

            # Save trajectory to buffer for each target in the group
            for target_smi in targets_to_save:
                try:
                    # Get existing trajectory data
                    existing_data =self.redis_traj_buffer.get_trajectory_data(
                        target_smi
                    )
                    if existing_data is None:
                        existing_data = {"success_actions": [], "failed_actions": []}

                    if (
                        action_sequence
                        not in existing_data["success_actions"]
                        + existing_data["failed_actions"]
                    ):
                        # Add new trajectory to appropriate list
                        if is_successful:
                            existing_data["success_actions"].append(action_sequence)
                        else:
                            existing_data["failed_actions"].append(action_sequence)
                        # print(
                        #     f"Saved {'successful' if is_successful else 'failed'} trajectory for {target_smi}: {action_sequence}"
                        # )
                        # Save updated data back to buffer
                        self.redis_traj_buffer.store_trajectory_data(
                            target_smi, existing_data
                        )
                    # print(
                    #     f"Saved {'successful' if is_successful else 'failed'} trajectory for {target_smi}: {action_sequence}"
                    # )
                except Exception as e:
                    print(f"Error saving trajectory to buffer for {target_smi}: {e}")

    def sample_from_offline_trajectories(
        self,
        gen_batch: DataProto,
        cur_step: int,
        actor_rollout_wg,
    ) -> DataProto:
        """
        Sample from offline trajectories based on target_smiles in the batch.

        This method now supports batches with different target_smiles per sample.
        For each sample in the batch, it looks up the corresponding target_smiles
        and samples an appropriate trajectory from the offline buffer.

        Args:
            gen_batch (DataProto): Batch containing samples with target_smiles
            cur_step (int): Current step in the trajectory to extract actions from

        Returns:
            DataProto: Batch output with sampled offline actions
        """
        batch_size = len(gen_batch.batch)

        # Sample trajectories for each sample based on its target_smiles
        selected_trajs = gen_batch.non_tensor_batch["offline_actions"]

        # if "target_smiles" not in gen_batch.non_tensor_batch:
        #     raise ValueError("no target_smiles in gen_batch!!!!")
        # else:
        #     target_smiles_list = gen_batch.non_tensor_batch["target_smiles"]
        #     # Convert numpy array to list if needed
        #     if isinstance(target_smiles_list, np.ndarray):
        #         target_smiles_list = target_smiles_list.tolist()
        #     for target_smiles in target_smiles_list:
        #         if isinstance(target_smiles, str):
        #             # Sample one trajectory for this target_smiles
        #             trajs = self.select_from_offline_buffer_for_single_target(
        #                 target_smiles, n_samples=1
        #             )
        #             selected_trajs.append(
        #                 trajs[0]
        #             )  # Take the first (and only) trajectory
        #         elif isinstance(target_smiles, list):
        #             # grouped rollout fed in a list of target_smiles
        #             # For grouped rollouts, we need to select one representative trajectory
        #             # We'll try each target_smiles in the group until we find one with available trajectories
        #             group_traj = None
        #             for smi in target_smiles:
        #                 try:
        #                     trajs = self.select_from_offline_buffer_for_single_target(
        #                         smi, n_samples=1
        #                     )
        #                     # Check if we got a valid trajectory (not just TERMINATE)
        #                     if trajs[0] != ["TERMINATE search"]:
        #                         group_traj = trajs[0]
        #                         break  # Use the first available valid trajectory
        #                 except Exception as e:
        #                     print(f"Error sampling trajectory for {smi} in group: {e}")
        #                     continue

        #             # If no valid trajectory found for any target in the group, use terminate action
        #             if group_traj is None:
        #                 group_traj = ["TERMINATE search"]

        #             selected_trajs.append(group_traj)

        actions_chosen = [
            tmp[cur_step] if len(tmp) > cur_step else "TERMINATE search"
            for tmp in selected_trajs
        ]
        # print(
        #     f"actions_chosen: {actions_chosen} from {selected_trajs} at step {cur_step}"
        # )
        # pad to the right for responses
        self.tokenizer.padding_side = "right"
        actions_chosen = self.tokenizer.batch_encode_plus(
            [
                (
                    f"{'<think></think>' if self.config.env.retrosynthesis.use_think else ''}<action>{action}</action>{self.tokenizer.eos_token}"
                    if "<action>" not in action
                    else action + self.tokenizer.eos_token
                )
                for action in actions_chosen
            ],
            add_special_tokens=True,
            return_tensors="pt",
            padding="max_length",
            max_length=self.config.data.max_response_length,
            truncation=True,
        )

        # pad to the left for prompts
        self.tokenizer.padding_side = "left"

        # Convert raw_prompt (chat messages) to strings using chat template
        prompt_strings = []
        raw_prompts = gen_batch.non_tensor_batch["raw_prompt"]
        # Convert numpy array to list if needed
        if isinstance(raw_prompts, np.ndarray):
            raw_prompts = raw_prompts.tolist()

        for raw_prompt in raw_prompts:
            if isinstance(raw_prompt, (list, np.ndarray)):
                # Apply chat template to convert chat messages to string
                prompt_string = self.tokenizer.apply_chat_template(
                    raw_prompt, add_generation_prompt=True, tokenize=False
                )
            else:
                # If it's already a string, use it directly
                prompt_string = raw_prompt
            prompt_strings.append(prompt_string)

        prompts = self.tokenizer.batch_encode_plus(
            prompt_strings,
            add_special_tokens=True,
            return_tensors="pt",
            padding="max_length",
            max_length=self.config.data.max_prompt_length,
            truncation=True,
        )

        # Generate position_ids manually since tokenizer doesn't provide them
        prompts_position_ids = compute_position_id_with_mask(prompts["attention_mask"])
        actions_position_ids = compute_position_id_with_mask(
            actions_chosen["attention_mask"]
        )

        # Prepare all tensors
        responses = actions_chosen["input_ids"]
        prompts_ids = prompts["input_ids"]
        input_ids = torch.cat([prompts_ids, responses], dim=1)
        attention_mask = torch.cat(
            [prompts["attention_mask"], actions_chosen["attention_mask"]], dim=1
        )
        position_ids = torch.cat([prompts_position_ids, actions_position_ids], dim=1)

        # Create TensorDict with all tensors
        tensor_dict = TensorDict(
            {
                "responses": responses,
                "prompts": prompts_ids,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
            },
            batch_size=[batch_size],
        )

        # Create DataProto with the complete TensorDict
        batch_output = DataProto(
            batch=tensor_dict,
            non_tensor_batch={
                "raw_prompt": gen_batch.non_tensor_batch.get(
                    "raw_prompt", np.array([None] * batch_size, dtype=object)
                ),
                "target_smiles": gen_batch.non_tensor_batch.get(
                    "target_smiles", np.array([None] * batch_size, dtype=object)
                ),
                "offline_actions": gen_batch.non_tensor_batch.get(
                    "offline_actions", np.array([None] * batch_size, dtype=object)
                ),
            },
            meta_info=gen_batch.meta_info,
        )
        padded_batch = adjust_batch(self.config, batch_output, mode="copy")
        rollout_log_probs = actor_rollout_wg.compute_log_prob(padded_batch)
        batch_output.batch["rollout_log_probs"] = rollout_log_probs.batch[
            "old_log_probs"
        ][
            : batch_output.batch["responses"].size(0), :
        ]  # only keep the log probs for the actual responses #

        return batch_output

    def get_all_offline_trajectories(
        self,
        input_batch: DataProto,  # should be a batch of single datum with target_smiles
    ) -> DataProto | None:
        """
        Get all actions for all offline trajectories at a certain step for a given target_smiles
        return None if no trajectory is found for the target_smiles
        """
        batch_size = len(input_batch.batch)
        assert batch_size == 1, "only support batch size 1 for now"
        # Sample trajectories for each sample based on its target_smiles
        selected_trajs = []

        if "target_smiles" not in input_batch.non_tensor_batch:
            raise ValueError("no target_smiles in input_batch!!!!")
        target_smiles_list = input_batch.non_tensor_batch["target_smiles"]
        # Convert numpy array to list if needed
        if isinstance(target_smiles_list, np.ndarray):
            target_smiles_list = target_smiles_list.tolist()
        for target_smiles in target_smiles_list:
            if isinstance(target_smiles, str):
                trajs = self.redis_traj_buffer.get_trajectory_data(
                    target_smiles=target_smiles
                )
                if trajs is None:
                    return None
                selected_trajs.extend(
                    trajs["success_actions"] + trajs["failed_actions"]
                )
                is_success = np.array(
                    [True] * len(trajs["success_actions"])
                    + [False] * len(trajs["failed_actions"])
                )
            elif isinstance(target_smiles, list):
                # grouped rollout fed in a list of target_smiles
                # For grouped rollouts, we need to select one representative trajectory
                # We'll try each target_smiles in the group until we find one with available trajectories
                assert (
                    len(set(target_smiles)) == 1
                ), "grouped rollouts should have the same target_smiles"
                target_smiles = target_smiles[0]
                try:
                    trajs = self.redis_traj_buffer.get_trajectory_data(
                        target_smiles=target_smiles
                    )
                    if trajs is None:
                        return None
                    selected_trajs.extend(
                        trajs["success_actions"] + trajs["failed_actions"]
                    )
                    is_success = np.array(
                        [True] * len(trajs["success_actions"])
                        + [False] * len(trajs["failed_actions"])
                    )
                except Exception as e:
                    print(
                        f"Error sampling trajectory for {target_smiles} in group: {e}"
                    )
                    continue
        intial_actions = [tmp[0] for tmp in selected_trajs]
        batch_size = len(intial_actions)
        # pad to the right for responses
        self.tokenizer.padding_side = "right"
        actions_chosen = self.tokenizer.batch_encode_plus(
            [
                f"{'<think></think>' if self.config.env.retrosynthesis.use_think else ''}<action>{action}</action>{self.tokenizer.eos_token}"
                for action in intial_actions
            ],
            add_special_tokens=True,
            return_tensors="pt",
            padding="max_length",
            max_length=self.config.data.max_response_length,
            truncation=True,
        )

        # pad to the left for prompts
        self.tokenizer.padding_side = "left"

        # Convert raw_prompt (chat messages) to strings using chat template
        prompt_strings = []
        raw_prompts = input_batch.non_tensor_batch["raw_prompt"]
        # Convert numpy array to list if needed
        if isinstance(raw_prompts, np.ndarray):
            raw_prompts = raw_prompts.tolist()

        for raw_prompt in raw_prompts:
            if isinstance(raw_prompt, (list, np.ndarray)):
                # Apply chat template to convert chat messages to string
                prompt_string = self.tokenizer.apply_chat_template(
                    raw_prompt, add_generation_prompt=True, tokenize=False
                )
            else:
                # Ifr it's already a string, use it directly
                prompt_string = raw_prompt
            for _ in range(len(intial_actions)):
                prompt_strings.append(prompt_string)

        prompts = self.tokenizer.batch_encode_plus(
            prompt_strings,
            add_special_tokens=True,
            return_tensors="pt",
            padding="max_length",
            max_length=self.config.data.max_prompt_length,
            truncation=True,
        )

        # Generate position_ids manually since tokenizer doesn't provide them
        prompts_position_ids = compute_position_id_with_mask(prompts["attention_mask"])
        actions_position_ids = compute_position_id_with_mask(
            actions_chosen["attention_mask"]
        )

        # Prepare all tensors
        responses = actions_chosen["input_ids"]
        prompts_ids = prompts["input_ids"]
        input_ids = torch.cat([prompts_ids, responses], dim=1)
        attention_mask = torch.cat(
            [prompts["attention_mask"], actions_chosen["attention_mask"]], dim=1
        )
        position_ids = torch.cat([prompts_position_ids, actions_position_ids], dim=1)
        # rollout_log_probs = torch.zeros_like(responses) # use zero log probs for offline trajectories
        # Create TensorDict with all tensors
        tensor_dict = TensorDict(
            {
                "responses": responses,
                "response_mask": actions_chosen["attention_mask"],
                "prompts": prompts_ids,
                "prompts_mask": prompts["attention_mask"],
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                # "rollout_log_probs": rollout_log_probs,
            },
            batch_size=[len(intial_actions)],
        )
        # Create DataProto with the complete TensorDict
        batch_output = DataProto(
            batch=tensor_dict,
            non_tensor_batch={
                "prompts": np.array(prompt_strings, dtype=object),
                "responses": np.array(
                    [
                        f"{'<think></think>' if self.config.env.retrosynthesis.use_think else ''}<action>{action}</action>{self.tokenizer.eos_token}"
                        for action in intial_actions
                    ],
                    dtype=object,
                ),
                "trajectory_data": np.array(
                    selected_trajs,
                    dtype=object,
                ),  # if trajs have different lengths, it will be stored as a list of lists
                "is_success": np.array(
                    is_success,
                    dtype=bool,
                ),
            },
            meta_info=input_batch.meta_info,
        )
        return batch_output

    def gather_rollout_data(
        self,
        total_batch_list: List[List[Dict]],
        episode_rewards: np.ndarray,
        episode_lengths: np.ndarray,
        success: Dict[str, np.ndarray],
        traj_uid: np.ndarray,
    ) -> DataProto:
        """
        Collect and organize trajectory data, handling batch size adjustments to meet parallel training requirements.

        Parameters:
            total_batch_list (List[List[Dict]): List of trajectory data for each environment
            episode_rewards (np.ndarray): Total rewards for each environment
            episode_lengths (np.ndarray): Total steps for each environment
            success (Dict[str, np.ndarray]): Success samples for each environment
            traj_uid (np.ndarray): Trajectory unique identifiers

        Returns:
            DataProto: Collected and organized trajectory data
        """
        batch_size = len(total_batch_list)

        episode_rewards_mean = np.mean(episode_rewards)
        episode_rewards_min = np.min(episode_rewards)
        episode_rewards_max = np.max(episode_rewards)

        episode_lengths_mean = np.mean(episode_lengths)
        episode_lengths_min = np.min(episode_lengths)
        episode_lengths_max = np.max(episode_lengths)

        success_rate = {}
        for key, value in success.items():
            success_rate[key] = np.mean(value)

        effective_batch = []
        for bs in range(batch_size):
            # sum the rewards for each data in total_batch_list[bs]
            for data in total_batch_list[bs]:
                assert (
                    traj_uid[bs] == data["traj_uid"]
                ), "data is not from the same trajectory"
                if data["active_masks"]:
                    # episode_rewards
                    data["episode_rewards"] = episode_rewards[bs]
                    data["episode_rewards_mean"] = episode_rewards_mean
                    data["episode_rewards_min"] = episode_rewards_min
                    data["episode_rewards_max"] = episode_rewards_max
                    # episode_lengths
                    data["episode_lengths"] = episode_lengths[bs]
                    data["episode_lengths_mean"] = episode_lengths_mean
                    data["episode_lengths_min"] = episode_lengths_min
                    data["episode_lengths_max"] = episode_lengths_max
                    # success_rate
                    for key, value in success_rate.items():
                        data[key] = value

                    effective_batch.append(data)

        # Convert trajectory data to DataProto format
        gen_batch_output = DataProto.from_single_dict(data=collate_fn(effective_batch))
        return gen_batch_output

    def vanilla_multi_turn_loop(
        self,
        gen_batch: DataProto,
        actor_rollout_wg,
        envs: EnvironmentManagerBase,
    ) -> DataProto:
        """
        Collects trajectories through parallel agent-environment agent_loop.
        Parameters:
            gen_batch (DataProto): Initial batch with prompts to start the agent_loop
            actor_rollout_wg (WorkerGroup): Worker group containing the actor model for policy decisions
            envs (EnvironmentManagerBase): Environment manager containing parallel environment instances

        Returns:
            total_batch_list (List[Dict]): List of trajectory data for each environment
            episode_rewards (np.ndarray): Total rewards for each environment
            episode_lengths (np.ndarray): Total steps for each environment
            success (Dict[str, np.ndarray]): Success samples for each environment
            traj_uid (np.ndarray): Trajectory unique identifiers
        """
        overall_start_time = time.perf_counter()
        # print("vanilla_multi_turn_loop")
        # print(
        #     "gen_batch",
        #     gen_batch.batch.keys(),
        #     gen_batch.batch.batch_size,
        #     gen_batch.non_tensor_batch.keys(),
        # )
        if "validate" in gen_batch.meta_info and gen_batch.meta_info["validate"]:
            # print("Validation mode, using envs.group_n for repeat_times")
            repeat_times = envs.envs.group_n
        else:
            # print("Training mode, using config.env.rollout.n for repeat_times")
            repeat_times = (
                self.config.env.rollout.n if self.config.env.rollout.n > 0 else 1
            )
        if gen_batch.non_tensor_batch.get("target_smiles", None) is not None:
            # Initial observations from the environment given target smiles, purchasable molecules, and seed
            target_smiles_for_env = gen_batch.non_tensor_batch["target_smiles"]

            # Handle grouped rollouts: for each group, use the first target_smiles for environment reset
            if isinstance(target_smiles_for_env, np.ndarray):
                target_smiles_for_env = target_smiles_for_env.tolist()

            env_reset_targets = []
            for target_smiles in target_smiles_for_env:
                if isinstance(target_smiles, str):
                    env_reset_targets.append(target_smiles)
                elif isinstance(target_smiles, list) and len(target_smiles) > 0:
                    # For grouped rollouts, use the first target_smiles in the group for environment reset
                    assert (
                        len(set(target_smiles)) == 1
                    ), "grouped rollouts should have the same target_smiles"
                    env_reset_targets.append(target_smiles[0])
                else:
                    # Fallback to a default target if something goes wrong
                    raise ValueError(
                        f"Invalid target_smiles format: {target_smiles}, using default"
                    )
            env_reset_targets_repeated = []
            for i in range(len(env_reset_targets)):
                for _ in range(repeat_times):
                    env_reset_targets_repeated.append(env_reset_targets[i])
            obs, infos = envs.reset(
                target_smiles=np.array(env_reset_targets_repeated, dtype=object)
            )
        else:
            # Initial observations from the environment
            obs, infos = envs.reset()

        # Initialize trajectory collection
        # print(gen_batch.non_tensor_batch["target_smiles"])
        lenght_obs = len(obs["text"]) if obs["text"] is not None else len(obs["image"])
        # print(len(gen_batch.batch), lenght_obs, len(envs.envs.workers))
        if len(gen_batch.batch) != lenght_obs and repeat_times > 1:
            gen_batch = gen_batch.repeat(repeat_times=repeat_times, interleave=True)
            # repeat genbatch (d1, d2, ..., d_bs) to (d1, d_1, ..., d_1, d_2, ..., d_2, ..., d_bs, ..., d_bs)
        # print(gen_batch.non_tensor_batch["target_smiles"], env_reset_targets_repeated)
        assert (
            len(gen_batch.batch) == lenght_obs
        ), f"gen_batch size {len(gen_batch.batch)} does not match obs size {lenght_obs}"
        # print("Batch size after interleaving", gen_batch.batch.batch_size, type(gen_batch.batch.batch_size[0]))
        batch_size = gen_batch.batch.batch_size[0]
        batch_output = None

        # Select offline trajectories for each sample in gen_batch
        if self.config.actor_rollout_ref.rollout.online_ratio < 1:
            if self.config.actor_rollout_ref.rollout.log_prob_based_offline_sampling:
                # screen offline trajectories for each sample in gen_batch
                smiles_to_offline_traj_buffer = {}
                for target_smiles in env_reset_targets:
                    if target_smiles not in smiles_to_offline_traj_buffer:
                        idx = (
                            gen_batch.non_tensor_batch["target_smiles"]
                            .tolist()
                            .index(target_smiles)
                        )
                        smiles_to_offline_traj_buffer[target_smiles] = (
                            self.get_all_offline_trajectories(
                                gen_batch.select_idxs([idx])
                            )
                        )
                mol2maxLogProb = {}
                for mol, offline_batch in smiles_to_offline_traj_buffer.items():
                    if not offline_batch:
                        mol2maxLogProb[mol] = -np.inf
                        continue
                    offline_batch = adjust_batch(self.config, offline_batch)
                    log_prob_batch = actor_rollout_wg.compute_log_prob(offline_batch)
                    mean_log_prob = (
                        offline_batch.batch["response_mask"].cpu()
                        * log_prob_batch.batch["old_log_probs"]
                    ).sum(dim=-1) / offline_batch.batch["response_mask"].cpu().sum(
                        dim=-1
                    )
                    smiles_to_offline_traj_buffer[mol] = offline_batch.union(
                        log_prob_batch
                    )
                    smiles_to_offline_traj_buffer[mol].non_tensor_batch[
                        "mean_log_prob"
                    ] = mean_log_prob.cpu().numpy()
                    mol2maxLogProb[mol] = mean_log_prob.max().item()
                    del offline_batch, log_prob_batch
                offline_size = batch_size - int(
                    batch_size * self.config.actor_rollout_ref.rollout.online_ratio
                )
                # Filter out molecules with -inf log probabilities
                valid_mols = [
                    (mol, prob)
                    for mol, prob in mol2maxLogProb.items()
                    if prob > -np.inf
                ]

                if len(valid_mols) == 0:
                    offline_mols = []
                else:
                    # Convert log probabilities to probabilities for sampling
                    mols, log_probs = zip(*valid_mols)
                    log_probs = np.array(log_probs)
                    probs = np.exp(log_probs - np.max(log_probs))  # Numerical stability
                    probs = probs / np.sum(probs)  # Normalize

                    # Sample molecules based on their probabilities
                    actual_offline_size = min(offline_size, len(valid_mols))
                    replace = actual_offline_size > len(valid_mols)
                    selected_indices = np.random.choice(
                        len(valid_mols),
                        size=actual_offline_size,
                        replace=replace,
                        p=probs,
                    )
                    offline_mols = [valid_mols[i] for i in selected_indices]
                online_offline_mask = np.ones(batch_size, dtype=bool)
                for mol, _ in offline_mols:
                    online_offline_mask[
                        gen_batch.non_tensor_batch["target_smiles"] == mol
                    ] = False
                gen_batch.non_tensor_batch["online"] = online_offline_mask
                gen_batch.meta_info["online_ratio"] = (
                    self.config.actor_rollout_ref.rollout.online_ratio
                )
                gen_batch.meta_info["online_mask"] = online_offline_mask
                gen_batch.non_tensor_batch["offline_actions"] = np.array(
                    [[""] * self.config.env.max_steps for _ in range(batch_size)],
                    dtype=object,
                )
                # print(mol2maxLogProb)
                for mol, offline_batch in smiles_to_offline_traj_buffer.items():
                    if not offline_batch:
                        continue
                    # Sort the actions based on their mean log probabilities
                    sorted_indices = np.argsort(
                        -offline_batch.non_tensor_batch["mean_log_prob"]
                    )
                    # Select the top-k actions
                    # Sample based on mean_log_prob probabilities
                    num_samples = repeat_times
                    mean_log_probs = offline_batch.non_tensor_batch["mean_log_prob"]
                    # Convert log probabilities to probabilities for sampling
                    probs = np.exp(
                        mean_log_probs - np.max(mean_log_probs)
                    )  # Numerical stability
                    probs = probs / np.sum(probs)  # Normalize

                    # Sample indices based on probabilities with replacement if needed
                    replace = num_samples > len(mean_log_probs)
                    top_k_indices = np.random.choice(
                        len(mean_log_probs), size=num_samples, replace=replace, p=probs
                    )
                    print(
                        f"Selecting {len(top_k_indices)} actions from {len(offline_batch.non_tensor_batch['trajectory_data'])} trajectories"
                    )
                    # Filter the offline batch to only include the top-k actions
                    all_action_seqs = offline_batch.non_tensor_batch["trajectory_data"]
                    selected_action_seqs = [
                        (
                            all_action_seqs[i].tolist()
                            if isinstance(all_action_seqs[i], np.ndarray)
                            else all_action_seqs[i]
                        )
                        for i in top_k_indices
                    ]
                    # Check if there is at least one successful trajectory in the top-k
                    if any(offline_batch.non_tensor_batch["is_success"][top_k_indices]):
                        pass
                    else:
                        if not offline_batch.non_tensor_batch["is_success"].any():
                            continue
                        # Remove the last trajectory
                        selected_action_seqs.pop()
                        # Append the most probable successful trajectory
                        most_probable_successful_index = np.argmax(
                            offline_batch.non_tensor_batch["mean_log_prob"][
                                offline_batch.non_tensor_batch["is_success"]
                            ]
                        )
                        selected_action_seqs.append(
                            offline_batch.non_tensor_batch["trajectory_data"][
                                most_probable_successful_index
                            ].tolist()
                            if isinstance(
                                offline_batch.non_tensor_batch["trajectory_data"][
                                    most_probable_successful_index
                                ],
                                np.ndarray,
                            )
                            else offline_batch.non_tensor_batch["trajectory_data"][
                                most_probable_successful_index
                            ]
                        )
                    cur_mol_idx = np.where(
                        gen_batch.non_tensor_batch["target_smiles"] == mol
                    )[0].tolist()
                    # print(gen_batch.non_tensor_batch["target_smiles"])
                    # print(cur_mol_idx)
                    # print(selected_action_seqs)
                    assert len(selected_action_seqs) == len(
                        cur_mol_idx
                    ), "this two should be the same"
                    # print(
                    #     gen_batch.non_tensor_batch["offline_actions"][
                    #         cur_mol_idx, : len(selected_action_seqs) + 1
                    #     ]
                    # )
                    # print(selected_action_seqs)
                    for i in range(len(selected_action_seqs)):
                        gen_batch.non_tensor_batch["offline_actions"][
                            cur_mol_idx[i],
                            : min(
                                len(selected_action_seqs[i]), self.config.env.max_steps
                            ),
                        ] = np.array(
                            selected_action_seqs[i][: self.config.env.max_steps],
                            dtype=object,
                        )
            else:
                # create a new tensor of length batch_size, with value 1 for online and 0 for offline
                online_offline_mask = (
                    np.random.rand(batch_size)
                    < self.config.actor_rollout_ref.rollout.online_ratio
                )
                gen_batch.non_tensor_batch["online"] = (
                    online_offline_mask  # 0: offline, 1: online
                )
                gen_batch.meta_info["online_ratio"] = (
                    self.config.actor_rollout_ref.rollout.online_ratio
                )
                gen_batch.meta_info["online_mask"] = online_offline_mask
                gen_batch.non_tensor_batch["offline_actions"] = np.array(
                    [[""] * self.config.env.max_steps for _ in range(batch_size)],
                    dtype=object,
                )
                offline_batch = gen_batch.select_idxs(~online_offline_mask.tolist())
                for target_smiles in offline_batch.non_tensor_batch["target_smiles"]:
                    action_seqs = self.select_from_offline_buffer_for_single_target(
                        target_smiles,
                        repeat_times,
                    )
                    cur_mol_idx = (
                        gen_batch.non_tensor_batch["target_smiles"] == target_smiles
                    )
                    for i in range(len(action_seqs)):
                        gen_batch.non_tensor_batch["offline_actions"][
                            cur_mol_idx[i], : len(action_seqs[i])
                        ] = np.array(action_seqs[i], dtype=object)
        else:
            gen_batch.non_tensor_batch["online"] = np.ones(batch_size, dtype=bool)
            gen_batch.meta_info["online_ratio"] = 1
            gen_batch.meta_info["online_mask"] = np.ones(batch_size, dtype=bool)
            gen_batch.non_tensor_batch["offline_actions"] = [
                [] for _ in range(batch_size)
            ]
        # Note: We'll sample from offline buffer per-sample in sample_from_offline_trajectories
        # based on each sample's individual target_smiles
        # print(
        #     f"Amount of online trajectories: {sum(gen_batch.meta_info['online_mask'])} / {batch_size}"
        # )
        if repeat_times > 1:  # env grouping
            uid_batch = []
            for i in range(batch_size):
                if i % repeat_times == 0:
                    uid = str(uuid.uuid4())
                uid_batch.append(uid)
            uid_batch = np.array(uid_batch, dtype=object)
        else:  # no env grouping, set all to the same uid
            uid = str(uuid.uuid4())
            uid_batch = np.array(
                [uid for _ in range(len(gen_batch.batch))], dtype=object
            )
        is_done = np.zeros(batch_size, dtype=bool)
        traj_uid = np.array(
            [str(uuid.uuid4()) for _ in range(batch_size)], dtype=object
        )

        total_batch_list = [[] for _ in range(batch_size)]
        total_infos = [[] for _ in range(batch_size)]
        episode_lengths = np.zeros(batch_size, dtype=np.int32)
        episode_rewards = np.zeros(batch_size, dtype=np.float32)
        episode_actions = []
        episode_times = defaultdict(list)
        # Trajectory collection loop
        for _step in range(self.config.env.max_steps):
            active_masks = np.logical_not(is_done)
            batch = self.preprocess_batch(gen_batch=gen_batch, obs=obs)
            # print(f"Step {_step} batch size: {batch.batch.batch_size}")
            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
            if "multi_modal_data" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("multi_modal_data")
            if "raw_prompt" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt")
            if "tools_kwargs" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools_kwargs")
            if "target_smiles" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("target_smiles")
            if "offline_actions" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("offline_actions")
            batch_input = batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )
            batch_input.meta_info = gen_batch.meta_info
            # Split batch based on online/offline mask
            # online_mask = batch_input.meta_info["online_mask"]
            # online_indices = np.where(online_mask)[0]
            # offline_indices = np.where(~online_mask)[0]
            # print(f"At step {_step}, collect {len(online_indices)} online and {len(offline_indices)} offline trajectories")
            batch_outputs = []
            offline_elapsed = 0.0
            # print("online_mask", batch_input.meta_info["online_mask"])
            # print("offline_actions", batch_input.non_tensor_batch["offline_actions"])
            if sum(~batch_input.meta_info["online_mask"]) > 0:
                start_time = time.perf_counter()
                # print(
                #     "Collecting offline trajectories for ",
                #     np.where(~batch_input.meta_info["online_mask"])[0],
                # )
                # use offline actions from gen_batch
                offline_indices = np.where(~batch_input.meta_info["online_mask"])[
                    0
                ].tolist()
                offline_batch_input = batch_input.select_idxs(offline_indices)
                offline_batch_output = self.sample_from_offline_trajectories(
                    offline_batch_input, _step, actor_rollout_wg
                )
                batch_outputs.append((offline_indices, offline_batch_output))
                offline_elapsed = time.perf_counter() - start_time
            online_elapsed = 0.0
            start_time = time.perf_counter()
            if sum(batch_input.meta_info["online_mask"]) > 0:
                # Create online batch
                online_indices = np.where(batch_input.meta_info["online_mask"])[
                    0
                ].tolist()
                # print("Collecting online trajectories for ", online_indices)
                online_batch_input = batch_input.select_idxs(online_indices)
                online_batch_input.non_tensor_batch["raw_prompt_ids"] = np.array([
                    tmp[-self.config.data.max_prompt_length:]
                    for tmp in online_batch_input.non_tensor_batch["raw_prompt_ids"]
                ], dtype=object)# slice the raw_prompt_ids to the last max_prompt_length tokens
                try:
                    # print(
                    #     "online_batch_input",
                    #     online_batch_input.batch.keys(),
                    #     online_batch_input.batch.batch_size,
                    #     online_batch_input.non_tensor_batch.keys(),
                    # )
                    online_batch_output = actor_rollout_wg.generate_sequences(
                        online_batch_input
                    )
                    # print(
                    #     "Response (online_batch_output)",
                    #     self.tokenizer.batch_decode(
                    #         online_batch_output.batch["responses"],
                    #         skip_special_tokens=True,
                    #     )[0],
                    # )
                except Exception as e:
                    raise ValueError(
                        f"Error in online batch generation: {e} Typically lengthy response"
                    )
                batch_outputs.append((online_indices, online_batch_output))
                online_elapsed = time.perf_counter() - start_time
            # Reconstruct full batch output in original order
            # Create a list to hold outputs in correct order
            # sorted_outputs = [None] * len(batch_input)
            # for indices, output in batch_outputs:
            #     for i, idx in enumerate(indices):
            #         # Use indexing to get individual items from output
            #         item = output[i]  # This returns a DataProtoItem
            #         sorted_outputs[idx] = item

            # # Convert DataProtoItems to dictionaries for collate_fn
            # sorted_dicts = []
            # # print(sorted_outputs)
            # for item in sorted_outputs:
            #     if item is None:
            #         raise ValueError("Found None item in sorted_outputs - this indicates a bug in combining online/offline outputs")

            #     # Convert DataProtoItem to dictionary format
            #     item_dict = {}
            #     # Add tensors from batch
            #     if hasattr(item, 'batch') and item.batch is not None:
            #         for key, tensor in item.batch.items():
            #             item_dict[key] = tensor
            #     # Add non-tensor data
            #     if hasattr(item, 'non_tensor_batch') and item.non_tensor_batch is not None:
            #         for key, value in item.non_tensor_batch.items():
            #             item_dict[key] = value
            #     sorted_dicts.append(item_dict)
            # # print(sorted_dicts)
            # Create clean meta_info without numpy arrays that cause union issues
            clean_meta_info = {}
            for key, value in batch_input.meta_info.items():
                # Skip numpy arrays that cause comparison issues in union
                if not isinstance(value, np.ndarray):
                    clean_meta_info[key] = value
            if (
                sum(~batch_input.meta_info["online_mask"]) > 0
                and sum(batch_input.meta_info["online_mask"]) > 0
            ):
                batch_output = DataProto.concat(
                    [online_batch_output, offline_batch_output]
                )
                batch_output.reorder(
                    numpy_to_torch(
                        np.concatenate([online_indices, offline_indices]), device="cpu"
                    )
                )
            elif sum(~batch_input.meta_info["online_mask"]) > 0:
                batch_output = offline_batch_output
            elif sum(batch_input.meta_info["online_mask"]) > 0:
                batch_output = online_batch_output
            batch_output.meta_info = clean_meta_info
            batch.non_tensor_batch["uid"] = uid_batch
            batch.non_tensor_batch["traj_uid"] = traj_uid

            # print(
            #     "Response (batch_output before union)",
            #     self.tokenizer.batch_decode(
            #         batch_output.batch["responses"], skip_special_tokens=True
            #     )[0],
            # )
            batch = batch.union(batch_output)
            # print(f"Step {_step} after union batch size: {batch.batch.batch_size}")
            text_actions = self.tokenizer.batch_decode(
                batch.batch["responses"], skip_special_tokens=True
            )
            episode_actions.append(text_actions)
            env_step_start = time.perf_counter()
            # print(
            #     "Input Prompts:",
            #     self.tokenizer.batch_decode(
            #         batch.batch["prompts"], skip_special_tokens=True
            #     )[0],
            # )
            # print("---"*10, "\nStep ", _step)
            # print("Text Actions:", text_actions)
            next_obs, rewards, dones, infos = envs.step(text_actions)
            env_elapsed = time.perf_counter() - env_step_start
            # in the future, we can also sample from offline trajectories here
            # but it's already buffered in the state transition buffer inside env hence should be fine
            # TODO(potential improvement): sample from offline trajectories here
            # print("next_obs (example)", next_obs[0])
            # print("rewards", rewards)
            # print("dones", dones)
            # if sum(~dones) <= 2:
            #     # only print when there are less than 2 unsolved environments for debugging
            #     print("Unsolved Observations", [x for (x, y) in zip(next_obs['text'], dones) if not y])
            # print("infos", infos)
            is_terminate = np.array(
                [
                    (
                        1
                        if "action" in info and info["action"] == "TERMINATE search"
                        else 0
                    )
                    for info in infos
                ]
            )  # 1 if the action is terminate, 0 otherwise, used to assign episode rewards
            if len(rewards.shape) == 2:
                rewards = rewards.squeeze(1)
            if len(dones.shape) == 2:
                # dones is numpy, delete a dimension
                dones = dones.squeeze(1)

            manager_profile = getattr(envs, "last_step_profile", {})
            worker_profiles = [info.get("profile", {}) for info in infos if isinstance(info, dict)]
            worker_profile_summary = summarize_numeric_dicts(worker_profiles)

            episode_times["online"].append(float(online_elapsed))
            episode_times["offline"].append(float(offline_elapsed))
            episode_times["env"].append(float(env_elapsed))
            episode_times["active_env_count"].append(float(active_masks.sum()))
            episode_times["inactive_env_count"].append(float((~active_masks).sum()))
            episode_times["active_env_fraction"].append(float(active_masks.mean()))
            if len(active_masks) > 0:
                inactive_fraction = 1.0 - float(active_masks.mean())
                episode_times["llm_inactive_est_s"].append(float(online_elapsed * inactive_fraction))
                episode_times["env_inactive_est_s"].append(float(env_elapsed * inactive_fraction))
            for key, value in manager_profile.items():
                episode_times[key].append(float(value))
            for key, value in worker_profile_summary["mean"].items():
                episode_times[f"worker_mean/{key}"].append(float(value))
            for key, value in worker_profile_summary["max"].items():
                episode_times[f"worker_max/{key}"].append(float(value))

            if "is_action_valid" in infos[0]:
                batch.non_tensor_batch["is_action_valid"] = np.array(
                    [info["is_action_valid"] for info in infos], dtype=bool
                )
            else:
                batch.non_tensor_batch["is_action_valid"] = np.ones(
                    batch_size, dtype=bool
                )

            # Create reward tensor, only assign rewards for active environments
            episode_rewards += (
                torch_to_numpy(rewards) * torch_to_numpy(active_masks) * is_terminate
            )  # only assign episode rewards based on the terminate action, not the stepwise rewards
            import collections

            traj_uid_to_episode_rewards = collections.defaultdict(list)
            for i in range(len(batch)):
                traj_uid_to_episode_rewards[
                    batch.non_tensor_batch["traj_uid"][i]
                ].append(episode_rewards[i])
            for (
                traj_uid_idx,
                episode_rewards_list,
            ) in traj_uid_to_episode_rewards.items():
                if len(set(episode_rewards_list)) > 1:
                    raise ValueError(
                        f"Inconsistent episode rewards for traj_uid {traj_uid_idx}: {episode_rewards_list}"
                    )

            # TODO: This is a hack to assign stepwise rewards to each action instead of using episode rewards
            # This is currently implemented by assign "reward" from envs.step() to each token in the response
            if self.config.actor_rollout_ref.rollout.get("stepwise_reward", False):
                reward_tensor = torch.zeros_like(
                    batch.batch["responses"], dtype=torch.float32
                )
                for i in range(len(batch)):
                    data_item = batch[i]
                    prompt_ids = data_item.batch["prompts"]
                    prompt_length = prompt_ids.shape[-1]
                    valid_response_length = data_item.batch["attention_mask"][
                        prompt_length:
                    ].sum()
                    # batch.batch['rm_scores'] = numpy_to_torch(episode_rewards, batch.batch['prompts'].device)
                    reward_tensor[i, valid_response_length - 1] = torch.tensor(
                        (rewards * active_masks)[i],
                        dtype=torch.float32,
                        device=prompt_ids.device,
                    )
                batch.batch["rm_scores"] = reward_tensor
            episode_lengths[active_masks] += 1
            # print(_step)
            # print(episode_rewards)
            # print(rewards)
            # print(active_masks)
            assert (
                len(rewards) == batch_size
            ), f"env should return rewards for all environments, got {len(rewards)} rewards for {batch_size} environments"
            batch.non_tensor_batch["rewards"] = torch_to_numpy(rewards, is_object=True)
            batch.non_tensor_batch["active_masks"] = torch_to_numpy(
                active_masks, is_object=True
            )

            # Update episode lengths for active environments
            batch_list: list[dict] = to_list_of_dict(batch)

            for i in range(batch_size):
                total_batch_list[i].append(batch_list[i])
                total_infos[i].append(infos[i])

            # Update done states
            is_done = np.logical_or(is_done, dones)

            # Update observations for next step
            obs = next_obs

            profile_row = {
                "phase": gen_batch.meta_info.get("profile_phase", "train" if self.config.trainer.get("val_only", False) is False else "val"),
                "trainer_global_step": gen_batch.meta_info.get("trainer_global_step"),
                "validation_batch_step": gen_batch.meta_info.get("validation_batch_step"),
                "rollout_step": _step,
                "timestamp": time.time(),
                "batch_size": int(batch_size),
                "num_active_before_step": int(active_masks.sum()),
                "num_inactive_before_step": int((~active_masks).sum()),
                "num_online": int(sum(batch_input.meta_info["online_mask"])),
                "num_offline": int(sum(~batch_input.meta_info["online_mask"])),
                "durations_s": {
                    "online_generate_s": float(online_elapsed),
                    "offline_sample_s": float(offline_elapsed),
                    "env_manager_step_wall_s": float(env_elapsed),
                },
                "manager_profile": manager_profile,
                "worker_profile_summary": worker_profile_summary,
                "workers": [
                    {
                        "worker_idx": i,
                        "active_before_step": bool(active_masks[i]),
                        "reward": float(rewards[i]),
                        "done_after_step": bool(dones[i]),
                        "action": infos[i].get("action", text_actions[i]),
                        "is_action_valid": bool(infos[i].get("is_action_valid", True)),
                        "won": bool(infos[i].get("won", False)),
                        "profile": infos[i].get("profile", {}),
                    }
                    for i in range(len(infos))
                ],
            }
            self._write_rollout_profile_row(profile_row, is_train=not gen_batch.meta_info.get("validate", False))

            # Break if all environments are done
            if is_done.all():
                break

        # print(episode_rewards)
        success: Dict[str, np.ndarray] = envs.success_evaluator(
            total_infos=total_infos,
            total_batch_list=total_batch_list,
            episode_rewards=episode_rewards,
            episode_lengths=episode_lengths,
        )
        # print(success)
        # raise Exception("Stop here")
        # Save online-generated trajectories to buffer for future offline sampling
        if (
            "target_smiles" in gen_batch.non_tensor_batch
            and self.config.actor_rollout_ref.rollout.save_to_buffer
            and self.config.actor_rollout_ref.rollout.online_ratio > 0
        ):
            target_smiles_list = gen_batch.non_tensor_batch["target_smiles"]
            if isinstance(target_smiles_list, np.ndarray):
                target_smiles_list = target_smiles_list.tolist()
            self.save_trajectories_to_buffer(
                total_batch_list=total_batch_list,
                success=success,
                target_smiles_list=target_smiles_list,
            )
        timing_metrics = {
            "step_breakdown/overall": float(time.perf_counter() - overall_start_time),
        }
        for key, values in episode_times.items():
            if len(values) == 0:
                continue
            timing_metrics[f"step_breakdown/{key}"] = float(sum(values))
            timing_metrics[f"step_breakdown/{key}_mean"] = float(np.mean(values))
            timing_metrics[f"step_breakdown/{key}_std"] = float(np.std(values))
        return (
            total_batch_list,
            episode_rewards,
            episode_lengths,
            success,
            traj_uid,
            [],  # episode_actions is already collected in the loop,
            timing_metrics,
        )

    def dynamic_multi_turn_loop(
        self,
        gen_batch: DataProto,
        actor_rollout_wg,
        envs: EnvironmentManagerBase,
    ) -> DataProto:
        """
        Conduct dynamic rollouts until a target batch size is met.
        Keeps sampling until the desired number of effective trajectories is collected.
        Adopted from DAPO (https://arxiv.org/abs/2503.14476)

        Args:
            gen_batch (DataProto): Initial batch for rollout.
            actor_rollout_wg: Actor model workers for generating responses.
            envs (EnvironmentManagerBase): Environment manager instance.

        Returns:
            total_batch_list (List[Dict]): Complete set of rollout steps.
            total_episode_rewards (np.ndarray): Accumulated rewards.
            total_episode_lengths (np.ndarray): Lengths per episode.
            total_success (Dict[str, np.ndarray]): Success metrics.
            total_traj_uid (np.ndarray): Trajectory IDs.
        """
        if "validate" in gen_batch.meta_info and gen_batch.meta_info["validate"]:
            # print("Validation mode, using envs.group_n for repeat_times")
            repeat_times = envs.envs.group_n
        else:
            # print("Training mode, using config.env.rollout.n for repeat_times")
            repeat_times = (
                self.config.env.rollout.n if self.config.env.rollout.n > 0 else 1
            )
        total_batch_list = []
        total_episode_rewards = []
        total_episode_lengths = []
        total_success = []
        total_traj_uid = []
        try_count: int = 0
        max_try_count = self.config.algorithm.filter_groups.max_num_gen_batches
        total_episode_actions = []
        total_episode_times = []
        while (
            len(total_batch_list) < self.config.data.train_batch_size * repeat_times
            and try_count < max_try_count
        ):

            if True:  # len(total_batch_list) > 0:
                print(
                    f"valid num={len(total_batch_list)} < target num={self.config.data.train_batch_size * repeat_times}. Keep generating... ({try_count}/{max_try_count})"
                )
            try_count += 1

            (
                batch_list,
                episode_rewards,
                episode_lengths,
                success,
                traj_uid,
                episode_actions,
                episode_times,
            ) = self.vanilla_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
            )
            # print(len(batch_list), len(episode_rewards), len(episode_lengths), len(success), len(traj_uid))
            batch_list, episode_rewards, episode_lengths, success, traj_uid = (
                filter_group_data(
                    batch_list=batch_list,
                    episode_rewards=episode_rewards,
                    episode_lengths=episode_lengths,
                    success=success,
                    traj_uid=traj_uid,
                    config=self.config,
                    last_try=(try_count == max_try_count),
                )
            )

            total_batch_list += batch_list
            total_episode_rewards.append(episode_rewards)
            total_episode_lengths.append(episode_lengths)
            total_success.append(success)
            total_traj_uid.append(traj_uid)
            total_episode_actions.append(episode_actions)
            total_episode_times.append(episode_times)

        total_episode_rewards = np.concatenate(total_episode_rewards, axis=0)
        total_episode_lengths = np.concatenate(total_episode_lengths, axis=0)
        total_success = {
            key: np.concatenate([success[key] for success in total_success], axis=0)
            for key in total_success[0].keys()
        }
        total_traj_uid = np.concatenate(total_traj_uid, axis=0)
        timing_metrics = {}
        if total_episode_times:
            keys = sorted({key for timing_dict in total_episode_times for key in timing_dict.keys()})
            for key in keys:
                values = [float(timing_dict[key]) for timing_dict in total_episode_times if key in timing_dict]
                if not values:
                    continue
                if key.endswith("_mean") or key.endswith("_std"):
                    timing_metrics[key] = float(np.mean(values))
                else:
                    timing_metrics[key] = float(sum(values))

        return (
            total_batch_list,
            total_episode_rewards,
            total_episode_lengths,
            total_success,
            total_traj_uid,
            timing_metrics,
        )

    def multi_turn_loop(
        self,
        gen_batch: DataProto,
        actor_rollout_wg,
        envs: EnvironmentManagerBase,
        is_train: bool = True,
    ) -> DataProto:
        """
        Select and run the appropriate rollout loop (dynamic or vanilla).

        Args:
            gen_batch (DataProto): Initial prompt batch.
            actor_rollout_wg: Actor model workers.
            envs (EnvironmentManagerBase): Environment manager for interaction.
            is_train (bool): Whether in training mode (affects dynamic sampling).

        Returns:
            DataProto: Final collected trajectory data with metadata.
        """
        if is_train:
            self.config.actor_rollout_ref.rollout.online_ratio = (
                self.config.actor_rollout_ref.rollout.online_ratio_train
            )
            self.config.env.max_steps = self.config.env.get(
                "max_train_steps", self.config.env.max_steps
            )
        else:
            self.config.actor_rollout_ref.rollout.online_ratio = (
                1.0  # for validation, we use all online data
            )
            self.config.env.max_steps = self.config.env.get(
                "max_val_steps", self.config.env.max_steps
            )
        # Initial observations from the environment
        if self.config.algorithm.filter_groups.enable and is_train:
            # Dynamic Sampling (for DAPO and Dynamic GiGPO)
            (
                total_batch_list,
                total_episode_rewards,
                total_episode_lengths,
                total_success,
                total_traj_uid,
                timing_metrics,
            ) = self.dynamic_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
            )
        else:
            # Vanilla Sampling
            (
                total_batch_list,
                total_episode_rewards,
                total_episode_lengths,
                total_success,
                total_traj_uid,
                episode_actions,
                timing_metrics,
            ) = self.vanilla_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
            )
        assert len(total_batch_list) == len(total_episode_rewards)
        assert len(total_batch_list) == len(total_episode_lengths)
        assert len(total_batch_list) == len(total_traj_uid)

        # # Save online-generated trajectories to buffer for future offline sampling
        # if (
        #     self.config.actor_rollout_ref.rollout.save_to_buffer
        #     and "target_smiles" in gen_batch.non_tensor_batch
        # ):
        #     target_smiles_list = gen_batch.non_tensor_batch["target_smiles"]
        #     if isinstance(target_smiles_list, np.ndarray):
        #         target_smiles_list = target_smiles_list.tolist()
        #     self.save_trajectories_to_buffer(
        #         total_batch_list=total_batch_list,
        #         success=total_success,
        #         target_smiles_list=target_smiles_list,
        #     )

        # Create trajectory data
        gen_batch_output: DataProto = self.gather_rollout_data(
            total_batch_list=total_batch_list,
            episode_rewards=total_episode_rewards,
            episode_lengths=total_episode_lengths,
            success=total_success,
            traj_uid=total_traj_uid,
        )
        return gen_batch_output, timing_metrics
