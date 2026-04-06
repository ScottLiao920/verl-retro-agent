from typing import List, Tuple, Dict, Union, Any
from collections import defaultdict, Counter
import torch
import numpy as np
from functools import partial
import json
import os
import time
import sys

# sys.path.insert(0, "./")
from agent_system.environments.prompts import *
from agent_system.environments.base import EnvironmentManagerBase, to_numpy


def parse_gamefile(infos):
    gamefile = []
    for info in infos:
        if "extra.gamefile" in info:
            gamefile.append(info["extra.gamefile"])
        else:
            gamefile.append(None)
    return gamefile


def set_gamefile(infos, gamefile):
    for i in range(len(infos)):
        if "extra.gamefile" in infos[i]:
            infos[i]["extra.gamefile"] = gamefile[i]
        else:
            infos[i]["extra.gamefile"] = None
    return infos


class AlfWorldEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, env_name):
        super().__init__(envs, projection_f, env_name)

    def reset(self):
        text_obs, image_obs, infos = self.envs.reset()
        self.gamefile = parse_gamefile(infos)
        # initialize the history buffer
        if self.buffers is not None:
            self.buffers.clear()
        self.buffers = [[] for _ in range(len(text_obs))]
        self.tasks = []
        self.pre_text_obs = text_obs
        self.extract_task(text_obs)

        full_text_obs = self.build_text_obs(
            text_obs, self.envs.get_admissible_commands, init=True
        )
        return {"text": full_text_obs, "image": image_obs, "anchor": text_obs}, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(
            text_actions, self.envs.get_admissible_commands
        )
        text_obs, image_obs, rewards, dones, infos = self.envs.step(actions)
        self.save_to_history_buffer(self.pre_text_obs, actions)
        self.pre_text_obs = text_obs

        full_text_obs = self.build_text_obs(text_obs, self.envs.get_admissible_commands)
        if infos[0].get("extra.gamefile") is None:
            infos = set_gamefile(infos, self.gamefile)

        # add action_valid to infos
        for i, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[i])

        next_observations = {
            "text": full_text_obs,
            "image": image_obs,
            "anchor": text_obs,
        }
        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos

    def extract_task(self, text_obs: List[str]):
        for obs in text_obs:
            task_start = obs.find("Your task is to: ")

            if task_start != -1:
                self.tasks.append(obs[task_start + len("Your task is to: ") :].strip())
            else:
                raise ValueError("Task description not found in text observation.")

    def build_text_obs(
        self,
        text_obs: List[str],
        admissible_actions: List[List[str]],
        init: bool = False,
        history_length: int = 2,
    ) -> List[str]:
        """
        This function builds the text observation for the agent.
        """
        postprocess_text_obs = []
        for i in range(len(text_obs)):
            # exclude 'help' in admissible_actions[i]
            reformatted_admissible_actions = "\n ".join(
                f"'{s}'" for s in admissible_actions[i] if s != "help"
            )

            if init or history_length <= 0:
                obs = ALFWORLD_TEMPLATE_NO_HIS.format(
                    current_observation=text_obs[i],
                    admissible_actions=reformatted_admissible_actions,
                )
            else:
                # Get last `history_length` steps
                recent_history = self.buffers[i][-history_length:]
                valid_history_length = len(recent_history)
                start_index = len(self.buffers[i]) - valid_history_length
                action_history = ""
                for j, record in enumerate(recent_history):
                    step_number = start_index + j + 1
                    action = record["action"]
                    env_obs = record["text_obs"]
                    action_history += f"\n[Observation {step_number}: '{env_obs}', Action {step_number}: '{action}']"
                obs = ALFWORLD_TEMPLATE.format(
                    task_description=self.tasks[i],
                    step_count=len(self.buffers[i]),
                    history_length=valid_history_length,
                    action_history=action_history.strip(),
                    current_step=len(self.buffers[i]) + 1,
                    current_observation=text_obs[i],
                    admissible_actions=reformatted_admissible_actions,
                )

            postprocess_text_obs.append(obs)

        return postprocess_text_obs

    def save_to_history_buffer(self, text_obs, actions):
        for i in range(len(actions)):
            self.buffers[i].append({"text_obs": text_obs[i], "action": actions[i]})

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        # Find the last entry with active masks
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item["active_masks"]:
                info = total_infos[batch_idx][i]
                won_value = float(info["won"])
                success["success_rate"].append(won_value)

                # Process game file if it exists
                gamefile = info.get("extra.gamefile")
                if gamefile:
                    self._process_gamefile(gamefile, won_value, success)
                return  # Exit after finding the first active mask

    def _process_gamefile(self, gamefile, won_value, success):
        tasks = [
            "pick_and_place",
            "pick_two_obj_and_place",
            "look_at_obj_in_light",
            "pick_heat_then_place_in_recep",
            "pick_cool_then_place_in_recep",
            "pick_clean_then_place_in_recep",
        ]

        for task in tasks:
            if task in gamefile:
                success[f"{task}_success_rate"].append(won_value)
                break


class SokobanEnvironmentManager(EnvironmentManagerBase):
    ACTION_LOOKUP = {
        0: "Still",
        1: "Up",
        2: "Down",
        3: "Left",
        4: "Right",
    }

    def __init__(self, envs, projection_f, env_name):
        self.is_multi_modal = envs.mode == "rgb_array"
        super().__init__(envs, projection_f, env_name)

    def reset(self):
        obs, infos = self.envs.reset()
        if self.is_multi_modal:
            obs = np.array(obs, obs[0].dtype)
            self.pre_text_obs = self.envs.render(mode="tiny_rgb_array")
            observations = {
                "text": self.build_text_obs(infos, init=True),
                "image": obs,
                "anchor": obs,
            }
        else:
            self.pre_text_obs = obs
            observations = {
                "text": self.build_text_obs(infos, obs, init=True),
                "image": None,
                "anchor": obs,
            }
        # initialize the history buffer
        if self.buffers is not None:
            self.buffers.clear()
        self.buffers = [[] for _ in range(len(infos))]
        return observations, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)

        next_obs, rewards, dones, infos = self.envs.step(actions)

        for i, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[i])

        if self.is_multi_modal:
            next_obs = np.array(next_obs, next_obs[0].dtype)
            self.save_to_history_buffer(self.pre_text_obs, actions)
            self.pre_text_obs = self.envs.render(mode="tiny_rgb_array")
            next_observations = {
                "text": self.build_text_obs(infos),
                "image": next_obs,
                "anchor": next_obs,
            }
        else:
            self.save_to_history_buffer(self.pre_text_obs, actions)
            self.pre_text_obs = next_obs
            next_observations = {
                "text": self.build_text_obs(infos, next_obs),
                "image": None,
                "anchor": next_obs,
            }

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos

    def build_text_obs(
        self,
        infos,
        text_obs: List[str] = None,
        init: bool = False,
        history_length: int = 2,
    ) -> List[str]:
        """
        This function builds the text observation for the agent.
        """
        postprocess_text_obs = []
        for i in range(len(infos)):
            if init or history_length <= 0:
                obs = (
                    SOKOBAN_VISUAL_TEMPLATE
                    if self.is_multi_modal
                    else SOKOBAN_TEMPLATE_NO_HIS.format(
                        current_observation=text_obs[i],
                    )
                )
            else:
                # Get last `history_length` steps
                recent_history = self.buffers[i][-history_length:]
                valid_history_length = len(recent_history)
                start_index = len(self.buffers[i]) - valid_history_length
                action_history = ""
                for j, record in enumerate(recent_history):
                    step_number = start_index + j + 1
                    if self.is_multi_modal:
                        action_history += (
                            f"\n[Action {step_number}: '{record['action']}']"
                        )
                    else:
                        action_history += f"\n[Text Observation {step_number}: \n{record['text_obs']}\nAction {step_number}: '{record['action']}']"

                if self.is_multi_modal:
                    obs = SOKOBAN_VISUAL_TEMPLATE
                else:
                    obs = SOKOBAN_TEMPLATE.format(
                        step_count=len(self.buffers[i]),
                        history_length=valid_history_length,
                        action_history=action_history.strip(),
                        current_step=len(self.buffers[i]) + 1,
                        current_observation=text_obs[i],
                    )
            postprocess_text_obs.append(obs)

        return postprocess_text_obs

    def save_to_history_buffer(self, text_obs, actions):
        for i in range(len(actions)):
            self.buffers[i].append(
                {"text_obs": text_obs[i], "action": self.ACTION_LOOKUP[actions[i]]}
            )


class GymCardEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, env_name):
        super().__init__(envs, projection_f, env_name)

    def reset(self) -> Dict[str, Any]:
        obs, infos = self.envs.reset()
        # infos = [None] * self.envs.num_envs
        observations = {
            "text": self.build_text_obs(infos),
            "image": obs,
            "anchor": obs.copy(),
        }

        return observations, infos

    def step(self, text_actions: List[str]):
        next_observations, rewards, dones, infos = super().step(text_actions)

        # add text observation to next_observations
        next_observations["text"] = self.build_text_obs(infos)
        next_observations["anchor"] = next_observations["image"].copy()

        return next_observations, rewards, dones, infos

    def build_text_obs(self, infos: Tuple[Dict] = None) -> List[str]:
        """
        This function builds the text observation for the agent.
        """
        postprocess_text_obs = []
        for i in range(len(infos)):
            if "ezpoints" in self.env_name.lower():
                text_formula = (
                    "".join(str(element) for element in infos[i]["Formula"])
                    if infos[i] is not None
                    else ""
                )
                obs = GYM_CARDS_EZPOINTS_TEMPLATE.format(text_formula=text_formula)
            elif "points24" in self.env_name.lower():
                text_formula = (
                    "".join(str(element) for element in infos[i]["Formula"])
                    if infos[i] is not None
                    else ""
                )
                obs = GYM_CARDS_POINTS24_TEMPLATE.format(text_formula=text_formula)
            elif "numberline" in self.env_name.lower():
                obs = GYM_CARDS_NUMBERLINE_TEMPLATE
            elif "blackjack" in self.env_name.lower():
                obs = GYM_CARDS_BLACKJACK_TEMPLATE
            else:
                raise ValueError(f"Unsupported environment: {self.env_name}")
            postprocess_text_obs.append(obs)
        return postprocess_text_obs


class WebshopEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, env_name):
        super().__init__(envs, projection_f, env_name)

    def reset(self) -> Dict[str, Any]:
        obs, infos = self.envs.reset()
        self.tasks = self.extract_task(obs)
        obs = self.format_obs(obs)
        # infos = [None] * self.envs.num_envs
        observations = {
            "text": self.build_text_obs(obs, infos, init=True),
            "image": None,
            "anchor": obs.copy(),
        }
        self.pre_text_obs = obs
        # initialize the history buffer
        if self.buffers is not None:
            self.buffers.clear()
        self.buffers = [[] for _ in range(len(infos))]
        return observations, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)
        next_obs, rewards, dones, infos = self.envs.step(actions)

        next_obs = self.format_obs(next_obs)

        self.save_to_history_buffer(self.pre_text_obs, actions)
        self.pre_text_obs = next_obs

        next_observations = {
            "text": self.build_text_obs(next_obs, infos),
            "image": None,
            "anchor": next_obs.copy(),
        }
        # add action_valid to infos
        for i, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[i])

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos

    def extract_task(self, text_obs: List[str]):
        tasks = []
        for obs in text_obs:
            parts = obs.split(" [SEP] ")
            assert parts[1] == "Instruction:"
            tasks.append(parts[2])
        return tasks

    def format_obs(self, text_obs):
        postprocess_text_obs = []
        for i in range(len(text_obs)):
            parts = text_obs[i].split(" [SEP] ")
            # the index of self.tasks[i] in parts
            try:
                index = parts.index(self.tasks[i])
                reformatted_obs = " [SEP] ".join(f"'{p}'" for p in parts[index + 1 :])
            except:
                reformatted_obs = text_obs[i]

            postprocess_text_obs.append(reformatted_obs)

        return postprocess_text_obs

    def format_avail_actions(self, avail):
        actions = []

        for key in avail.keys():
            if key not in ["has_search_bar", "clickables"]:
                raise ValueError(f"Unknown key in available actions: {key}")

        if avail["has_search_bar"]:
            actions.append("search[<your query>]")

        for txt in avail["clickables"]:
            actions.append(f"click[{txt}]")

        return actions

    def save_to_history_buffer(self, text_obs, actions):
        for i in range(len(actions)):
            self.buffers[i].append({"text_obs": text_obs[i], "action": actions[i]})

    def build_text_obs(
        self,
        text_obs: List[str],
        infos: List[List[str]],
        init: bool = False,
        history_length: int = 2,
    ) -> List[str]:
        """
        This function builds the text observation for the agent.
        """
        postprocess_text_obs = []
        for i in range(len(text_obs)):

            available_actions = self.format_avail_actions(infos[i]["available_actions"])
            reformatted_available_actions = "\n".join(
                f"'{s}'," for s in available_actions
            )

            if init or history_length <= 0:
                obs = WEBSHOP_TEMPLATE_NO_HIS.format(
                    task_description=self.tasks[i],
                    current_observation=text_obs[i],
                    available_actions=reformatted_available_actions,
                )
            else:
                # Get last `history_length` steps
                recent_history = self.buffers[i][-history_length:]
                valid_history_length = len(recent_history)
                start_index = len(self.buffers[i]) - valid_history_length
                action_history = ""
                for j, record in enumerate(recent_history):
                    step_number = start_index + j + 1
                    action = record["action"]
                    env_obs = record["text_obs"]
                    action_history += f"\n[Observation {step_number}: '{env_obs}', Action {step_number}: '{action}']"
                obs = WEBSHOP_TEMPLATE.format(
                    task_description=self.tasks[i],
                    step_count=len(self.buffers[i]),
                    history_length=valid_history_length,
                    action_history=action_history.strip(),
                    current_step=len(self.buffers[i]) + 1,
                    current_observation=text_obs[i],
                    available_actions=reformatted_available_actions,
                )
                if len(obs) > 13000:
                    print(f"Warning len(obs)={len(obs)} is too long")
                    obs = WEBSHOP_TEMPLATE_NO_HIS.format(
                        task_description=self.tasks[i],
                        current_observation=text_obs[i],
                        available_actions=reformatted_available_actions,
                    )

            postprocess_text_obs.append(obs)

        return postprocess_text_obs

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item["active_masks"]:
                info = total_infos[batch_idx][i]
                won_value = float(info["won"])
                score_value = float(info["task_score"])
                success["success_rate"].append(won_value)
                success["webshop_task_score (not success_rate)"].append(score_value)
                return


class AppWorldEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, env_name):
        super().__init__(envs, projection_f, env_name)

    def reset(self):
        text_obs, infos = self.envs.reset()

        self.supervisors = [info["supervisor"] for info in infos]
        # initialize the history buffer
        if self.buffers is not None:
            self.buffers.clear()
        self.buffers = [[] for _ in range(len(text_obs))]
        self.tasks = text_obs.copy()
        self.pre_text_obs = text_obs

        full_text_obs = self.build_text_obs(text_obs, init=True)
        return {"text": full_text_obs, "image": None, "anchor": text_obs}, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)

        text_obs, rewards, dones, infos = self.envs.step(actions)

        self.save_to_history_buffer(text_obs, actions)
        self.pre_text_obs = text_obs

        full_text_obs = self.build_text_obs(text_obs)

        # add action_valid to infos
        for i, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[i])

        next_observations = {"text": full_text_obs, "image": None, "anchor": text_obs}
        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos

    def build_text_obs(
        self, text_obs: List[str], init: bool = False, history_length: int = 10
    ) -> List[str]:
        """
        This function builds the text observation for the agent.
        """
        postprocess_text_obs = []
        if init and self.supervisors is not None:
            for i in range(len(text_obs)):
                obs = APPWORLD_TEMPLATE_NO_HIS.format(
                    supervisor_first_name=self.supervisors[i]["first_name"],
                    supervisor_last_name=self.supervisors[i]["last_name"],
                    supervisor_email=self.supervisors[i]["email"],
                    supervisor_phone_number=self.supervisors[i]["phone_number"],
                    task_description=self.tasks[i],
                )
                postprocess_text_obs.append(obs)
        else:
            for i in range(len(text_obs)):
                # Get last `history_length` steps
                recent_history = self.buffers[i][-history_length:]
                valid_history_length = len(recent_history)
                start_index = len(self.buffers[i]) - valid_history_length
                action_history = ""
                for j, record in enumerate(recent_history):
                    step_number = start_index + j + 1
                    action = record["action"]
                    env_obs = record["text_obs"]
                    action_history += f"\nCode {step_number}: \n{action}\n\nResult {step_number}: \n{env_obs}\n"

                if len(action_history) > 10000:
                    action_history = "... " + action_history[-10000:]

                obs = APPWORLD_TEMPLATE.format(
                    supervisor_first_name=self.supervisors[i]["first_name"],
                    supervisor_last_name=self.supervisors[i]["last_name"],
                    supervisor_email=self.supervisors[i]["email"],
                    supervisor_phone_number=self.supervisors[i]["phone_number"],
                    task_description=self.tasks[i],
                    step_count=len(self.buffers[i]),
                    history_length=valid_history_length,
                    action_history=action_history.strip(),
                    current_step=len(self.buffers[i]) + 1,
                    current_observation=text_obs[i],
                )
                postprocess_text_obs.append(obs)
        return postprocess_text_obs

    def save_to_history_buffer(self, text_obs, actions):
        for i in range(len(actions)):
            self.buffers[i].append({"text_obs": text_obs[i], "action": actions[i]})


def build_retrosynthesis_text_obs(
    obs, infos, buffers, init, history_length, use_think=True
):
    """
    This function builds the text observation for the agent.
    Should use prompt template to build the text observation.
    """
    if use_think:
        init_template = RETROSYNTHESIS_TEMPLATE_NO_HIS
        step_template = RETROSYNTHESIS_TEMPLATE
    else:
        init_template = RETROSYNTHESIS_TEMPLATE_NO_THINK_NO_HIS
        step_template = RETROSYNTHESIS_TEMPLATE_NO_THINK
    text_obs = []
    for i in range(len(obs)):
        # valid_actions = infos[i]["valid_actions"]
        # valid_actions = (
        #     "TERMINATE search or EXPAND "
        #     + "/".join([tmp["smiles"] for tmp in obs[i]["expandable_molecules"]])
        #     + (
        #         " ...(only showed 50 molecules)"
        #         if len(obs[i]["expandable_molecules"]) == 50
        #         else ""
        #     )
        #     + " using "
        #     + "/".join(obs[i]["available_models"])
        #     + "(select one molecule and one model)"
        # )
        import random
        if init:  # init text observation
            text_obs.append(
                init_template.format(
                    current_observation=obs[i]["textual_description"],
                    # available_actions=valid_actions,
                    available_models="\n".join(
                        [f"- {model}" for model in random.sample(obs[i]["available_models"], len(obs[i]["available_models"]))]
                    ),
                )
            )
        else:  # history text observation
            history_text = ""
            for j in range(history_length):
                if buffers[i] is not None and len(buffers[i]) > j:
                    # print(buffers[i], len(buffers[i]))
                    indented_text_obs = "\n    ".join(
                        buffers[i][-j - 1]["text_obs"].split("\n")
                    )
                    history_text += f"\nHistory of the last {j+1} step: \n  Observation:\n    {indented_text_obs}\n  Action:\n    {buffers[i][-j-1]['action']}\n  Reward:\n    {buffers[i][-j-1]['reward']}\n  Result:\n    {buffers[i][-j-1]['result']}"
                else:
                    break

            text_obs.append(
                step_template.format(
                    current_observation=obs[i]["textual_description"],
                    # available_actions=valid_actions,
                    history=history_text,
                    available_models="\n".join(
                        [f"- {model}" for model in random.sample(obs[i]["available_models"], len(obs[i]["available_models"]))]
                    ),
                )
            )
    return text_obs


class RetrosynthesisEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, env_name):
        self.use_think = envs.use_think
        self.buffers = [[] for _ in range(envs.num_processes)]
        self.prior_obs = [None for _ in range(envs.num_processes)]
        self.last_step_profile = {}
        super().__init__(envs, projection_f, env_name)

    @staticmethod
    def _build_expandable_anchor(obs_entry: Dict[str, Any]) -> str:
        expandable_molecules = obs_entry.get("expandable_molecules")
        if expandable_molecules is None:
            return None
        return "\t".join(
            sorted([mol["smiles"] for mol in expandable_molecules[:20]])
        )

    @staticmethod
    def _build_search_graph_anchor(obs_entry: Dict[str, Any]) -> str:
        tree = obs_entry.get("tree")
        if tree is None:
            return None

        def molecule_sort_key(item):
            (smiles, depth, status, is_purchasable, is_target, num_child_reactions), _ = item
            return (
                smiles,
                -1 if depth is None else depth,
                status,
                int(is_purchasable),
                int(is_target),
                num_child_reactions,
            )

        def reaction_sort_key(item):
            (parent_smiles, precursors, model_name, depth, status), _ = item
            return (
                parent_smiles,
                tuple(precursors),
                model_name,
                -1 if depth is None else depth,
                status,
            )

        molecule_counts = Counter()
        for nodes in tree.molecule_nodes.values():
            for node in nodes:
                molecule_counts[
                    (
                        node.smiles,
                        node.depth,
                        node.status.value,
                        bool(node.is_purchasable),
                        bool(node.is_target),
                        len(node.child_reactions),
                    )
                ] += 1

        reaction_counts = Counter()
        for reaction in tree.reaction_nodes:
            reaction_counts[
                (
                    reaction.parent_molecule.smiles,
                    tuple(sorted(precursor.smiles for precursor in reaction.precursor_molecules)),
                    reaction.model_name,
                    reaction.depth,
                    reaction.status.value,
                )
            ] += 1

        payload = {
            "anchor_type": "retrosynthesis_search_graph_v1",
            "target_smiles": tree.target_smiles,
            "molecules": [
                [
                    smiles,
                    depth,
                    status,
                    is_purchasable,
                    is_target,
                    num_child_reactions,
                    count,
                ]
                for (
                    smiles,
                    depth,
                    status,
                    is_purchasable,
                    is_target,
                    num_child_reactions,
                ), count in sorted(molecule_counts.items(), key=molecule_sort_key)
            ],
            "reactions": [
                [
                    parent_smiles,
                    list(precursors),
                    model_name,
                    depth,
                    status,
                    count,
                ]
                for (
                    parent_smiles,
                    precursors,
                    model_name,
                    depth,
                    status,
                ), count in sorted(reaction_counts.items(), key=reaction_sort_key)
            ],
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def _build_anchor(self, obs_entry: Dict[str, Any], fallback_obs: Dict[str, Any] = None) -> str:
        search_graph_anchor = self._build_search_graph_anchor(obs_entry)
        if search_graph_anchor is not None:
            return search_graph_anchor

        expandable_anchor = self._build_expandable_anchor(obs_entry)
        if expandable_anchor is not None:
            return expandable_anchor

        if fallback_obs is not None:
            fallback_graph_anchor = self._build_search_graph_anchor(fallback_obs)
            if fallback_graph_anchor is not None:
                return fallback_graph_anchor

            fallback_expandable_anchor = self._build_expandable_anchor(fallback_obs)
            if fallback_expandable_anchor is not None:
                return fallback_expandable_anchor

        return "No expandable molecules found"

    def reset(self, target_smiles=None):
        obs, infos = self.envs.reset(target_smiles=target_smiles)
        text_obs = self.build_text_obs(obs, infos, init=True)
        self.buffers = [[] for _ in range(self.envs.num_processes)]
        self.prior_obs = obs
        return {
            "text": text_obs,
            "image": None,
            "anchor": [self._build_anchor(tmp) for tmp in obs],
        }, infos

    def step(self, text_actions: List[str]):
        step_start = time.perf_counter()
        step_profile = {}
        projection_start = time.perf_counter()
        actions, valids = self.projection_f(text_actions)
        step_profile["env_manager/projection_s"] = float(time.perf_counter() - projection_start)
        raw_env_start = time.perf_counter()
        obs, rewards, dones, infos = self.envs.step(actions)
        step_profile["env_manager/raw_env_step_s"] = float(time.perf_counter() - raw_env_start)
        if hasattr(self.envs, "last_step_profile"):
            for key, value in self.envs.last_step_profile.items():
                step_profile[key] = float(value)
        for i in range(len(obs)):
            self.prior_obs[i]["last_action_result"] = obs[i][
                "last_action_result"
            ]  # make sure the result of current step is saved to prior obs for history buffer
        save_history_start = time.perf_counter()
        self.save_to_history_buffer(
            self.prior_obs, actions, rewards
        )  # save prior text obs as well as corresponding actions and rewards to history buffer
        step_profile["env_manager/save_history_s"] = float(time.perf_counter() - save_history_start)
        build_text_start = time.perf_counter()
        text_obs = self.build_text_obs(
            obs, infos, init=False, history_length=1
        )  # use the most recent history
        step_profile["env_manager/build_text_obs_s"] = float(time.perf_counter() - build_text_start)
        # only use valids if the envs do not provide is_action_valid, otherwise use the envs' is_action_valid from projection function
        for i, info in enumerate(infos):
            if "is_action_valid" not in info:
                info["is_action_valid"] = valids[
                    i
                ]  # use valids if the envs do not provide is_action_valid
            else:
                info["is_action_valid"] = int(
                    info["is_action_valid"]
                )  # convert to int since the envs return bool
            info.setdefault("profile", {})
        anchor_obs = []
        anchor_start = time.perf_counter()
        for i in range(len(obs)):
            anchor_obs.append(self._build_anchor(obs[i], fallback_obs=self.prior_obs[i]))
        step_profile["env_manager/build_anchor_s"] = float(time.perf_counter() - anchor_start)
        step_profile["env_manager/total_s"] = float(time.perf_counter() - step_start)
        self.last_step_profile = step_profile
        self.prior_obs = obs
        rewards = to_numpy(rewards)
        dones = to_numpy(dones)
        return (
            {"text": text_obs, "image": None, "anchor": anchor_obs},
            rewards,
            dones,
            infos,
        )

    def render(self, target_smiles=None):
        self.envs.render(target_smiles=target_smiles)

    def build_text_obs(
        self,
        obs: List[str],
        infos: List[Dict[str, Any]],
        init: bool = False,
        history_length: int = 1,
    ) -> List[str]:
        return build_retrosynthesis_text_obs(
            obs, infos, self.buffers, init, history_length, self.use_think
        )

    def save_to_history_buffer(self, obs, actions, rewards):
        # store ob, action, reward, result to history buffer
        action_result_observable_keys = [
            "success",
            "action_type",
            "target_smiles",
            "model_name",
            "num_predictions",
            "error",
        ]
        for i in range(len(actions)):
            if obs[i]["last_action_result"] is not None:
                result = {
                    k: v
                    for k, v in obs[i]["last_action_result"].items()
                    if k in action_result_observable_keys
                }
                if "error" not in result:
                    # only show predictions when there is no error
                    predictions = obs[i]["last_action_result"].get("predictions", [])
                    pred_str = f"Top {'3' if len(predictions) > 3 else len(predictions)} predictions: \n"
                    for prediction in predictions[:3]:
                        pred_str += f"  {'.'.join(prediction['precursors'])} (prob: {prediction['confidence']:.3f})\n"
                    result["predictions"] = pred_str
            else:
                result = "No action result yet."
            self.buffers[i].append(
                {
                    "text_obs": obs[i]["textual_description"],
                    "action": actions[i],
                    "reward": rewards[i],
                    "result": result,
                    "expandable_molecules": obs[i]["expandable_molecules"],
                }
            )
        # print(self.buffers)


def make_envs(config):
    """
    Create enviroments
    """
    # check if config.env.rollout.n is an integer
    if not isinstance(config.env.rollout.n, int):
        raise ValueError("config.env.rollout.n should be an integer")
    group_n = config.env.rollout.n if config.env.rollout.n > 0 else 1
    if "gym_cards" in config.env.env_name.lower():
        from agent_system.environments.env_package.gym_cards import (
            build_gymcards_envs,
            gym_projection,
        )

        _envs = build_gymcards_envs(
            env_name=config.env.env_name,
            seed=config.env.seed,
            env_num=config.data.train_batch_size,
            group_n=group_n,
            is_train=True,
        )
        _val_envs = build_gymcards_envs(
            env_name=config.env.env_name,
            seed=config.env.seed + 1000,
            env_num=config.data.val_batch_size,
            group_n=1,
            is_train=False,
        )

        projection_f = partial(gym_projection, env_name=config.env.env_name)
        envs = GymCardEnvironmentManager(_envs, projection_f, config.env.env_name)
        val_envs = GymCardEnvironmentManager(
            _val_envs, projection_f, config.env.env_name
        )
        return envs, val_envs
    elif "alfworld" in config.env.env_name.lower():
        from agent_system.environments.env_package.alfworld import (
            build_alfworld_envs,
            alfworld_projection,
        )

        if config.env.env_name == "alfworld/AlfredThorEnv":
            alf_config_path = os.path.join(
                os.path.dirname(__file__), "env_package/alfworld/configs/config_tw.yaml"
            )
        elif config.env.env_name == "alfworld/AlfredTWEnv":
            alf_config_path = os.path.join(
                os.path.dirname(__file__), "env_package/alfworld/configs/config_tw.yaml"
            )
        else:
            raise ValueError(f"Unsupported environment: {config.env.env_name}")

        env_kwargs = {
            "eval_dataset": "eval_in_distribution",  # 'eval_in_distribution' or 'eval_out_of_distribution'
        }
        _envs = build_alfworld_envs(
            alf_config_path,
            config.env.seed,
            config.data.train_batch_size,
            group_n,
            is_train=True,
            env_kwargs=env_kwargs,
        )
        _val_envs = build_alfworld_envs(
            alf_config_path,
            config.env.seed + 1000,
            config.data.val_batch_size,
            1,
            is_train=False,
            env_kwargs=env_kwargs,
        )

        projection_f = partial(alfworld_projection)
        envs = AlfWorldEnvironmentManager(_envs, projection_f, config.env.env_name)
        val_envs = AlfWorldEnvironmentManager(
            _val_envs, projection_f, config.env.env_name
        )
        return envs, val_envs
    elif "sokoban" in config.env.env_name.lower():
        from agent_system.environments.env_package.sokoban import (
            build_sokoban_envs,
            sokoban_projection,
        )

        env_kwargs = {
            "dim_room": config.env.sokoban.dim_room,
            "num_boxes": config.env.sokoban.num_boxes,
            "max_steps": config.env.max_steps,
            "search_depth": config.env.sokoban.search_depth,
        }
        _envs = build_sokoban_envs(
            config.env.seed,
            config.data.train_batch_size,
            group_n,
            mode=config.env.sokoban.mode,
            is_train=True,
            env_kwargs=env_kwargs,
        )
        _val_envs = build_sokoban_envs(
            config.env.seed + 1000,
            config.data.val_batch_size,
            1,
            mode=config.env.sokoban.mode,
            is_train=False,
            env_kwargs=env_kwargs,
        )

        projection_f = partial(sokoban_projection)
        envs = SokobanEnvironmentManager(_envs, projection_f, config.env.env_name)
        val_envs = SokobanEnvironmentManager(
            _val_envs, projection_f, config.env.env_name
        )
        return envs, val_envs
    elif "webshop" in config.env.env_name.lower():
        from agent_system.environments.env_package.webshop import (
            build_webshop_envs,
            webshop_projection,
        )

        if config.env.webshop.use_small:
            file_path = os.path.join(
                os.path.dirname(__file__),
                "env_package/webshop/webshop/data/items_shuffle_1000.json",
            )
            attr_path = os.path.join(
                os.path.dirname(__file__),
                "env_package/webshop/webshop/data/items_ins_v2_1000.json",
            )
        else:
            file_path = os.path.join(
                os.path.dirname(__file__),
                "env_package/webshop/webshop/data/items_shuffle.json",
            )
            attr_path = os.path.join(
                os.path.dirname(__file__),
                "env_package/webshop/webshop/data/items_ins_v2.json",
            )
        env_kwargs = {
            "observation_mode": "text",
            "num_products": None,
            "human_goals": config.env.webshop.human_goals,
            "file_path": file_path,
            "attr_path": attr_path,
        }
        _envs = build_webshop_envs(
            seed=config.env.seed,
            env_num=config.data.train_batch_size,
            group_n=group_n,
            is_train=True,
            env_kwargs=env_kwargs,
        )
        _val_envs = build_webshop_envs(
            seed=config.env.seed + 1000,
            env_num=config.data.val_batch_size,
            group_n=1,
            is_train=False,
            env_kwargs=env_kwargs,
        )

        projection_f = partial(webshop_projection)
        envs = WebshopEnvironmentManager(_envs, projection_f, config.env.env_name)
        val_envs = WebshopEnvironmentManager(
            _val_envs, projection_f, config.env.env_name
        )
        import time

        time.sleep(
            (config.data.train_batch_size * group_n + config.data.val_batch_size) * 0.1
        )  # wait for the envs to be ready
        return envs, val_envs
    elif "appworld" in config.env.env_name.lower():
        from agent_system.environments.env_package.appworld import (
            build_appworld_envs,
            appworld_projection,
        )

        _envs = build_appworld_envs(
            dataset_name="train",
            seed=config.env.seed,
            env_num=config.data.train_batch_size,
            group_n=group_n,
            start_server_id=0,
        )
        _val_envs = build_appworld_envs(
            dataset_name="test_normal",
            seed=config.env.seed + 1000,
            env_num=config.data.val_batch_size,
            group_n=1,
            start_server_id=config.data.train_batch_size * group_n,
        )

        projection_f = partial(appworld_projection)
        envs = AppWorldEnvironmentManager(_envs, projection_f, config.env.env_name)
        val_envs = AppWorldEnvironmentManager(
            _val_envs, projection_f, config.env.env_name
        )
        return envs, val_envs
    elif "retrosynthesis" in config.env.env_name.lower():
        from agent_system.environments.env_package.retrosynthesis import (
            build_retrosynthesis_envs,
            retrosynthesis_projection,
        )

        env_kwargs = {}
        retro_config = config.env.retrosynthesis

        # Safely get attributes with defaults or skip if not present
        if hasattr(retro_config, "model_servers"):
            env_kwargs["model_servers"] = retro_config.model_servers
        if hasattr(retro_config, "active_models"):
            env_kwargs["active_models"] = retro_config.active_models
        if hasattr(retro_config, "request_timeout"):
            env_kwargs["request_timeout"] = retro_config.request_timeout
        if hasattr(retro_config, "max_retries"):
            env_kwargs["max_retries"] = retro_config.max_retries
        if hasattr(retro_config, "max_steps"):
            env_kwargs["max_steps"] = retro_config.max_steps
        if hasattr(retro_config, "max_tree_depth"):
            env_kwargs["max_tree_depth"] = retro_config.max_tree_depth
        if hasattr(retro_config, "max_unique_smiles"):
            env_kwargs["max_unique_smiles"] = retro_config.max_unique_smiles
        if hasattr(retro_config, "max_predictions"):
            env_kwargs["max_predictions"] = retro_config.max_predictions
        if hasattr(retro_config, "reward_type"):
            env_kwargs["reward_type"] = retro_config.reward_type
        if hasattr(retro_config, "reward_config"):
            env_kwargs["reward_config"] = retro_config.reward_config
        if hasattr(retro_config, "use_text_interface"):
            env_kwargs["use_text_interface"] = retro_config.use_text_interface
        if hasattr(retro_config, "max_text_length"):
            env_kwargs["max_text_length"] = retro_config.max_text_length
        if hasattr(retro_config, "default_num_predictions"):
            env_kwargs["default_num_predictions"] = retro_config.default_num_predictions
        if hasattr(retro_config, "purchasable_check_batch_size"):
            env_kwargs["purchasable_check_batch_size"] = (
                retro_config.purchasable_check_batch_size
            )
        if hasattr(retro_config, "render_width"):
            env_kwargs["render_width"] = retro_config.render_width
        if hasattr(retro_config, "render_height"):
            env_kwargs["render_height"] = retro_config.render_height
        if hasattr(retro_config, "render_dpi"):
            env_kwargs["render_dpi"] = retro_config.render_dpi
        if hasattr(retro_config, "gif_path"):
            env_kwargs["gif_path"] = retro_config.gif_path
        if hasattr(retro_config, "use_think"):
            env_kwargs["use_think"] = retro_config.use_think
        if hasattr(retro_config, "viz"):
            env_kwargs["viz"] = retro_config.viz
        if hasattr(retro_config, "use_otc_reward"):
            env_kwargs["use_otc_reward"] = retro_config.use_otc_reward
        if hasattr(retro_config, "sort_by_scscore"):
            env_kwargs["sort_by_scscore"] = retro_config.sort_by_scscore
        if hasattr(retro_config, "max_tree_depth"):
            env_kwargs["max_tree_depth"] = retro_config.max_tree_depth
        if hasattr(retro_config, "max_unique_smiles"):
            env_kwargs["max_unique_smiles"] = retro_config.max_unique_smiles
        if hasattr(retro_config, "max_predictions"):
            env_kwargs["max_predictions"] = retro_config.max_predictions
        _envs = build_retrosynthesis_envs(
            seed=config.env.seed,
            env_num=config.data.train_batch_size,
            group_n=group_n,
            is_train=True,
            env_kwargs=env_kwargs,
        ) if not config.get('trainer.val_only', False) else None
        _val_envs = build_retrosynthesis_envs(
            seed=config.env.seed + 1000,
            env_num=config.data.val_batch_size,
            group_n=getattr(retro_config, "val_group_n", 1),
            is_train=False,
            env_kwargs=env_kwargs,
        )

        projection_f = partial(retrosynthesis_projection)
        envs = RetrosynthesisEnvironmentManager(
            _envs, projection_f, config.env.env_name
        ) if not config.get('trainer.val_only', False) else None
        val_envs = RetrosynthesisEnvironmentManager(
            _val_envs, projection_f, config.env.env_name
        )
        return envs, val_envs
    else:
        print("Environment not supported")
        exit(1)


if __name__ == "__main__":
    env_name = "retrosynthesis"
    if env_name == "gym_cards":
        # Test GymCardEnvironmentManager
        env_num = 2
        group_n = 5
        from agent_system.environments.env_package.gym_cards import (
            build_gymcards_envs,
            gym_projection,
        )

        envs = build_gymcards_envs("gym_cards/EZPoints-v0", 0, env_num, group_n)
        projection_f = partial(gym_projection, env_name="gym_cards/EZPoints-v0")
        env_manager = GymCardEnvironmentManager(
            envs, projection_f, "gym_cards/EZPoints-v0"
        )
        obs, infos = env_manager.reset()
        for i in range(100):
            random_actions = [
                f'"action": {np.random.randint(0, 10)}' for i in range(len(infos))
            ]
            obs, rewards, dones, infos = env_manager.step(random_actions)
            env_manager.save_image(obs["image"], i)
        print("completed")
    elif env_name == "alfworld":
        # Test AlfWorldEnvironmentManager
        from agent_system.environments.env_package.alfworld import alfworld_projection
        from agent_system.environments.env_package.alfworld import build_alfworld_envs
        import time

        alf_config_path = os.path.join(
            os.path.dirname(__file__), "env_package/alfworld/configs/config_tw.yaml"
        )
        env_num = 8
        group_n = 5
        time1 = time.time()
        envs = build_alfworld_envs(
            alf_config_path, seed=1, env_num=env_num, group_n=group_n
        )
        # val_envs = build_alfworld_envs(alf_config_path, 1000, 4)
        env_manager = AlfWorldEnvironmentManager(
            envs, alfworld_projection, "alfworld/AlfredThorEnv"
        )
        time2 = time.time()
        print(f"env_num: {env_num}, group_n: {group_n}, init time: ", time2 - time1)
        # val_env_manager = AlfWorldEnvironmentManager(val_envs, alfworld_projection, 'alfworld/AlfredTWEnv')
        for k in range(10):
            time1 = time.time()
            obs, infos = env_manager.reset()
            for i in range(20):
                # get random actions from admissible 'valid' commands (not available for AlfredThorEnv)
                print("step: ", i)
                random_actions = [
                    np.random.choice(env_manager.envs.get_admissible_commands[i])
                    for i in range(len(env_manager.envs.get_admissible_commands))
                ]
                # step
                obs, rewards, dones, infos = env_manager.step(random_actions)
                if np.array(dones).any():
                    print("Episode completed")

                for k in range(len(infos)):
                    assert infos[k]["won"] == False
                if obs["image"] is not None:
                    env_manager.save_image(obs["image"], i)
                # print("obs['image'].shape: ", obs['image'].shape)
            time2 = time.time()
            print(
                f"env_num: {env_num}, group_n: {group_n}, Time elapsed: ", time2 - time1
            )
            print("completed")

    elif env_name == "sokoban":
        # Test SokobanEnvironmentManager
        from agent_system.environments.env_package.sokoban import sokoban_projection
        from agent_system.environments.env_package.sokoban import build_sokoban_envs

        env_num = 2
        group_n = 5
        env_kwargs = {
            "dim_room": (6, 6),
            "num_boxes": 1,
            "max_steps": 100,
            "search_depth": 30,
        }
        action_pools = {
            1: "<action>up</action>",
            2: "<action>down</action>",
            3: "<action>left</action>",
            4: "<action>right</action>",
        }
        # ['tiny_rgb_array', 'list', 'state', 'rgb_array']
        envs = build_sokoban_envs(
            0, env_num, group_n, mode="rgb_array", is_train=True, env_kwargs=env_kwargs
        )
        projection_f = partial(sokoban_projection)
        env_manager = SokobanEnvironmentManager(envs, projection_f, "sokoban")
        obs, infos = env_manager.reset()
        for i in range(100):
            random_actions = [
                action_pools[np.random.randint(1, 5)] for i in range(len(infos))
            ]
            obs, rewards, dones, infos = env_manager.step(random_actions)
            if obs["image"] is not None:
                env_manager.save_image(obs["image"][0], i)
            if np.array(dones).any():
                print("Episode completed")
    elif env_name == "webshop":
        # Test WebshopEnvironmentManager
        from agent_system.environments.env_package.webshop import webshop_projection
        from agent_system.environments.env_package.webshop import build_webshop_envs
        from agent_system.environments.env_package.webshop.webshop.web_agent_site.models import (
            RandomPolicy,
        )
        import time

        env_num = 2
        group_n = 5
        time1 = time.time()
        file_path = os.path.join(
            os.path.dirname(__file__),
            "env_package/webshop/webshop/data/items_shuffle_1000.json",
        )
        attr_path = os.path.join(
            os.path.dirname(__file__),
            "env_package/webshop/webshop/data/items_ins_v2_1000.json",
        )
        env_kwargs = {
            "observation_mode": "text",
            "num_products": None,
            "human_goals": False,
            "file_path": file_path,
            "attr_path": attr_path,
        }
        envs = build_webshop_envs(
            seed=1,
            env_num=env_num,
            group_n=group_n,
            env_kwargs=env_kwargs,
            is_train=True,
        )
        # val_envs = build_webshop_envs(1000, 4)
        env_manager = WebshopEnvironmentManager(envs, webshop_projection, "webshop")
        policy = RandomPolicy()
        time2 = time.time()
        print(f"env_num: {env_num}, group_n: {group_n}, init time: ", time2 - time1)
        # val_env_manager = AlfWorldEnvironmentManager(val_envs, alfworld_projection, 'alfworld/AlfredTWEnv')
        for k in range(10):
            time1 = time.time()
            obs, infos = env_manager.reset()
            for i in range(20):
                # get random actions from admissible 'valid' commands (not available for AlfredThorEnv)
                print("step: ", i)
                random_actions = [
                    "<action>"
                    + policy.forward(None, info["available_actions"])
                    + "</action>"
                    for info in infos
                ]
                # step
                obs, rewards, dones, infos = env_manager.step(random_actions)
                if np.array(dones).any():
                    print("Episode completed")

                if obs["image"] is not None:
                    env_manager.save_image(obs["image"], i)
                # print("obs['image'].shape: ", obs['image'].shape)
            time2 = time.time()
            print(
                f"env_num: {env_num}, group_n: {group_n}, Time elapsed: ", time2 - time1
            )
        print("completed")

    elif env_name == "appworld":
        # Test AppWorldEnvironmentManager
        from agent_system.environments.env_package.appworld import appworld_projection
        from agent_system.environments.env_package.appworld import build_appworld_envs
        import time

        env_num = 2
        group_n = 5
        time1 = time.time()
        envs = build_appworld_envs(
            dataset_name="test_normal",
            max_interactions=50,
            seed=1,
            env_num=env_num,
            group_n=group_n,
        )
        # val_envs = build_alfworld_envs(alf_config_path, 1000, 4)
        env_manager = AppWorldEnvironmentManager(envs, appworld_projection, "appworld")
        time2 = time.time()
        print(f"env_num: {env_num}, group_n: {group_n}, init time: ", time2 - time1)
        # val_env_manager = AlfWorldEnvironmentManager(val_envs, alfworld_projection, 'alfworld/AlfredTWEnv')
        for k in range(10):
            time1 = time.time()
            obs, infos = env_manager.reset()
            for i in range(20):
                # get random actions from admissible 'valid' commands (not available for AlfredThorEnv)
                print("step: ", i)
                random_actions = [
                    "print(apis.api_docs.show_api_doc(app_name='supervisor', api_name='show_account_passwords'))"
                    for i in range(len(obs["text"]))
                ]
                # print(apis.api_docs.show_api_descriptions(app_name='supervisor'))
                # step
                obs, rewards, dones, infos = env_manager.step(random_actions)
                if np.array(dones).any():
                    print("Episode completed")

                for k in range(len(infos)):
                    assert infos[k]["won"] == False
                if obs["image"] is not None:
                    env_manager.save_image(obs["image"], i)
                # print("obs['image'].shape: ", obs['image'].shape)
            time2 = time.time()
            print(
                f"env_num: {env_num}, group_n: {group_n}, Time elapsed: ", time2 - time1
            )
        print("completed")

    elif env_name == "retrosynthesis":
        # Test RetrosynthesisEnvironmentManager
        from agent_system.environments.env_package.retrosynthesis import (
            retrosynthesis_projection,
        )
        from agent_system.environments.env_package.retrosynthesis import (
            build_retrosynthesis_envs,
        )
        import time

        env_num = 1
        group_n = 1
        time1 = time.time()
        envs = build_retrosynthesis_envs(
            seed=1, env_num=env_num, group_n=group_n, is_train=True
        )
        env_manager = RetrosynthesisEnvironmentManager(
            envs, retrosynthesis_projection, "retrosynthesis"
        )
        obs, infos = env_manager.reset(
            target_smiles="C[C@H](c1ccccc1)N1C[C@]2(C(=O)OC(C)(C)C)C=CC[C@@H]2C1=S"
        )
        for i in range(3):
            print("-" * 100)
            print(f"step: {i}")
            valid_actions = env_manager.envs.get_available_actions()
            # print(valid_actions)
            random_actions = [
                "<action>" + np.random.choice(valid_actions[j]) + "</action>"
                for j in range(len(valid_actions))
            ]
            print(f"Random actions: {random_actions}")
            obs, rewards, dones, infos = env_manager.step(random_actions)
            print(f"Obs: {obs}")
            print(f"Rewards: {rewards}")
            print(f"Dones: {dones}")
            print(f"Infos: {infos}")
            if np.array(dones).any():
                print("Episode completed")
        print("completed")
        env_manager.render()
