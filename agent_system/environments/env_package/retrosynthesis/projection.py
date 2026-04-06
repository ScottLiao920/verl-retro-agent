# used to project the text actions to the actions in the environment

import torch
import random
from typing import List
import re


def retrosynthesis_projection(actions: List[str]):
    """
    A function to process the actions.
    actions: the list of actions to be processed, it is a list of strings.
    Currently implemented actions:
        - EXPAND <molecule> USING <model_name> (predictions=<k>)
        - CHECK_PURCHASABLE all_leaf_molecules [DEPRECATED]
        - TERMINATE search

    Expected format of actions in string should be one of the following:
        <think>some reasoning...</think><action>EXPAND <molecule> USING <model_name> (predictions=<k>)</action>
        <think>some reasoning...</think><action>CHECK_PURCHASABLE all_leaf_molecules</action> [DEPRECATED]
        <think>some reasoning...</think><action>TERMINATE search</action>
    returns
        - actions: the list of actions to be processed, it is a list of strings.
        - valids: the list of valid actions, it is a list of booleans.
    """

    valids = [0] * len(actions)

    for i in range(len(actions)):
        original_str = actions[i]  # keep the original string
        # actions[i] = actions[
        #     i
        # ].lower()  # do not lower the original string to avoid messing up SMILES
        # Attempt to extract the substring within <think>...</think>
        think_start_tag = "<think>"
        think_end_tag = "</think>"
        think_start_idx = actions[i].find(think_start_tag)
        think_end_idx = actions[i].find(think_end_tag)
        try:
            if think_start_idx == -1 and think_end_idx == -1:
                # qwen 2.5 series won't output <think>...</think> hence we don't need to do anything
                pass
            elif think_start_idx == -1 or think_end_idx == -1:
                # only one of the two tags is present, mark as invalid
                # If we can't find a valid <think>...</think> block, mark as invalid
                extracted_think = actions[i]  # if invalid think, keep the original action as is
                valids[i] = 0
                actions[i] = f"Unnecessary lengthy thinking process: {actions[i][:100]}..." # only keep the first 100 characters of the thinking process
                continue

            # Extract just the content between the think tags
            extracted_think = actions[i][
                think_start_idx + len(think_start_tag) : think_end_idx
            ].strip()

            # Now attempt to extract the substring within <action>...</action> from the remaining string
            remaining_str = actions[i][think_end_idx + len(think_end_tag):] if think_end_idx != -1 else actions[i]
            start_tag = "<action>"
            end_tag = "</action>"
            start_idx = remaining_str.find(start_tag)
            end_idx = remaining_str.find(end_tag)

            if start_idx == -1 or end_idx == -1:
                # If we can't find a valid <action>...</action> block, mark as invalid
                extracted_action = actions[i]  # if invalid action, keep the original action as is
                valids[i] = 0
                actions[i] = extracted_action
                continue

            # Extract just the content between the action tags
            extracted_action = remaining_str[
                start_idx + len(start_tag) : end_idx
            ].strip()  # do not lower the extracted action to avoid messing up SMILES
            actions[i] = extracted_action
            valids[i] = 1

        except:
            extracted_action = actions[i]  # if invalid action, keep the original action as is
            valids[i] = 0
            actions[i] = extracted_action

        # encourage the agent to think before taking actions
        # check if <think>...</think> is present in the original string, if not, mark as invalid
        think_start_idx = original_str.find("<think>")
        think_end_idx = original_str.find("</think>")
        if think_start_idx == -1 and think_end_idx == -1:
            # qwen 2.5 series won't output <think>...</think>
            pass
        elif think_start_idx == -1 or think_end_idx == -1:
            # only one of the two tags is present, mark as invalid
            valids[i] = 0

    return actions, valids
