import os
import numpy as np
import time
import logging
from datetime import datetime
import sys

sys.path.insert(0, "./")
from agent_system.environments.env_manager import *
from openai import OpenAI
import pickle


def build_env(env_name, env_num=1, env_kwargs=None):
    group_n = 1
    if env_name == "retrosynthesis":
        # Test AlfWorldEnvironmentManager
        from agent_system.environments.env_package.retrosynthesis import (
            retrosynthesis_projection,
        )
        from agent_system.environments.env_package.retrosynthesis import (
            build_retrosynthesis_envs,
        )

        # retrosynthesis_config_path = os.path.join(os.path.dirname(__file__), '../../agent_system/environments/env_package/retrosynthesis/configs/config_tw.yaml')
        envs = build_retrosynthesis_envs(
            seed=1, env_num=env_num, group_n=group_n, is_train=False, env_kwargs=env_kwargs
        )
        env_manager = RetrosynthesisEnvironmentManager(
            envs, retrosynthesis_projection, "retrosynthesis/RetrosynthesisEnv"
        )
    else:
        raise ValueError(f"Unsupported environment name: {env_name}")

    return env_manager


class Agent:
    def __init__(self, model_name="Qwen/Qwen3-8B"):
        self.model_name = model_name
        self.client = OpenAI(
            api_key="EMPTY",
            base_url="http://localhost:1028/v1",
        )

    def get_action_from_gpt(self, obs):
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": obs}],
                temperature=0.6,
                top_p=0.95,
                max_completion_tokens=38912,
                n=1,
                stop=None,
            )
            action = response.choices[0].message.content.strip()
            reasoning = response.choices[0].message.reasoning_content.strip()
            return action, reasoning
        except Exception as e:
            logging.error(f"Error in get_action_from_gpt: {e}")
            return "<action>TERMINATE search </action>", "Error in get_action_from_gpt"


if __name__ == "__main__":

    # -------- logging ----------
    os.makedirs("logs/qwen3-8B-baseline-sparser", exist_ok=True)
    log_fp = os.path.join(
        "logs/qwen3-8B-baseline-sparser",
        f"run_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(message)s",
        handlers=[
            logging.FileHandler(log_fp, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    # -------- Parameters ----------
    max_steps = 20
    env_num = 5  # top-k, number of environments to run in parallel, but still sequential for vLLM generation
    env_name = "retrosynthesis"
    routes = pickle.load(
        open(
            "./routes_possible_test_hard.pkl",
            "rb",
        )
    )
    molecules = [tmp[0].split(">>")[0] for tmp in routes]
    test_smiles = molecules
    test_times = len(test_smiles)  # how many molecules to test

    # -------- Environment and agent setup ----------
    env_manager = build_env(env_name, env_num, env_kwargs={
        'gif_path': './logs/qwen3-8B-baseline-sparser',
        'render_width': 10000,
        'render_height': 2000,
        'render_dpi': 500,
        'max_steps': max_steps,
    })
    agent = Agent()

    # Accumulated statistics
    overall_success_rates = []  # Overall success per round
    task_success_history = defaultdict(list)  # Subtask success per round
 
    # ======================= Main Loop =======================
    for test_idx in range(test_times):
        logging.info(
            f"\n========== Start test {test_idx}th SMILES: {test_smiles[test_idx]} =========="
        )
        start_time = time.time()

        obs, infos = env_manager.reset(target_smiles=np.array([test_smiles[test_idx] for _ in range(env_num)]))
        env_dones = [False] * env_num

        # Statistics for single round
        overall_success_this_round = np.zeros(env_num, dtype=bool)

        for step_idx in range(max_steps):
            logging.info(f"========== Step {step_idx} ==========")
            logging.info(f"Step {step_idx}")
            logging.info(
                f"Step {step_idx}; Dones ({np.array(env_dones).sum().item()}/{env_num}); SR {overall_success_this_round.mean().item()}"
            )

            # --- Assemble actions ---
            actions = []
            responses = []
            for i in range(env_num):
                if env_dones[i]:
                    actions.append("None")
                    responses.append("None")
                else:
                    action, reasoning = agent.get_action_from_gpt(obs["text"][i])
                    full_response=f"<think>{reasoning}</think>{action}"
                    actions.append(action)
                    responses.append(full_response)
            logging.info(f"Actions: {actions}")
            logging.info(f"Responses: {responses}")
            # --- Environment stepping ---
            obs, rewards, dones, infos = env_manager.step(responses)
            logging.info(f"Obs: {obs}")
            logging.info(f"Rewards: {rewards}")
            logging.info(f"Dones: {dones}")
            logging.info(f"Infos: {infos}")
            # --- Determine endings and successes ---
            for i in range(env_num):
                if env_dones[i]:
                    continue

                if dones[i]:
                    env_dones[i] = True
                    won = bool(infos[i].get("won", False))
                    overall_success_this_round[i] = won

            if all(env_dones):
                logging.info("All environments finished early!")
                break
        
        # save the gif of the current target molecule
        env_manager.render(target_smiles=test_smiles[test_idx])
        
        # -------- Single round results --------
        round_success_rate = overall_success_this_round.mean()
        overall_success_rates.append(round_success_rate)

        logging.info(f"Test {test_idx} overall success: {round_success_rate:.4f}")

        logging.info(f"Test {test_idx} time elapsed: {time.time() - start_time:.2f}s\n")

    # ======================= Final Summary =======================
    logging.info("=============== Final Summary ===============")
    logging.info(
        f"Total tests: {test_times} | Envs / test: {env_num} | Total envs: {env_num * test_times}"
    )
    logging.info(
        f"Overall success avg ± std: "
        f"{np.mean(overall_success_rates):.4f} ± {np.std(overall_success_rates):.4f}"
    )

