import ray
import gymnasium as gym
import time
from agent_system.environments.env_package.retrosynthesis.retrosynthesis import (
    RetrosynthesisEnv,
    EnvironmentConfig,
)
import numpy as np
from collections import defaultdict
from typing import Optional, List
from ray.exceptions import GetTimeoutError
from agent_system.profiling_utils import summarize_numeric_dicts


@ray.remote(num_cpus=0.2, memory=1 * 1024 * 1024 * 1024)  # 1 cpu per task,limit memory usage to 1GB
class RetrosynthesisWorker:
    """
    Ray remote actor that replaces the worker function.
    Each actor holds its own independent instance of RetrosynthesisEnv.
    """

    def __init__(self, env_kwargs):
        """Initialize the Retrosynthesis environment in this worker"""
        self.viz = env_kwargs.pop(
            'viz', False
        )
        import os
        self.gif_path = env_kwargs.pop(
            "gif_path", os.environ.get("GIF_PATH", "./logs/gifs/")
        )
        config = EnvironmentConfig(**env_kwargs)
        self.config = config
        # self.config.max_retries = 3
        # self.config.purchasable_check_batch_size = 128
        # self.config.max_steps = 20
        # self.config.max_predictions = 5
        # self.config.max_text_length = 1000
        self.render_buffer = {}
        self.env = RetrosynthesisEnv(config)

    def step(self, action):
        """Execute a step in the environment"""
        total_start = time.perf_counter()
        env_step_start = time.perf_counter()
        obs, reward, done, info = self.env.step(action)
        profile = info.setdefault("profile", {})
        profile["worker/env_step_s"] = float(time.perf_counter() - env_step_start)
        if self.viz:
            render_start = time.perf_counter()
            if self.env.tree.target_smiles not in self.render_buffer:
                self.render_buffer[self.env.tree.target_smiles] = [self.env.render()]
            else:
                self.render_buffer[self.env.tree.target_smiles].append(self.env.render())
            profile["worker/render_s"] = float(time.perf_counter() - render_start)
        # print(
        #     f"Step {self.env.step_count} done, containing {len(self.render_buffer[self.env.tree.target_smiles])} renders"
        # )
        profile["worker/total_s"] = float(time.perf_counter() - total_start)
        return obs, reward, done, info

    def reset(self, target_smiles: Optional[str] = None):
        """Reset the environment with given seed"""
        obs, info = self.env.reset(target_smiles=target_smiles)
        if len(self.render_buffer) > 0:
            # Save the current render buffer to a GIF
            self.save_gif()  # save all the renders in the buffer to disk
            # Clear the render buffer to only keep the most current render
            self.render_buffer = {}
        self.render_buffer[self.env.tree.target_smiles] = [self.env.render()]
        return obs, info

    def render(self):
        """Render the environment"""
        rendered = self.env.render()
        return rendered

    def save_gif(self, target_smiles: Optional[List[str]] = None):
        """Save the GIF of the environment for each target molecule"""
        if not self.viz:
            return 
        import os

        if target_smiles is not None:
            if isinstance(target_smiles, str) and target_smiles in self.render_buffer:
                keys = [target_smiles]
            elif isinstance(target_smiles, list):
                keys = [tmp for tmp in target_smiles if tmp in self.render_buffer]
            else:
                keys = []
        else:
            keys = list(self.render_buffer.keys())

        if len(keys) == 0:
            # no render found for any target smiles, maybe in other workers
            return

        for target_smiles_key in keys:
            rendered_list = self.render_buffer[target_smiles_key]
            # Filter out None values from rendered_list
            rendered_list = [img for img in rendered_list if img is not None]

            if not rendered_list:
                # print(f"No valid renders found for {target_smiles_key}")
                continue
            else:
                # print(f"Found {len(rendered_list)} renders for {target_smiles_key}")
                pass
            # Convert images to PIL Images and save as GIF
            from PIL import Image

            pil_images = []
            for img in rendered_list:
                try:
                    if hasattr(img, "canvas"):
                        # This is a matplotlib figure (legacy support)
                        import matplotlib.pyplot as plt

                        img.canvas.draw()
                        buf = img.canvas.buffer_rgba()
                        pil_img = Image.frombuffer(
                            "RGBA",
                            img.canvas.get_width_height(),
                            buf,
                            "raw",
                            "RGBA",
                            0,
                            1,
                        )
                        pil_images.append(pil_img.convert("RGB"))
                        plt.close(img)  # Close the figure to free memory
                    elif hasattr(img, "convert"):
                        # This is already a PIL Image (current implementation)
                        pil_images.append(img.convert("RGB"))
                    elif hasattr(img, "save"):
                        # This is a PIL Image without convert method
                        pil_images.append(img)
                    elif hasattr(img, "shape"):
                        # This is a numpy array
                        pil_img = Image.fromarray(img)
                        pil_images.append(pil_img.convert("RGB"))
                    else:
                        print(f"Unknown image type: {type(img)}, skipping...")
                        continue
                except Exception as e:
                    print(f"Error processing image: {e}")
                    continue

            # Save as GIF using PIL
            if pil_images:
                # Create logs directory if it doesn't exist
                log_dir = self.gif_path
                os.makedirs(log_dir, exist_ok=True)

                # Find the maximum dimensions among all images
                max_width = max(img.width for img in pil_images)
                max_height = max(img.height for img in pil_images)
                # print(f"Max dimensions: {max_width}x{max_height}")

                # Resize all images to the maximum dimensions
                resized_images = []
                for img in pil_images:
                    if img.size != (max_width, max_height):
                        # Create a new image with max dimensions and white background
                        new_img = Image.new("RGB", (max_width, max_height), "white")
                        # Align horizontally to center, but align vertically to top
                        # This keeps the root node (at top) in consistent position
                        x_offset = (max_width - img.width) // 2  # Center horizontally
                        y_offset = 0  # Align to top (where root node is)
                        new_img.paste(img, (x_offset, y_offset))
                        resized_images.append(new_img)
                    else:
                        resized_images.append(img)

                # Sanitize filename (replace problematic characters)
                safe_filename = (
                    target_smiles_key.replace("/", "_")
                    .replace("\\", "_")
                    .replace(":", "_")
                )
                gif_path = os.path.join(
                    log_dir,
                    f"{safe_filename}-ray-{ray.get_runtime_context().get_actor_id()}-retro-tree.gif",
                )

                try:
                    resized_images[0].save(
                        gif_path,
                        format="GIF",
                        save_all=True,
                        append_images=(
                            resized_images[1:] if len(resized_images) > 1 else []
                        ),
                        duration=1000,  # 1000ms per frame
                        loop=0,  # Loop forever
                    )
                    print(f"Saved GIF to: {gif_path}")
                    del self.render_buffer[target_smiles_key]
                except Exception as e:
                    print(f"Error saving GIF for {target_smiles_key}: {e}")
            else:
                print(f"No valid images to save for {target_smiles_key}")

    def get_valid_actions_text(self):
        """Get valid actions as text list for LLM agents"""
        return self.env.get_valid_actions_text()

    def get_expansion_info(self, molecule_smiles: str):
        """Get expansion information for coordination between workers"""
        return self.env.get_expansion_info(molecule_smiles)

    def get_database_statistics(self):
        """Get database statistics for monitoring"""
        return {}

    def save_planning_tree(self, path=None):
        """Save the planning tree to a file"""
        if self.env.tree is None:
            return False
        import pickle
        from syntheseus.interface.molecule import Molecule, Bag
        from syntheseus.interface.reaction import SingleProductReaction
        from syntheseus.search.graph.message_passing import (
            depth_update,
            has_solution_update,
            run_message_passing,
        )
        from syntheseus.search.graph.and_or import AndOrGraph, AndNode, OrNode
        from rdkit import Chem
        tree = self.env.tree
        syntheseus_graph = AndOrGraph(
            root_node=OrNode(Molecule(tree.root.smiles, metadata={"is_purchasable": tree.root.is_purchasable})), one_node_per_molecule=True
        )
        root_smiles = Chem.MolToSmiles(Chem.MolFromSmiles(tree.root.smiles))
        to_visit = [tree.root]
        while to_visit:
            cur_node = to_visit.pop()
            canon_mol = Chem.MolToSmiles(Chem.MolFromSmiles(cur_node.smiles))
            reaction_list = []
            for reaction in cur_node.child_reactions:
                if not all(
                    bool(Chem.MolFromSmiles(reactant.smiles))
                    and Chem.MolToSmiles(Chem.MolFromSmiles(reactant.smiles)) != canon_mol
                    and Chem.MolToSmiles(Chem.MolFromSmiles(reactant.smiles)) != root_smiles
                    for reactant in reaction.precursor_molecules
                ):
                    # print(f'Invalid reactants among {reactants} found for {cur_mol} with model {cur_model}')
                    continue
                else:
                    reactants = Bag([Molecule(mol.smiles, metadata={"is_purchasable": mol.is_purchasable}) for mol in reaction.precursor_molecules])
                syntheseus_reaction = SingleProductReaction(
                    reactants=reactants,
                    product=Molecule(reaction.parent_molecule.smiles),
                    metadata={
                        "model_name": reaction.model_name,
                        "confidence": reaction.confidence,
                    },
                )
                reaction_list.append(syntheseus_reaction)
                to_visit.extend(reaction.precursor_molecules)
            matching_nodes = [
                node
                for node in syntheseus_graph.nodes()
                if isinstance(node, OrNode)
                and node.mol.smiles == canon_mol
                and not node.is_expanded
            ]
            for node in matching_nodes:
                syntheseus_graph.expand_with_reactions(reaction_list, node, ensure_tree=False)
        all_new_nodes = list(syntheseus_graph._graph.nodes())
        run_message_passing(  # depth
            syntheseus_graph,
            all_new_nodes,
            update_fns=[depth_update],
            update_predecessors=False,
        )
        run_message_passing(  # has_solution
            syntheseus_graph,
            sorted(
                all_new_nodes, key=lambda node: node.depth, reverse=True
            ),  # for efficiency
            update_fns=[has_solution_update],
            update_successors=False,
        )
        safe_filename = (
            tree.target_smiles.replace("/", "_")
            .replace("\\", "_")
            .replace(":", "_")
        )
        import os
        if not path:
            path = self.gif_path
        path = f"{path}/{ray.get_runtime_context().get_actor_id()}"
        os.makedirs(path, exist_ok=True)
        pickle.dump(syntheseus_graph, open(f"{path}/{safe_filename}-syntheseus-tree.pkl", "wb"))
        return True

class RetrosynthesisMultiProcessEnv(gym.Env):
    """
    Ray-based wrapper for the Retrosynthesis environment.
    Each Ray actor creates an independent RetrosynthesisEnv instance.
    The main process communicates with Ray actors to collect step/reset results.
    """

    def __init__(
        self,
        seed=0,
        env_num=1,
        group_n=1,
        is_train=True,
        env_kwargs=None,
    ):
        """
        - env_num: Number of different environments
        - group_n: Number of same environments in each group (for GRPO and GiGPO)
        - env_kwargs: Dictionary of parameters for initializing RetrosynthesisEnv
        - seed: Random seed for reproducibility
        """
        super().__init__()

        # Initialize Ray if not already initialized
        if not ray.is_initialized():
            ray.init()
        self.optimal_mc_cnts = defaultdict(lambda: np.inf)
        self.is_train = is_train
        self.group_n = group_n
        self.env_num = env_num
        self.num_processes = env_num * group_n
        np.random.seed(seed)

        if env_kwargs is None:
            env_kwargs = {}
        self.use_think = env_kwargs.get("use_think", True)
        self.use_otc_reward = env_kwargs.pop("use_otc_reward", False)
        assert 'use_otc_reward' not in env_kwargs, "use_otc_reward should not be in the env_kwargs"
        self.last_step_profile = {}
        # Create Ray remote actors instead of processes
        self.workers = []
        for i in range(self.num_processes):
            worker = RetrosynthesisWorker.remote(env_kwargs)
            self.workers.append(worker)

    def step(self, actions):
        """
        Perform step in parallel.
        :param actions: list[int], length must match self.num_processes
        :return:
            obs_list, reward_list, done_list, info_list
            Each is a list of length self.num_processes
        """
        total_start = time.perf_counter()
        # Send step commands to all workers, do not send to the abundant workers
        futures = []
        submit_start = time.perf_counter()
        for i, (worker, action) in enumerate(zip(self.workers, actions)):
            if i >= len(actions):
                # do not step the abundant workers
                continue
            # print(f"Action: {action} for worker: {worker}")
            future = worker.step.remote(action)
            futures.append(future)
        submit_elapsed = time.perf_counter() - submit_start

        # Collect results
        results = []
        # Specify the timeout in seconds
        timeout_seconds = 30.0  # set to half minute

        wait_start = time.perf_counter()
        ready_futures, remaining_futures = ray.wait(
            futures,
            num_returns=len(futures), # once all futures are ready, return
            timeout=timeout_seconds,  # Total timeout for all tasks
        )
        wait_elapsed = time.perf_counter() - wait_start
        cancel_start = time.perf_counter()
        if remaining_futures:
            for future in remaining_futures:
                # force_mode=True will interrupt the running thread
                ray.cancel(future)#, force_mode=True)
        cancel_elapsed = time.perf_counter() - cancel_start
        # Gets all results in one batch call.
        get_ready_start = time.perf_counter()
        ready_results = ray.get(ready_futures)
        get_ready_elapsed = time.perf_counter() - get_ready_start
        results_map = {future: result for future, result in zip(ready_futures, ready_results)}

        # 3. Reconstruct the results in the original order
        reconstruct_start = time.perf_counter()
        ordered_results = []
        for future in futures:
            # Use the map to find the result for the original future.
            # If a future timed out, it won't be in the map.
            result = results_map.get(future)
            ordered_results.append(result) # result will be None if the future timed out
        # Replace None results (timeouts) with default error responses
        for i, result in enumerate(ordered_results):
            if result is None:
                action = actions[i] if i < len(actions) else "unknown"
                ordered_results[i] = (
                    {
                        "textual_description": f"Timeout: Did not get result for a worker within {timeout_seconds} seconds. Action: {action}",
                        "available_models": ["the same as the last step"],
                        "last_action_result": {
                            "success": False,
                            "error": f"Timeout: Did not get result for a worker within {timeout_seconds} seconds. Action: {action}",
                        },
                        "expandable_molecules": None,
                    },
                    0,
                    False,
                    {"won": False},
                )
        reconstruct_elapsed = time.perf_counter() - reconstruct_start
        results = ordered_results

        obs_list, reward_list, done_list, info_list = [], [], [], []
        for obs, reward, done, info in results:
            obs_list.append(obs)
            done_list.append(done)
            info_list.append(info)
            # print(reward, info['won'])
            if self.use_otc_reward and info['won']:
                # update the optimal tool call count for the target smiles
                target_smiles = obs['target_smiles']
                cur_step_cnt = obs['step_count']
                self.optimal_mc_cnts[target_smiles] = min(self.optimal_mc_cnts[target_smiles], cur_step_cnt)
                import math
                # Cosine function: 1 when cur_step_cnt equals optimal, 0 when cur_step_cnt is much larger
                optimal_steps = self.optimal_mc_cnts[target_smiles]
                cosine_reward = math.cos(math.pi * (cur_step_cnt - optimal_steps) / (4 * optimal_steps)) if cur_step_cnt <= 3 * optimal_steps else 0
                reward_list.append(reward * max(0, cosine_reward))
            else:
                reward_list.append(reward)

        worker_profiles = [info.get("profile", {}) for info in info_list if isinstance(info, dict)]
        worker_summary = summarize_numeric_dicts(worker_profiles)
        worker_totals = [float(profile.get("worker/total_s", 0.0)) for profile in worker_profiles if "worker/total_s" in profile]
        batch_total_elapsed = time.perf_counter() - total_start
        self.last_step_profile = {
            "env_batch/submit_s": float(submit_elapsed),
            "env_batch/wait_all_s": float(wait_elapsed),
            "env_batch/cancel_s": float(cancel_elapsed),
            "env_batch/get_ready_s": float(get_ready_elapsed),
            "env_batch/reconstruct_s": float(reconstruct_elapsed),
            "env_batch/total_s": float(batch_total_elapsed),
            "env_batch/timeout_count": float(len(remaining_futures)),
            "env_batch/result_count": float(len(results)),
            "env_batch/worker_profile_count": float(worker_summary["count"]),
        }
        if worker_totals:
            worker_total_sum = float(sum(worker_totals))
            worker_total_max = float(max(worker_totals))
            worker_total_mean = float(worker_total_sum / len(worker_totals))
            self.last_step_profile.update(
                {
                    "env_batch/worker_total_sum_s": worker_total_sum,
                    "env_batch/worker_total_max_s": worker_total_max,
                    "env_batch/worker_total_mean_s": worker_total_mean,
                    "env_batch/sync_idle_sum_s": float(worker_total_max * len(worker_totals) - worker_total_sum),
                    "env_batch/sync_idle_mean_s": float(worker_total_max - worker_total_mean),
                    "env_batch/driver_overhead_s": float(max(0.0, batch_total_elapsed - worker_total_max)),
                }
            )
        for key, value in worker_summary["mean"].items():
            self.last_step_profile[f"env_worker_mean/{key}"] = float(value)
        for key, value in worker_summary["max"].items():
            self.last_step_profile[f"env_worker_max/{key}"] = float(value)
        
        # IDEA: maintain a dict of least tool calls for each target smiles
        # if the current tool call is less than the least tool call, update the least tool call
        # give the reward as a cosine function with 1 being the least tool call and 0 being the current tool call

        return obs_list, reward_list, done_list, info_list

    def reset(self, target_smiles: Optional[np.ndarray] = None):
        """
        Perform reset in parallel.
        input target_smiles is a numpy array of shape (env_num,), each element is a target smiles
        :return: obs_list and info_list, the initial observations for each environment
        """
        # Send reset commands to all workers
        if not self.is_train and self.group_n == 10:
            # only save the planning tree for evaluation
            save_futures = []
            for worker in self.workers:
                save_future = worker.save_planning_tree.remote()
                save_futures.append(save_future)
            ray.get(save_futures)
        futures = []
        target_smiles = target_smiles.tolist()
        for i, (worker, target_smiles_i) in enumerate(zip(self.workers, target_smiles)):

            if i >= len(target_smiles):
                # do not reset the abundant workers
                continue
            future = worker.reset.remote(
                target_smiles=target_smiles_i,
            )
            futures.append(future)


        # Collect results
        results = ray.get(futures)
        obs_list = []
        info_list = []
        for obs, info in results:
            obs_list.append(obs)
            info_list.append(info)
        return obs_list, info_list

    def render(self, target_smiles=None):
        """
        Request rendering from Ray actor environments.
        Can specify target_smiles to get render result for a specific target molecule,
        otherwise returns a list from all environments.
        """
        futures = []
        for worker in self.workers:
            future = worker.render.remote()
            gif_future = worker.save_gif.remote(target_smiles)
            futures.append(future)
            futures.append(gif_future)
        results = ray.get(futures)
        return results

    def get_available_actions(self):
        """
        Get available actions for all environments
        :return:
            available_actions_list, each is a list of strings
        """
        futures = []
        for worker in self.workers:
            future = worker.get_valid_actions_text.remote()
            futures.append(future)
        return ray.get(futures)

    def get_database_statistics(self):
        """Get database statistics from any worker"""
        if self.workers:
            future = self.workers[0].get_database_statistics.remote()
            return ray.get(future)
        return {}

    def get_expansion_coordination_info(self, target_smiles: Optional[str] = None):
        """Get coordination information for intelligent action selection"""
        return {}

    # def close(self):
    #     """
    #     Close all Ray actors
    #     """
    #     # Kill all Ray actors
    #     for worker in self.workers:
    #         print(f"Killing worker: {worker}")
    #         ray.kill(worker)

    # def __del__(self):
    #     self.close()


def build_retrosynthesis_envs(
    seed=0, env_num=1, group_n=1, is_train=True, env_kwargs=None
):
    return RetrosynthesisMultiProcessEnv(
        seed, env_num, group_n, is_train, env_kwargs=env_kwargs
    )
    }
        except Exception as e:
            print(f"Error getting coordination info: {e}")
            return {}

    # def close(self):
    #     """
    #     Close all Ray actors
    #     """
    #     # Kill all Ray actors
    #     for worker in self.workers:
    #         print(f"Killing worker: {worker}")
    #         ray.kill(worker)

    # def __del__(self):
    #     self.close()


def build_retrosynthesis_envs(
    seed=0, env_num=1, group_n=1, is_train=True, env_kwargs=None
):
    return RetrosynthesisMultiProcessEnv(
        seed, env_num, group_n, is_train, env_kwargs=env_kwargs
    )
