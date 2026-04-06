# verl-retro-agent

Reinforcement learning for multi-step retrosynthesis planning, built on top of [VERL](https://github.com/volcengine/verl). An LLM agent learns to select which molecules to expand and which single-step retrosynthesis model to call, guided by **GiGPO** (Group-incentivized Generalized Policy Optimization) with scaffold-aware advantage normalization.

---

## Overview

Given a target molecule, the agent iteratively builds a retrosynthesis search tree by choosing:
1. **Which molecule** in the current tree frontier to expand.
2. **Which retrosynthesis model** (e.g., EditRetro, LocalRetro, MEGAN, RetroKNN, ...) to query.
3. **How many predictions** to request from that model (1--10).
4. **When to terminate** the search.

The agent is trained via online RL (GiGPO) where trajectories are grouped by molecular scaffold similarity for more stable advantage estimation.

### Architecture

```
                       +------------------+
                       |   LLM Policy     |
                       | (Qwen2.5-1.5B)  |
                       +--------+---------+
                                |
              action: EXPAND mol using model (predictions=k)
                                |
                       +--------v---------+
                       |  Retrosynthesis  |
                       |   Environment    |
                       +--------+---------+
                                |
                   REST calls to model servers
                                |
            +-------+-------+-------+-------+-------+
            |       |       |       |       |       |
         EditRetro LocalRetro MEGAN RetroKNN ChemFormer ...
```

## Method: GiGPO with Scaffold Clustering

Standard GRPO normalizes advantages across rollouts sharing the same prompt. In multi-step retrosynthesis, different rollouts from the same target molecule can diverge into structurally different search states. GiGPO addresses this by introducing a **step-level advantage** that groups intermediate observations by chemical similarity before normalization:

1. **Episode-level advantage** -- standard mean-normalization across all trajectories for the same prompt (target molecule).
2. **Step-level advantage** -- at each decision step, observations are clustered by Bemis-Murcko scaffold similarity (Jaccard on scaffold sets, agglomerative clustering). Advantages are then mean-normalized *within each cluster*, so the agent compares like with like.
3. **Combined advantage** = episode advantage + `w` * step advantage.

Three clustering strategies are supported:
| Strategy | Description |
|----------|-------------|
| `scaffold` | Cluster on Bemis-Murcko scaffold fingerprints (default) |
| `graph` | Cluster on full retrosynthesis search-graph features (molecule status, reaction depth, model used) |
| `auto` | Use `graph` when JSON graph anchors are available, else fall back to `scaffold` |

Core implementation: [`gigpo/core_gigpo.py`](gigpo/core_gigpo.py)

## Repository Structure

```
verl-retro-agent/
|-- gigpo/
|   +-- core_gigpo.py              # GiGPO advantage computation + scaffold clustering
|-- agent_system/
|   +-- environments/
|   |   +-- env_manager.py         # Multi-process env orchestration, observation formatting
|   |   +-- env_package/
|   |       +-- retrosynthesis/
|   |           +-- retrosynthesis/
|   |           |   +-- env.py              # Core Gymnasium environment
|   |           |   +-- tree.py             # AND-OR search tree
|   |           |   +-- reward.py           # Sparse / SCScore reward functions
|   |           |   +-- action_space.py     # EXPAND / TERMINATE action parsing
|   |           |   +-- observation_space.py
|   |           +-- envs.py                 # Ray-parallel multi-env wrapper
|   +-- multi_turn_rollout/
|       +-- rollout_loop.py        # Multi-turn trajectory collection
|-- api_servers/
|   +-- start_model_servers.py     # Launch all retrosynthesis model REST APIs
|   +-- editretro_api.py           # EditRetro model server
|   +-- predict_standalone.py      # ChemFormer, LocalRetro, MEGAN, RetroKNN, RootAligned
|-- examples/
|   +-- retro_trainer/
|   |   +-- run_retro-online-gigpo.sh      # Main training script
|   |   +-- run_retro-online-gigpo-phase2.sh
|   |   +-- run_retro-eval.sh              # Evaluation script
|   +-- data_preprocess/
|       +-- retrosynthesis.py      # Convert syntheseus AND-OR graphs to VERL trajectories
|-- verl/                          # VERL framework (trainer, workers, rollout, protocol, ...)
+-- recipe/                        # Other RL recipes (DAPO, PRIME, SPIN, SPPO, R1)
```

## Setup

### Prerequisites

- Python 3.10+
- CUDA-capable GPUs (4x recommended for training)
- [syntheseus](https://github.com/microsoft/syntheseus) environment (`syntheseus-full`) for model servers

### Installation

```bash
pip install -e .
pip install -r requirements.txt
```

### Starting Model Servers

The retrosynthesis environment calls single-step models via REST APIs. Follow [`api_servers/README.md`](api_servers/README.md) for setup, then:

```bash
# In the syntheseus-full conda environment:
cd api_servers && python start_model_servers.py

# EditRetro runs separately (different dependencies):
python editretro_api.py
```

### Data Preparation

Convert syntheseus AND-OR search graphs into VERL-compatible training data:

```bash
python -m examples.data_preprocess.retrosynthesis
```

This produces parquet files with multi-turn conversation trajectories ready for RL training.

## Training

```bash
bash examples/retro_trainer/run_retro-online-gigpo.sh [vllm|hf]
```

Key configuration flags (set inside the script or via CLI overrides):

| Flag | Default | Description |
|------|---------|-------------|
| `algorithm.adv_estimator` | `gigpo` | Advantage estimator (`gigpo` or `grpo`) |
| `algorithm.gigpo.step_advantage_w` | `1.0` | Weight of step-level advantage |
| `algorithm.gigpo.grouping_strategy` | `scaffold` | Clustering strategy |
| `algorithm.gigpo.grouping_threshold` | `0.95` | Jaccard similarity threshold for merging clusters |
| `algorithm.gamma` | `0.95` | Discount factor for step-level returns |
| `env.retrosynthesis.reward_type` | `sparse` | `sparse` (+1 on solve) or `scscore` (complexity-based) |
| `env.retrosynthesis.active_models` | `[B,C,D]` | Which retrosynthesis models the agent can call |
| `env.max_steps` | `50` | Maximum steps per episode |
| `actor_rollout_ref.model.path` | `Qwen/Qwen2.5-1.5B-Instruct` | Base LLM |
| `env.rollout.n` | `16` | Group size (rollouts per prompt) |

Training logs to W&B under project `verl_agent_retro`.

## Evaluation

```bash
bash examples/retro_trainer/run_retro-eval.sh [vllm|hf]
```

Runs validation-only mode with `+trainer.val_only=True`. Evaluation uses top-k sampling and reports solve rates.

## Acknowledgements

This repository builds on:
- [VERL](https://github.com/volcengine/verl) -- Volcano Engine Reinforcement Learning for LLMs
- [verl-agent](https://github.com/RAGEN-AI/RAGEN) -- Multi-turn agent RL framework
- [syntheseus](https://github.com/microsoft/syntheseus) -- Microsoft's retrosynthesis framework
- [RDKit](https://www.rdkit.org/) -- Cheminformatics (scaffold extraction, SMILES handling)

## License

See [LICENSE](LICENSE) for details.
