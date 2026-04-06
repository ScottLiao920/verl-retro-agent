# Retrosynthesis Gymnasium Environment

A Gymnasium environment for multi-step retrosynthesis planning. The agent builds an AND-OR search tree by iteratively selecting molecules to expand and single-step retrosynthesis (SSR) models to query, until a complete synthesis route from purchasable building blocks is found.

## Action Space

The agent produces **text actions** in one of two forms:

```
EXPAND <SMILES> using <model> (predictions=<k>)
TERMINATE search
```

| Component | Description | Constraints |
|-----------|-------------|-------------|
| `SMILES` | Molecule in the tree frontier to expand | Must be a valid, expandable SMILES in the current tree |
| `model` | SSR model proxy name | One of `A`--`G` (or real names like `editretro`) |
| `predictions` | Number of candidate reactions to request | 1--10 (capped internally) |

Invalid actions (bad SMILES, unknown model, malformed syntax) are caught by the parser and penalised.

Implementation: [`action_space.py`](action_space.py)

## Observation Space

Each step the agent receives a structured observation containing:

| Field | Type | Description |
|-------|------|-------------|
| `expandable_molecules` | list of SMILES | Molecules in the tree frontier that can still be expanded |
| `tree_statistics` | dict | Depth, molecule count, reaction count, solved status |
| `last_action_result` | dict | Whether the previous action succeeded, predictions returned, etc. |
| `available_models` | list | SSR models the agent may call |
| `target_smiles` | str | The root target molecule |

Observations are formatted into natural-language prompts by the environment manager (`env_manager.py`) before being fed to the LLM policy.

Implementation: [`observation_space.py`](observation_space.py)

## Search Tree

The core data structure is an AND-OR retrosynthesis tree:

```
           Target molecule  (OR node -- needs at least one solved child reaction)
              /        \
     Reaction A       Reaction B   (AND nodes -- all precursors must be solved)
      /     \            |
  Precursor1 Precursor2  Precursor3
  (solved)   (expand?)   (purchasable)
```

- **MoleculeNode** (OR): solved if purchasable or if any child reaction is solved.
- **ReactionNode** (AND): solved if all precursor molecules are solved.
- The tree tracks node status (`PENDING`, `EXPANDING`, `EXPANDED`, `SOLVED`), performs cycle detection, and supports route extraction once solved.

Implementation: [`tree.py`](tree.py)

## Reward Functions

| Reward | Signal | Use Case |
|--------|--------|----------|
| **SparseReward** | +1 on successful `TERMINATE` when tree is solved; 0 otherwise | Default for RL training -- clean signal, sample-inefficient |
| **SCScoreReward** | Reduction in minimum [SCScore](https://pubs.acs.org/doi/10.1021/acs.jcim.7b00622) across expandable molecules after each step | Denser shaping signal based on synthetic complexity |

Both support an optional per-step penalty to encourage shorter solutions.

Implementation: [`reward.py`](reward.py)

## Environment Configuration

```python
from retrosynthesis.env import RetrosynthesisEnv, EnvironmentConfig

env = RetrosynthesisEnv(EnvironmentConfig(
    max_steps=50,                   # episode length limit
    max_tree_depth=20,              # maximum AND-OR tree depth
    reward_type="sparse",           # "sparse" or "scscore"
    default_num_predictions=5,      # predictions per SSR call if agent doesn't specify
    active_models=["B", "C", "D"], # subset of SSR models the agent may use
))

obs, info = env.reset(target_smiles="CC(=O)Oc1ccccc1C(=O)O")

for _ in range(50):
    action_text = policy(obs)  # LLM generates action string
    obs, reward, done, truncated, info = env.step(action_text)
    if done:
        break
```

Key `EnvironmentConfig` fields:

| Field | Default | Description |
|-------|---------|-------------|
| `max_steps` | 200 | Maximum steps per episode |
| `max_tree_depth` | 20 | Maximum depth of the AND-OR tree |
| `max_unique_smiles` | 1000 | Cap on distinct molecules in the tree |
| `reward_type` | `"sparse"` | `"sparse"` or `"scscore"` |
| `default_num_predictions` | 5 | Default k when agent omits `predictions=` |
| `active_models` | all (A--G) | Which SSR model proxies the agent can call |
| `sort_by_scscore` | False | Sort expandable molecules by synthetic complexity |
| `use_text_interface` | False | Return raw text observations (vs structured dicts) |

## File Reference

| File | Purpose |
|------|---------|
| `env.py` | Main `RetrosynthesisEnv(gym.Env)` class and all config dataclasses |
| `tree.py` | AND-OR search tree (`RetrosynthesisTree`, `MoleculeNode`, `ReactionNode`) |
| `action_space.py` | Action parsing and validation (`EXPAND` / `TERMINATE`) |
| `observation_space.py` | Observation construction from tree state |
| `reward.py` | `SparseReward` and `SCScoreReward` implementations |
| `scscorer.py` | SCScore model wrapper for synthetic complexity estimation |
| `value_function.py` | Optional value function utilities |
| `SPA_PRM.py` | Step-level process reward model |
| `success_failure_db.py` | Redis-backed action success/failure tracking (optional) |

## Episode Lifecycle

```
reset(target_smiles)
  |
  v
Observation 0  -->  Agent produces action  -->  env.step(action)
  |                                                    |
  v                                                    v
  +--- action parsed by ActionSpace ---------+
  |                                          |
  |  EXPAND: call SSR model server,          |  TERMINATE: end episode
  |          add predictions to tree,        |
  |          check purchasability,           |
  |          update tree solve status        |
  |                                          |
  v                                          v
Observation 1  -->  ...  -->  done=True (solved / max_steps / terminate)
```
