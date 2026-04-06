"""
LLM Agent RL Demo for Retrosynthesis Gym Environment

This demo shows how to use the environment for LLM agent reinforcement learning
with text-based actions and states.
"""

import random
from typing import List, Tuple
from retrosynthesis.env import RetrosynthesisEnv, EnvironmentConfig


class SimpleLLMAgent:
    """
    A simple LLM agent simulator for demonstration.
    In practice, this would be replaced with actual LLM API calls.
    """
    
    def __init__(self):
        self.action_preferences = [
            "chemformer", "localretro", "graph2edits", "megan", "retroknn"
        ]
    
    def select_action(self, state_text: str, valid_actions: List[str]) -> str:
        """
        Select an action based on the current state.
        This is a simple heuristic - replace with LLM reasoning.
        """
        if not valid_actions:
            return "TERMINATE search"
        
        # Priority: expand molecules with preferred models, then check purchasable, then terminate
        expand_actions = [a for a in valid_actions if a.startswith("EXPAND")]
        check_actions = [a for a in valid_actions if a.startswith("CHECK_PURCHASABLE")]
        terminate_actions = [a for a in valid_actions if a.startswith("TERMINATE")]
        
        # If we have expandable molecules, prefer expansion
        if expand_actions:
            # Prefer certain models and simpler molecules (shorter SMILES)
            scored_actions = []
            for action in expand_actions:
                score = 0
                # Prefer certain models
                for i, model in enumerate(self.action_preferences):
                    if model in action:
                        score += (len(self.action_preferences) - i) * 10
                        break
                
                # Prefer shorter SMILES (simpler molecules first)
                try:
                    smiles = action.split()[1]
                    score += max(0, 20 - len(smiles))  # Bonus for shorter SMILES
                except:
                    pass
                
                scored_actions.append((score, action))
            
            # Sort by score and pick the best
            scored_actions.sort(reverse=True)
            return scored_actions[0][1]
        
        # If no expansion possible, check purchasability
        if check_actions:
            return check_actions[0]
        
        # Otherwise terminate
        if terminate_actions:
            return terminate_actions[0]
        
        return valid_actions[0]
    
    def reflect_on_result(self, state_text: str, action: str, reward: float, new_state_text: str, info: dict):
        """
        Reflect on the action result for learning.
        In practice, this would update the LLM's understanding.
        """
        success = info.get('action_result', {}).get('success', False)
        print(f"Action '{action}' -> Success: {success}, Reward: {reward:.3f}")


def run_llm_agent_episode(target_smiles: str, max_steps: int = 20) -> dict:
    """Run a single episode with the LLM agent"""
    
    # Configure environment for LLM agents
    config = EnvironmentConfig(
        use_text_interface=True,
        max_steps=max_steps,
        reward_type="shaped"
    )
    
    # Create environment and agent
    env = RetrosynthesisEnv(config=config)
    agent = SimpleLLMAgent()
    
    # Initialize episode
    state_text = env.reset(target_smiles=target_smiles)
    done = False
    step = 0
    total_reward = 0.0
    episode_history = []
    
    print(f"Starting episode for target: {target_smiles}")
    print("="*80)
    
    while not done and step < max_steps:
        print(f"\n--- STEP {step + 1} ---")
        
        # Get valid actions
        valid_actions = env.get_valid_actions_text()
        print(f"Valid actions: {len(valid_actions)}")
        
        # Agent selects action
        action = agent.select_action(state_text, valid_actions)
        print(f"Selected action: {action}")
        
        # Execute action
        new_state_text, reward, done, info = env.execute_text_action(action)
        total_reward += reward
        
        # Agent reflects on result
        agent.reflect_on_result(state_text, action, reward, new_state_text, info)
        
        # Store history
        episode_history.append({
            'step': step + 1,
            'state': state_text,
            'action': action,
            'reward': reward,
            'new_state': new_state_text,
            'done': done,
            'info': info
        })
        
        # Update state
        state_text = new_state_text
        step += 1
        
        # Print current state summary
        if env.current_observation:
            obs = env.current_observation
            print(f"Tree: {obs.total_molecules} molecules, {obs.total_reactions} reactions")
            print(f"Solved: {obs.is_solved}, Expandable: {len(obs.expandable_molecules or [])}")
            print(f"Total reward: {total_reward:.3f}")
    
    env.close()
    
    # Return episode summary
    return {
        'target_smiles': target_smiles,
        'solved': env.current_observation.is_solved if env.current_observation else False,
        'total_steps': step,
        'total_reward': total_reward,
        'final_tree_stats': env.current_observation.tree.get_tree_statistics() if env.current_observation else {},
        'history': episode_history
    }


def demonstrate_multi_discrete_action_space():
    """Demonstrate the multi-discrete action space structure"""
    
    print("\n" + "="*80)
    print("MULTI-DISCRETE ACTION SPACE DEMONSTRATION")
    print("="*80)
    
    config = EnvironmentConfig(use_text_interface=False)
    env = RetrosynthesisEnv(config=config)
    
    print(f"Action Space: {env.action_space}")
    print(f"Action Space Dimensions: {env.action_space.nvec}")
    print(f"  - Action Type: {env.action_space.nvec[0]} options (EXPAND_MOLECULE, CHECK_PURCHASABLE, TERMINATE)")
    print(f"  - SMILES Index: {env.action_space.nvec[1]} options (dynamic mapping to unique SMILES)")
    print(f"  - Model Index: {env.action_space.nvec[2]} options")
    print(f"  - Num Predictions: {env.action_space.nvec[3]} options")
    
    print("\nKey Features:")
    print("  - EXPAND actions use molecule SMILES instead of indices")
    print("  - Multiple nodes with same SMILES are expanded together") 
    print("  - Model calls are made once per unique SMILES")
    
    # Sample some actions and show their text representations
    print("\nSample Actions:")
    for i in range(5):
        action = env.action_space.sample()
        decoded = env.action_space_manager.decode_action(action)
        text = decoded.to_text()
        print(f"  {action} -> {text}")
    
    print("\nExample Text Actions:")
    examples = [
        "EXPAND CCO using chemformer (predictions=5)",
        "EXPAND c1ccccc1 using localretro (predictions=3)", 
        "CHECK_PURCHASABLE all_leaf_molecules",
        "TERMINATE search"
    ]
    for example in examples:
        print(f"  '{example}'")
    
    env.close()


def demonstrate_tree_state_observer():
    """Demonstrate the tree state observer functionality"""
    
    print("\n" + "="*80)
    print("TREE STATE OBSERVER DEMONSTRATION")
    print("="*80)
    
    config = EnvironmentConfig(use_text_interface=True)
    env = RetrosynthesisEnv(config=config)
    
    state_text = env.reset(target_smiles="CCO")
    print("Initial State Text:")
    print(state_text)
    print("\n" + "-"*40)
    
    # Access tree directly
    tree = env.current_observation.tree
    print("Tree Object Methods:")
    print(f"  - get_tree_statistics(): {tree.get_tree_statistics()}")
    print(f"  - get_expandable_molecules(): {len(tree.get_expandable_molecules())} molecules")
    print(f"  - get_leaf_molecules(): {len(tree.get_leaf_molecules())} molecules")
    print(f"  - get_unsolved_leaves(): {len(tree.get_unsolved_leaves())} molecules")
    
    # Show observation object
    obs = env.current_observation
    print(f"\nObservation Object:")
    print(f"  - target_smiles: {obs.target_smiles}")
    print(f"  - is_solved: {obs.is_solved}")
    print(f"  - total_molecules: {obs.total_molecules}")
    print(f"  - expandable_molecules: {len(obs.expandable_molecules or [])}")
    print(f"  - unsolved_leaf_molecules: {len(obs.unsolved_leaf_molecules or [])}")
    
    # Execute an expand action to see tree growth
    expandable_mols = obs.expandable_molecules or []
    if expandable_mols:
        # Get the SMILES of the first expandable molecule (it's a dictionary)
        target_smiles = expandable_mols[0]['smiles']
        action = f"EXPAND {target_smiles} using chemformer (predictions=3)"
        print(f"\nExecuting: {action}")
        
        state, reward, done, info = env.execute_text_action(action)
        
        # Check tree again
        new_tree = env.current_observation.tree
        new_stats = new_tree.get_tree_statistics()
        
        print(f"New Tree Statistics: {new_stats}")
        print(f"Tree grew by {new_stats['total_molecules'] - tree.get_tree_statistics()['total_molecules']} molecules")
        
        # Show action result details
        action_result = info.get('action_result', {})
        if action_result.get('success'):
            print(f"Expansion applied to {action_result.get('nodes_expanded', 0)} node(s)")
            print(f"Generated {action_result.get('total_new_reactions', 0)} new reactions")
            if action_result.get('nodes_expanded', 0) > 1:
                print(f"Multiple nodes with SMILES '{target_smiles}' were expanded simultaneously")
    
    env.close()


if __name__ == "__main__":
    # Test molecules with different complexities
    test_molecules = [
        "CCO",        # Ethanol (simple)
        "CC(=O)O",    # Acetic acid (simple)
        "c1ccccc1",   # Benzene (aromatic)
        "CC(C)O",     # Isopropanol (branched)
    ]
    
    print("LLM AGENT RL DEMONSTRATION")
    print("="*80)
    
    # Run episodes for different targets
    results = []
    for target in test_molecules:
        print(f"\n{'='*20} TARGET: {target} {'='*20}")
        result = run_llm_agent_episode(target, max_steps=10)
        results.append(result)
    
    # Summary
    print("\n" + "="*80)
    print("EPISODE SUMMARY")
    print("="*80)
    for result in results:
        status = "SOLVED" if result['solved'] else "UNSOLVED"
        print(f"{result['target_smiles']:12} | {status:8} | {result['total_steps']:2} steps | {result['total_reward']:6.3f} reward")
    
    # Demonstrate technical aspects
    demonstrate_multi_discrete_action_space()
    demonstrate_tree_state_observer()
    
    print("\nDemo completed!") 