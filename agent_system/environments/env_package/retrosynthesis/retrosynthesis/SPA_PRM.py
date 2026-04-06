import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import PreTrainedModel, Trainer
import transformers
from typing import Dict
from tqdm import tqdm

class prm_model(PreTrainedModel):
    def __init__(self, base_model, vocab_size=32000):
        # Use base_model's configuration
        super().__init__(base_model.config)
        # Use base_model as a submodule
        self.backbone = base_model
        # Don't specify device/dtype here - let DeepSpeed handle it
        self.LN = nn.Linear(vocab_size, 1)
        
        # Ensure correct configuration
        self.config.vocab_size = vocab_size

    def forward(self, input_ids, attention_mask, action_mask=None, **kwargs):
        """
        Forward pass for Process Reward Model (PRM)
        
        Args:
            input_ids: tokenized state-action pairs [batch_size, seq_len]
            attention_mask: attention mask [batch_size, seq_len]
            action_mask: mask indicating action tokens to score [batch_size, seq_len]
            **kwargs: Additional arguments (ignored) - allows Trainer to pass extra keys
            
        Returns:
            step_rewards: scalar rewards for each step [batch_size]
        """
        try:
            # Ensure LN layer is on the same device as inputs
            if self.LN.weight.device != input_ids.device:
                self.LN = self.LN.to(input_ids.device)
            
            # Get hidden states from backbone
            outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask).logits
            batch_size, seq_len, vocab_size = outputs.shape
            
            # More efficient batch processing
            if action_mask is not None:
                # Find the last action token for each sequence in the batch
                # Create a mask for the last action token in each sequence
                action_mask_bool = action_mask.bool()
                
                # Get the position of the last action token for each sequence
                batch_indices = torch.arange(batch_size, device=outputs.device, dtype=torch.long)
                
                # Find last action position for each sequence
                last_action_positions = []
                for i in range(batch_size):
                    action_positions = torch.where(action_mask_bool[i])[0]
                    if len(action_positions) > 0:
                        last_action_positions.append(action_positions[-1])
                    else:
                        # If no action tokens, use the last token
                        last_action_positions.append(seq_len - 1)
                
                last_action_positions = torch.tensor(last_action_positions, device=outputs.device, dtype=torch.long)
                
                # Extract the logits at the last action positions
                step_logits = outputs[batch_indices, last_action_positions, :]  # [batch_size, vocab_size]
            else:
                # If no action mask, use the last token for all sequences
                step_logits = outputs[:, -1, :]  # [batch_size, vocab_size]
            
            # CRITICAL FIX: Ensure LN layer has the same dtype as the model outputs
            if self.LN.weight.dtype != step_logits.dtype:
                # More explicit conversion
                self.LN.weight.data = self.LN.weight.data.to(step_logits.dtype)
                if self.LN.bias is not None:
                    self.LN.bias.data = self.LN.bias.data.to(step_logits.dtype)
            
            # Apply the linear layer to get step rewards
            try:
                step_rewards = self.LN(step_logits).squeeze(-1)  # [batch_size]
            except Exception as linear_error:
                print(f"Error in linear layer application: {linear_error}")
                # Force explicit dtype conversion as fallback
                step_logits_converted = step_logits.to(self.LN.weight.dtype)
                step_rewards = self.LN(step_logits_converted).squeeze(-1)
            
            # Ensure step_rewards is valid
            if not torch.isfinite(step_rewards).all():
                print("Warning: Non-finite step_rewards detected, replacing with zeros")
                step_rewards = torch.zeros_like(step_rewards, requires_grad=True)
            
            return step_rewards
            
        except Exception as e:
            print(f"Error in prm_model.forward: {e}")
            # Return fallback rewards
            batch_size = input_ids.shape[0]
            device = input_ids.device
            # Use the same dtype as the model outputs if available
            try:
                dtype = self.backbone(input_ids[:1], attention_mask[:1]).logits.dtype
            except:
                dtype = torch.float32
            return torch.zeros(batch_size, device=device, dtype=dtype, requires_grad=True)


class TrajectoryLevelLoss(nn.Module):
    """
    Custom loss function for PRM that enforces trajectory-level constraints.
    """
    def __init__(self):
        super(TrajectoryLevelLoss, self).__init__()
        
    def forward(self, step_rewards, trajectory_labels, step_indices):
        """
        Compute trajectory-level loss.
        
        Args:
            step_rewards: scalar rewards for each step [batch_size]
            trajectory_labels: trajectory-level labels (1 for success, 0 for failure) [batch_size]
            step_indices: indices indicating which trajectory each step belongs to [batch_size]
            
        Returns:
            loss: scalar loss value
        """

        
        # Ensure all tensors are on the same device and have proper dtypes
        device = step_rewards.device
        trajectory_labels = trajectory_labels.to(device).to(step_rewards.dtype)
        step_indices = step_indices.to(device)
        
        # Handle edge cases
        if step_rewards.numel() == 0:
            print("Warning: Empty step_rewards, returning dummy loss")
            return torch.tensor(0.0, device=device, dtype=step_rewards.dtype, requires_grad=True)
        
        # Group steps by trajectory and compute trajectory-level loss
        unique_trajectories = torch.unique(step_indices)
        
        if len(unique_trajectories) == 0:
            print("Warning: No unique trajectories found, returning dummy loss")
            return torch.tensor(0.1, device=device, dtype=step_rewards.dtype, requires_grad=True)
        
        trajectory_losses = []
        
        try:
            for traj_idx in unique_trajectories:
                # Get all steps for this trajectory
                traj_mask = (step_indices == traj_idx)
                traj_step_rewards = step_rewards[traj_mask]
                traj_labels = trajectory_labels[traj_mask]
                
                if len(traj_labels) == 0:
                    print(f"Warning: No labels for trajectory {traj_idx}, skipping")
                    continue
                    
                traj_label = traj_labels[0]  # All steps in trajectory have same label
                
                # Sum of step rewards should equal trajectory label
                traj_sum = traj_step_rewards.sum()
                traj_loss = (traj_sum - traj_label) ** 2
                trajectory_losses.append(traj_loss)
            
            if len(trajectory_losses) == 0:
                print("Warning: No trajectory losses computed, returning dummy loss")
                return torch.tensor(0.1, device=device, dtype=step_rewards.dtype, requires_grad=True)
            
            loss = torch.stack(trajectory_losses).mean()
            
            # Ensure loss is finite and has gradients
            if not torch.isfinite(loss):
                print("Warning: Non-finite loss, returning dummy loss")
                return torch.tensor(0.1, device=device, dtype=step_rewards.dtype, requires_grad=True)
            
            return loss
            
        except Exception as e:
            print(f"Error in trajectory loss computation: {e}")
            import traceback
            traceback.print_exc()
            return torch.tensor(0.1, device=device, dtype=step_rewards.dtype, requires_grad=True)


class PRMTrainer(Trainer):
    """
    Custom trainer for PRM that handles trajectory-level loss.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trajectory_loss = TrajectoryLevelLoss()
        
    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        """
        Override evaluate to handle dtype issues in optimizer state after evaluation.
        """
        # Temporarily disable bf16 for evaluation to avoid dtype issues
        original_bf16 = self.args.bf16
        self.args.bf16 = False
        
        # Also ensure model is in eval mode and parameters are consistent
        was_training = self.model.training
        self.model.eval()
        
        try:
            # Run normal evaluation with bf16 disabled
            eval_results = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        finally:
            # Restore original settings
            self.args.bf16 = original_bf16
            if was_training:
                self.model.train()
        
        return eval_results
        
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Custom loss computation for PRM.
        """
        # Extract inputs
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        action_mask = inputs["action_mask"]
        trajectory_labels = inputs["trajectory_labels"]
        step_indices = inputs["step_indices"]
        
        try:
            # Forward pass through model - only pass the arguments it needs
            step_rewards = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                action_mask=action_mask
            )
            
            # Ensure step_rewards is valid
            if step_rewards is None:
                print("Error: step_rewards is None!")
                device = input_ids.device
                step_rewards = torch.zeros_like(trajectory_labels, dtype=torch.float32, requires_grad=True)
            elif not torch.isfinite(step_rewards).all():
                print("Warning: Invalid step_rewards, using dummy values")
                step_rewards = torch.zeros_like(trajectory_labels, dtype=step_rewards.dtype, requires_grad=True)
            
            # Compute trajectory-level loss
            loss = self.trajectory_loss(step_rewards, trajectory_labels, step_indices)
            
            # Final check that loss is valid
            if loss is None:
                print("Error: Loss is None!")
                device = input_ids.device
                dtype = step_rewards.dtype if step_rewards is not None else torch.float32
                loss = torch.tensor(0.1, device=device, dtype=dtype, requires_grad=True)
            elif not torch.isfinite(loss):
                print("Warning: Invalid loss, using fallback")
                device = input_ids.device
                dtype = step_rewards.dtype if step_rewards is not None else torch.float32
                loss = torch.tensor(0.1, device=device, dtype=dtype, requires_grad=True)
            
            return (loss, step_rewards) if return_outputs else loss
            
        except Exception as e:
            print(f"Error in compute_loss: {e}")
            import traceback
            traceback.print_exc()
            # Return a fallback loss
            device = input_ids.device
            fallback_loss = torch.tensor(0.1, device=device, dtype=torch.float32, requires_grad=True)
            fallback_rewards = torch.zeros_like(trajectory_labels, dtype=torch.float32, requires_grad=True)
            return (fallback_loss, fallback_rewards) if return_outputs else fallback_loss



class StateActionDataset(Dataset):
    """Dataset for Process Reward Model training with state-action pairs."""

    def __init__(self, trajectory_data, tokenizer: transformers.PreTrainedTokenizer, max_length: int = 8192+256):
        super(StateActionDataset, self).__init__()
        
        print("Processing trajectory data...")
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Handle different input types for trajectory_data
        if isinstance(trajectory_data, str):
            # If it's a path pattern to parquet files (already processed)
            import pandas as pd
            import glob
            import os
            
            # Strip the path and pattern from the string
            base_path = os.path.dirname(trajectory_data)
            pattern = os.path.basename(trajectory_data)
            
            # Find all matching parquet files
            matching_files = glob.glob(os.path.join(base_path, pattern))
            print(f"Found {len(matching_files)} matching parquet files with pattern: {trajectory_data}")
            
            # Convert DataFrame to the expected format for this class
            self.state_action_pairs = []
            self.trajectory_labels = []
            self.step_indices = []
            
            # Iterate through matching files and load data
            for file_path in matching_files:
                print(f"Loading processed trajectory data from parquet file: {file_path}")
                df = pd.read_parquet(file_path)
                
                for _, row in df.iterrows():
                    self.state_action_pairs.append({
                        'input_ids': torch.tensor(row['input_ids']),
                        'attention_mask': torch.tensor(row['attention_mask']),
                        'action_mask': torch.tensor(row['action_mask'])
                    })
                    self.trajectory_labels.append(row['trajectory_labels'])
                    self.step_indices.append(row['step_indices'])
                # break
            print(f"Loaded {len(self.state_action_pairs)} processed state-action pairs from {len(matching_files)} parquet files")
            
        elif isinstance(trajectory_data, list):
            # If it's a list, process as before
            print(f"Processing list of {len(trajectory_data)} trajectories")
            
            # Process trajectory data into state-action pairs
            self.state_action_pairs = []
            self.trajectory_labels = []
            self.step_indices = []
            
            for traj_idx, trajectory in enumerate(tqdm(trajectory_data, desc="Processing trajectories")):
                # Determine if trajectory is successful
                is_successful = trajectory.get('is_successful', 0)  # 1 for success, 0 for failure
                
                # Extract state-action pairs from trajectory
                if 'state_action_pairs' in trajectory:
                    pairs = trajectory['state_action_pairs']
                else:
                    # If using the format from your notebook example
                    pairs = []
                    for state, action, is_valid in trajectory.get('steps', []):
                        pairs.append((state, action, is_valid))
                
                # Process each state-action pair in the trajectory
                for step_idx, (state, action, is_valid) in enumerate(pairs):
                    # Create state-action text
                    # Encode state and action separately
                    state_text = tokenizer.apply_chat_template(
                        [{"role": "user", "content": state}] if isinstance(state, str) else state,
                        tokenize=False,
                        add_generation_prompt=True
                    )
                    
                    action_text = action + tokenizer.eos_token # add eos token to the end of the action
                    
                    # Tokenize state and action separately
                    tokenizer.padding_side = "left" # for input prompt, pad on the left
                    state_encoded = tokenizer(
                        state_text,
                        add_special_tokens=True,
                        return_tensors='pt',
                        max_length=8192,
                        padding='max_length',
                        padding_side='left'
                    )
                    
                    tokenizer.padding_side = "right" # for output prompt, pad on the right
                    action_encoded = tokenizer(
                        action_text,
                        add_special_tokens=True,
                        return_tensors='pt',
                        max_length=256,
                        padding='max_length',
                        padding_side='right'
                    )
                    # print(state_text, action_te xt)
                    # Concatenate state and action tokens
                    input_ids = torch.cat([state_encoded['input_ids'][0], action_encoded['input_ids'][0]], dim=0)
                    attention_mask = torch.cat([state_encoded['attention_mask'][0], action_encoded['attention_mask'][0]], dim=0)
                    
                    # Create action mask (mark action tokens for scoring)
                    action_mask = torch.zeros_like(input_ids, dtype=torch.long)
                    
                    state_length = len(state_encoded['input_ids'][0])
                    action_length = (action_encoded['attention_mask'][0] == 1).sum().item()
                    # Mark action tokens in the mask
                    action_mask[state_length:state_length + action_length] = 1
                    
                    self.state_action_pairs.append({
                        'input_ids': input_ids,
                        'attention_mask': attention_mask,
                        'action_mask': action_mask
                    })
                    self.trajectory_labels.append(is_successful)
                    self.step_indices.append(traj_idx)
            
            print(f"Processed {len(self.state_action_pairs)} state-action pairs from {len(trajectory_data)} trajectories")
            
        else:
            raise ValueError("trajectory_data must be either a path to a parquet file or a list of trajectories")

    def __len__(self):
        return len(self.state_action_pairs)

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        return dict(
            input_ids=self.state_action_pairs[i]['input_ids'],
            attention_mask=self.state_action_pairs[i]['attention_mask'],
            action_mask=self.state_action_pairs[i]['action_mask'],
            trajectory_labels=torch.tensor(self.trajectory_labels[i], dtype=torch.float32),
            step_indices=torch.tensor(self.step_indices[i], dtype=torch.long)
        )