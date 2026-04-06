#!/usr/bin/env python3
"""
Training script for Process Reward Model (PRM) for retrosynthesis.

This script trains a PRM model that takes state-action pairs as input and produces scalar rewards.
The sum of step rewards from successful trajectories should equal 1, while failed trajectories should sum to 0.
"""

import os
import sys
import json
import pickle
import argparse
import glob
import numpy as np
from collections import defaultdict
from typing import List, Dict, Any

import torch
import torch.nn as nn
from torch.utils.data import Dataset, Subset, DataLoader
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer,
    TrainingArguments,
    DataCollatorWithPadding,
)
from peft import LoraConfig, get_peft_model, TaskType
from tqdm import tqdm
import transformers

# Add the project root to the path
sys.path.insert(0, "./")
sys.path.insert(0, "./agent_system/environments/env_package/retrosynthesis")

# Import our custom classes
from agent_system.environments.env_package.retrosynthesis.retrosynthesis.SPA_PRM import (
    prm_model, 
    TrajectoryLevelLoss, 
    PRMTrainer, 
    StateActionDataset
)


class TrajectoryBatchCollator:
    """
    Custom data collator that ensures each batch contains complete trajectories.
    Groups samples by trajectory and creates batches with multiple complete trajectories.
    """
    
    def __init__(self, tokenizer, min_trajectories_per_batch=2, max_batch_size=32):
        self.tokenizer = tokenizer
        self.min_trajectories_per_batch = min_trajectories_per_batch
        self.max_batch_size = max_batch_size
    
    def __call__(self, examples):
        """
        Collate examples into batches ensuring complete trajectories.
        
        Args:
            examples: List of samples from the dataset
            
        Returns:
            Dictionary containing batched tensors
        """
        # Group examples by trajectory
        trajectory_groups = defaultdict(list)
        for example in examples:
            # Handle both tensor and non-tensor step_indices
            step_indices = example['step_indices']
            if hasattr(step_indices, 'item'):
                traj_idx = step_indices.item()
            else:
                traj_idx = int(step_indices)
            trajectory_groups[traj_idx].append(example)
        
        # Ensure we have at least min_trajectories_per_batch complete trajectories
        if len(trajectory_groups) < self.min_trajectories_per_batch:
            # If we don't have enough complete trajectories, pad with existing ones
            traj_keys = list(trajectory_groups.keys())
            while len(trajectory_groups) < self.min_trajectories_per_batch:
                # Duplicate existing trajectories to meet minimum requirement
                for key in traj_keys:
                    if len(trajectory_groups) >= self.min_trajectories_per_batch:
                        break
                    new_key = f"{key}_dup_{len(trajectory_groups)}"
                    trajectory_groups[new_key] = trajectory_groups[key].copy()
        
        # Flatten all examples from selected trajectories
        batch_examples = []
        total_samples = 0
        
        for traj_idx, traj_examples in trajectory_groups.items():
            if total_samples + len(traj_examples) <= self.max_batch_size:
                batch_examples.extend(traj_examples)
                total_samples += len(traj_examples)
            else:
                # Stop adding trajectories if we would exceed max batch size
                break
        
        # If we still don't have enough samples, take what we have
        if not batch_examples:
            batch_examples = examples
        
        # Convert to tensors
        batch = {}
        
        # Stack input_ids with padding
        input_ids = [ex['input_ids'] for ex in batch_examples]
        attention_masks = [ex['attention_mask'] for ex in batch_examples]
        action_masks = [ex['action_mask'] for ex in batch_examples]
        trajectory_labels = [ex['trajectory_labels'] for ex in batch_examples]
        step_indices = [ex['step_indices'] for ex in batch_examples]
        
        # Pad sequences to the same length
        max_len = max(len(ids) for ids in input_ids)
        
        padded_input_ids = []
        padded_attention_masks = []
        padded_action_masks = []
        
        for i in range(len(input_ids)):
            # Pad with tokenizer pad_token_id
            pad_length = max_len - len(input_ids[i])
            
            padded_input_ids.append(
                torch.cat([input_ids[i], torch.full((pad_length,), self.tokenizer.pad_token_id, dtype=torch.long)])
            )
            padded_attention_masks.append(
                torch.cat([attention_masks[i], torch.zeros(pad_length, dtype=torch.long)])
            )
            padded_action_masks.append(
                torch.cat([action_masks[i], torch.zeros(pad_length, dtype=torch.long)])
            )
        
        batch['input_ids'] = torch.stack(padded_input_ids)
        batch['attention_mask'] = torch.stack(padded_attention_masks)
        batch['action_mask'] = torch.stack(padded_action_masks)
        batch['trajectory_labels'] = torch.stack(trajectory_labels)
        batch['step_indices'] = torch.stack(step_indices)
        
        return batch


def load_trajectory_data_from_eval_results(file_path: str) -> List[Dict[str, Any]]:
    """
    Load trajectory data from evaluation results.
    
    Args:
        file_path: Path to the directory containing evaluation results
        
    Returns:
        List of trajectory dictionaries
    """
    print(f"Loading trajectory data from: {file_path}")
    trajectory_data = []
    
    for cur_dir in os.listdir(file_path):
        if "val-" in cur_dir:
            cur_dir = os.path.join(file_path, cur_dir)
        else:
            continue
            
        rewards_by_smi_traj = defaultdict(lambda: defaultdict(list))
        action_by_smi_traj = defaultdict(lambda: defaultdict(list))
        obs_by_smi_traj = defaultdict(lambda: defaultdict(list))
        
        # Load tokenizer for decoding (assuming Qwen model)
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", trust_remote_code=True)
        
        for fname in tqdm(
            sorted(
                [
                    tmp
                    for tmp in os.listdir(cur_dir)
                    if "val" in tmp and tmp.endswith(".pkl") and "val-samples-0" not in tmp
                ],
                key=lambda x: int(x.split("-")[-1].replace(".pkl", "")),
            ),
            desc=f"Processing {cur_dir}"
        ):
            cur_test_batch = pickle.load(
                open(
                    os.path.join(cur_dir, fname),
                    "rb",
                )
            )
            actions = tokenizer.batch_decode(
                cur_test_batch.batch["responses"], skip_special_tokens=True
            )

            prompts = cur_test_batch.non_tensor_batch["raw_prompt"].tolist()
            for target_smiles, rewards, traj_uid, action, prompt in zip(
                cur_test_batch.non_tensor_batch["target_smiles"].tolist(),
                cur_test_batch.non_tensor_batch["rewards"].tolist(),
                cur_test_batch.non_tensor_batch["traj_uid"].tolist(),
                actions,
                prompts,
            ):
                rewards_by_smi_traj[target_smiles][traj_uid].append(rewards)
                action_by_smi_traj[target_smiles][traj_uid].append(action)
                obs_by_smi_traj[target_smiles][traj_uid].append(prompt)
                
        for target_smiles in rewards_by_smi_traj:
            for traj_uid in rewards_by_smi_traj[target_smiles]: 
                state_action_pairs = []
                for action, prompt, reward in zip(
                    action_by_smi_traj[target_smiles][traj_uid], 
                    obs_by_smi_traj[target_smiles][traj_uid], 
                    rewards_by_smi_traj[target_smiles][traj_uid]
                ):
                    state_action_pairs.append((prompt, action, reward >= 0))
                    
                trajectory_data.append({
                    'is_successful': any(reward >= 1 for reward in rewards_by_smi_traj[target_smiles][traj_uid]),
                    'steps': state_action_pairs,
                })
                
    print(f"Loaded {len(trajectory_data)} trajectories")
    successful = sum(1 for t in trajectory_data if t['is_successful'] == 1)
    failed = len(trajectory_data) - successful
    print(f"Successful: {successful}, Failed: {failed}")
    
    return trajectory_data


def create_datasets(trajectory_data: List[Dict], tokenizer, max_length: int = 8448):
    """
    Create training and validation datasets from trajectory data.
    
    Args:
        trajectory_data: List of trajectory dictionaries
        tokenizer: Tokenizer for processing text
        max_length: Maximum sequence length
        
    Returns:
        Tuple of (train_dataset, val_dataset)
    """
    print("Creating datasets...")
    
    # Create the full dataset
    full_dataset = StateActionDataset(trajectory_data, tokenizer, max_length=max_length)
    
    # Split dataset based on step_indices into training and validation (95:5 ratio)
    step_indices = []
    for i in range(len(full_dataset)):
        step_idx = full_dataset[i]['step_indices']
        if hasattr(step_idx, 'item'):
            step_indices.append(step_idx.item())
        else:
            step_indices.append(int(step_idx))
    unique_step_indices = list(set(step_indices))
    
    # Shuffle and split step indices
    np.random.seed(42)  # For reproducibility
    np.random.shuffle(unique_step_indices)
    
    # Calculate split point (95% for training, 5% for validation)
    split_point = int(0.95 * len(unique_step_indices))
    train_step_indices = set(unique_step_indices[:split_point])
    val_step_indices = set(unique_step_indices[split_point:])
    
    # Create indices for training and validation datasets
    train_indices = [i for i, step_idx in enumerate(step_indices) if step_idx in train_step_indices]
    val_indices = [i for i, step_idx in enumerate(step_indices) if step_idx in val_step_indices]
    
    # Create training and validation datasets
    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)
    
    print(f"Total dataset size: {len(full_dataset)}")
    print(f"Training dataset size: {len(train_dataset)}")
    print(f"Validation dataset size: {len(val_dataset)}")
    print(f"Training ratio: {len(train_dataset) / len(full_dataset):.3f}")
    print(f"Validation ratio: {len(val_dataset) / len(full_dataset):.3f}")
    
    return train_dataset, val_dataset


def compute_prm_metrics(eval_pred):
    """
    Compute metrics for PRM evaluation.
    
    Args:
        eval_pred: Tuple of (predictions, labels)
        
    Returns:
        Dictionary of computed metrics
    """
    predictions, labels = eval_pred
    
    # Ensure numpy arrays and handle potential dtype issues
    if hasattr(predictions, 'cpu'):
        predictions = predictions.cpu().numpy()
    if hasattr(labels, 'cpu'):
        labels = labels.cpu().numpy()
    
    # Convert to float32 to avoid dtype issues
    predictions = np.array(predictions, dtype=np.float32)
    labels = np.array(labels, dtype=np.float32)
    
    # Handle empty arrays
    if len(predictions) == 0 or len(labels) == 0:
        print("Warning: Empty predictions or labels in compute_prm_metrics")
        return {
            "step_mse": 0.0,
            "step_mae": 0.0, 
            "step_accuracy": 0.0,
            "mean_step_reward": 0.0,
            "std_step_reward": 0.0,
            "valid_range_ratio": 0.0,
            "mean_label": 0.0
        }
    
    # Basic step-level metrics
    step_mse = np.mean((predictions - labels) ** 2)
    step_mae = np.mean(np.abs(predictions - labels))
    
    # Accuracy for individual steps (within 0.1 tolerance)
    step_accuracy = np.mean(np.abs(predictions - labels) <= 0.1)
    
    # Additional metrics for PRM
    mean_step_reward = np.mean(predictions)
    std_step_reward = np.std(predictions)
    
    # Check if step rewards are in valid range [0,1]
    valid_range_ratio = np.mean((predictions >= 0) & (predictions <= 1))
    
    return {
        "step_mse": float(step_mse),
        "step_mae": float(step_mae), 
        "step_accuracy": float(step_accuracy),
        "mean_step_reward": float(mean_step_reward),
        "std_step_reward": float(std_step_reward),
        "valid_range_ratio": float(valid_range_ratio),
        "mean_label": float(np.mean(labels))
    }


def save_datasets(train_dataset, val_dataset, save_dir: str):
    """
    Save training and validation datasets to disk.
    
    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset
        save_dir: Directory to save datasets
    """
    os.makedirs(save_dir, exist_ok=True)
    
    print("Saving datasets to disk...")
    torch.save(train_dataset, os.path.join(save_dir, "train_dataset.pt"))
    torch.save(val_dataset, os.path.join(save_dir, "val_dataset.pt"))
    
    print(f"Saved train_dataset ({len(train_dataset)} samples) to {save_dir}/train_dataset.pt")
    print(f"Saved val_dataset ({len(val_dataset)} samples) to {save_dir}/val_dataset.pt")


def load_datasets(args):
    """
    Load training and validation datasets from disk.
    
    Args:
        args: Arguments containing dataset_save_dir and other parameters
        
    Returns:
        Tuple of (train_dataset, val_dataset)
    """
    train_path = os.path.join(args.dataset_save_dir, "train_dataset.pt")
    val_path = os.path.join(args.dataset_save_dir, "val_dataset.pt")
    train_pattern = os.path.join(args.dataset_save_dir, 'train_dataset_batch_*.parquet')
    val_pattern = os.path.join(args.dataset_save_dir, 'val_dataset_batch_*.parquet')
    
    train_files = glob.glob(train_pattern)
    val_files = glob.glob(val_pattern)
    
    if len(train_files) > 0 and len(val_files) > 0:
        print(f"Loading existing datasets from chunked parquet files...")
        print(f"Found {len(train_files)} training chunks and {len(val_files)} validation chunks")
        
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model, trust_remote_code=True)
        max_length = args.max_length
        
        # Use glob patterns to load all chunks
        train_dataset = StateActionDataset(train_pattern, tokenizer, max_length=max_length)
        val_dataset = StateActionDataset(val_pattern, tokenizer, max_length=max_length)
        
        print(f"Loaded train_dataset ({len(train_dataset)} samples)")
        print(f"Loaded val_dataset ({len(val_dataset)} samples)")
        
        return train_dataset, val_dataset
    # First try to load .pt files
    elif os.path.exists(train_path) and os.path.exists(val_path):
        print("Loading existing datasets from .pt files...")
        train_dataset = torch.load(train_path, map_location='cpu', weights_only=False)
        val_dataset = torch.load(val_path, map_location='cpu', weights_only=False)
        
        print(f"Loaded train_dataset ({len(train_dataset)} samples)")
        print(f"Loaded val_dataset ({len(val_dataset)} samples)")
        
        return train_dataset, val_dataset
    
    # Then try to load single parquet files
    elif os.path.exists(os.path.join(args.dataset_save_dir, 'train_dataset.parquet')) and os.path.exists(os.path.join(args.dataset_save_dir, 'val_dataset.parquet')):
        print("Loading existing datasets from single parquet files...")
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model, trust_remote_code=True)
        max_length = args.max_length
        train_dataset = StateActionDataset(os.path.join(args.dataset_save_dir, 'train_dataset.parquet'), tokenizer, max_length=max_length)
        val_dataset = StateActionDataset(os.path.join(args.dataset_save_dir, 'val_dataset.parquet'), tokenizer, max_length=max_length)
        
        print(f"Loaded train_dataset ({len(train_dataset)} samples)")
        print(f"Loaded val_dataset ({len(val_dataset)} samples)")
        
        return train_dataset, val_dataset
    
    # Finally try to load chunked parquet files
    else:
        raise FileNotFoundError(f"Datasets not found in {args.dataset_save_dir}. Please ensure train_dataset.pt and val_dataset.pt exist, or chunked parquet files exist.")

def main():
    parser = argparse.ArgumentParser(description="Train PRM model for retrosynthesis")
    parser.add_argument("--data_path", type=str, default="./logs", 
                       help="Path to trajectory data directory")
    parser.add_argument("--dataset_save_dir", type=str, default="./PRM_datasets",
                       help="Directory to save/load processed datasets")
    parser.add_argument("--model_save_dir", type=str, default="./ckt/prm_retrosynthesis",
                       help="Directory to save trained model")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-0.5B",
                       help="Base model for PRM")
    parser.add_argument("--tokenizer_model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct",
                       help="Tokenizer model")
    parser.add_argument("--max_length", type=int, default=8448,
                       help="Maximum sequence length")
    parser.add_argument("--num_epochs", type=int, default=3,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4,
                       help="Training batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-5,
                       help="Learning rate")
    parser.add_argument("--warmup_steps", type=int, default=100,
                       help="Number of warmup steps")
    parser.add_argument("--eval_steps", type=int, default=5000,
                       help="Evaluation frequency")
    parser.add_argument("--save_steps", type=int, default=100,
                       help="Model saving frequency")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2,
                       help="Gradient accumulation steps")
    parser.add_argument("--load_existing_datasets", action="store_true",
                       help="Load existing processed datasets if available")
    parser.add_argument("--cuda_devices", type=str, default="0",  # Use only 1 GPU to avoid DataParallel
                       help="CUDA devices to use")
    parser.add_argument("--min_trajectories_per_batch", type=int, default=2,
                       help="Minimum number of complete trajectories per batch")
    parser.add_argument("--max_batch_size", type=int, default=32,
                       help="Maximum number of samples per batch")
    parser.add_argument("--lora_r", type=int, default=16,
                       help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32,
                       help="LoRA alpha scaling parameter")
    parser.add_argument("--lora_dropout", type=float, default=0.1,
                       help="LoRA dropout rate")
    parser.add_argument("--lora_target_modules", type=str, nargs="+", 
                       default=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                       help="Target modules for LoRA adaptation")
    
    args = parser.parse_args()
    
    # Set environment variables - CRITICAL: Use only 1 GPU to prevent DataParallel
    os.environ['CUDA_VISIBLE_DEVICES'] = args.cuda_devices
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    print("=== PRM Training Script with LoRA ===")
    print(f"Data path: {args.data_path}")
    print(f"Dataset save directory: {args.dataset_save_dir}")
    print(f"Model save directory: {args.model_save_dir}")
    print(f"Base model: {args.base_model}")
    print(f"CUDA devices: {args.cuda_devices}")
    print(f"LoRA configuration:")
    print(f"  - Rank (r): {args.lora_r}")
    print(f"  - Alpha: {args.lora_alpha}")
    print(f"  - Dropout: {args.lora_dropout}")
    print(f"  - Target modules: {args.lora_target_modules}")
    
    # Load tokenizer and base model
    print("Loading tokenizer and base model...")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model, trust_remote_code=True)
    
    # Ensure tokenizer has a pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    # Load base model and move to GPU immediately
    base_model = AutoModelForCausalLM.from_pretrained(args.base_model, trust_remote_code=True, torch_dtype=torch.bfloat16)
    
    # CRITICAL: Move base model to GPU before LoRA and DeepSpeed
    if torch.cuda.is_available():
        print("Moving base model to GPU...")
        base_model = base_model.cuda()
        print(f"Base model moved to: {next(base_model.parameters()).device}")
    
    # Load datasets from the specified directory
    print(f"Loading datasets from: {args.dataset_save_dir}")
    train_dataset, val_dataset = load_datasets(args)
    
    if train_dataset is None or val_dataset is None:
        raise FileNotFoundError(f"Datasets not found in {args.dataset_save_dir}. Please ensure train_dataset.pt and val_dataset.pt exist.")
    vocab_size = base_model.model.embed_tokens.weight.shape[0]
    
    # Apply LoRA to the base model (already on GPU)
    print("Applying LoRA configuration to base model...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,  # LoRA rank
        lora_alpha=args.lora_alpha,  # LoRA scaling parameter
        lora_dropout=args.lora_dropout,  # LoRA dropout
        target_modules=args.lora_target_modules,  # Target modules for LoRA
        bias="none",
        inference_mode=False,
    )
    
    # Apply LoRA to base model
    base_model_lora = get_peft_model(base_model, lora_config)
    print(f"LoRA applied. Model device: {next(base_model_lora.parameters()).device}")
    base_model_lora.print_trainable_parameters()
    
    # Create PRM model instance with LoRA-enabled base model
    print("Creating PRM model instance...")
    prm_model_instance = prm_model(base_model_lora, vocab_size)
    
    # CRITICAL: Move entire PRM model to GPU
    if torch.cuda.is_available():
        print("Moving PRM model to GPU...")
        prm_model_instance = prm_model_instance.cuda()
        print(f"PRM model backbone device: {next(prm_model_instance.backbone.parameters()).device}")
        print(f"PRM model LN device: {prm_model_instance.LN.weight.device}")
    
    # Ensure LN (linear layer) parameters are trainable (not frozen by LoRA)
    print("Ensuring LN parameters are fully trainable...")
    for name, param in prm_model_instance.named_parameters():
        if 'LN' in name:
            param.requires_grad = True
            print(f"  {name}: requires_grad = {param.requires_grad}")
    
    # Print parameter counts
    total_params = sum(p.numel() for p in prm_model_instance.parameters())
    trainable_params = sum(p.numel() for p in prm_model_instance.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
    
    # Create custom data collator for trajectory batching
    print(f"Creating trajectory batch collator (min_trajectories={args.min_trajectories_per_batch}, max_batch_size={args.max_batch_size})")
    data_collator = TrajectoryBatchCollator(
        tokenizer=tokenizer,
        min_trajectories_per_batch=args.min_trajectories_per_batch,
        max_batch_size=args.max_batch_size
    )
    
    # Training configuration - DISABLE DeepSpeed for now to test basic functionality
    training_args = TrainingArguments(
        output_dir=args.model_save_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        warmup_steps=args.warmup_steps,
        weight_decay=0.01,
        max_grad_norm=1.0,
        lr_scheduler_type="cosine",
        logging_dir='./logs/prm',
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        load_best_model_at_end=False,
        learning_rate=args.learning_rate,
        bf16=True,
        save_safetensors=False,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        dataloader_drop_last=False,
        remove_unused_columns=False,
        report_to='wandb',
        # DISABLE DeepSpeed temporarily to test basic functionality
        dataloader_num_workers=0,  # Avoid multiprocessing issues
    )
    
    # Create PRM Trainer
    print("Creating PRM Trainer...")
    print(f"Model device before trainer: {next(prm_model_instance.parameters()).device}")
    
    prm_trainer = PRMTrainer(
        model=prm_model_instance,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_prm_metrics,
        data_collator=data_collator,
    )
    
    print(f"Model device after trainer: {next(prm_trainer.model.parameters()).device}")
    print("Trainer initialization completed")
    
    # Start training
    print("Starting PRM training...")
    print(f"Training on {len(train_dataset)} state-action pairs")
    print(f"Validation on {len(val_dataset)} state-action pairs")
    prm_trainer.train()
    
    # Evaluate the model
    print("Evaluating PRM model...")
    prm_results = prm_trainer.evaluate()
    print("PRM Results:", prm_results)
    
    # Save the final model
    print("Saving PRM model...")
    os.makedirs(args.model_save_dir, exist_ok=True)
    
    # Save LoRA adapters
    lora_save_path = os.path.join(args.model_save_dir, "lora_adapters")
    base_model_lora.save_pretrained(lora_save_path)
    print(f"LoRA adapters saved to: {lora_save_path}")
    
    # Save the LN layer separately (fully fine-tuned part)
    model_to_save = prm_trainer.model.module if hasattr(prm_trainer.model, 'module') else prm_trainer.model
    ln_state = {
        'ln_state_dict': model_to_save.LN.state_dict(),
        'hidden_size': vocab_size,
        'training_args': training_args,
        'final_results': prm_results,
        'lora_config': lora_config.__dict__
    }
    torch.save(ln_state, os.path.join(args.model_save_dir, "ln_state.pt"))
    print(f"LN layer saved to: {os.path.join(args.model_save_dir, 'ln_state.pt')}")
    
    # Save the original base model and tokenizer for reference
    base_model_save_path = os.path.join(args.model_save_dir, "base_model")
    base_model.save_pretrained(base_model_save_path)
    tokenizer.save_pretrained(base_model_save_path)
    print(f"Base model and tokenizer saved to: {base_model_save_path}")
    
    # Save training configuration
    with open(os.path.join(args.model_save_dir, "training_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    
    print(f"PRM model saved to: {args.model_save_dir}")
    print("Training completed successfully!")


if __name__ == "__main__":
    main()