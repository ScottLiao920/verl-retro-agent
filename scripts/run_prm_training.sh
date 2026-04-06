#!/bin/bash

# Example script to run PRM training
# Make sure you have the required dependencies installed:
# pip install torch transformers tqdm numpy

echo "Starting PRM training for retrosynthesis..."

python train_SPA_PRM.py \
    --data_path "./logs" \
    --dataset_save_dir "./PRM_datasets" \
    --model_save_dir "./ckt/prm_retrosynthesis" \
    --base_model "Qwen/Qwen2.5-0.5B" \
    --tokenizer_model "Qwen/Qwen2.5-0.5B-Instruct" \
    --max_length 8448 \
    --num_epochs 3 \
    --batch_size 4 \
    --learning_rate 1e-5 \
    --warmup_steps 100 \
    --eval_steps 50 \
    --save_steps 100 \
    --gradient_accumulation_steps 2 \
    --load_existing_datasets \
    --cuda_devices "4,5,6,7"

echo "Training completed!"
