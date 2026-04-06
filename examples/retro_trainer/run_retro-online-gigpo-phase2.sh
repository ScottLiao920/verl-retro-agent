set -x
ENGINE=${1:-vllm} # vllm for real training or hf for debugging
export VLLM_ATTENTION_BACKEND=FLASH_ATTN # XFORMERS
export CUDA_VISIBLE_DEVICES=4,5,6,7
export HYDRA_FULL_ERROR=1
export OC_CAUSE=1
train_data_size=16
val_data_size=32
group_size=8 # number of examples in each group must be smaller than train_data_size and val_data_size, will extend batch size to train_data_size * group_size (one group per datum)

clip_ratio_low=0.2
clip_ratio_high=0.28
enable_filter_groups=False # set to false since training on hard data, no need to filter for now 
max_num_gen_batches=5
online=True  # True for online training, False for offline training
mixed=False # True for mixed training
thinking=False # True for thinking, False for no thinking
otc=True # True for otc, False for no otc
sft_epochs=7
# exp_name=gigpo-Fm1-ShuffleModels-qwen2.5-1.5b-oob-sparse-Online_${online}-Mixed_${mixed}-Filtered_${enable_filter_groups}-sparser-thinking_${thinking}-OTC_${otc}-Top1Percent-UpdatedPrompt-Easy2Hard-MoreExpandableMols-ProxyNames
exp_name=phase2-NoSortBySCScore-Qwen2.5-1.5B-Instruct-LR3e-6-CosineWarmup-Scaffolds-StateClustering
mode="mean_norm" # "mean_norm" or "mean_std_norm". mean_norm is better for complex tasks, mean_std_norm is better for simple tasks.
max_steps=50
# python3 -m examples.data_preprocess.prepare \
#     --mode 'text' \
#     --train_data_size ${train_data_size} \
#     --val_data_size ${val_data_size} \
#     --data_source ./RetroData/ \
#     --local_dir ./RetroDataRLHF/

# sleep $((3600 * 2)) # sleep for 2 hours

python3 -m verl.trainer.main_ppo \
    ray_init.num_cpus=48 \
    algorithm.adv_estimator=gigpo \
    data.train_files=./RetroData/RLHF-sampled-480/train.parquet \
    data.val_files=./RetroData/RLHF-Top1Percent-Easy2Hard/val.parquet \
    data.train_batch_size=${train_data_size} \
    data.val_batch_size=${val_data_size} \
    data.max_prompt_length=8192 \
    data.max_response_length=128 \
    data.filter_overlong_prompts=True \
    data.truncation='left' \
    data.return_raw_chat=True \
    data.shuffle=False \
    reward_model.enable=False \
    actor_rollout_ref.model.path='/data/verl-agent/rlhf-ckpts/phase1-Easy2Hard-NoSortBySCScore-MaxTreeDepth20-Qwen2.5-1.5B-Instruct-SFT_500steps-GroupSize16-LR3e-6/global_step_120/model' \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.lora_rank=64 \
    actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.model.target_modules="all-linear" \
    actor_rollout_ref.actor.optim.lr=3e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1 \
    actor_rollout_ref.actor.optim.min_lr_ratio=1e-8 \
    actor_rollout_ref.actor.optim.warmup_style=cosine \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.load_format="safetensors" \
    actor_rollout_ref.rollout.disable_log_stats=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.dtype=bfloat16 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0 \
    algorithm.use_kl_in_reward=False \
    algorithm.filter_groups.enable=${enable_filter_groups} \
    algorithm.filter_groups.max_num_gen_batches=${max_num_gen_batches} \
    algorithm.gamma=0.95 \
    algorithm.gigpo.step_advantage_w=1.0 \
    algorithm.gigpo.mode=$mode \
    env.env_name=retrosynthesis/RetroEnv \
    env.seed=0 \
    env.max_steps=${max_steps} \
    env.rollout.n=${group_size} \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name='verl_agent_retro' \
    trainer.experiment_name=${exp_name} \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.total_epochs=10 \
    trainer.val_before_train=False \
    trainer.log_val_generations=3 \
    trainer.default_local_dir=./rlhf-ckpts/${exp_name} \
    trainer.rollout_data_dir=./logs/trajectory_data-${exp_name} \
    +env.retrosynthesis.gif_path=./logs/trajectory_data-${exp_name} \
    +env.retrosynthesis.max_steps=${max_steps} \
    +env.retrosynthesis.reward_type=sparse \
    +env.retrosynthesis.use_text_interface=False \
    +env.retrosynthesis.max_text_length=1024 \
    +env.retrosynthesis.default_num_predictions=10 \
    +env.retrosynthesis.purchasable_check_batch_size=2048 \
    +env.retrosynthesis.viz=False \
    +env.retrosynthesis.render_width=10000 \
    +env.retrosynthesis.render_height=2000 \
    +env.retrosynthesis.render_dpi=500 \
    +env.retrosynthesis.val_group_n=1 \
    +env.retrosynthesis.use_otc_reward=${otc} \
    +env.retrosynthesis.use_think=${thinking} \
    +env.retrosynthesis.max_tree_depth=50 \
    +env.retrosynthesis.max_unique_smiles=1000000 \
    +actor_rollout_ref.rollout.online_ratio_train=$(if [ "$online" = "True" ]; then echo "1.0"; elif [ "$mixed" = "True" ]; then echo "0.5"; else echo "0.0"; fi) \
    +actor_rollout_ref.rollout.online_ratio=1.0 \
    +actor_rollout_ref.rollout.log_prob_based_offline_sampling=False \
    +actor_rollout_ref.rollout.save_to_buffer=True \
    +env.max_train_steps=${max_steps} \
    +env.max_val_steps=${max_steps} \
    +actor_rollout_ref.rollout.stepwise_reward=False \
    +env.retrosynthesis.sort_by_scscore=False \
    $@

    
    # vllm
    # actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    # actor_rollout_ref.rollout.enable_chunked_prefill=False \
    # actor_rollout_ref.rollout.enforce_eager=False \
    # actor_rollout_ref.rollout.free_cache_engine=False \
    # lora 
    # actor_rollout_ref.model.lora_rank=256 \
    # actor_rollout_ref.model.lora_alpha=512 \
    # actor_rollout_ref.model.target_modules="all-linear" \
    # use sfted model
    # sfted path: ./checkpoints/retro-sft-Qwen3-0.6B-lora/global_step_450-sft-merged
    # lr scheduler
    # actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1 \
    # actor_rollout_ref.actor.optim.min_lr_ratio=1e-8 \
    # actor_rollout_ref.actor.optim.warmup_style=cosine \