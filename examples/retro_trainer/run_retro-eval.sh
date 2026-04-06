set -x
ENGINE=${1:-vllm} # vllm for real training or hf for debugging
export VLLM_ATTENTION_BACKEND=FLASH_ATTN # XFORMERS
export CUDA_VISIBLE_DEVICES=0
# export RAY_ENABLE_RECORD_ACTOR_TASK_LOGGING=1
# export RAY_record_task_actor_creation_sites=true
export HYDRA_FULL_ERROR=1
export OC_CAUSE=1
train_data_size=1
val_data_size=1
group_size=1 # number of examples in each group must be smaller than train_data_size and val_data_size, will extend batch size to train_data_size * group_size (one group per datum)

clip_ratio_low=0.2
clip_ratio_high=0.28
enable_filter_groups=True
max_num_gen_batches=10
max_val_steps=50
k=10
exp_name=val-Full-Qwen2.5-1.5B-Instruct-Top${k}-expand50

# python3 -m examples.data_preprocess.prepare \
#     --mode 'text' \
#     --train_data_size ${train_data_size} \
#     --val_data_size ${val_data_size} \
#     --data_source ./RetroData/ \
#     --local_dir ./RetroDataRLHF/
# sleep 3600

python3 -m verl.trainer.main_ppo \
    ray_init.num_cpus=24 \
    algorithm.adv_estimator=grpo \
    data.train_files=./RetroData/RLHF-Easy-100/train.parquet \
    data.val_files=./RetroData/RLHF-KnownHard-1000/test-part1.parquet \
    data.train_batch_size=${train_data_size} \
    data.val_batch_size=${val_data_size} \
    data.max_prompt_length=8192 \
    data.max_response_length=128 \
    data.filter_overlong_prompts=True \
    data.truncation='left' \
    data.return_raw_chat=True \
    reward_model.enable=False \
    actor_rollout_ref.model.path='/data/verl-agent/rlhf-ckpts/phase2-OnTopof-SFT500+RL120-NoSortBySCScore-Qwen2.5-1.5B-Instruct-LR3e-6/global_step_180/model' \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1 \
    actor_rollout_ref.actor.optim.min_lr_ratio=1e-6 \
    actor_rollout_ref.actor.optim.warmup_style=cosine \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.1 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.load_format="safetensors" \
    actor_rollout_ref.rollout.disable_log_stats=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.dtype=bfloat16 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_k=50 \
    actor_rollout_ref.rollout.top_p=0.8 \
    actor_rollout_ref.rollout.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.8 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.8 \
    actor_rollout_ref.rollout.val_kwargs.top_k=5 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    algorithm.filter_groups.enable=${enable_filter_groups} \
    algorithm.filter_groups.max_num_gen_batches=${max_num_gen_batches} \
    env.env_name=retrosynthesis/RetroEnv \
    env.seed=0 \
    env.max_steps=${max_val_steps} \
    env.rollout.n=${group_size} \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name='verl_agent_retro' \
    trainer.experiment_name="${exp_name}" \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=25 \
    trainer.total_epochs=1 \
    trainer.val_before_train=True \
    trainer.log_val_generations=190 \
    trainer.rollout_data_dir=./logs/${exp_name} \
    +env.retrosynthesis.gif_path=./logs/${exp_name} \
    +env.retrosynthesis.max_steps=${max_val_steps} \
    +env.retrosynthesis.reward_type=sparse \
    +env.retrosynthesis.use_text_interface=False \
    +env.retrosynthesis.max_text_length=128 \
    +env.retrosynthesis.default_num_predictions=10 \
    +env.retrosynthesis.purchasable_check_batch_size=2048 \
    +env.retrosynthesis.render_width=10000 \
    +env.retrosynthesis.render_height=2000 \
    +env.retrosynthesis.render_dpi=500 \
    +env.retrosynthesis.viz=False \
    +env.retrosynthesis.val_group_n=${k} \
    +env.retrosynthesis.use_think=False \
    +env.retrosynthesis.use_otc_reward=True \
    +actor_rollout_ref.rollout.online_ratio_train=1.0 \
    +actor_rollout_ref.rollout.online_ratio=1.0 \
    +actor_rollout_ref.rollout.log_prob_based_offline_sampling=False \
    +actor_rollout_ref.rollout.save_to_buffer=False \
    +env.max_train_steps=100 \
    +env.max_val_steps=${max_val_steps} \
    +trainer.val_only=True \
    +env.retrosynthesis.sort_by_scscore=False
    $@
    # +actor_rollout_ref.rollout.stepwise_reward=True \
    # $@

    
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