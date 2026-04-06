export CUDA_VISIBLE_DEVICES=4,5,6,7
export HYDRA_FULL_ERROR=1

torchrun --standalone --nnodes=1 --nproc_per_node=4 \
     -m verl.trainer.fsdp_sft_trainer \
    data.train_files=./RetroData/SFTno_think-ProbCutoff/train.parquet \
    data.val_files=./RetroData/SFTno_think-ProbCutoff/val.parquet \
    data.prompt_key=raw_ios \
    data.response_key=raw_ios \
    data.prompt_dict_keys=['observation'] \
    data.response_dict_keys=['response'] \
    data.train_batch_size=4 \
    data.micro_batch_size_per_gpu=1 \
    data.max_length=8192 \
    model.partial_pretrain=Qwen/Qwen2.5-1.5B-Instruct \
    model.strategy=fsdp2 \
    model.enable_gradient_checkpointing=True \
    optim.lr=1e-6 \
    model.lora_rank=64 \
    model.lora_alpha=64 \
    model.target_modules=all-linear \
    trainer.default_local_dir=./checkpoints/retro-sft-Qwen2.5-1.5B-Instruct-ProbCutoff-LoRA-R64 \
    trainer.project_name=retro-sft \
    trainer.experiment_name=retro-sft-qwen2.5-1.5b-instruct-probcutoff-lora-r64 \
    trainer.total_epochs=1 \
    trainer.logger=['console','wandb'] \
    trainer.default_hdfs_dir=null \
    +trainer.save_freq=100 \
    +trainer.val_freq=100 $@