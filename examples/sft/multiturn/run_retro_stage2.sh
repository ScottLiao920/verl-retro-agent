export CUDA_VISIBLE_DEVICES=0,1,2,3
export HYDRA_FULL_ERROR=1

torchrun --standalone --nnodes=1 --nproc_per_node=4 \
     -m verl.trainer.fsdp_sft_trainer \
    data.train_files=./RetroData/SFTno_think-Testset/train.parquet \
    data.val_files=./RetroData/SFTno_think-Testset/val.parquet \
    data.prompt_key=raw_ios \
    data.response_key=raw_ios \
    data.prompt_dict_keys=['observation'] \
    data.response_dict_keys=['response'] \
    data.train_batch_size=4 \
    data.micro_batch_size_per_gpu=1 \
    data.max_length=8192 \
    model.partial_pretrain=./checkpoints/retro-sft-Qwen2.5-1.5B-Instruct-ProbCutoff/merged-7epochs \
    model.lora_rank=32 \
    model.lora_alpha=32 \
    model.target_modules=all-linear \
    optim.lr=1e-5 \
    optim.lr_scheduler=cosine \
    optim.warmup_steps_ratio=0.1 \
    optim.weight_decay=0.1 \
    trainer.default_local_dir=./checkpoints/retro-sft-Qwen2.5-1.5B-Instruct-TestsetUpdated-lora  \
    trainer.project_name=retro-sft \
    trainer.experiment_name=retro-sft-qwen2.5-0.5b-instruct-hard-testset-1000Updated-lora \
    trainer.total_epochs=10 \
    trainer.logger=['console','wandb'] \
    trainer.default_hdfs_dir=null $@

#     model.lora_rank=512 \
#     model.lora_alpha=512 \
#     model.target_modules=all-linear \