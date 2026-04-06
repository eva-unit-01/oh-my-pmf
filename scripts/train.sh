#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="0,1"

export PRJ_DIR="/data/hjy/code/oh-my-pmf"
export RUN_NAME="train1"

export LOG_FILE="${PRJ_DIR}/logs/${RUN_NAME}.log"
export CKPT_DIR="${PRJ_DIR}/checkpoints/${RUN_NAME}"



uv run accelerate launch ../train.py \
    --dataset_path "/data/hjy/datasets/better_dataset4" \
    --prop_list C11 C12 C13 C22 C23 C33 \
    --width 128 \
    --height 128 \
    --channels 1 \
    --patch_size 16 \
    --d_model 768 \
    --n_layers 6 \
    --n_heads 6 \
    --dropout 0.1 \
    --output_dir "${CKPT_DIR}" \
    --dataloader_num_workers 8 \
    --num_train_epochs 100 \
    --per_device_train_batch_size 256 \
    --per_device_eval_batch_size 512 \
    --bf16 True \
    --learning_rate 1e-4 \
    --torch_compile True \
    --weight_decay 1e-4 \
    --lr_scheduler_type "cosine" \
    --warmup_ratio 0.1 \
    --logging_steps 50 \
    --eval_strategy "steps" \
    --eval_steps 500 \
    --save_strategy "steps" \
    --save_steps 500 \
    --save_total_limit 5 \
    --load_best_model_at_end True \
    --metric_for_best_model "eval_loss" \
    --report_to "tensorboard" \
    --remove_unused_columns False \
    > "${LOG_FILE}" 2>&1