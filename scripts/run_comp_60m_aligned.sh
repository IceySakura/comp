#!/bin/bash
# CoMP Baseline - 对齐论文 60M 设置
# 
# 用法:
#   bash run_comp_60m_aligned.sh                    # 不启用 wandb
#   USE_WANDB=true bash run_comp_60m_aligned.sh    # 启用 wandb
#
# 论文设置 (from Table 7 & 8):
#   - Training Tokens: 1.3B, Seq: 256, Batch: 512, LR: 2E-3, Cosine

set -e

cd /home/comp/Mixed-precision_Training

# 激活 conda 环境
eval "$(/home/mix_pre/miniconda3/bin/conda shell.bash hook)"
conda activate comp

# 设置 HuggingFace 镜像
export HF_ENDPOINT=https://hf-mirror.com

# Wandb 配置 (设置 USE_WANDB=true 启用)
USE_WANDB=${USE_WANDB:-false}
WANDB_PROJECT="mixed-precision-training"

WANDB_ARGS=""
if [ "${USE_WANDB}" = "true" ]; then
    WANDB_ARGS="--wandb --wandb_project ${WANDB_PROJECT}"
    echo "Wandb enabled: project=${WANDB_PROJECT}"
fi

# 数据路径配置
LOCAL_DATA=${LOCAL_DATA:-""}
LOCAL_DATA_FILE="/home/comp/Mixed-precision_Training/data/c4_local/train.jsonl"
TOKENIZED_DATA_DIR="/home/comp/Mixed-precision_Training/data/c4_local/tokenized"

# 数据加载优先级: tokenized > local > remote
DATA_ARGS=""
if [ -d "${TOKENIZED_DATA_DIR}" ]; then
    DATA_ARGS="--tokenized_data ${TOKENIZED_DATA_DIR}"
    echo "Using PRE-TOKENIZED data: ${TOKENIZED_DATA_DIR} (fastest)"
elif [ -n "${LOCAL_DATA}" ] && [ -f "${LOCAL_DATA}" ]; then
    DATA_ARGS="--local_data ${LOCAL_DATA}"
    echo "Using LOCAL data: ${LOCAL_DATA}"
elif [ -f "${LOCAL_DATA_FILE}" ]; then
    DATA_ARGS="--local_data ${LOCAL_DATA_FILE}"
    echo "Using LOCAL data: ${LOCAL_DATA_FILE}"
else
    echo "Using REMOTE data: allenai/c4 (streaming)"
fi

echo "=========================================="
echo "CoMP Mixed-Precision Training"
echo "Model: LLaMA-60M"
echo "Precision: FP16/FP32 (static, operator-wise)"
echo "=========================================="

# 8 卡 H100 分布式训练
torchrun --standalone --nproc_per_node 8 comp_train.py \
    --model_config configs/llama_60m.json \
    --dataset_name allenai/c4 \
    --dataset_config en \
    ${DATA_ARGS} \
    --max_length 256 \
    --lr 0.002 \
    --weight_decay 0.0 \
    --batch_size 64 \
    --total_batch_size 512 \
    --num_training_steps 10000 \
    --warmup_steps 1000 \
    --scheduler cosine \
    --min_lr_ratio 0.1 \
    --dtype bfloat16 \
    --steps_per_epoch 500 \
    --loss_threshold 1.01 \
    --eval_every 500 \
    --save_every 2000 \
    --log_every 100 \
    --save_dir checkpoints/comp_60m_aligned \
    ${WANDB_ARGS} \
    "$@"

echo "Training complete!"
