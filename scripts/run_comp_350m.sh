#!/bin/bash
#
# CoMP: 350M LLaMA 模型训练脚本
#
# 配置说明:
#   - 模型: 350M 参数 (24层, hidden_size=1024)
#   - Token 数: ~7B (350M * 20 = 7B tokens)
#   - 训练步数: 60000 (total_batch_size=512, seq_len=1024 → 512*1024*60000 ≈ 31B tokens 看到的)
#   - Stage1: 5000 steps/epoch, 简化采样 (4个计划)
#   - Stage2: batch-level 性能采样

set -e

# 时间戳
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# GPU 数量
NGPUS=${NGPUS:-4}

# 基础配置
MODEL_CONFIG="configs/llama_350m.json"
SAVE_DIR="checkpoints/comp_350m_${TIMESTAMP}"

# 训练超参数 (与原 codebase 一致)
LR=0.01
BATCH_SIZE=128
TOTAL_BATCH_SIZE=512
NUM_STEPS=60000
WARMUP_STEPS=6000
WEIGHT_DECAY=0

# CoMP 配置
STEPS_PER_EPOCH=5000    # 每个伪 epoch 的步数
LOSS_THRESHOLD=1.01     # 收敛阈值 (101%)

echo "============================================"
echo "CoMP Training: LLaMA 350M"
echo "============================================"
echo "GPUs: ${NGPUS}"
echo "Save dir: ${SAVE_DIR}"
echo "Steps per epoch: ${STEPS_PER_EPOCH}"
echo "Loss threshold: ${LOSS_THRESHOLD}"
echo "============================================"

torchrun --standalone --nproc_per_node ${NGPUS} comp_train.py \
    --model_config ${MODEL_CONFIG} \
    --lr ${LR} \
    --batch_size ${BATCH_SIZE} \
    --total_batch_size ${TOTAL_BATCH_SIZE} \
    --num_training_steps ${NUM_STEPS} \
    --warmup_steps ${WARMUP_STEPS} \
    --weight_decay ${WEIGHT_DECAY} \
    --dtype bfloat16 \
    --steps_per_epoch ${STEPS_PER_EPOCH} \
    --loss_threshold ${LOSS_THRESHOLD} \
    --save_dir ${SAVE_DIR} \
    --eval_every 1000 \
    --save_every 5000 \
    --log_every 100

echo "Training complete! Results saved to ${SAVE_DIR}"
