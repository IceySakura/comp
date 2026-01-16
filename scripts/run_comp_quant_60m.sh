#!/bin/bash
# comp_quant 60M 模型训练脚本
# 使用 4-bit/8-bit 激活量化的 CoMP 训练

set -e

# ============== 配置 ==============
MODE=${1:-comp}  # comp / all_8bit / all_4bit / all_none

MODEL_CONFIG="configs/llama_60m.json"
TOKENIZED_DATA="data/c4_local/tokenized"
SAVE_DIR="checkpoints/comp_quant_60m_${MODE}"

# 训练参数 (对齐论文 Table 1: 60M, 1.1B tokens)
# tokens = batch_size * seq_len * steps = 512 * 256 * 8400 ≈ 1.1B
BATCH_SIZE=32
TOTAL_BATCH_SIZE=512
MAX_LENGTH=256
LR=2e-3                    # 论文设置: 2E-3
WEIGHT_DECAY=0.0
WARMUP_STEPS=1000
NUM_TRAINING_STEPS=8400    # 1.1B tokens / (512 * 256) ≈ 8400
SCHEDULER=cosine
MIN_LR_RATIO=0.1

# Stage1 参数 (仅 mode=comp 时有效)
# 模拟 Post-training 前 500 步，使用相同的学习率和 warmup 比例
STEPS_PER_EPOCH=500      # 每套方案跑 500 步
LOSS_THRESHOLD=1.01      # 允许 1% loss 增加

# 日志
LOG_EVERY=50
SAVE_EVERY=5000

# GPU 数量
NGPU=${NGPU:-8}

# ============== 打印配置 ==============
echo "=============================================="
echo "comp_quant Training (4-bit/8-bit)"
echo "=============================================="
echo "Mode: ${MODE}"
echo "Model: ${MODEL_CONFIG}"
echo "Data: ${TOKENIZED_DATA}"
echo "Save: ${SAVE_DIR}"
echo ""
echo "Training:"
echo "  Batch size: ${BATCH_SIZE} x ${NGPU} GPUs"
echo "  Total batch: ${TOTAL_BATCH_SIZE}"
echo "  LR: ${LR}"
echo "  Warmup: ${WARMUP_STEPS} steps"
echo "  Steps: ${NUM_TRAINING_STEPS}"
echo ""
if [ "$MODE" = "comp" ]; then
echo "Stage1 (simulating first ${STEPS_PER_EPOCH} steps of post-training):"
echo "  Steps per plan: ${STEPS_PER_EPOCH}"
echo "  Loss threshold: ${LOSS_THRESHOLD}"
echo "  LR: ${LR} (same as post-training)"
echo "  Warmup ratio: ~12% (same as post-training)"
echo "  Plans: 8bit_baseline, 4bit_all, attn_8bit_mlp_4bit, ..."
fi
echo "=============================================="

# ============== 运行 ==============
torchrun --standalone --nproc_per_node=${NGPU} comp_quant_train.py \
    --model_config ${MODEL_CONFIG} \
    --tokenized_data ${TOKENIZED_DATA} \
    --batch_size ${BATCH_SIZE} \
    --total_batch_size ${TOTAL_BATCH_SIZE} \
    --max_length ${MAX_LENGTH} \
    --lr ${LR} \
    --weight_decay ${WEIGHT_DECAY} \
    --warmup_steps ${WARMUP_STEPS} \
    --num_training_steps ${NUM_TRAINING_STEPS} \
    --scheduler ${SCHEDULER} \
    --min_lr_ratio ${MIN_LR_RATIO} \
    --mode ${MODE} \
    --steps_per_epoch ${STEPS_PER_EPOCH} \
    --loss_threshold ${LOSS_THRESHOLD} \
    --save_dir ${SAVE_DIR} \
    --log_every ${LOG_EVERY} \
    --save_every ${SAVE_EVERY}

echo ""
echo "Training complete! Checkpoints saved to ${SAVE_DIR}"
