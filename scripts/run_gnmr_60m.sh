#!/bin/bash
# GNMR Dynamic Mixed-Precision Training - LLaMA 60M
#
# 基于论文的 GNMR 方法，使用 BF16/FP32 动态混合精度
# 
# 论文参数设置 (Table 2, DeepSeek-style):
#   - 两阶段阈值: 初始 1.5, 主训练 1.1
#   - maxO: 约 25% 层数 (60M 8层 → 2层)
#   - 不使用 Δ-GNMR (gss_increase_threshold=1e9)
#
# 60M 模型配置 (来自论文 Table 7):
#   - Hidden: 512, Intermediate: 1376, Heads: 8, Layers: 8
#   - Training Tokens: 1.3B
#   - LR: 2E-3, Cosine scheduler
#   - Batch: 512, Seq: 256

set -e

cd /home/comp/Mixed-precision_Training

# 激活 conda 环境
eval "$(/home/mix_pre/miniconda3/bin/conda shell.bash hook)"
conda activate comp

# HuggingFace 镜像
export HF_ENDPOINT=https://hf-mirror.com
# 增加数据集下载超时时间
export HF_DATASETS_OFFLINE=0
export HF_HUB_DOWNLOAD_TIMEOUT=300

# 训练参数
MODEL_CONFIG="configs/llama_60m.json"
BATCH_SIZE=64
TOTAL_BATCH_SIZE=512
MAX_LENGTH=256
LR=0.002
WARMUP_STEPS=1000
# 1.3B tokens / 512 batch / 256 seq ≈ 10000 steps
NUM_STEPS=10000

# GNMR 参数 (论文最佳设置)
GSS_THRESHOLD=1.5           # 初始阶段阈值
GSS_THRESHOLD_MAIN=1.1      # 主训练阶段阈值
GSS_INIT_RATIO=0.025        # 初始阶段比例 (2.5%)
GSS_INCREASE_THRESHOLD=1e9  # 不使用 Δ-GNMR
MAX_FP32_LAYERS=2           # 8层 × 25% = 2

# 输出目录
SAVE_DIR="checkpoints/gnmr_60m_$(date +%Y%m%d_%H%M%S)"

# Wandb 配置 (通过环境变量 USE_WANDB=true 启用)
USE_WANDB=${USE_WANDB:-false}
WANDB_PROJECT="mixed-precision-training"
WANDB_RUN_NAME=""  # 留空则自动生成 (gnmr_{model}_{timestamp})

echo "=========================================="
echo "GNMR Dynamic Mixed-Precision Training"
echo "Model: LLaMA-60M"
echo "Precision: FP16/FP32 (dynamic)"
echo "GSS Threshold: ${GSS_THRESHOLD} (init) -> ${GSS_THRESHOLD_MAIN} (main)"
echo "Max FP32 Layers: ${MAX_FP32_LAYERS}"
echo "Save Dir: ${SAVE_DIR}"
echo "=========================================="

# 构建 wandb 参数
WANDB_ARGS=""
if [ "${USE_WANDB}" = "true" ]; then
    WANDB_ARGS="--wandb --wandb_project ${WANDB_PROJECT}"
    if [ -n "${WANDB_RUN_NAME}" ]; then
        WANDB_ARGS="${WANDB_ARGS} --wandb_run_name ${WANDB_RUN_NAME}"
    fi
    echo "Wandb enabled: project=${WANDB_PROJECT}"
fi

# 8 卡分布式训练
torchrun --standalone --nproc_per_node 8 torch_ds_main_1.py \
    --model_config ${MODEL_CONFIG} \
    --batch_size ${BATCH_SIZE} \
    --total_batch_size ${TOTAL_BATCH_SIZE} \
    --max_length ${MAX_LENGTH} \
    --lr ${LR} \
    --scheduler cosine \
    --min_lr_ratio 0.1 \
    --warmup_steps ${WARMUP_STEPS} \
    --num_training_steps ${NUM_STEPS} \
    --dtype float16 \
    --gss_threshold ${GSS_THRESHOLD} \
    --gss_threshold_main ${GSS_THRESHOLD_MAIN} \
    --gss_init_ratio ${GSS_INIT_RATIO} \
    --gss_increase_threshold ${GSS_INCREASE_THRESHOLD} \
    --max_fp32_layers ${MAX_FP32_LAYERS} \
    --grad_clipping 1.0 \
    --save_every 2000 \
    --save_dir ${SAVE_DIR} \
    --name "gnmr_60m" \
    --workers 0 \
    ${WANDB_ARGS}

echo "Training complete! Results saved to ${SAVE_DIR}"
