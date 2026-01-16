#!/bin/bash
# CoMP 快速测试脚本 - 60M 模型，8 卡 H100

cd /home/comp/Mixed-precision_Training

# 8 卡分布式训练
torchrun --standalone --nproc_per_node 8 comp_train.py \
    --model_config configs/llama_60m.json \
    --lr 0.001 \
    --batch_size 16 \
    --total_batch_size 128 \
    --num_training_steps 200 \
    --warmup_steps 20 \
    --steps_per_epoch 50 \
    --eval_every 50 \
    --save_every 100 \
    --log_every 10 \
    --save_dir checkpoints/test_60m \
    --skip_stage2
