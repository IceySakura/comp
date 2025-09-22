# LLaMA-1B, GaLore-Adam, 8 A100, 1 Node
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

CUDA_VISIBLE_DEVICES=1,2,3  torchrun --standalone --nproc_per_node 2 /home/kba/huawei/torchrun_ds_main.py \
    --model_config configs/llama_60m.json \
    --lr 0.0025 \
    --galore_scale 0.25 \
    --rank 1024 \
    --update_proj_gap 200 \
    --batch_size 1 \
    --total_batch_size 2 \
    --num_training_steps 1000 \
    --warmup_steps 100 \
    --weight_decay 0 \
    --dtype float32 \
    --eval_every 1000 \
    --optimizer adam \
    --save_dir checkpoints/llama_1b_${lr}_${TIMESTAMP} 