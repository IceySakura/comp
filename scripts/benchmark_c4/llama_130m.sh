# LLaMA-130M, GaLore-Adam, 1 A100, 1 Node
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
lr=0.0025
dtype=float32
quant_bits=8

torchrun --standalone --nproc_per_node 4 torchrun_main.py \
    --model_config configs/llama_130m.json \
    --lr "$lr" \
    --galore_scale 0.25 \
    --rank 128 \
    --update_proj_gap 200 \
    --batch_size 32 \
    --total_batch_size 512 \
    --num_training_steps 10000 \
    --warmup_steps 1000 \
    --weight_decay 0 \
    --quant_bits "$quant_bits" \
    --dtype "$dtype" \
    --eval_every 500 \
    --optimizer adam \
    --save_dir checkpoints/llama_130m_lr_${lr}_dtype_${dtype}_quantBits_${quant_bits}_${TIMESTAMP}