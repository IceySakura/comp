TIMESTAMP=$(date +%Y%m%d_%H%M%S)
lr=0.0025
dtype=bfloat16
quant_bits_high=8
quant_bits_low=6
dynamic_quant=True

torchrun --standalone --nproc_per_node 4 torchrun_main2.py \
    --model_config configs/llama_130m.json \
    --lr "$lr" \
    --galore_scale 0.25 \
    --rank 128 \
    --update_proj_gap 200 \
    --batch_size 128 \
    --total_batch_size 512 \
    --num_training_steps 20000 \
    --warmup_steps 2000 \
    --weight_decay 0 \
    --dynamic_quant "$dynamic_quant" \
    --bits_high "$quant_bits_high" \
    --bits_low "$quant_bits_low" \
    --dtype "$dtype" \
    --eval_every 500 \
    --optimizer adam \
    --save_dir checkpoints/0718_llama_130m_lr_${lr}_dtype_${dtype}_quantBitsHigh_${quant_bits_high}_quantBitsLow_${quant_bits_low}_${TIMESTAMP}_3.0_1.0
    
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
lr=0.0025
dtype=bfloat16
quant_bits_high=8
quant_bits_low=8
dynamic_quant=True

torchrun --standalone --nproc_per_node 4 torchrun_main2.py \
    --model_config configs/llama_130m.json \
    --lr "$lr" \
    --galore_scale 0.25 \
    --rank 128 \
    --update_proj_gap 200 \
    --batch_size 128 \
    --total_batch_size 512 \
    --num_training_steps 20000 \
    --warmup_steps 2000 \
    --weight_decay 0 \
    --dynamic_quant "$dynamic_quant" \
    --bits_high "$quant_bits_high" \
    --bits_low "$quant_bits_low" \
    --dtype "$dtype" \
    --eval_every 500 \
    --optimizer adam \
    --save_dir checkpoints/0718_llama_130m_lr_${lr}_dtype_${dtype}_quantBitsHigh_${quant_bits_high}_quantBitsLow_${quant_bits_low}_${TIMESTAMP}_3.0_1.0

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
lr=0.0025
dtype=bfloat16
quant_bits_high=16
quant_bits_low=8
dynamic_quant=True

torchrun --standalone --nproc_per_node 4 torchrun_main2.py \
    --model_config configs/llama_130m.json \
    --lr "$lr" \
    --galore_scale 0.25 \
    --rank 128 \
    --update_proj_gap 200 \
    --batch_size 128 \
    --total_batch_size 512 \
    --num_training_steps 20000 \
    --warmup_steps 2000 \
    --weight_decay 0 \
    --dynamic_quant "$dynamic_quant" \
    --bits_high "$quant_bits_high" \
    --bits_low "$quant_bits_low" \
    --dtype "$dtype" \
    --eval_every 500 \
    --optimizer adam \
    --save_dir checkpoints/0718_llama_130m_lr_${lr}_dtype_${dtype}_quantBitsHigh_${quant_bits_high}_quantBitsLow_${quant_bits_low}_${TIMESTAMP}_3.0_1.0

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
lr=0.0025
dtype=bfloat16
quant_bits_high=16
quant_bits_low=16
dynamic_quant=True

torchrun --standalone --nproc_per_node 4 torchrun_main2.py \
    --model_config configs/llama_130m.json \
    --lr "$lr" \
    --galore_scale 0.25 \
    --rank 128 \
    --update_proj_gap 200 \
    --batch_size 128 \
    --total_batch_size 512 \
    --num_training_steps 20000 \
    --warmup_steps 2000 \
    --weight_decay 0 \
    --dynamic_quant "$dynamic_quant" \
    --bits_high "$quant_bits_high" \
    --bits_low "$quant_bits_low" \
    --dtype "$dtype" \
    --eval_every 500 \
    --optimizer adam \
    --save_dir checkpoints/0718_llama_130m_lr_${lr}_dtype_${dtype}_quantBitsHigh_${quant_bits_high}_quantBitsLow_${quant_bits_low}_${TIMESTAMP}_3.0_1.0


TIMESTAMP=$(date +%Y%m%d_%H%M%S)
lr=0.0025
dtype=bfloat16
quant_bits_high=4
quant_bits_low=4
dynamic_quant=True

torchrun --standalone --nproc_per_node 4 torchrun_main2.py \
    --model_config configs/llama_130m.json \
    --lr "$lr" \
    --galore_scale 0.25 \
    --rank 128 \
    --update_proj_gap 200 \
    --batch_size 128 \
    --total_batch_size 512 \
    --num_training_steps 20000 \
    --warmup_steps 2000 \
    --weight_decay 0 \
    --dynamic_quant "$dynamic_quant" \
    --bits_high "$quant_bits_high" \
    --bits_low "$quant_bits_low" \
    --dtype "$dtype" \
    --eval_every 500 \
    --optimizer adam \
    --save_dir checkpoints/0718_llama_130m_lr_${lr}_dtype_${dtype}_quantBitsHigh_${quant_bits_high}_quantBitsLow_${quant_bits_low}_${TIMESTAMP}_3.0_1.0

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
lr=0.0025
dtype=bfloat16
quant_bits_high=8
quant_bits_low=4
dynamic_quant=True

torchrun --standalone --nproc_per_node 4 torchrun_main2.py \
    --model_config configs/llama_130m.json \
    --lr "$lr" \
    --galore_scale 0.25 \
    --rank 128 \
    --update_proj_gap 200 \
    --batch_size 128 \
    --total_batch_size 512 \
    --num_training_steps 20000 \
    --warmup_steps 2000 \
    --weight_decay 0 \
    --dynamic_quant "$dynamic_quant" \
    --bits_high "$quant_bits_high" \
    --bits_low "$quant_bits_low" \
    --dtype "$dtype" \
    --eval_every 500 \
    --optimizer adam \
    --save_dir checkpoints/0718_llama_130m_lr_${lr}_dtype_${dtype}_quantBitsHigh_${quant_bits_high}_quantBitsLow_${quant_bits_low}_${TIMESTAMP}_3.0_1.0


TIMESTAMP=$(date +%Y%m%d_%H%M%S)
lr=0.0025
dtype=bfloat16
quant_bits_high=8
quant_bits_low=8
dynamic_quant=True

torchrun --standalone --nproc_per_node 4 torchrun_main.py \
    --model_config configs/llama_130m.json \
    --lr "$lr" \
    --galore_scale 0.25 \
    --rank 128 \
    --update_proj_gap 200 \
    --batch_size 128 \
    --total_batch_size 512 \
    --num_training_steps 20000 \
    --warmup_steps 2000 \
    --weight_decay 0 \
    --dynamic_quant "$dynamic_quant" \
    --bits_high "$quant_bits_high" \
    --bits_low "$quant_bits_low" \
    --dtype "$dtype" \
    --eval_every 500 \
    --optimizer adam \
    --save_dir checkpoints/0718_llama_130m_lr_${lr}_dtype_${dtype}_quantBitsHigh_${quant_bits_high}_quantBitsLow_${quant_bits_low}_${TIMESTAMP}_2.0_0.5
    
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
lr=0.0025
dtype=bfloat16
quant_bits_high=8
quant_bits_low=6
dynamic_quant=True

torchrun --standalone --nproc_per_node 4 torchrun_main.py \
    --model_config configs/llama_130m.json \
    --lr "$lr" \
    --galore_scale 0.25 \
    --rank 128 \
    --update_proj_gap 200 \
    --batch_size 128 \
    --total_batch_size 512 \
    --num_training_steps 20000 \
    --warmup_steps 2000 \
    --weight_decay 0 \
    --dynamic_quant "$dynamic_quant" \
    --bits_high "$quant_bits_high" \
    --bits_low "$quant_bits_low" \
    --dtype "$dtype" \
    --eval_every 500 \
    --optimizer adam \
    --save_dir checkpoints/0718_llama_130m_lr_${lr}_dtype_${dtype}_quantBitsHigh_${quant_bits_high}_quantBitsLow_${quant_bits_low}_${TIMESTAMP}_2.0_0.5

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
lr=0.0025
dtype=bfloat16
quant_bits_high=16
quant_bits_low=8
dynamic_quant=True

torchrun --standalone --nproc_per_node 4 torchrun_main.py \
    --model_config configs/llama_130m.json \
    --lr "$lr" \
    --galore_scale 0.25 \
    --rank 128 \
    --update_proj_gap 200 \
    --batch_size 128 \
    --total_batch_size 512 \
    --num_training_steps 20000 \
    --warmup_steps 2000 \
    --weight_decay 0 \
    --dynamic_quant "$dynamic_quant" \
    --bits_high "$quant_bits_high" \
    --bits_low "$quant_bits_low" \
    --dtype "$dtype" \
    --eval_every 500 \
    --optimizer adam \
    --save_dir checkpoints/0718_llama_130m_lr_${lr}_dtype_${dtype}_quantBitsHigh_${quant_bits_high}_quantBitsLow_${quant_bits_low}_${TIMESTAMP}_2.0_0.5

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
lr=0.0025
dtype=bfloat16
quant_bits_high=16
quant_bits_low=16
dynamic_quant=True

torchrun --standalone --nproc_per_node 4 torchrun_main.py \
    --model_config configs/llama_130m.json \
    --lr "$lr" \
    --galore_scale 0.25 \
    --rank 128 \
    --update_proj_gap 200 \
    --batch_size 128 \
    --total_batch_size 512 \
    --num_training_steps 20000 \
    --warmup_steps 2000 \
    --weight_decay 0 \
    --dynamic_quant "$dynamic_quant" \
    --bits_high "$quant_bits_high" \
    --bits_low "$quant_bits_low" \
    --dtype "$dtype" \
    --eval_every 500 \
    --optimizer adam \
    --save_dir checkpoints/0718_llama_130m_lr_${lr}_dtype_${dtype}_quantBitsHigh_${quant_bits_high}_quantBitsLow_${quant_bits_low}_${TIMESTAMP}_2.0_0.5


TIMESTAMP=$(date +%Y%m%d_%H%M%S)
lr=0.0025
dtype=bfloat16
quant_bits_high=4
quant_bits_low=4
dynamic_quant=True

torchrun --standalone --nproc_per_node 4 torchrun_main.py \
    --model_config configs/llama_130m.json \
    --lr "$lr" \
    --galore_scale 0.25 \
    --rank 128 \
    --update_proj_gap 200 \
    --batch_size 128 \
    --total_batch_size 512 \
    --num_training_steps 20000 \
    --warmup_steps 2000 \
    --weight_decay 0 \
    --dynamic_quant "$dynamic_quant" \
    --bits_high "$quant_bits_high" \
    --bits_low "$quant_bits_low" \
    --dtype "$dtype" \
    --eval_every 500 \
    --optimizer adam \
    --save_dir checkpoints/0718_llama_130m_lr_${lr}_dtype_${dtype}_quantBitsHigh_${quant_bits_high}_quantBitsLow_${quant_bits_low}_${TIMESTAMP}_2.0_0.5

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
lr=0.0025
dtype=bfloat16
quant_bits_high=8
quant_bits_low=4
dynamic_quant=True

torchrun --standalone --nproc_per_node 4 torchrun_main.py \
    --model_config configs/llama_130m.json \
    --lr "$lr" \
    --galore_scale 0.25 \
    --rank 128 \
    --update_proj_gap 200 \
    --batch_size 128 \
    --total_batch_size 512 \
    --num_training_steps 20000 \
    --warmup_steps 2000 \
    --weight_decay 0 \
    --dynamic_quant "$dynamic_quant" \
    --bits_high "$quant_bits_high" \
    --bits_low "$quant_bits_low" \
    --dtype "$dtype" \
    --eval_every 500 \
    --optimizer adam \
    --save_dir checkpoints/0718_llama_130m_lr_${lr}_dtype_${dtype}_quantBitsHigh_${quant_bits_high}_quantBitsLow_${quant_bits_low}_${TIMESTAMP}_2.0_0.5


TIMESTAMP=$(date +%Y%m%d_%H%M%S)
lr=0.0025
dtype=bfloat16
quant_bits_high=8
quant_bits_low=8
dynamic_quant=True

torchrun --standalone --nproc_per_node 4 torchrun_main1.py \
    --model_config configs/llama_130m.json \
    --lr "$lr" \
    --galore_scale 0.25 \
    --rank 128 \
    --update_proj_gap 200 \
    --batch_size 128 \
    --total_batch_size 512 \
    --num_training_steps 20000 \
    --warmup_steps 2000 \
    --weight_decay 0 \
    --dynamic_quant "$dynamic_quant" \
    --bits_high "$quant_bits_high" \
    --bits_low "$quant_bits_low" \
    --dtype "$dtype" \
    --eval_every 500 \
    --optimizer adam \
    --save_dir checkpoints/0718_llama_130m_lr_${lr}_dtype_${dtype}_quantBitsHigh_${quant_bits_high}_quantBitsLow_${quant_bits_low}_${TIMESTAMP}_1.5_0.3
    
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
lr=0.0025
dtype=bfloat16
quant_bits_high=8
quant_bits_low=6
dynamic_quant=True

torchrun --standalone --nproc_per_node 4 torchrun_main1.py \
    --model_config configs/llama_130m.json \
    --lr "$lr" \
    --galore_scale 0.25 \
    --rank 128 \
    --update_proj_gap 200 \
    --batch_size 128 \
    --total_batch_size 512 \
    --num_training_steps 20000 \
    --warmup_steps 2000 \
    --weight_decay 0 \
    --dynamic_quant "$dynamic_quant" \
    --bits_high "$quant_bits_high" \
    --bits_low "$quant_bits_low" \
    --dtype "$dtype" \
    --eval_every 500 \
    --optimizer adam \
    --save_dir checkpoints/0718_llama_130m_lr_${lr}_dtype_${dtype}_quantBitsHigh_${quant_bits_high}_quantBitsLow_${quant_bits_low}_${TIMESTAMP}_1.5_0.3

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
lr=0.0025
dtype=bfloat16
quant_bits_high=16
quant_bits_low=8
dynamic_quant=True

torchrun --standalone --nproc_per_node 4 torchrun_main1.py \
    --model_config configs/llama_130m.json \
    --lr "$lr" \
    --galore_scale 0.25 \
    --rank 128 \
    --update_proj_gap 200 \
    --batch_size 128 \
    --total_batch_size 512 \
    --num_training_steps 20000 \
    --warmup_steps 2000 \
    --weight_decay 0 \
    --dynamic_quant "$dynamic_quant" \
    --bits_high "$quant_bits_high" \
    --bits_low "$quant_bits_low" \
    --dtype "$dtype" \
    --eval_every 500 \
    --optimizer adam \
    --save_dir checkpoints/0718_llama_130m_lr_${lr}_dtype_${dtype}_quantBitsHigh_${quant_bits_high}_quantBitsLow_${quant_bits_low}_${TIMESTAMP}_1.5_0.3

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
lr=0.0025
dtype=bfloat16
quant_bits_high=16
quant_bits_low=16
dynamic_quant=True

torchrun --standalone --nproc_per_node 4 torchrun_main1.py \
    --model_config configs/llama_130m.json \
    --lr "$lr" \
    --galore_scale 0.25 \
    --rank 128 \
    --update_proj_gap 200 \
    --batch_size 128 \
    --total_batch_size 512 \
    --num_training_steps 20000 \
    --warmup_steps 2000 \
    --weight_decay 0 \
    --dynamic_quant "$dynamic_quant" \
    --bits_high "$quant_bits_high" \
    --bits_low "$quant_bits_low" \
    --dtype "$dtype" \
    --eval_every 500 \
    --optimizer adam \
    --save_dir checkpoints/0718_llama_130m_lr_${lr}_dtype_${dtype}_quantBitsHigh_${quant_bits_high}_quantBitsLow_${quant_bits_low}_${TIMESTAMP}_1.5_0.3


TIMESTAMP=$(date +%Y%m%d_%H%M%S)
lr=0.0025
dtype=bfloat16
quant_bits_high=4
quant_bits_low=4
dynamic_quant=True

torchrun --standalone --nproc_per_node 4 torchrun_main1.py \
    --model_config configs/llama_130m.json \
    --lr "$lr" \
    --galore_scale 0.25 \
    --rank 128 \
    --update_proj_gap 200 \
    --batch_size 128 \
    --total_batch_size 512 \
    --num_training_steps 20000 \
    --warmup_steps 2000 \
    --weight_decay 0 \
    --dynamic_quant "$dynamic_quant" \
    --bits_high "$quant_bits_high" \
    --bits_low "$quant_bits_low" \
    --dtype "$dtype" \
    --eval_every 500 \
    --optimizer adam \
    --save_dir checkpoints/0718_llama_130m_lr_${lr}_dtype_${dtype}_quantBitsHigh_${quant_bits_high}_quantBitsLow_${quant_bits_low}_${TIMESTAMP}_1.5_0.3

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
lr=0.0025
dtype=bfloat16
quant_bits_high=8
quant_bits_low=4
dynamic_quant=True

torchrun --standalone --nproc_per_node 4 torchrun_main1.py \
    --model_config configs/llama_130m.json \
    --lr "$lr" \
    --galore_scale 0.25 \
    --rank 128 \
    --update_proj_gap 200 \
    --batch_size 128 \
    --total_batch_size 512 \
    --num_training_steps 20000 \
    --warmup_steps 2000 \
    --weight_decay 0 \
    --dynamic_quant "$dynamic_quant" \
    --bits_high "$quant_bits_high" \
    --bits_low "$quant_bits_low" \
    --dtype "$dtype" \
    --eval_every 500 \
    --optimizer adam \
    --save_dir checkpoints/0718_llama_130m_lr_${lr}_dtype_${dtype}_quantBitsHigh_${quant_bits_high}_quantBitsLow_${quant_bits_low}_${TIMESTAMP}_1.5_0.3

