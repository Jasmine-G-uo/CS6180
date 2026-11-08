#!/bin/bash
# Submit all 13 training runs of HW2. Run from inside the moe_homework dir.
# The installed PyTorch does not support P100 GPUs, so ask for a V100 explicitly.
G="--gres=gpu:v100-sxm2:1 --mem=16G --cpus-per-task=2"

# dense baseline (one MLP per layer, same as one expert of E=4, k=1)
sbatch $G -J dense run.sh --num_experts 1 --top_k 1 --log_dir logs/dense

# Q2: E=4, k=1 with different null_expert_bias b (seed 0)
sbatch $G -J e4k1 run.sh --num_experts 4 --top_k 1 --expert_hidden 3072 --log_dir logs/e4k1
for b in 1 3 10 30 100; do
  sbatch $G -J e4k1_b$b run.sh --num_experts 4 --top_k 1 --expert_hidden 3072 \
    --null_expert_bias $b.0 --log_dir logs/e4k1_b$b
done

# Q2: repeat b = 0, 1, 10 with seed 1 to estimate the run-to-run noise
for b in 0 1 10; do
  sbatch $G -J e4k1_b${b}_s1 run.sh --num_experts 4 --top_k 1 --expert_hidden 3072 \
    --null_expert_bias $b.0 --seed 1 --log_dir logs/e4k1_b${b}_seed1
done

# Q4: same total and active parameters (E*h = 12288, k*h = 3072), b = 0
sbatch $G -J e8k2 run.sh --num_experts 8 --top_k 2 --expert_hidden 1536 --log_dir logs/e8k2
sbatch $G -J e16k4 run.sh --num_experts 16 --top_k 4 --expert_hidden 768 \
  --device_batch_size 16 --log_dir logs/e16k4
sbatch $G -J e32k8 run.sh --num_experts 32 --top_k 8 --expert_hidden 384 \
  --device_batch_size 16 --log_dir logs/e32k8
