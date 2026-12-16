#!/bin/bash
# Parallel launch for ReactionDiffusion1D nu=0.01 rho=20 RL optimizer chain.

SCRIPT="experiments/Reaction/reaction_diffusion_chain_expand_set.py"


NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)

echo "Detected GPUs: $NUM_GPUS"

if [ "$NUM_GPUS" -eq 0 ]; then
    echo "No CUDA device found. Exiting."
    exit 1
fi

if [ "$NUM_GPUS" -eq 1 ]; then
    echo "Starting 2 processes on GPU 0..."
    CUDA_VISIBLE_DEVICES=0 python "$SCRIPT" --name reaction_diffusion_gpu0_a &
    pid1=$!
    CUDA_VISIBLE_DEVICES=0 python "$SCRIPT" --name reaction_diffusion_gpu0_b &
    pid2=$!
elif [ "$NUM_GPUS" -ge 2 ]; then
    echo "Starting 1 process on each of the first 2 GPUs..."
    CUDA_VISIBLE_DEVICES=0 python "$SCRIPT" --name reaction_diffusion_gpu0 &
    pid1=$!
    CUDA_VISIBLE_DEVICES=1 python "$SCRIPT" --name reaction_diffusion_gpu1 &
    pid2=$!
else
    echo "Unexpected GPU count: $NUM_GPUS"
    exit 1
fi

status=0
wait "$pid1" || status=1
wait "$pid2" || status=1
echo "All processes finished."
exit "$status"
