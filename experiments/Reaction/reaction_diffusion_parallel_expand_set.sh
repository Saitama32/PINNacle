#!/bin/bash
# Parallel launch for ReactionDiffusion1D nu=0.01 rho=20 RL optimizer chain.

SCRIPT="experiments/Reaction/reaction_diffusion_chain_expand_set.py"
RUN_SEED_0="${RUN_SEED_0:-1234}"
RUN_SEED_1="${RUN_SEED_1:-1235}"

NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)

echo "Detected GPUs: $NUM_GPUS"

if [ "$NUM_GPUS" -eq 0 ]; then
    echo "No CUDA device found. Exiting."
    exit 1
fi

if [ "$NUM_GPUS" -eq 1 ]; then
    echo "Starting 2 processes on GPU 0 with seeds $RUN_SEED_0 and $RUN_SEED_1..."
    CUDA_VISIBLE_DEVICES=0 python "$SCRIPT" "$@" --seed "$RUN_SEED_0" &
    CUDA_VISIBLE_DEVICES=0 python "$SCRIPT" "$@" --seed "$RUN_SEED_1" &
elif [ "$NUM_GPUS" -ge 2 ]; then
    echo "Starting 1 process on each of the first 2 GPUs with seeds $RUN_SEED_0 and $RUN_SEED_1..."
    CUDA_VISIBLE_DEVICES=0 python "$SCRIPT" "$@" --seed "$RUN_SEED_0" &
    CUDA_VISIBLE_DEVICES=1 python "$SCRIPT" "$@" --seed "$RUN_SEED_1" &
else
    echo "Unexpected GPU count: $NUM_GPUS"
    exit 1
fi

wait
echo "All processes finished."
