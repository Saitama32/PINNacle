#!/bin/bash
# PB 2D + Heat 2D-CG transfer experiment, two independent seeds.

SCRIPT="experiments/optimization_multi_pde/poisson2d_heat2d_cg_transfer_chain.py"
RUN_SEED_0="${RUN_SEED_0:-1234}"
RUN_SEED_1="${RUN_SEED_1:-1235}"

if [ "$RUN_SEED_0" = "$RUN_SEED_1" ]; then
    echo "RUN_SEED_0 and RUN_SEED_1 must be different."
    exit 1
fi

if [ ! -f "$SCRIPT" ]; then
    echo "Experiment entrypoint not found: $SCRIPT"
    exit 1
fi

NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
echo "Detected GPUs: $NUM_GPUS"

if [ "$NUM_GPUS" -eq 0 ]; then
    echo "No CUDA device found. Exiting."
    exit 1
elif [ "$NUM_GPUS" -eq 1 ]; then
    CUDA_VISIBLE_DEVICES=0 python "$SCRIPT" "$@" --seed "$RUN_SEED_0" &
    PID_0=$!
    # CUDA_VISIBLE_DEVICES=0 python "$SCRIPT" "$@" --seed "$RUN_SEED_1" &
    # PID_1=$!
else
    CUDA_VISIBLE_DEVICES=0 python "$SCRIPT" "$@" --seed "$RUN_SEED_0" &
    PID_0=$!
    # CUDA_VISIBLE_DEVICES=1 python "$SCRIPT" "$@" --seed "$RUN_SEED_1" &
    # PID_1=$!
fi

STATUS=0
wait "$PID_0" || STATUS=$?
wait "$PID_1" || STATUS=$?
exit "$STATUS"
