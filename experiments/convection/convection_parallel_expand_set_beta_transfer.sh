#!/bin/bash
# Parallel launch for the Convection1D beta=40/60 multi-task RL chain.

SCRIPT="experiments/convection/convection_chain_expand_set_beta_transfer.py"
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
fi

if [ "$NUM_GPUS" -eq 1 ]; then
    echo "Starting 2 processes on GPU 0 with seeds $RUN_SEED_0 and $RUN_SEED_1..."
    CUDA_VISIBLE_DEVICES=0 python "$SCRIPT" "$@" --seed "$RUN_SEED_0" &
    PID_0=$!
    CUDA_VISIBLE_DEVICES=0 python "$SCRIPT" "$@" --seed "$RUN_SEED_1" &
    PID_1=$!
elif [ "$NUM_GPUS" -ge 2 ]; then
    echo "Starting 1 process on each of the first 2 GPUs with seeds $RUN_SEED_0 and $RUN_SEED_1..."
    CUDA_VISIBLE_DEVICES=0 python "$SCRIPT" "$@" --seed "$RUN_SEED_0" &
    PID_0=$!
    CUDA_VISIBLE_DEVICES=1 python "$SCRIPT" "$@" --seed "$RUN_SEED_1" &
    PID_1=$!
else
    echo "Unexpected GPU count: $NUM_GPUS"
    exit 1
fi

STATUS=0
wait "$PID_0" || STATUS=$?
wait "$PID_1" || STATUS=$?
if [ "$STATUS" -ne 0 ]; then
    echo "At least one experiment process failed with status $STATUS."
    exit "$STATUS"
fi
echo "All processes finished."
