#!/bin/bash
# Auto-run RL chain and distribute jobs across available GPUs.

SCRIPT="experiments/HeatConductivity/heat2d_multiscale_chain.py"

LOG_KEY_FOR_NEW_STATE="true"
EXP_KEY_1="7cb70254b82349c48ee19af951694f3d"
STEP_1=2002
EXP_KEY_2="88a05788e04e476c9d235767fc924def"
STEP_2=2000
SEEDS_1=""
SEEDS_2=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --exp-key-1)
            EXP_KEY_1="$2"
            shift 2
            ;;
        --exp-key-2)
            EXP_KEY_2="$2"
            shift 2
            ;;
        --exp-key)
            EXP_KEY_1="$2"
            EXP_KEY_2="$2"
            shift 2
            ;;
        --step-1)
            STEP_1="$2"
            shift 2
            ;;
        --step-2)
            STEP_2="$2"
            shift 2
            ;;
        --seeds-1)
            SEEDS_1="$2"
            shift 2
            ;;
        --seeds-2)
            SEEDS_2="$2"
            shift 2
            ;;
        --seeds)
            SEEDS_1="$2"
            SEEDS_2="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1"
            exit 1
            ;;
    esac
done


# Detect available GPUs
NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)

echo "Detected GPUs: $NUM_GPUS"
echo "log_key: $LOG_KEY_FOR_NEW_STATE"
echo "exp_key_1: $EXP_KEY_1"
echo "exp_key_2: $EXP_KEY_2"
echo "step_1: $STEP_1"
echo "step_2: $STEP_2"
echo "seeds_1: $SEEDS_1"
echo "seeds_2: $SEEDS_2"

if [ "$NUM_GPUS" -eq 0 ]; then
    echo "No CUDA devices found. Exiting."
    exit 1
fi

if [ "$NUM_GPUS" -eq 1 ]; then
    echo "Launching 2 processes on a single GPU..."
    CUDA_VISIBLE_DEVICES=0 python "$SCRIPT" --log_key_for_new_state "$LOG_KEY_FOR_NEW_STATE" --exp_key "$EXP_KEY_1" --model_step "$STEP_1" --seeds "$SEEDS_1" &
    CUDA_VISIBLE_DEVICES=0 python "$SCRIPT" --log_key_for_new_state "$LOG_KEY_FOR_NEW_STATE" --exp_key "$EXP_KEY_2" --model_step "$STEP_2" --seeds "$SEEDS_2" &
else
    echo "Launching one process per GPU on first two GPUs..."
    CUDA_VISIBLE_DEVICES=0 python "$SCRIPT" --log_key_for_new_state "$LOG_KEY_FOR_NEW_STATE" --exp_key "$EXP_KEY_1" --model_step "$STEP_1" --seeds "$SEEDS_1" &
    CUDA_VISIBLE_DEVICES=1 python "$SCRIPT" --log_key_for_new_state "$LOG_KEY_FOR_NEW_STATE" --exp_key "$EXP_KEY_2" --model_step "$STEP_2" --seeds "$SEEDS_2" &
fi

wait
echo "All processes finished."
