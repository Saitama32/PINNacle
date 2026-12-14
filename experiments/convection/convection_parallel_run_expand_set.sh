#!/bin/bash
# Automatic launch of convection_chain.py with GPU distribution

SCRIPT="experiments/convection/convection_chain_expand_set.py"

LOG_KEY="true"
EXP_KEY_1="7cb70254b82349c48ee19af951694f3d"
STEP_1=1000
EXP_KEY_2="bc6c3529542b415c885b06c2265ff1ea"
STEP_2=1000
SEEDS_1=""
SEEDS_2=""
BETA_1=50.0
BETA_2=50.0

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
        --beta-1)
            BETA_1="$2"
            shift 2
            ;;
        --beta-2)
            BETA_2="$2"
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
echo "log_key: $LOG_KEY"
echo "exp_key_1: $EXP_KEY_1"
echo "exp_key_2: $EXP_KEY_2"
echo "step_1: $STEP_1"
echo "step_2: $STEP_2"
echo "seeds_1: $SEEDS_1"
echo "seeds_2: $SEEDS_2"
echo "beta_1: $BETA_1"
echo "beta_2: $BETA_2"

if [ "$NUM_GPUS" -eq 0 ]; then
    echo "No CUDA devices found. Exiting."
    exit 1
fi

if [ "$NUM_GPUS" -eq 1 ]; then
    echo "Launching 2 processes on a single GPU..."
    CUDA_VISIBLE_DEVICES=0 python "$SCRIPT" --log_key "$LOG_KEY" --exp_key "$EXP_KEY_1" --model_step "$STEP_1" --beta "$BETA_1" --seeds "$SEEDS_1" &
    CUDA_VISIBLE_DEVICES=0 python "$SCRIPT" --log_key "$LOG_KEY" --exp_key "$EXP_KEY_2" --model_step "$STEP_2" --beta "$BETA_2" --seeds "$SEEDS_2" &
else
    echo "Launching one process per GPU on first two GPUs..."
    CUDA_VISIBLE_DEVICES=0 python "$SCRIPT" --log_key "$LOG_KEY" --exp_key "$EXP_KEY_1" --model_step "$STEP_1" --beta "$BETA_1" --seeds "$SEEDS_1" &
    CUDA_VISIBLE_DEVICES=1 python "$SCRIPT" --log_key "$LOG_KEY" --exp_key "$EXP_KEY_2" --model_step "$STEP_2" --beta "$BETA_2" --seeds "$SEEDS_2" &
fi

wait
echo "All processes finished."
