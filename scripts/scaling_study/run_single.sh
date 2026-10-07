#!/usr/bin/env bash
# Run one cell of the scaling study.
#
# Usage:
#   ./scripts/scaling_study/run_single.sh --model 125m --data 1500M --epochs 4 [OPTIONS]
#
# Required:
#   --model           Model size (a key of MODEL_CONFIGS in dcscaling/train/models.py)
#   --data            Unique-token budget (a key of DATA_BUDGETS in config.sh)
#   --epochs          Passes over the budget (the study uses 1, 2, 4, 8, 12, 16)
#
# Optional:
#   --dataset         fineweb (default) or fineweb_edu; picks the cached subset
#   --weight_decay    AdamW weight decay (default 0.1)
#   --grad_accum      Split each 128-sequence batch into this many micro-batches (default 1)
#   --gpu             Pin the run to this GPU (default: whatever the environment gives)
#   --wandb_prefix    Prefix for the W&B run name
#   --no_wandb        Do not log to Weights & Biases
#   --dry-run         Print the command to stdout without executing it

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"
PROJECT_ROOT="$(get_project_root)"

MODEL_SIZE=""
DATA_BUDGET=""
EPOCHS=""
DATASET="fineweb"
GPU_ID=""
WEIGHT_DECAY="$DEFAULT_WEIGHT_DECAY"
WANDB_PREFIX=""
USE_WANDB=true
GRAD_ACCUM=1
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --model)          MODEL_SIZE="$2";          shift 2 ;;
        --data)           DATA_BUDGET="$2";         shift 2 ;;
        --epochs)         EPOCHS="$2";              shift 2 ;;
        --dataset)        DATASET="$2";             shift 2 ;;
        --gpu)            GPU_ID="$2";              shift 2 ;;
        --wandb_prefix)   WANDB_PREFIX="$2";        shift 2 ;;
        --no_wandb)       USE_WANDB=false;          shift ;;
        --weight_decay)   WEIGHT_DECAY="$2";        shift 2 ;;
        --grad_accum)     GRAD_ACCUM="$2";          shift 2 ;;
        --dry-run)        DRY_RUN=true;             shift ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [ -z "$MODEL_SIZE" ] || [ -z "$DATA_BUDGET" ] || [ -z "$EPOCHS" ]; then
    echo "Error: --model, --data, and --epochs are required" >&2
    echo "Usage: $0 --model 125m --data 1500M --epochs 4" >&2
    exit 1
fi

UNIQUE_TOKENS="${DATA_BUDGETS[$DATA_BUDGET]:-}"
if [ -z "$UNIQUE_TOKENS" ]; then
    echo "Error: Invalid data budget '$DATA_BUDGET'. Valid: ${!DATA_BUDGETS[*]}" >&2
    exit 1
fi
check_number "$WEIGHT_DECAY" || exit 1
if ! [[ "$GRAD_ACCUM" =~ ^[1-9][0-9]*$ ]] || (( BATCH_SEQUENCES % GRAD_ACCUM )); then
    echo "Error: --grad_accum must divide $BATCH_SEQUENCES, got '$GRAD_ACCUM'" >&2
    exit 1
fi
BATCH_SIZE=$(( BATCH_SEQUENCES / GRAD_ACCUM ))

OUTPUT_DIR="$(build_output_dir "$MODEL_SIZE" "$DATA_BUDGET" "$EPOCHS" "$WEIGHT_DECAY" "$DATASET")"
WANDB_NAME="${WANDB_PREFIX}$(build_wandb_name "$MODEL_SIZE" "$DATA_BUDGET" "$EPOCHS" "$WEIGHT_DECAY" "$DATASET")"

# Every hyperparameter is passed explicitly so the command is a complete record,
# and it starts by changing to the repository root so it runs from anywhere.
CMD="cd $(printf %q "$PROJECT_ROOT") && "
[ -n "$GPU_ID" ] && CMD+="CUDA_VISIBLE_DEVICES=$GPU_ID "
CMD+="python -m dcscaling.train.trainer"
CMD+=" --model_size $MODEL_SIZE"
CMD+=" --max_length $SEQ_LEN"
CMD+=" --batch_size $BATCH_SIZE"
CMD+=" --gradient_accumulation_steps $GRAD_ACCUM"
CMD+=" --learning_rate $LEARNING_RATE"
CMD+=" --weight_decay $WEIGHT_DECAY"
CMD+=" --warmup_ratio $WARMUP_RATIO"
CMD+=" --mixed_precision $MIXED_PRECISION"
CMD+=" --unique_token_budget $UNIQUE_TOKENS"
CMD+=" --num_repeats $EPOCHS"
CMD+=" --cached_data_dir ${CACHED_DATA_BASE}/${DATASET}/${DATA_BUDGET}"
CMD+=" --auto_resume"
CMD+=" --output_dir $OUTPUT_DIR"
if $USE_WANDB; then
    CMD+=" --wandb_project $WANDB_PROJECT --wandb_name $WANDB_NAME"
else
    CMD+=" --wandb_project ''"
fi

# The banner goes to stderr so that under --dry-run stdout carries nothing but
# the command itself, one per line, ready to pipe into a scheduler or xargs.
{
echo "=================================================="
echo "Scaling Study Experiment"
echo "  Model:          $MODEL_SIZE"
echo "  Dataset:        $DATASET"
echo "  Data:           $DATA_BUDGET ($UNIQUE_TOKENS tokens)"
echo "  Epochs:         $EPOCHS"
echo "  Weight Decay:   $WEIGHT_DECAY"
echo "  Output:         $OUTPUT_DIR"
echo "  W&B:            $($USE_WANDB && echo "$WANDB_NAME" || echo off)"
echo "=================================================="
} >&2

if $DRY_RUN; then
    echo "$CMD"
    exit 0
fi

cd "$PROJECT_ROOT"
mkdir -p "$OUTPUT_DIR"
eval "$CMD"

echo "Experiment complete: $MODEL_SIZE dc$DATA_BUDGET ${EPOCHS}ep" >&2
