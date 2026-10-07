#!/usr/bin/env bash
# Enumerate one phase of the scaling grid and run every cell via run_single.sh.
#
# This is the grid the paper reports. Phase 1 is the single-epoch sweep that
# fits the Chinchilla law; Phase 2 repeats a fixed unique-token budget for
# 2/4/8/12/16 epochs to probe overfitting from repetition. Every arm uses the
# same grid; each arm in dcscaling/data/runs.csv is missing a few of its cells,
# so a full rerun fits a slightly different set of runs from the paper's.
#
# Usage:
#   ./scripts/scaling_study/run_sweep.sh --phase 1                       # standard study, lambda=0.1
#   ./scripts/scaling_study/run_sweep.sh --phase 2 --weight-decay 1.0    # weight decay sweep arm
#   ./scripts/scaling_study/run_sweep.sh --phase 1 --dataset fineweb_edu # FineWeb-Edu replication
#   ./scripts/scaling_study/run_sweep.sh --phase 2 --dry-run             # print commands only
#
# Runs are sequential on one GPU (choose it with --gpu); --grad-accum N splits
# each 128-sequence batch into N micro-batches for smaller GPUs. Under --dry-run
# stdout is the bare command list, one grid cell per line, for any job runner.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"

PHASE=""
DATASET="fineweb"
WEIGHT_DECAY="$DEFAULT_WEIGHT_DECAY"
PASS=()     # options forwarded to run_single.sh

while [[ $# -gt 0 ]]; do
    case $1 in
        --phase)                       PHASE="$2";                shift 2 ;;
        --dataset)                     DATASET="$2";              shift 2 ;;
        --weight-decay|--weight_decay) WEIGHT_DECAY="$2";         shift 2 ;;
        --grad-accum|--grad_accum)     PASS+=(--grad_accum "$2"); shift 2 ;;
        --gpu)                         PASS+=(--gpu "$2");        shift 2 ;;
        --no-wandb|--no_wandb)         PASS+=(--no_wandb);        shift ;;
        --dry-run)                     PASS+=(--dry-run);         shift ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [[ "$PHASE" != "1" && "$PHASE" != "2" ]]; then
    echo "Error: --phase must be 1 or 2" >&2
    exit 1
fi
if [[ "$DATASET" != "fineweb" && "$DATASET" != "fineweb_edu" ]]; then
    echo "Error: --dataset must be fineweb or fineweb_edu" >&2
    exit 1
fi
check_number "$WEIGHT_DECAY" || exit 1

# ------------------------------------------------------------------
# Phase 1: single-epoch grid (58 cells)
# ------------------------------------------------------------------

P1_CELLS=(
    15m:50M   15m:100M  15m:200M  15m:400M
    25m:50M   25m:100M  25m:200M  25m:400M  25m:800M  25m:1500M  25m:3B  25m:6B
    35m:50M   35m:100M  35m:200M  35m:400M
    50m:50M   50m:100M  50m:200M  50m:400M  50m:800M  50m:1500M  50m:3B  50m:6B
    125m:50M  125m:100M 125m:200M 125m:400M 125m:800M 125m:1500M 125m:3B 125m:6B
    250m:50M  250m:100M 250m:200M 250m:400M 250m:800M 250m:1500M 250m:3B 250m:6B
    500m:50M  500m:100M 500m:200M 500m:400M 500m:800M 500m:1500M 500m:3B 500m:6B
    750m:50M  750m:100M 750m:200M 750m:400M 750m:800M
    1b:50M    1b:100M   1b:200M   1b:400M   1b:800M
)

# ------------------------------------------------------------------
# Phase 2: multi-epoch grid (17 cells x 5 epoch counts = 85 runs)
# ------------------------------------------------------------------

P2_CELLS=(
    25m:50M   25m:100M  25m:200M
    50m:50M   50m:100M  50m:200M
    125m:100M 125m:200M 125m:400M 125m:800M
    250m:100M 250m:200M 250m:400M 250m:800M
    500m:100M 500m:200M 500m:400M
)
P2_EPOCHS=(2 4 8 12 16)

# ------------------------------------------------------------------

if [[ "$PHASE" == "1" ]]; then
    CELLS=("${P1_CELLS[@]}")
    EPOCHS=(1)
else
    CELLS=("${P2_CELLS[@]}")
    EPOCHS=("${P2_EPOCHS[@]}")
fi

# To stderr, so --dry-run's stdout is the bare command list (see the header).
echo "Phase $PHASE | dataset=$DATASET | weight_decay=$WEIGHT_DECAY" >&2
echo "${#CELLS[@]} cells x ${#EPOCHS[@]} epoch level(s) = $(( ${#CELLS[@]} * ${#EPOCHS[@]} )) runs" >&2

for cell in "${CELLS[@]}"; do
    MODEL="${cell%%:*}"
    DATA="${cell##*:}"
    for EP in "${EPOCHS[@]}"; do
        "$SCRIPT_DIR/run_single.sh" \
            --model "$MODEL" \
            --data "$DATA" \
            --epochs "$EP" \
            --dataset "$DATASET" \
            --weight_decay "$WEIGHT_DECAY" \
            ${PASS[@]+"${PASS[@]}"}
    done
done
