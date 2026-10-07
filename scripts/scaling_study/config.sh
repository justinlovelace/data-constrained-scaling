#!/usr/bin/env bash
# Shared configuration for the scaling study.
# Source from other scripts: source "$(dirname "$0")/config.sh"

# ============================================================
# Data budgets (unique tokens)
# ============================================================

declare -A DATA_BUDGETS
DATA_BUDGETS[50M]=50000000
DATA_BUDGETS[100M]=100000000
DATA_BUDGETS[200M]=200000000
DATA_BUDGETS[250M]=250000000
DATA_BUDGETS[400M]=400000000
DATA_BUDGETS[500M]=500000000
DATA_BUDGETS[800M]=800000000
DATA_BUDGETS[1B]=1000000000
DATA_BUDGETS[1500M]=1500000000
DATA_BUDGETS[3B]=3000000000
DATA_BUDGETS[6B]=6000000000

# ============================================================
# Training hyperparameters — fixed across every run in the study
# ============================================================

SEQ_LEN=512
LEARNING_RATE=2e-4
MIXED_PRECISION=bf16
WARMUP_RATIO=0.01
DEFAULT_WEIGHT_DECAY=0.1

# Every run trains on batches of 128 sequences. --grad_accum N splits each into
# N micro-batches of 128 / N for smaller GPUs; the optimization is unchanged.
BATCH_SEQUENCES=128

# ============================================================
# Output paths and tracking
# ============================================================

WANDB_PROJECT="data-constrained-scaling"
CHECKPOINT_BASE="checkpoints/scaling_study"
CACHED_DATA_BASE="data/cached_subsets"

# ============================================================
# Helper functions
# ============================================================

# Get the project root directory
get_project_root() {
    echo "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
}

# Fail unless $1 is a plain non-negative number (awk reads anything else as 0).
check_number() {
    if ! [[ "$1" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
        echo "Error: '$1' is not a number" >&2
        return 1
    fi
}

# Whether two numbers are equal as numbers, so that 1.0 and 1, or 0.10 and
# 0.1, name the same weight decay.
same_number() {
    awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 == b + 0) }'
}

# Directory / run-name tag of a weight decay: 0.5 -> 50, 1.0 -> 100.
wd_to_tag() {
    check_number "$1" || return 1
    awk -v w="$1" 'BEGIN { printf "%.0f", w * 100 }'
}

# Checkpoint directory of one run. FineWeb-Edu runs get their own subtree, and
# non-default weight decays a _wd<tag> suffix, so no two cells collide.
build_output_dir() {
    local model_size=$1
    local data_budget=$2
    local epochs=$3
    local weight_decay=${4:-$DEFAULT_WEIGHT_DECAY}
    local dataset=${5:-fineweb}

    local ds_seg=""
    if [ "$dataset" != "fineweb" ]; then
        ds_seg="${dataset}/"
    fi
    local dir="${CHECKPOINT_BASE}/${ds_seg}${model_size}/dc${data_budget}_${epochs}ep"
    if ! same_number "$weight_decay" "$DEFAULT_WEIGHT_DECAY"; then
        local wd_tag
        wd_tag=$(wd_to_tag "$weight_decay") || return 1
        dir="${dir}_wd${wd_tag}"
    fi
    echo "$dir"
}

# W&B run name, following the same naming as the checkpoint directory.
build_wandb_name() {
    local model_size=$1
    local data_budget=$2
    local epochs=$3
    local weight_decay=${4:-$DEFAULT_WEIGHT_DECAY}
    local dataset=${5:-fineweb}

    local name="scaling_${model_size}_dc${data_budget}_${epochs}ep"
    if ! same_number "$weight_decay" "$DEFAULT_WEIGHT_DECAY"; then
        local wd_tag
        wd_tag=$(wd_to_tag "$weight_decay") || return 1
        name="${name}_wd${wd_tag}"
    fi
    if [ "$dataset" != "fineweb" ]; then
        name="${dataset}_${name}"
    fi
    echo "$name"
}
