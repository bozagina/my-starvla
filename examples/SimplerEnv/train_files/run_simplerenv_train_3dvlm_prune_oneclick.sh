#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

export BENCHMARK="simplerenv"
export MODE="${MODE:-full}"
export TARGET_BRANCH="${TARGET_BRANCH:-3d-vla-vlm-prune}"
export CONFIG_YAML="${CONFIG_YAML:-${REPO_ROOT}/starVLA/config/training/starvla_train_simplerenv_mapanything_llava3d_prune.yaml}"
export DATA_ROOT="${DATA_ROOT:-/2025233147/zzq/SpatialVLA_llava3d/playground/Datasets/OXE_LEROBOT_DATASET}"
export DATA_MIX="${DATA_MIX:-bridge_rt_1}"
export BASE_VLM="${BASE_VLM:-/2025233147/zzq/SpatialVLA_llava3d/model_zoo/mapanythingllava3d_base_v3}"
export RUN_ROOT_DIR="${RUN_ROOT_DIR:-./results/Checkpoints}"
export NUM_PROCESSES="${NUM_PROCESSES:-4}"
export PER_DEVICE_BS="${PER_DEVICE_BS:-4}"
export GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-8}"
export MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-100000}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-5000}"
export EVAL_INTERVAL="${EVAL_INTERVAL:-1000}"
export LOGGING_FREQUENCY="${LOGGING_FREQUENCY:-10}"
export WANDB_PROJECT="${WANDB_PROJECT:-starvla_mapanything_llava3d}"
export WANDB_MODE="${WANDB_MODE:-online}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

bash "${REPO_ROOT}/tools/run_pruned_3dvlm_train_oneclick.sh" --benchmark "${BENCHMARK}" --mode "${MODE}" "$@"
