#!/usr/bin/env bash
set -euo pipefail
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

timestamp() {
  date +"%Y%m%d_%H%M%S"
}

log() {
  printf '[oneclick][%s] %s\n' "$(date '+%F %T')" "$*"
}

die() {
  printf '[oneclick][ERROR] %s\n' "$*" >&2
  exit 1
}

usage() {
  cat <<'EOF'
Usage:
  bash tools/run_pruned_3dvlm_train_oneclick.sh --benchmark <libero|simplerenv> [options]

Options:
  --benchmark <name>         Benchmark: libero | simplerenv
  --mode <full|smoke>        Training mode (default: full)
  --config-yaml <path>       Override config yaml
  --data-root <path>         Override dataset root
  --data-mix <name>          Override data mix
  --run-id <name>            Override run_id
  --resume                   Resume from latest checkpoint under RUN_ROOT_DIR/RUN_ID/checkpoints
  --resume-ckpt <path>       Resume from a specific checkpoint file/dir
  --target-branch <branch>   Git branch to pull/switch
  --download-mode <mode>     Dataset download mode: full | mini
  --no-sync-code             Skip git fetch/pull
  --no-auto-download         Skip dataset auto download
  -h, --help                 Show this help

Environment variables (common):
  BASE_VLM, RUN_ROOT_DIR, SEED, NUM_PROCESSES, PER_DEVICE_BS, GRAD_ACCUM_STEPS
  MAX_TRAIN_STEPS, SAVE_INTERVAL, EVAL_INTERVAL, LOGGING_FREQUENCY
  FREEZE_MODULE_LIST, MAIN_PROCESS_PORT
  WANDB_MODE, WANDB_PROJECT, WANDB_ENTITY, WANDB_API_KEY
  HF_ENDPOINT (default: https://hf-mirror.com)
  UV_ENV_DIR, BASE_ENV, SKIP_UV_SYNC
EOF
}

BENCHMARK="${BENCHMARK:-}"
MODE="${MODE:-full}"
CONFIG_YAML="${CONFIG_YAML:-}"
DATA_ROOT="${DATA_ROOT:-}"
DATA_MIX="${DATA_MIX:-}"
RUN_ID="${RUN_ID:-}"
RUN_ID_EXPLICIT="${RUN_ID_EXPLICIT:-0}"
DATA_ROOT_EXPLICIT="${DATA_ROOT_EXPLICIT:-0}"
if [[ -n "${RUN_ID}" ]]; then
  RUN_ID_EXPLICIT="1"
fi

TARGET_BRANCH="${TARGET_BRANCH:-3d-vla-vlm-prune}"
SYNC_CODE="${SYNC_CODE:-1}"
AUTO_DOWNLOAD_DATA="${AUTO_DOWNLOAD_DATA:-1}"
DATA_DOWNLOAD_MODE="${DATA_DOWNLOAD_MODE:-}"
RESUME_TRAINING="${RESUME_TRAINING:-0}"
RESUME_CKPT="${RESUME_CKPT:-}"
TRUST_EXPLICIT_DATA_ROOT="${TRUST_EXPLICIT_DATA_ROOT:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --benchmark)
      BENCHMARK="$2"
      shift 2
      ;;
    --mode)
      MODE="$2"
      shift 2
      ;;
    --config-yaml)
      CONFIG_YAML="$2"
      shift 2
      ;;
    --data-root)
      DATA_ROOT="$2"
      DATA_ROOT_EXPLICIT="1"
      shift 2
      ;;
    --data-mix)
      DATA_MIX="$2"
      shift 2
      ;;
    --run-id)
      RUN_ID="$2"
      RUN_ID_EXPLICIT="1"
      shift 2
      ;;
    --resume)
      RESUME_TRAINING="1"
      shift 1
      ;;
    --resume-ckpt)
      RESUME_CKPT="$2"
      RESUME_TRAINING="1"
      shift 2
      ;;
    --target-branch)
      TARGET_BRANCH="$2"
      shift 2
      ;;
    --download-mode)
      DATA_DOWNLOAD_MODE="$2"
      shift 2
      ;;
    --no-sync-code)
      SYNC_CODE="0"
      shift 1
      ;;
    --no-auto-download)
      AUTO_DOWNLOAD_DATA="0"
      shift 1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "Unknown argument: $1"
      ;;
  esac
done

[[ -n "${BENCHMARK}" ]] || die "--benchmark is required"
[[ "${BENCHMARK}" == "libero" || "${BENCHMARK}" == "simplerenv" ]] || die "--benchmark must be libero|simplerenv"
[[ "${MODE}" == "full" || "${MODE}" == "smoke" ]] || die "--mode must be full|smoke"

if [[ -z "${DATA_DOWNLOAD_MODE}" ]]; then
  if [[ "${MODE}" == "smoke" ]]; then
    DATA_DOWNLOAD_MODE="mini"
  else
    DATA_DOWNLOAD_MODE="full"
  fi
fi
[[ "${DATA_DOWNLOAD_MODE}" == "full" || "${DATA_DOWNLOAD_MODE}" == "mini" ]] || die "--download-mode must be full|mini"

FRAMEWORK_NAME="${FRAMEWORK_NAME:-MapAnythingLlava3DPI}"
RUN_ROOT_DIR="${RUN_ROOT_DIR:-./results/Checkpoints}"
SEED="${SEED:-42}"
BASE_VLM="${BASE_VLM:-/2025233147/zzq/SpatialVLA_llava3d/model_zoo/mapanythingllava3d_base_v3}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-${REPO_ROOT}/starVLA/config/deepseeds/deepspeed_zero2.yaml}"
FREEZE_MODULE_LIST="${FREEZE_MODULE_LIST:-}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export WANDB_MODE="${WANDB_MODE:-online}"
export HF_ENABLE_PARALLEL_LOADING="${HF_ENABLE_PARALLEL_LOADING:-true}"
export HF_PARALLEL_LOADING_WORKERS="${HF_PARALLEL_LOADING_WORKERS:-8}"
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
SMOKE_NUM_VLM_LAYERS="${SMOKE_NUM_VLM_LAYERS:-}"
SMOKE_DIT_NUM_LAYERS="${SMOKE_DIT_NUM_LAYERS:-}"
SMOKE_FREEZE_MODULE_LIST="${SMOKE_FREEZE_MODULE_LIST:-}"

if [[ "${BENCHMARK}" == "libero" ]]; then
  CONFIG_YAML="${CONFIG_YAML:-${REPO_ROOT}/starVLA/config/training/starvla_train_libero_mapanything_llava3d_prune.yaml}"
  DATA_ROOT="${DATA_ROOT:-/2025233147/zzq/SpatialVLA_llava3d/playground/Datasets/LEROBOT_LIBERO_DATA}"
  DATA_MIX="${DATA_MIX:-libero_all}"
  NUM_PROCESSES="${NUM_PROCESSES:-4}"
  PER_DEVICE_BS="${PER_DEVICE_BS:-6}"
  GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-8}"
  MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-80000}"
  SAVE_INTERVAL="${SAVE_INTERVAL:-5000}"
  EVAL_INTERVAL="${EVAL_INTERVAL:-100}"
  LOGGING_FREQUENCY="${LOGGING_FREQUENCY:-10}"
  WANDB_PROJECT="${WANDB_PROJECT:-starvla_mapanything_llava3d}"
else
  CONFIG_YAML="${CONFIG_YAML:-${REPO_ROOT}/starVLA/config/training/starvla_train_simplerenv_mapanything_llava3d_prune.yaml}"
  DATA_ROOT="${DATA_ROOT:-/2025233147/zzq/SpatialVLA_llava3d/playground/Datasets/OXE_LEROBOT_DATASET}"
  DATA_MIX="${DATA_MIX:-bridge_rt_1}"
  NUM_PROCESSES="${NUM_PROCESSES:-4}"
  PER_DEVICE_BS="${PER_DEVICE_BS:-4}"
  GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-8}"
  MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-100000}"
  SAVE_INTERVAL="${SAVE_INTERVAL:-5000}"
  EVAL_INTERVAL="${EVAL_INTERVAL:-1000}"
  LOGGING_FREQUENCY="${LOGGING_FREQUENCY:-10}"
  WANDB_PROJECT="${WANDB_PROJECT:-starvla_mapanything_llava3d}"
fi

if [[ "${MODE}" == "smoke" ]]; then
  MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS_SMOKE:-1}"
  SAVE_INTERVAL="${SAVE_INTERVAL_SMOKE:-1000}"
  EVAL_INTERVAL="${EVAL_INTERVAL_SMOKE:-1000000}"
  LOGGING_FREQUENCY="${LOGGING_FREQUENCY_SMOKE:-1}"
  if [[ -n "${SMOKE_FREEZE_MODULE_LIST}" ]]; then
    FREEZE_MODULE_LIST="${SMOKE_FREEZE_MODULE_LIST}"
  fi
fi

WANDB_ENTITY="${WANDB_ENTITY:-}"
RUN_ID="${RUN_ID:-${BENCHMARK}_3dvlm_prune_s${SEED}_$(timestamp)}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-$((29500 + RANDOM % 2000))}"
UV_ENV_DIR="${UV_ENV_DIR:-${REPO_ROOT}/.venv/llava3d_vla_train_uv}"

find_latest_step_ckpt() {
  local search_dir="$1"
  local latest_file
  latest_file="$(
    find "${search_dir}" -maxdepth 1 -type f -name 'steps_*_pytorch_model.pt' 2>/dev/null \
      | sed -E 's#^.*/steps_([0-9]+)_pytorch_model\.pt$#\1\t&#' \
      | sort -n \
      | tail -n 1 \
      | cut -f2-
  )"
  [[ -n "${latest_file}" ]] || return 1
  printf '%s\n' "${latest_file}"
}

resolve_resume_ckpt() {
  [[ -n "${RESUME_CKPT}" ]] || return 0

  if [[ -f "${RESUME_CKPT}" ]]; then
    return 0
  fi

  if [[ -d "${RESUME_CKPT}" ]]; then
    local latest_file=""
    latest_file="$(find_latest_step_ckpt "${RESUME_CKPT}" || true)"
    if [[ -z "${latest_file}" && -d "${RESUME_CKPT}/checkpoints" ]]; then
      latest_file="$(find_latest_step_ckpt "${RESUME_CKPT}/checkpoints" || true)"
    fi
    [[ -n "${latest_file}" ]] || die "No steps_*_pytorch_model.pt found under resume path: ${RESUME_CKPT}"
    RESUME_CKPT="${latest_file}"
    return 0
  fi

  die "Invalid --resume-ckpt path: ${RESUME_CKPT}"
}

validate_resume_options() {
  if [[ "${RESUME_TRAINING}" != "1" ]]; then
    return 0
  fi

  resolve_resume_ckpt

  if [[ -n "${RESUME_CKPT}" ]]; then
    [[ -f "${RESUME_CKPT}" ]] || die "Resolved resume checkpoint file not found: ${RESUME_CKPT}"
    return 0
  fi

  if [[ "${RUN_ID_EXPLICIT}" != "1" ]]; then
    die "--resume without --resume-ckpt requires explicit --run-id (or env RUN_ID) to locate existing checkpoints."
  fi

  local resume_dir="${RUN_ROOT_DIR}/${RUN_ID}/checkpoints"
  [[ -d "${resume_dir}" ]] || die "Resume directory not found: ${resume_dir}"
  local latest_file=""
  latest_file="$(find_latest_step_ckpt "${resume_dir}" || true)"
  [[ -n "${latest_file}" ]] || die "No steps_*_pytorch_model.pt found under: ${resume_dir}"
}

data_root_matches_benchmark() {
  if [[ "${BENCHMARK}" == "libero" ]]; then
    if [[ "${DATA_MIX}" == "libero_all" ]]; then
      local required=(
        "libero_object_no_noops_1.0.0_lerobot"
        "libero_goal_no_noops_1.0.0_lerobot"
        "libero_spatial_no_noops_1.0.0_lerobot"
        "libero_10_no_noops_1.0.0_lerobot"
      )
      local d=""
      for d in "${required[@]}"; do
        [[ -d "${DATA_ROOT}/${d}" ]] || return 1
      done
      return 0
    fi

    compgen -G "${DATA_ROOT}/libero_*_lerobot" >/dev/null || return 1
    return 0
  fi

  [[ -d "${DATA_ROOT}/bridge_orig_1.0.0_lerobot" ]] || return 1
  [[ -d "${DATA_ROOT}/fractal20220817_data_0.1.0_lerobot" ]] || return 1
  return 0
}

sync_code_if_needed() {
  if [[ "${SYNC_CODE}" != "1" ]]; then
    log "SYNC_CODE=0, skip git sync."
    return
  fi
  if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    log "Current directory is not a git repository, skip git sync."
    return
  fi
  if ! git remote get-url origin >/dev/null 2>&1; then
    log "No origin remote found, skip git sync."
    return
  fi
  if ! git diff --quiet || ! git diff --cached --quiet; then
    log "Repository is dirty, skip checkout/pull to avoid overriding local changes."
    return
  fi

  log "Fetching latest code from origin."
  git fetch origin

  if [[ -n "${TARGET_BRANCH}" ]]; then
    if git show-ref --verify --quiet "refs/heads/${TARGET_BRANCH}" || git ls-remote --exit-code --heads origin "${TARGET_BRANCH}" >/dev/null 2>&1; then
      log "Switching to branch: ${TARGET_BRANCH}"
      git checkout "${TARGET_BRANCH}"
      if ! git pull --ff-only origin "${TARGET_BRANCH}"; then
        log "git pull failed; continue with local branch state."
      fi
    else
      log "Target branch '${TARGET_BRANCH}' not found, keep current branch."
    fi
  fi
}

validate_paths() {
  [[ -f "${CONFIG_YAML}" ]] || die "Config file not found: ${CONFIG_YAML}"
  [[ -f "${DEEPSPEED_CONFIG}" ]] || die "Deepspeed config not found: ${DEEPSPEED_CONFIG}"
  [[ -d "${BASE_VLM}" ]] || die "base_vlm not found: ${BASE_VLM}"
  mkdir -p "${DATA_ROOT}"
  mkdir -p "${RUN_ROOT_DIR}"
}

ensure_llava3d_import() {
  if python - <<'PY' >/dev/null 2>&1
import importlib.util
raise SystemExit(0 if importlib.util.find_spec("LLaVA_3D.llava") is not None else 1)
PY
  then
    log "LLaVA_3D import check passed."
    return
  fi

  local candidates=()
  if [[ -n "${LLAVA3D_PARENT:-}" ]]; then
    candidates+=("${LLAVA3D_PARENT}")
  fi
  candidates+=(
    "/2025233147/zzq/SpatialVLA_llava3d"
    "/2025233147/zzq/mapAnythingLlava3dPi0.5"
    "/2025233147/mapAnythingLlava3dPi0.5"
  )

  local candidate=""
  for candidate in "${candidates[@]}"; do
    if [[ -d "${candidate}/LLaVA_3D/llava" ]]; then
      export PYTHONPATH="${candidate}:${PYTHONPATH:-}"
      log "Added LLaVA_3D parent to PYTHONPATH: ${candidate}"
      break
    fi
  done

  if python - <<'PY' >/dev/null 2>&1
import importlib.util
raise SystemExit(0 if importlib.util.find_spec("LLaVA_3D.llava") is not None else 1)
PY
  then
    log "LLaVA_3D import check passed after PYTHONPATH patch."
    return
  fi

  die "Cannot import LLaVA_3D.llava. Set LLAVA3D_PARENT to a directory containing LLaVA_3D/."
}

validate_wandb() {
  local mode_lower
  mode_lower="$(echo "${WANDB_MODE}" | tr '[:upper:]' '[:lower:]')"
  if [[ "${mode_lower}" == "disabled" || "${mode_lower}" == "offline" ]]; then
    log "WANDB_MODE=${WANDB_MODE}; skip online wandb validation."
    return
  fi

  [[ -n "${WANDB_PROJECT}" ]] || die "WANDB_PROJECT is required when WANDB_MODE=${WANDB_MODE}"
  [[ -n "${WANDB_ENTITY}" ]] || die "WANDB_ENTITY is required when WANDB_MODE=${WANDB_MODE}"

  case "${WANDB_PROJECT}" in
    your_wandb_project|your_project|changeme)
      die "Invalid WANDB_PROJECT placeholder: ${WANDB_PROJECT}"
      ;;
  esac
  case "${WANDB_ENTITY}" in
    your_wandb_entity|your_name|changeme)
      die "Invalid WANDB_ENTITY placeholder: ${WANDB_ENTITY}"
      ;;
  esac

  if [[ -z "${WANDB_API_KEY:-}" ]]; then
    if ! grep -q "api.wandb.ai" "${HOME}/.netrc" 2>/dev/null; then
      die "No WANDB_API_KEY found and ~/.netrc has no api.wandb.ai entry."
    fi
  fi
}

ensure_hf_cli() {
  if ! command -v hf >/dev/null 2>&1; then
    log "Installing huggingface-hub CLI."
    python -m pip install -U "huggingface-hub==0.35.3"
  fi
}

run_hf_cli() {
  if command -v hf >/dev/null 2>&1; then
    hf "$@"
  else
    python -m huggingface_hub.commands.huggingface_cli "$@"
  fi
}

run_hf_download_with_fallback() {
  local endpoint_before="${HF_ENDPOINT:-}"
  if run_hf_cli "$@"; then
    return 0
  fi

  if [[ "${endpoint_before}" == "https://hf-mirror.com" ]]; then
    log "HF mirror download failed. Retry with official endpoint: https://huggingface.co"
    export HF_ENDPOINT="https://huggingface.co"
    run_hf_cli "$@"
    export HF_ENDPOINT="${endpoint_before}"
    return 0
  fi

  return 1
}

has_minimal_lerobot_v2_data() {
  local root="$1"
  [[ -f "${root}/meta/info.json" ]] || return 1
  [[ -f "${root}/meta/episodes.jsonl" ]] || return 1
  [[ -f "${root}/meta/tasks.jsonl" ]] || return 1
  compgen -G "${root}/data/*/*.parquet" >/dev/null || return 1
  compgen -G "${root}/videos/*/*/*.mp4" >/dev/null || compgen -G "${root}/videos/*/*/*/*.mp4" >/dev/null || return 1
  return 0
}

download_dataset() {
  local repo_id="$1"
  local dest_dir="$2"
  local video_include="$3"

  mkdir -p "${dest_dir}"
  if [[ "${DATA_DOWNLOAD_MODE}" == "mini" ]]; then
    log "Downloading MINI dataset from ${repo_id} -> ${dest_dir}"
    run_hf_download_with_fallback download "${repo_id}" \
      --repo-type dataset \
      --local-dir "${dest_dir}" \
      --resume-download \
      --include "meta/*.json" \
      --include "meta/*.jsonl" \
      --include "data/chunk-000/episode_000000.parquet" \
      --include "${video_include}"
  else
    log "Downloading FULL dataset from ${repo_id} -> ${dest_dir}"
    run_hf_download_with_fallback download "${repo_id}" --repo-type dataset --local-dir "${dest_dir}" --resume-download
  fi
}

ensure_libero_data() {
  local modality_src="${REPO_ROOT}/examples/LIBERO/train_files/modality.json"
  [[ -f "${modality_src}" ]] || die "Missing modality file: ${modality_src}"

  local pairs=(
    "IPEC-COMMUNITY/libero_object_no_noops_1.0.0_lerobot|libero_object_no_noops_1.0.0_lerobot"
    "IPEC-COMMUNITY/libero_goal_no_noops_1.0.0_lerobot|libero_goal_no_noops_1.0.0_lerobot"
    "IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot|libero_spatial_no_noops_1.0.0_lerobot"
    "IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot|libero_10_no_noops_1.0.0_lerobot"
  )

  for pair in "${pairs[@]}"; do
    local repo="${pair%%|*}"
    local subdir="${pair##*|}"
    local dst="${DATA_ROOT}/${subdir}"
    if [[ "${TRUST_EXPLICIT_DATA_ROOT}" == "1" ]]; then
      [[ -d "${dst}" ]] || die "Missing expected libero subset under explicit data root: ${dst}"
    elif ! has_minimal_lerobot_v2_data "${dst}"; then
      [[ "${AUTO_DOWNLOAD_DATA}" == "1" ]] || die "Missing dataset ${dst}. Enable auto download or prepare data manually."
      download_dataset "${repo}" "${dst}" "videos/chunk-000/**/episode_000000.mp4"
    fi
    mkdir -p "${dst}/meta"
    cp "${modality_src}" "${dst}/meta/modality.json"
  done
}

ensure_oxe_data() {
  local bridge_modality="${REPO_ROOT}/examples/SimplerEnv/train_files/modality.json"
  local fractal_modality="${REPO_ROOT}/examples/SimplerEnv/train_files/fractal_modality.json"
  [[ -f "${bridge_modality}" ]] || die "Missing modality file: ${bridge_modality}"
  [[ -f "${fractal_modality}" ]] || die "Missing modality file: ${fractal_modality}"

  local bridge_dir="${DATA_ROOT}/bridge_orig_1.0.0_lerobot"
  local fractal_dir="${DATA_ROOT}/fractal20220817_data_0.1.0_lerobot"

  if [[ "${TRUST_EXPLICIT_DATA_ROOT}" == "1" ]]; then
    [[ -d "${bridge_dir}" ]] || die "Missing bridge subset under explicit data root: ${bridge_dir}"
    [[ -d "${fractal_dir}" ]] || die "Missing fractal subset under explicit data root: ${fractal_dir}"
  else
    if ! has_minimal_lerobot_v2_data "${bridge_dir}"; then
      [[ "${AUTO_DOWNLOAD_DATA}" == "1" ]] || die "Missing dataset ${bridge_dir}. Enable auto download or prepare data manually."
      download_dataset "IPEC-COMMUNITY/bridge_orig_lerobot" "${bridge_dir}" "videos/chunk-000/observation.images.image_0/episode_000000.mp4"
    fi
    if ! has_minimal_lerobot_v2_data "${fractal_dir}"; then
      [[ "${AUTO_DOWNLOAD_DATA}" == "1" ]] || die "Missing dataset ${fractal_dir}. Enable auto download or prepare data manually."
      download_dataset "IPEC-COMMUNITY/fractal20220817_data_lerobot" "${fractal_dir}" "videos/chunk-000/observation.images.image/episode_000000.mp4"
    fi
  fi

  mkdir -p "${bridge_dir}/meta" "${fractal_dir}/meta"
  cp "${bridge_modality}" "${bridge_dir}/meta/modality.json"
  cp "${fractal_modality}" "${fractal_dir}/meta/modality.json"
}

prepare_data() {
  if [[ "${DATA_ROOT_EXPLICIT}" == "1" ]]; then
    if data_root_matches_benchmark; then
      TRUST_EXPLICIT_DATA_ROOT="1"
      AUTO_DOWNLOAD_DATA="0"
      log "Explicit --data-root matches benchmark=${BENCHMARK}; skip dataset downloading."
    else
      die "Explicit --data-root does not match benchmark=${BENCHMARK} structure: ${DATA_ROOT}"
    fi
  fi

  if [[ "${AUTO_DOWNLOAD_DATA}" == "1" ]]; then
    ensure_hf_cli
  fi
  if [[ "${BENCHMARK}" == "libero" ]]; then
    ensure_libero_data
  else
    ensure_oxe_data
  fi
}

run_train() {
  local output_dir="${RUN_ROOT_DIR}/${RUN_ID}"
  local raw_log_file="${output_dir}/train.raw.log"
  local log_file="${output_dir}/train.log"
  mkdir -p "${output_dir}"
  cp "${BASH_SOURCE[0]}" "${output_dir}/"
  cp "${CONFIG_YAML}" "${output_dir}/config.resolved.yaml"

  local freeze_args=()
  local smoke_override_args=()
  local resume_args=()
  if [[ -n "${FREEZE_MODULE_LIST}" ]]; then
    freeze_args=(--trainer.freeze_modules "${FREEZE_MODULE_LIST}")
  fi
  if [[ "${RESUME_TRAINING}" == "1" ]]; then
    if [[ -n "${RESUME_CKPT}" ]]; then
      resume_args+=(--trainer.pretrained_checkpoint "${RESUME_CKPT}" --trainer.is_resume false)
    else
      resume_args+=(--trainer.is_resume true)
    fi
  fi
  if [[ "${MODE}" == "smoke" ]]; then
    if [[ -n "${SMOKE_NUM_VLM_LAYERS}" ]]; then
      smoke_override_args+=(--framework.mapanything_llava3d.num_vlm_layers "${SMOKE_NUM_VLM_LAYERS}")
    fi
    if [[ -n "${SMOKE_DIT_NUM_LAYERS}" ]]; then
      smoke_override_args+=(--framework.action_model.diffusion_model_cfg.num_layers "${SMOKE_DIT_NUM_LAYERS}")
    fi
  fi

  log "Launch training."
  log "benchmark=${BENCHMARK} mode=${MODE} run_id=${RUN_ID}"
  log "config=${CONFIG_YAML}"
  log "data_root=${DATA_ROOT} data_mix=${DATA_MIX}"
  log "num_processes=${NUM_PROCESSES} per_device_bs=${PER_DEVICE_BS} grad_accum=${GRAD_ACCUM_STEPS}"
  log "max_steps=${MAX_TRAIN_STEPS} wandb_mode=${WANDB_MODE} hf_endpoint=${HF_ENDPOINT}"
  if [[ "${RESUME_TRAINING}" == "1" ]]; then
    if [[ -n "${RESUME_CKPT}" ]]; then
      log "resume=on mode=checkpoint path=${RESUME_CKPT}"
    else
      log "resume=on mode=auto run_id=${RUN_ID}"
    fi
  else
    log "resume=off"
  fi
  if [[ "${MODE}" == "smoke" ]]; then
    log "smoke_overrides: num_vlm_layers=${SMOKE_NUM_VLM_LAYERS:-<keep>} dit_layers=${SMOKE_DIT_NUM_LAYERS:-<keep>} freeze_modules=${FREEZE_MODULE_LIST:-<none>}"
  fi

  stdbuf -oL -eL python -m accelerate.commands.launch \
    --config_file "${DEEPSPEED_CONFIG}" \
    --gradient_accumulation_steps "${GRAD_ACCUM_STEPS}" \
    --num_processes "${NUM_PROCESSES}" \
    --main_process_port "${MAIN_PROCESS_PORT}" \
    starVLA/training/train_starvla.py \
    --config_yaml "${CONFIG_YAML}" \
    --framework.name "${FRAMEWORK_NAME}" \
    --framework.mapanything_llava3d.base_vlm "${BASE_VLM}" \
    --framework.mapanything_llava3d.normalize_vl_hidden true \
    --datasets.vla_data.data_root_dir "${DATA_ROOT}" \
    --datasets.vla_data.data_mix "${DATA_MIX}" \
    --datasets.vla_data.per_device_batch_size "${PER_DEVICE_BS}" \
    --datasets.vla_data.video_backend torchvision_av \
    "${freeze_args[@]}" \
    "${resume_args[@]}" \
    "${smoke_override_args[@]}" \
    --trainer.max_train_steps "${MAX_TRAIN_STEPS}" \
    --trainer.save_interval "${SAVE_INTERVAL}" \
    --trainer.logging_frequency "${LOGGING_FREQUENCY}" \
    --trainer.eval_interval "${EVAL_INTERVAL}" \
    --trainer.gradient_accumulation_steps "${GRAD_ACCUM_STEPS}" \
    --seed "${SEED}" \
    --run_root_dir "${RUN_ROOT_DIR}" \
    --run_id "${RUN_ID}" \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_entity "${WANDB_ENTITY}" \
    2>&1 | tee -a "${raw_log_file}"

  local train_exit="${PIPESTATUS[0]}"
  tr '\r' '\n' < "${raw_log_file}" > "${log_file}"
  log "Saved raw log to: ${raw_log_file}"
  log "Saved normalized log to: ${log_file}"

  if [[ "${MODE}" == "smoke" ]]; then
    if grep -Eq "Step[[:space:]]*1|global_step[=: ]*1" "${log_file}"; then
      log "Smoke check passed: found step-1 evidence in log."
    else
      die "Smoke check failed: cannot find step-1 evidence in ${log_file}"
    fi
  fi

  return "${train_exit}"
}

main() {
  sync_code_if_needed
  bash "${REPO_ROOT}/tools/setup_uv_training_env.sh"
  # shellcheck disable=SC1090
  source "${UV_ENV_DIR}/bin/activate"
  validate_paths
  validate_resume_options
  ensure_llava3d_import
  validate_wandb
  prepare_data
  run_train
}

main "$@"
