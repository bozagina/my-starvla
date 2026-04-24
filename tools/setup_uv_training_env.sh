#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

UV_ENV_DIR="${UV_ENV_DIR:-${REPO_ROOT}/.venv/llava3d_vla_train_uv}"
BASE_ENV="${BASE_ENV:-/2025233147/envs/llava3d_vla_train}"
PYTHON_BIN="${PYTHON_BIN:-}"
UV_BIN="${UV_BIN:-}"
SKIP_UV_SYNC="${SKIP_UV_SYNC:-0}"
INSTALL_FLASH_ATTN="${INSTALL_FLASH_ATTN:-0}"
UV_CMD=""

log() {
  printf '[uv-setup] %s\n' "$*"
}

die() {
  printf '[uv-setup][ERROR] %s\n' "$*" >&2
  exit 1
}

if [[ -n "${UV_BIN}" && -x "${UV_BIN}" ]]; then
  UV_CMD="${UV_BIN}"
elif command -v uv >/dev/null 2>&1; then
  UV_CMD="$(command -v uv)"
else
  for candidate in \
    "/2025233147/miniconda3/bin/uv" \
    "${HOME}/.cargo/bin/uv" \
    "/usr/local/bin/uv"
  do
    if [[ -x "${candidate}" ]]; then
      UV_CMD="${candidate}"
      break
    fi
  done
fi

[[ -n "${UV_CMD}" ]] || die "uv is not installed. Please install uv first: https://docs.astral.sh/uv/"
log "Using uv executable: ${UV_CMD}"

if [[ -z "${PYTHON_BIN}" ]]; then
  if [[ -x "${BASE_ENV}/bin/python" ]]; then
    PYTHON_BIN="${BASE_ENV}/bin/python"
  else
    PYTHON_BIN="$(command -v python3 || true)"
  fi
fi

[[ -n "${PYTHON_BIN}" ]] || die "Cannot find python interpreter. Set PYTHON_BIN manually."

mkdir -p "$(dirname "${UV_ENV_DIR}")"
if [[ ! -f "${UV_ENV_DIR}/bin/activate" ]]; then
  log "Creating uv venv at ${UV_ENV_DIR} (system-site-packages enabled)"
  "${UV_CMD}" venv --python "${PYTHON_BIN}" --system-site-packages "${UV_ENV_DIR}"
else
  log "Reusing existing uv venv: ${UV_ENV_DIR}"
fi

# shellcheck disable=SC1090
source "${UV_ENV_DIR}/bin/activate"
log "Python: $(python -V 2>&1)"
log "Pip: $(python -m pip --version 2>&1)"

if [[ "${SKIP_UV_SYNC}" == "1" ]]; then
  log "SKIP_UV_SYNC=1, skip dependency sync."
else
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  log "Syncing dependencies from requirements.txt and editable install."
  "${UV_CMD}" pip install --upgrade pip setuptools wheel
  "${UV_CMD}" pip install -r "${REPO_ROOT}/requirements.txt"
  "${UV_CMD}" pip install -e "${REPO_ROOT}"
fi

if [[ "${INSTALL_FLASH_ATTN}" == "1" ]]; then
  log "Installing flash-attn (best effort)."
  if ! "${UV_CMD}" pip install flash-attn --no-build-isolation; then
    log "flash-attn installation failed; continue without blocking."
  fi
fi

log "Done. Activate with: source ${UV_ENV_DIR}/bin/activate"
