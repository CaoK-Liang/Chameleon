#!/usr/bin/env bash
set -euo pipefail

CHAMELEON_ROOT="${CHAMELEON_ROOT:-/root/Chameleon}"
BUILD_DIR="${BUILD_DIR:-${CHAMELEON_ROOT}/Transformer-CKKS/build-final}"
DEMO="${BUILD_DIR}/demo_encoder_24layer"
LOG_DIR="${LOG_DIR:-${BUILD_DIR}/final_runs}"
HE_THREADS="${HE_THREADS:-64}"
MPC_THREADS="${MPC_THREADS:-32}"
LAYERS_MODE="${LAYERS_MODE:-full}"

if [[ ! -x "${DEMO}" ]]; then
  echo "Missing executable: ${DEMO}" >&2
  echo "Build the final target using README.md first." >&2
  exit 1
fi

mkdir -p "${LOG_DIR}"

run_case() {
  local model="$1"
  local seq="$2"
  local full_layers="$3"
  local name="$4"
  local layers="${full_layers}"
  if [[ "${LAYERS_MODE}" == "smoke" ]]; then
    layers=1
  fi

  local log_path="${LOG_DIR}/${name}_layers${layers}.log"
  echo "Running ${model} seq=${seq} layers=${layers}"
  OMP_NUM_THREADS="${HE_THREADS}" \
  OPENBLAS_NUM_THREADS="${HE_THREADS}" \
  "${DEMO}" \
    --model="${model}" \
    --seq="${seq}" \
    --layers="${layers}" \
    --he-threads="${HE_THREADS}" \
    --mpc-threads="${MPC_THREADS}" \
    > "${log_path}" 2>&1

  grep -E 'total\(measured\)|encoder_24layer_total_MSE_vs_plain_reference|accounting_status=PASS' \
    "${log_path}" | tail -n 4
}

run_case gpt2 64 12 gpt2_64
run_case bert-base 128 12 bert_base_128
run_case bert-large 128 24 bert_large_128
