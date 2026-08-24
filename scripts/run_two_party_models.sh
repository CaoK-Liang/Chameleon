#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHAMELEON_ROOT="${CHAMELEON_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
BUILD_DIR="${BUILD_DIR:-${CHAMELEON_ROOT}/Transformer-CKKS/build-final-2pc}"
DEMO="${BUILD_DIR}/demo_encoder_24layer"
LOG_DIR="${LOG_DIR:-${BUILD_DIR}/two_party_runs}"
HE_THREADS="${HE_THREADS:-64}"
MPC_THREADS="${MPC_THREADS:-32}"
LAYERS_MODE="${LAYERS_MODE:-full}"
BASE_PORT="${BASE_PORT:-28000}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-3600}"

if [[ ! -x "${DEMO}" ]]; then
  echo "Missing executable: ${DEMO}" >&2
  echo "Build the EzPC/SCI-enabled target first." >&2
  exit 1
fi

if [[ "${LAYERS_MODE}" != "full" && "${LAYERS_MODE}" != "smoke" ]]; then
  echo "LAYERS_MODE must be full or smoke" >&2
  exit 1
fi

if (( BASE_PORT <= 0 || BASE_PORT + 10002 > 65535 )); then
  echo "BASE_PORT must leave room for three main ports and SCI ports (+10000)" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}"

alice_pid=""
bob_pid=""
cleanup() {
  if [[ -n "${alice_pid}" ]]; then
    kill "${alice_pid}" 2>/dev/null || true
  fi
  if [[ -n "${bob_pid}" ]]; then
    kill "${bob_pid}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

run_case() {
  local model="$1"
  local seq="$2"
  local full_layers="$3"
  local name="$4"
  local port="$5"
  local layers="${full_layers}"
  if [[ "${LAYERS_MODE}" == "smoke" ]]; then
    layers=1
  fi

  local alice_log="${LOG_DIR}/${name}_layers${layers}_alice.log"
  local bob_log="${LOG_DIR}/${name}_layers${layers}_bob.log"
  local -a common_args=(
    "--model=${model}"
    "--seq=${seq}"
    "--layers=${layers}"
    "--he-threads=${HE_THREADS}"
    "--mpc-threads=${MPC_THREADS}"
    "--port=${port}"
    "--quiet-2pc"
  )

  echo "Running two-party ${model} seq=${seq} layers=${layers} port=${port}"
  OMP_NUM_THREADS="${HE_THREADS}" OPENBLAS_NUM_THREADS="${HE_THREADS}" \
    timeout "${TIMEOUT_SECONDS}s" "${DEMO}" \
      "${common_args[@]}" --party=1 >"${alice_log}" 2>&1 &
  alice_pid=$!
  sleep 1
  OMP_NUM_THREADS="${HE_THREADS}" OPENBLAS_NUM_THREADS="${HE_THREADS}" \
    timeout "${TIMEOUT_SECONDS}s" "${DEMO}" \
      "${common_args[@]}" --party=2 --ip=127.0.0.1 >"${bob_log}" 2>&1 &
  bob_pid=$!

  local alice_status=0
  local bob_status=0
  wait "${alice_pid}" || alice_status=$?
  wait "${bob_pid}" || bob_status=$?
  alice_pid=""
  bob_pid=""

  if (( alice_status != 0 || bob_status != 0 )); then
    echo "Two-party run failed: Alice=${alice_status}, Bob=${bob_status}" >&2
    echo "Alice log: ${alice_log}" >&2
    echo "Bob log: ${bob_log}" >&2
    return 1
  fi

  echo "Alice:"
  grep -E '^setup_ms=|^\[phase-profile-total\] aggregate_layers=|^total\(measured\)|^two_party_socket_comm_MB=' \
    "${alice_log}" | tail -n 4
  echo "Bob:"
  grep -E '^setup_ms=|^\[phase-profile-total\] aggregate_layers=|^total\(measured\)|^two_party_socket_comm_MB=' \
    "${bob_log}" | tail -n 4
}

run_case gpt2 64 12 gpt2_64 "${BASE_PORT}"
run_case bert-base 128 12 bert_base_128 "$((BASE_PORT + 1))"
run_case bert-large 128 24 bert_large_128 "$((BASE_PORT + 2))"
