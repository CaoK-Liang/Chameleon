#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/root/Project-R-main/Transformer-CKKS}"
OUTPUT_DIR="${OUTPUT_DIR:-/root/Project-R-main/OUTPUT}"
BIN="${BIN:-${PROJECT_DIR}/build-sci/demo_encoder_24layer}"
RESULT="${RESULT:-${OUTPUT_DIR}/encoder_multilayer_2pc_network_results.tsv}"
STAGE_RESULT="${STAGE_RESULT:-${OUTPUT_DIR}/encoder_multilayer_2pc_network_stages.tsv}"
SUMMARY="${SUMMARY:-${OUTPUT_DIR}/encoder_multilayer_2pc_network_summary.txt}"
RUN_NETWORKS=" ${RUN_NETWORKS:-LAN WAN1 WAN2 WAN3 WAN4} "
RUN_MODELS=" ${RUN_MODELS:-bert_base_seq64 bert_base_seq128 bert_large_seq128} "
DRY_RUN="${DRY_RUN:-0}"

COMMON_ENV=(
  OMP_NUM_THREADS="${OMP_NUM_THREADS:-64}"
  OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-64}"
  MKL_NUM_THREADS="${MKL_NUM_THREADS:-64}"
  NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-64}"
)

COMMON_ARGS=(
  --2pc
  --he-threads="${HE_THREADS:-64}"
  --mpc-threads="${MPC_THREADS:-32}"
  --hidden-std=1.0
  --weight-std=0.02
  --share-mask-std=0.003
)

STAGES=(
  "QKV"
  "Attention score"
  "softmax_euston"
  "Attention head"
  "Multi-head attention"
  "LayerNorm 1"
  "FC1"
  "GELU"
  "FC2"
  "LayerNorm 2"
)

ALICE_PID=""
NETEM_ACTIVE=0

usage() {
  cat <<'EOF'
Run all 3 model configurations under NONE/LAN/WAN1/WAN2/WAN3/WAN4:
  sudo ./run_encoder_multilayer_netbench.sh

Run only LAN:
  sudo env RUN_NETWORKS=LAN ./run_encoder_multilayer_netbench.sh

Run only BERT-base seq64 under WAN2:
  sudo env RUN_NETWORKS=WAN2 RUN_MODELS=bert_base_seq64 \
    ./run_encoder_multilayer_netbench.sh

Available networks: NONE LAN WAN1 WAN2 WAN3 WAN4 RTT20 RTT60
Available models:   bert_base_seq64 bert_base_seq128 bert_large_seq128
EOF
}

should_run() {
  local selected="$1"
  local value="$2"
  [[ "${selected}" == *" ${value} "* ]]
}

clear_net() {
  tc qdisc del dev lo root 2>/dev/null || true
}

cleanup_alice() {
  if [[ -n "${ALICE_PID}" ]]; then
    kill -TERM "-${ALICE_PID}" 2>/dev/null || \
      kill -TERM "${ALICE_PID}" 2>/dev/null || true
    sleep 1
    kill -KILL "-${ALICE_PID}" 2>/dev/null || \
      kill -KILL "${ALICE_PID}" 2>/dev/null || true
  fi
  ALICE_PID=""
}

cleanup_all() {
  cleanup_alice
  if [[ "${NETEM_ACTIVE}" == "1" ]]; then
    clear_net
  fi
}
trap cleanup_all EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

wait_port() {
  local port="$1"
  for _ in $(seq 1 120); do
    if ss -ltn | grep -Eq ":${port}([[:space:]]|$)"; then
      return 0
    fi
    sleep 0.25
  done
  return 1
}

parse_pair_total() {
  local file="$1"
  sed -n 's/^total(measured).*time_ms=[[:space:]]*\([0-9.]*\).*comm_MB=[[:space:]]*\([0-9.]*\).*/\1 \2/p' \
    "${file}" | tail -n 1
}

parse_socket() {
  local file="$1"
  sed -n 's/^two_party_socket_comm_MB=\([0-9.]*\) rounds=\([0-9]*\).*/\1 \2/p' \
    "${file}" | tail -n 1
}

parse_setup_ms() {
  local file="$1"
  sed -n 's/^setup_ms=\([0-9.]*\).*/\1/p' "${file}" | tail -n 1
}

parse_mse() {
  local file="$1"
  sed -n 's/^encoder_24layer_total_MSE_vs_plain_reference=\([^ ]*\).*/\1/p' \
    "${file}" | tail -n 1
}

parse_stage() {
  local file="$1"
  local stage="$2"
  awk -v stage="${stage}" '
    $0 ~ /time_ms=/ {
      line = $0
      label = line
      sub(/[[:space:]]+time_ms=.*/, "", label)
      if (label != stage) {
        next
      }
      time = line
      sub(/.*time_ms=[[:space:]]*/, "", time)
      sub(/[[:space:]]+comm_MB=.*/, "", time)
      comm = line
      sub(/.*comm_MB=[[:space:]]*/, "", comm)
      sub(/[[:space:]].*/, "", comm)
      last_time = time
      last_comm = comm
    }
    END {
      if (last_time != "") {
        print last_time, last_comm
      }
    }
  ' "${file}"
}

write_stage_rows() {
  local network="$1"
  local model_case="$2"
  local party="$3"
  local file="$4"
  local stage time_ms comm_mb

  for stage in "${STAGES[@]}"; do
    read -r time_ms comm_mb < <(parse_stage "${file}" "${stage}")
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
      "${network}" "${model_case}" "${party}" "${stage}" \
      "${time_ms}" "${comm_mb}" >> "${STAGE_RESULT}"
  done
}

network_config() {
  # netem delay is one-way on loopback; use half of the target RTT.
  case "$1" in
    NONE) NETWORK_RATE=none;    NETWORK_DELAY=none;   NETWORK_INDEX=7 ;;
    LAN)  NETWORK_RATE=1gbit;   NETWORK_DELAY=0.25ms; NETWORK_INDEX=0 ;;
    WAN1) NETWORK_RATE=400mbit; NETWORK_DELAY=2ms;    NETWORK_INDEX=1 ;;
    WAN2) NETWORK_RATE=400mbit; NETWORK_DELAY=40ms;   NETWORK_INDEX=2 ;;
    WAN3) NETWORK_RATE=100mbit; NETWORK_DELAY=2ms;    NETWORK_INDEX=3 ;;
    WAN4) NETWORK_RATE=100mbit; NETWORK_DELAY=40ms;   NETWORK_INDEX=4 ;;
    RTT20) NETWORK_RATE=400mbit; NETWORK_DELAY=20ms;  NETWORK_INDEX=5 ;;
    RTT60) NETWORK_RATE=400mbit; NETWORK_DELAY=60ms;  NETWORK_INDEX=6 ;;
    *) echo "Unknown network: $1" >&2; exit 2 ;;
  esac
}

model_config() {
  case "$1" in
    bert_base_seq64)
      MODEL_NAME=bert-base
      MODEL_SEQ=64
      MODEL_LAYERS=12
      MODEL_INDEX=0
      ;;
    bert_base_seq128)
      MODEL_NAME=bert-base
      MODEL_SEQ=128
      MODEL_LAYERS=12
      MODEL_INDEX=1
      ;;
    bert_large_seq128)
      MODEL_NAME=bert-large
      MODEL_SEQ=128
      MODEL_LAYERS=24
      MODEL_INDEX=2
      ;;
    *) echo "Unknown model: $1" >&2; exit 2 ;;
  esac
}

run_model_case() {
  local network="$1"
  local model_case="$2"
  local port=$((23100 + NETWORK_INDEX * 10 + MODEL_INDEX))
  local case_name="${network}_${model_case}_$([[ ${MODEL_LAYERS} == 12 ]] && echo 12layer || echo 24layer)_2pc"
  local alice_log="${OUTPUT_DIR}/${case_name}_alice.log"
  local bob_log="${OUTPUT_DIR}/${case_name}_bob.log"

  echo "=== ${case_name}: rate=${NETWORK_RATE}, delay=${NETWORK_DELAY}, port=${port} ==="
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "ALICE: ${BIN} --party=1 --port=${port} --model=${MODEL_NAME} --seq=${MODEL_SEQ} --layers=${MODEL_LAYERS}"
    echo "BOB:   ${BIN} --party=2 --ip=127.0.0.1 --port=${port} --model=${MODEL_NAME} --seq=${MODEL_SEQ} --layers=${MODEL_LAYERS}"
    return 0
  fi

  cleanup_alice
  rm -f "${alice_log}" "${bob_log}"

  setsid env "${COMMON_ENV[@]}" "${BIN}" \
    "${COMMON_ARGS[@]}" --party=1 --port="${port}" \
    --model="${MODEL_NAME}" --seq="${MODEL_SEQ}" --layers="${MODEL_LAYERS}" \
    > "${alice_log}" 2>&1 &
  ALICE_PID=$!

  if ! wait_port "${port}"; then
    echo "ALICE did not listen on port ${port}; see ${alice_log}" >&2
    return 1
  fi

  local start_ts end_ts wall_s status_bob status_alice
  start_ts=$(date +%s)
  set +e
  env "${COMMON_ENV[@]}" "${BIN}" \
    "${COMMON_ARGS[@]}" --party=2 --ip=127.0.0.1 --port="${port}" \
    --model="${MODEL_NAME}" --seq="${MODEL_SEQ}" --layers="${MODEL_LAYERS}" \
    > "${bob_log}" 2>&1
  status_bob=$?
  wait "${ALICE_PID}"
  status_alice=$?
  set -e
  ALICE_PID=""
  end_ts=$(date +%s)
  wall_s=$((end_ts - start_ts))

  if [[ "${status_alice}" -ne 0 || "${status_bob}" -ne 0 ]]; then
    echo "${case_name} failed: ALICE=${status_alice}, BOB=${status_bob}" >&2
    echo "Logs: ${alice_log} ${bob_log}" >&2
    return 1
  fi

  local alice_total_ms alice_stage_mb bob_total_ms bob_stage_mb
  local alice_socket_mb alice_rounds bob_socket_mb bob_rounds
  local alice_setup_ms bob_setup_ms mse max_total_ms
  read -r alice_total_ms alice_stage_mb < <(parse_pair_total "${alice_log}")
  read -r bob_total_ms bob_stage_mb < <(parse_pair_total "${bob_log}")
  read -r alice_socket_mb alice_rounds < <(parse_socket "${alice_log}")
  read -r bob_socket_mb bob_rounds < <(parse_socket "${bob_log}")
  alice_setup_ms=$(parse_setup_ms "${alice_log}")
  bob_setup_ms=$(parse_setup_ms "${bob_log}")
  mse=$(parse_mse "${alice_log}")
  max_total_ms=$(awk -v a="${alice_total_ms}" -v b="${bob_total_ms}" \
    'BEGIN {printf "%.3f", (a > b ? a : b)}')

  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "${network}" "${model_case}" "${NETWORK_RATE}" "${NETWORK_DELAY}" \
    "${status_alice}" "${status_bob}" "${wall_s}" \
    "${alice_setup_ms}" "${bob_setup_ms}" \
    "${alice_total_ms}" "${bob_total_ms}" "${max_total_ms}" \
    "${alice_stage_mb}" "${bob_stage_mb}" \
    "$(awk -v a="${alice_stage_mb}" -v b="${bob_stage_mb}" 'BEGIN {printf "%.3f", a+b}')" \
    "${alice_socket_mb}" "${bob_socket_mb}" \
    "$(awk -v a="${alice_socket_mb}" -v b="${bob_socket_mb}" 'BEGIN {printf "%.3f", a+b}')" \
    "${mse}" "${alice_log}" "${bob_log}" >> "${RESULT}"

  write_stage_rows "${network}" "${model_case}" alice "${alice_log}"
  write_stage_rows "${network}" "${model_case}" bob "${bob_log}"

  {
    echo "case=${case_name}"
    echo "status_alice=${status_alice} status_bob=${status_bob} wall_s=${wall_s}"
    echo "alice_total_ms=${alice_total_ms} bob_total_ms=${bob_total_ms} max_total_ms=${max_total_ms}"
    echo "stage_comm_MB alice=${alice_stage_mb} bob=${bob_stage_mb} sum=$(awk -v a="${alice_stage_mb}" -v b="${bob_stage_mb}" 'BEGIN {printf "%.3f", a+b}')"
    echo "socket_comm_MB alice=${alice_socket_mb} bob=${bob_socket_mb} sum=$(awk -v a="${alice_socket_mb}" -v b="${bob_socket_mb}" 'BEGIN {printf "%.3f", a+b}')"
    echo "mse=${mse}"
    echo "alice_log=${alice_log}"
    echo "bob_log=${bob_log}"
    echo
  } >> "${SUMMARY}"

  echo "completed ${case_name}: max_total_ms=${max_total_ms}, MSE=${mse}"
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi

if [[ "${EUID}" -ne 0 ]]; then
  echo "This script changes tc netem on lo; run it with sudo." >&2
  exit 1
fi

for command in tc ss setsid awk sed grep; do
  if ! command -v "${command}" >/dev/null 2>&1; then
    echo "Missing required command: ${command}" >&2
    exit 1
  fi
done

if [[ ! -x "${BIN}" ]]; then
  echo "Two-party executable not found: ${BIN}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"
cd "${PROJECT_DIR}"

if [[ "${DRY_RUN}" != "1" ]]; then
  printf 'network\tmodel_case\trate\tnetem_one_way_delay\talice_status\tbob_status\twall_s\talice_setup_ms\tbob_setup_ms\talice_total_ms\tbob_total_ms\tmax_total_ms\talice_stage_comm_MB\tbob_stage_comm_MB\tstage_sum_comm_MB\talice_socket_comm_MB\tbob_socket_comm_MB\tsocket_sum_comm_MB\tmse\talice_log\tbob_log\n' > "${RESULT}"
  printf 'network\tmodel_case\tparty\tstage\ttime_ms\tcomm_MB\n' > "${STAGE_RESULT}"
  : > "${SUMMARY}"
fi

for network in NONE LAN WAN1 WAN2 WAN3 WAN4 RTT20 RTT60; do
  should_run "${RUN_NETWORKS}" "${network}" || continue
  network_config "${network}"

  if [[ "${DRY_RUN}" != "1" ]]; then
    clear_net
    if [[ "${network}" == "NONE" ]]; then
      NETEM_ACTIVE=0
      echo "Applied ${network}: $(tc qdisc show dev lo)"
    else
      NETEM_ACTIVE=1
      tc qdisc replace dev lo root netem delay "${NETWORK_DELAY}" \
        rate "${NETWORK_RATE}" limit 20000
      echo "Applied ${network}: $(tc qdisc show dev lo)"
    fi
  fi

  for model_case in bert_base_seq64 bert_base_seq128 bert_large_seq128; do
    should_run "${RUN_MODELS}" "${model_case}" || continue
    model_config "${model_case}"
    run_model_case "${network}" "${model_case}"
  done

  if [[ "${DRY_RUN}" != "1" ]]; then
    clear_net
    NETEM_ACTIVE=0
  fi
done

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "Dry run complete; no tc settings or inference processes were started."
else
  echo "All selected runs completed."
  echo "Overall results: ${RESULT}"
  echo "Per-stage results: ${STAGE_RESULT}"
  echo "Text summary: ${SUMMARY}"
fi
