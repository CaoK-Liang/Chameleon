#!/usr/bin/env bash
set -euo pipefail

cd /root/Project-R-main/Transformer-CKKS

BIN="${BIN:-./build-sci/demo_encoder_layer}"
RESULT="${RESULT:-/tmp/project_r_encoder_layer_netbench.tsv}"
SUMMARY="${SUMMARY:-/tmp/project_r_encoder_layer_netbench_summary.txt}"
RUN_CASES=" ${RUN_CASES:-LAN WAN1 WAN2 WAN3 WAN4} "

COMMON_ENV=(
  OMP_NUM_THREADS=64
  OPENBLAS_NUM_THREADS=64
  MKL_NUM_THREADS=64
  NUMEXPR_NUM_THREADS=64
)

COMMON_ARGS=(
  --2pc
  --he-threads=64
  --mpc-threads=32
  --hidden-std=1.0
  --weight-std=0.02
  --share-mask-std=0.003
)

ALICE_PID=""

should_run() {
  [[ "${RUN_CASES}" == *" $1 "* ]]
}

clear_net() {
  tc qdisc del dev lo root 2>/dev/null || true
}

cleanup_alice() {
  if [[ -n "${ALICE_PID}" ]]; then
    kill -TERM "-${ALICE_PID}" 2>/dev/null || kill -TERM "${ALICE_PID}" 2>/dev/null || true
    sleep 1
    kill -KILL "-${ALICE_PID}" 2>/dev/null || kill -KILL "${ALICE_PID}" 2>/dev/null || true
  fi
  ALICE_PID=""
}

cleanup_all() {
  cleanup_alice
  clear_net
}
trap cleanup_all EXIT

wait_port() {
  local port="$1"
  for _ in $(seq 1 120); do
    if ss -ltn | rg -q ":${port}\\b"; then
      return 0
    fi
    sleep 0.25
  done
  return 1
}

parse_pair_total() {
  local file="$1"
  sed -n 's/^total(measured).*time_ms=[[:space:]]*\([0-9.]*\).*comm_MB=[[:space:]]*\([0-9.]*\).*/\1 \2/p' "${file}" | tail -n 1
}

parse_socket() {
  local file="$1"
  sed -n 's/^two_party_socket_comm_MB=\([0-9.]*\) rounds=\([0-9]*\).*/\1 \2/p' "${file}" | tail -n 1
}

parse_sci_metrics() {
  local file="$1"
  sed -n 's/^two_party_socket_comm_MB=.*main_runtime_rounds=\([0-9]*\).*sci_f2r_rounds=\([0-9]*\).*sci_f2r_calls=\([0-9]*\).*sci_f2r_comm_MB=\([0-9.]*\).*sci_bridge_setup_rounds=\([0-9]*\).*sci_bridge_setup_comm_MB=\([0-9.]*\).*sci_bridge_setup_ms=\([0-9.]*\).*/\1 \2 \3 \4 \5 \6 \7/p' "${file}" | tail -n 1
}

parse_setup_ms() {
  local file="$1"
  sed -n 's/^setup_ms=\([0-9.]*\).*/\1/p' "${file}" | tail -n 1
}

parse_mse() {
  local file="$1"
  sed -n 's/^total_MSE_vs_plain_reference=\([^ ]*\).*/\1/p' "${file}" | tail -n 1
}

run_case() {
  local name="$1"
  local rate="$2"
  local delay="$3"
  local port="$4"

  local alice_log="/tmp/project_r_encoder_${name}_alice.out"
  local bob_log="/tmp/project_r_encoder_${name}_bob.out"

  echo "=== ${name}: rate=${rate}, delay=${delay}, port=${port} ==="
  cleanup_alice
  clear_net
  tc qdisc replace dev lo root netem delay "${delay}" rate "${rate}" limit 20000
  tc qdisc show dev lo

  rm -f "${alice_log}" "${bob_log}"
  setsid env "${COMMON_ENV[@]}" "${BIN}" \
    "${COMMON_ARGS[@]}" --party=1 --port="${port}" \
    > "${alice_log}" 2>&1 &
  ALICE_PID=$!

  wait_port "${port}"

  local start_ts end_ts wall_s status_bob status_alice
  start_ts=$(date +%s)
  set +e
  env "${COMMON_ENV[@]}" "${BIN}" \
    "${COMMON_ARGS[@]}" --party=2 --ip=127.0.0.1 --port="${port}" \
    > "${bob_log}" 2>&1
  status_bob=$?
  wait "${ALICE_PID}"
  status_alice=$?
  set -e
  end_ts=$(date +%s)
  wall_s=$((end_ts - start_ts))
  ALICE_PID=""

  clear_net

  local alice_setup bob_setup alice_total_ms bob_total_ms alice_stage_mb bob_stage_mb
  local alice_socket_mb bob_socket_mb alice_rounds bob_rounds mse max_total_ms
  local alice_main_rounds bob_main_rounds alice_sci_f2r_rounds bob_sci_f2r_rounds
  local alice_sci_f2r_calls bob_sci_f2r_calls alice_sci_f2r_mb bob_sci_f2r_mb
  local alice_sci_setup_rounds bob_sci_setup_rounds
  local alice_sci_setup_mb bob_sci_setup_mb alice_sci_setup_ms bob_sci_setup_ms
  read -r alice_total_ms alice_stage_mb < <(parse_pair_total "${alice_log}")
  read -r bob_total_ms bob_stage_mb < <(parse_pair_total "${bob_log}")
  read -r alice_socket_mb alice_rounds < <(parse_socket "${alice_log}")
  read -r bob_socket_mb bob_rounds < <(parse_socket "${bob_log}")
  read -r alice_main_rounds alice_sci_f2r_rounds alice_sci_f2r_calls alice_sci_f2r_mb alice_sci_setup_rounds alice_sci_setup_mb alice_sci_setup_ms < <(parse_sci_metrics "${alice_log}")
  read -r bob_main_rounds bob_sci_f2r_rounds bob_sci_f2r_calls bob_sci_f2r_mb bob_sci_setup_rounds bob_sci_setup_mb bob_sci_setup_ms < <(parse_sci_metrics "${bob_log}")
  alice_setup=$(parse_setup_ms "${alice_log}")
  bob_setup=$(parse_setup_ms "${bob_log}")
  mse=$(parse_mse "${alice_log}")
  if [[ -z "${mse}" ]]; then
    mse=$(parse_mse "${bob_log}")
  fi

  max_total_ms=$(awk -v a="${alice_total_ms:-0}" -v b="${bob_total_ms:-0}" 'BEGIN {printf "%.3f", (a>b?a:b)}')

  local stage_sum_gb socket_sum_gb alice_stage_gb bob_stage_gb alice_socket_gb bob_socket_gb
  read -r alice_stage_gb bob_stage_gb stage_sum_gb alice_socket_gb bob_socket_gb socket_sum_gb < <(
    awk -v as="${alice_stage_mb:-0}" -v bs="${bob_stage_mb:-0}" \
        -v aw="${alice_socket_mb:-0}" -v bw="${bob_socket_mb:-0}" \
        'BEGIN {
           printf "%.6f %.6f %.6f %.6f %.6f %.6f\n",
                  as/1000.0, bs/1000.0, (as+bs)/1000.0,
                  aw/1000.0, bw/1000.0, (aw+bw)/1000.0
         }')

  local row=(
    "${name}" "${rate}" "${delay}" "${status_alice}" "${status_bob}" "${wall_s}"
    "${alice_setup}" "${bob_setup}" "${alice_total_ms}" "${bob_total_ms}" "${max_total_ms}"
    "${alice_stage_gb}" "${bob_stage_gb}" "${stage_sum_gb}"
    "${alice_socket_gb}" "${bob_socket_gb}" "${socket_sum_gb}"
    "${alice_main_rounds:-${alice_rounds:-0}}" "${bob_main_rounds:-${bob_rounds:-0}}"
    "${alice_sci_f2r_rounds:-0}" "${bob_sci_f2r_rounds:-0}"
    "${alice_sci_f2r_calls:-0}" "${bob_sci_f2r_calls:-0}"
    "${alice_sci_f2r_mb:-0}" "${bob_sci_f2r_mb:-0}"
    "${alice_sci_setup_rounds:-0}" "${bob_sci_setup_rounds:-0}"
    "${alice_sci_setup_mb:-0}" "${bob_sci_setup_mb:-0}"
    "${alice_sci_setup_ms:-0}" "${bob_sci_setup_ms:-0}"
    "${mse}" "${alice_log}" "${bob_log}"
  )
  (IFS=$'\t'; echo "${row[*]}") >> "${RESULT}"

  {
    echo "case=${name}"
    echo "status_alice=${status_alice} status_bob=${status_bob}"
    echo "alice_total_ms=${alice_total_ms} bob_total_ms=${bob_total_ms} max_total_ms=${max_total_ms}"
    echo "stage_comm_GB=${stage_sum_gb} socket_comm_GB=${socket_sum_gb}"
    echo "main_runtime_rounds alice=${alice_main_rounds:-${alice_rounds:-0}} bob=${bob_main_rounds:-${bob_rounds:-0}}"
    echo "sci_f2r_rounds alice=${alice_sci_f2r_rounds:-0} bob=${bob_sci_f2r_rounds:-0}"
    echo "sci_f2r_comm_MB alice=${alice_sci_f2r_mb:-0} bob=${bob_sci_f2r_mb:-0}"
    echo "sci_bridge_setup_rounds alice=${alice_sci_setup_rounds:-0} bob=${bob_sci_setup_rounds:-0}"
    echo "mse=${mse}"
    echo
  } >> "${SUMMARY}"

  if [[ "${status_alice}" -ne 0 || "${status_bob}" -ne 0 ]]; then
    echo "case ${name} failed; see ${alice_log} and ${bob_log}" >&2
    return 1
  fi
}

echo -e "case\trate\tnetem_one_way_delay\talice_status\tbob_status\twall_s\talice_setup_ms\tbob_setup_ms\talice_total_ms\tbob_total_ms\tmax_total_ms\talice_stage_comm_GB\tbob_stage_comm_GB\tstage_sum_comm_GB\talice_socket_comm_GB\tbob_socket_comm_GB\tsocket_sum_comm_GB\talice_main_runtime_rounds\tbob_main_runtime_rounds\talice_sci_f2r_rounds\tbob_sci_f2r_rounds\talice_sci_f2r_calls\tbob_sci_f2r_calls\talice_sci_f2r_comm_MB\tbob_sci_f2r_comm_MB\talice_sci_bridge_setup_rounds\tbob_sci_bridge_setup_rounds\talice_sci_bridge_setup_comm_MB\tbob_sci_bridge_setup_comm_MB\talice_sci_bridge_setup_ms\tbob_sci_bridge_setup_ms\tmse\talice_log\tbob_log" > "${RESULT}"
: > "${SUMMARY}"

# netem delay is one-way on loopback; use half of the target RTT.
should_run LAN && run_case LAN 1gbit 0.25ms 19100
should_run WAN1 && run_case WAN1 400mbit 2ms 19110
should_run WAN2 && run_case WAN2 400mbit 40ms 19120
should_run WAN3 && run_case WAN3 100mbit 2ms 19130
should_run WAN4 && run_case WAN4 100mbit 40ms 19140

clear_net
echo "=== result ==="
cat "${RESULT}"
