#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="${PROJECT_DIR:-/root/Project-R-main/Transformer-CKKS}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/root/Project-R-main/OUTPUT}"
RUN_ID="${RUN_ID:-project_r_all_networks_$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-${OUTPUT_ROOT}/${RUN_ID}}"
IFACE="${IFACE:-lo}"

NETWORKS="${NETWORKS:-NONE LAN WAN1 WAN2 WAN3 WAN4}"
MODELS="${MODELS:-bert_base_seq64 bert_base_seq128 bert_large_seq128}"

RESULT="${OUT_DIR}/project_r_all_networks_results.tsv"
STAGES="${OUT_DIR}/project_r_all_networks_stages.tsv"
SUMMARY="${OUT_DIR}/project_r_all_networks_summary.txt"
DRIVER_LOG="${OUT_DIR}/driver.log"

cleanup() {
  tc qdisc del dev "${IFACE}" root 2>/dev/null || true
}

main() {
  if [[ "$(id -u)" != "0" ]]; then
    echo "Run as root: sudo ${PROJECT_DIR}/run_project_r_all_networks_bert.sh" >&2
    exit 1
  fi

  if [[ "${IFACE}" != "lo" ]]; then
    echo "Project-R runner currently applies tc on lo; IFACE=${IFACE} is not supported here." >&2
    exit 2
  fi

  mkdir -p "${OUT_DIR}"
  exec > >(tee -a "${DRIVER_LOG}") 2>&1
  trap cleanup EXIT INT TERM

  cat > "${OUT_DIR}/run_manifest.txt" <<EOF
started_at=$(date --iso-8601=seconds)
project_dir=${PROJECT_DIR}
output_dir=${OUT_DIR}
binary=${PROJECT_DIR}/build-sci/demo_encoder_24layer
networks=${NETWORKS}
models=${MODELS}
NONE=no_tc
LAN=0.25ms_one_way,1gbit
WAN1=2ms_one_way,400mbit
WAN2=40ms_one_way,400mbit
WAN3=2ms_one_way,100mbit
WAN4=40ms_one_way,100mbit
he_threads=${HE_THREADS:-64}
mpc_threads=${MPC_THREADS:-32}
omp_threads=${OMP_NUM_THREADS:-64}
openblas_threads=${OPENBLAS_NUM_THREADS:-64}
EOF

  echo "output: ${OUT_DIR}"
  echo "networks: ${NETWORKS}"
  echo "models: ${MODELS}"
  echo "results: ${RESULT}"
  echo "stages: ${STAGES}"
  echo "summary: ${SUMMARY}"

  env \
    PROJECT_DIR="${PROJECT_DIR}" \
    OUTPUT_DIR="${OUT_DIR}" \
    RESULT="${RESULT}" \
    STAGE_RESULT="${STAGES}" \
    SUMMARY="${SUMMARY}" \
    RUN_NETWORKS="${NETWORKS}" \
    RUN_MODELS="${MODELS}" \
    "${PROJECT_DIR}/run_encoder_multilayer_netbench.sh"
}

main "$@"
