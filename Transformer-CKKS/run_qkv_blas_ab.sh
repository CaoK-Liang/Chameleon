#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="/root/Project-R-main/Transformer-CKKS"
OPENBLAS_BUILD="${OPENBLAS_BUILD:-${ROOT_DIR}/build-sci}"
AOCL_BUILD="${AOCL_BUILD:-${ROOT_DIR}/build-aocl}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/root/Project-R-main/OUTPUT}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-${OUTPUT_ROOT}/blas_ab_${RUN_ID}}"
THREADS_LIST="${THREADS_LIST:-32 48 64}"
REPEATS="${REPEATS:-6}"
SUMMARY="${OUT_DIR}/qkv_blas_ab_summary.tsv"

log() {
  printf '[%(%F %T)T] %s\n' -1 "$*"
}

binary_for() {
  local backend="$1"
  local model="$2"
  local build_dir
  case "${backend}" in
    openblas) build_dir="${OPENBLAS_BUILD}" ;;
    aocl) build_dir="${AOCL_BUILD}" ;;
    *) return 1 ;;
  esac
  case "${model}" in
    base) echo "${build_dir}/project_r_qkv_bert_base_128" ;;
    large) echo "${build_dir}/project_r_qkv_bert_large_128" ;;
    *) return 1 ;;
  esac
}

run_case() {
  local backend="$1"
  local model="$2"
  local threads="$3"
  local binary log_file time_file
  local avg_ms min_ms max_ms samples cpu_percent max_rss setup_ms
  binary="$(binary_for "${backend}" "${model}")"
  log_file="${OUT_DIR}/${backend}_${model}_t${threads}.log"
  time_file="${OUT_DIR}/${backend}_${model}_t${threads}.time"

  log "${backend} ${model} threads=${threads}"
  if [[ "${backend}" == "openblas" ]]; then
    /usr/bin/time -v -o "${time_file}" \
      env OMP_NUM_THREADS="${threads}" \
          OPENBLAS_NUM_THREADS="${threads}" \
          "${binary}" --repeat="${REPEATS}" > "${log_file}"
  else
    /usr/bin/time -v -o "${time_file}" \
      env OMP_NUM_THREADS="${threads}" \
          BLIS_NUM_THREADS="${threads}" \
          "${binary}" --repeat="${REPEATS}" > "${log_file}"
  fi

  read -r samples avg_ms min_ms max_ms < <(
    awk -F '[=,]' '
      /^repeat=/ && $2 > 1 {
        value = $4 + 0
        sum += value
        count += 1
        if (count == 1 || value < minimum) minimum = value
        if (count == 1 || value > maximum) maximum = value
      }
      END {
        if (count == 0) exit 1
        printf "%d %.6f %.6f %.6f\n",
               count, sum / count, minimum, maximum
      }
    ' "${log_file}"
  )
  cpu_percent="$(
    awk -F ': ' '/Percent of CPU this job got/ {
      gsub(/[% ]/, "", $2)
      print $2
    }' "${time_file}"
  )"
  max_rss="$(
    awk -F ': ' '/Maximum resident set size/ {
      gsub(/^[[:space:]]+/, "", $2)
      print $2
    }' "${time_file}"
  )"
  setup_ms="$(awk -F= '/^setup_keygen_encode_encrypt_ms=/{print $2}' "${log_file}")"

  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "${backend}" "${model}" "${threads}" "${samples}" \
    "${avg_ms}" "${min_ms}" "${max_ms}" "${cpu_percent}" \
    "${max_rss}" "${setup_ms}" "${log_file}" >> "${SUMMARY}"
}

main() {
  if (( REPEATS < 2 )); then
    echo "REPEATS must be at least 2 so the first run can be discarded." >&2
    exit 1
  fi
  for backend in openblas aocl; do
    for model in base large; do
      local binary
      binary="$(binary_for "${backend}" "${model}")"
      if [[ ! -x "${binary}" ]]; then
        echo "Missing executable: ${binary}" >&2
        exit 1
      fi
    done
  done

  mkdir -p "${OUT_DIR}"
  printf 'backend\tmodel\tthreads\tsamples\tavg_operator_ms\tmin_operator_ms\tmax_operator_ms\tprocess_cpu_percent\tmax_rss_kb\tsetup_ms\tlog\n' \
    > "${SUMMARY}"

  {
    echo "run_id=${RUN_ID}"
    echo "repeats_per_process=${REPEATS}"
    echo "discarded_repeats=1"
    echo "threads=${THREADS_LIST}"
    echo "openblas_build=${OPENBLAS_BUILD}"
    echo "aocl_build=${AOCL_BUILD}"
    echo "aocl_root=/root/aocl-5.3.0"
  } > "${OUT_DIR}/manifest.txt"

  cd "${ROOT_DIR}"
  for threads in ${THREADS_LIST}; do
    for model in base large; do
      # Interleave backends to reduce bias from host load and temperature.
      run_case openblas "${model}" "${threads}"
      run_case aocl "${model}" "${threads}"
    done
  done

  log "A/B benchmark complete"
  log "summary: ${SUMMARY}"
}

main "$@"
