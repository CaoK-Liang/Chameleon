#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="/root/Project-R-main/Transformer-CKKS"
OPENBLAS_BUILD="${OPENBLAS_BUILD:-${ROOT_DIR}/build-sci}"
AOCL_BUILD="${AOCL_BUILD:-${ROOT_DIR}/build-aocl}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/root/Project-R-main/OUTPUT}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-${OUTPUT_ROOT}/stage_blas_ab_${RUN_ID}}"
THREADS="${THREADS:-48}"
REPEATS="${REPEATS:-11}"
SUMMARY="${OUT_DIR}/stage_blas_ab_summary.tsv"
DETAILS="${OUT_DIR}/stage_blas_ab_details.tsv"

STAGES=(
  qkv
  attention_score
  attention_head
  multi_head_attention
  fc1
  fc2
)
MODELS=(base large)

log() {
  printf '[%(%F %T)T] %s\n' -1 "$*"
}

target_for() {
  local stage="$1"
  local model="$2"
  case "${stage}" in
    qkv) echo "project_r_qkv_bert_${model}_128" ;;
    attention_score) echo "project_r_score_bert_${model}_128" ;;
    attention_head) echo "project_r_softmax_vh_bert_${model}_128" ;;
    multi_head_attention) echo "project_r_mha_bert_${model}_128" ;;
    fc1) echo "project_r_fc1_bert_${model}_128" ;;
    fc2) echo "project_r_fc2_bert_${model}_128" ;;
    *) return 1 ;;
  esac
}

binary_for() {
  local backend="$1"
  local stage="$2"
  local model="$3"
  local build target
  target="$(target_for "${stage}" "${model}")"
  case "${backend}" in
    openblas) build="${OPENBLAS_BUILD}" ;;
    aocl) build="${AOCL_BUILD}" ;;
    *) return 1 ;;
  esac
  echo "${build}/${target}"
}

field() {
  local name="$1"
  local file="$2"
  awk -F= -v name="${name}" '$1 == name {print $2; exit}' "${file}"
}

run_case() {
  local backend="$1"
  local model="$2"
  local stage="$3"
  local binary log_file time_file
  local samples avg_ms min_ms max_ms cpu_percent max_rss setup_ms
  local shape operator reported_backend
  binary="$(binary_for "${backend}" "${stage}" "${model}")"
  log_file="${OUT_DIR}/${backend}_${model}_${stage}.log"
  time_file="${OUT_DIR}/${backend}_${model}_${stage}.time"

  log "${backend} ${model} ${stage}, threads=${THREADS}"
  if [[ "${backend}" == "openblas" ]]; then
    /usr/bin/time -v -o "${time_file}" \
      env OMP_NUM_THREADS="${THREADS}" \
          OPENBLAS_NUM_THREADS="${THREADS}" \
          "${binary}" --repeat="${REPEATS}" > "${log_file}"
  else
    /usr/bin/time -v -o "${time_file}" \
      env OMP_NUM_THREADS="${THREADS}" \
          BLIS_NUM_THREADS="${THREADS}" \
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
  setup_ms="$(field setup_keygen_encode_encrypt_ms "${log_file}")"
  [[ -n "${setup_ms}" ]] || setup_ms="$(field setup_ms "${log_file}")"
  operator="$(field operator "${log_file}")"
  reported_backend="$(field blas_backend "${log_file}")"
  shape="$(field shape "${log_file}")"
  [[ -n "${shape}" ]] || shape="$(field logical_shape "${log_file}")"

  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "${backend}" "${reported_backend}" "${model}" "${stage}" "${operator}" \
    "${shape}" "${THREADS}" "${samples}" "${avg_ms}" "${min_ms}" "${max_ms}" \
    "${cpu_percent}" "${max_rss}" "${log_file}" >> "${SUMMARY}"

  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "${backend}" "${model}" "${stage}" \
    "$(field avg_rlwe_to_mlwe_ms "${log_file}")" \
    "$(field avg_plain_times_b_ms "${log_file}")" \
    "$(field avg_plain_times_a_ms "${log_file}")" \
    "$(field avg_mlwe_rescale_ms "${log_file}")" \
    "$(field avg_mlwe_to_rlwe_ms "${log_file}")" \
    "$(field avg_right_cmt_ms "${log_file}")" \
    "$(field avg_ppmm_ms "${log_file}")" \
    "$(field avg_first_result_cmt_ms "${log_file}")" \
    "$(field avg_second_result_cmt_ms "${log_file}")" \
    "$(field avg_relinearize_ms "${log_file}")" \
    "$(field avg_combine_rescale_ms "${log_file}")" >> "${DETAILS}"
}

main() {
  if (( REPEATS < 2 )); then
    echo "REPEATS must be at least 2." >&2
    exit 1
  fi
  if ! [[ "${THREADS}" =~ ^[1-9][0-9]*$ ]] || (( THREADS > 64 )); then
    echo "THREADS must be an integer from 1 to 64." >&2
    exit 1
  fi
  for backend in openblas aocl; do
    for model in "${MODELS[@]}"; do
      for stage in "${STAGES[@]}"; do
        local binary
        binary="$(binary_for "${backend}" "${stage}" "${model}")"
        if [[ ! -x "${binary}" ]]; then
          echo "Missing executable: ${binary}" >&2
          exit 1
        fi
      done
    done
  done

  mkdir -p "${OUT_DIR}"
  printf 'backend\treported_backend\tmodel\tstage\toperator\tshape\tthreads\tsamples\tavg_operator_ms\tmin_operator_ms\tmax_operator_ms\tprocess_cpu_percent\tmax_rss_kb\tlog\n' \
    > "${SUMMARY}"
  printf 'backend\tmodel\tstage\trlwe_to_mlwe_ms\tub_ms\tua_ms\tmlwe_rescale_ms\tmlwe_to_rlwe_ms\tright_cmt_ms\tppmm_ms\tfirst_result_cmt_ms\tsecond_result_cmt_ms\trelinearize_ms\tcombine_rescale_ms\n' \
    > "${DETAILS}"

  {
    echo "run_id=${RUN_ID}"
    echo "threads=${THREADS}"
    echo "repeats_per_process=${REPEATS}"
    echo "discarded_repeats=1"
    echo "ckks_N=4096"
    echo "coeff_modulus_bits=38,32,38"
    echo "scale_bits=32"
    echo "sequence_length=128"
    echo "timing_scope=pure_matrix_operator"
  } > "${OUT_DIR}/manifest.txt"

  cd "${ROOT_DIR}"
  for model in "${MODELS[@]}"; do
    for stage in "${STAGES[@]}"; do
      run_case openblas "${model}" "${stage}"
      run_case aocl "${model}" "${stage}"
    done
  done

  log "stage A/B benchmark complete"
  log "summary: ${SUMMARY}"
  log "details: ${DETAILS}"
}

main "$@"
