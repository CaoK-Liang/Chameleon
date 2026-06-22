#!/usr/bin/env bash
set -euo pipefail

PROJECT_R_BUILD="${PROJECT_R_BUILD:-/root/Project-R-main/Transformer-CKKS/build-sci}"
BLB_BUILD="${BLB_BUILD:-/root/CKKS-MPC-main/SCI/build}"
OUTPUT_DIR="${OUTPUT_DIR:-/root/Project-R-main/OUTPUT/ckks_matmul_comparison}"
REPEAT="${REPEAT:-1}"

if ! [[ "${REPEAT}" =~ ^[1-9][0-9]*$ ]]; then
    echo "REPEAT must be a positive integer" >&2
    exit 2
fi

mkdir -p "${OUTPUT_DIR}"
SUMMARY="${OUTPUT_DIR}/summary.tsv"
printf 'implementation\tstage\tmodel\tN\tscale_bits\trepeats\tomp_threads\tblas_threads\tavg_operator_ms\tinput_ct\toutput_ct\tinput_bytes\toutput_bytes\tpt_muls\tcmuls\trotations\tvalidity\n' > "${SUMMARY}"

run_case() {
    local implementation="$1"
    local stage="$2"
    local model="$3"
    local executable="$4"
    local omp_threads="$5"
    local blas_threads="$6"
    local log="${OUTPUT_DIR}/${implementation}_${stage}_${model}.log"

    if [[ ! -x "${executable}" ]]; then
        echo "missing executable: ${executable}" >&2
        exit 1
    fi

    echo "running ${implementation} ${stage} ${model} (OMP=${omp_threads}, BLAS=${blas_threads})"
    env \
        OMP_NUM_THREADS="${omp_threads}" \
        OMP_THREAD_LIMIT="${omp_threads}" \
        OPENBLAS_NUM_THREADS="${blas_threads}" \
        MKL_NUM_THREADS="${blas_threads}" \
        NUMEXPR_NUM_THREADS="${blas_threads}" \
        "${executable}" "--repeat=${REPEAT}" > "${log}" 2>&1

    local n scale avg input_ct output_ct input_bytes output_bytes pt_muls cmuls rotations validity
    n="$(awk -F= '$1=="poly_modulus_degree" {print $2}' "${log}" | tail -n1)"
    scale="$(awk -F= '$1=="scale_bits" {print $2}' "${log}" | tail -n1)"
    avg="$(awk -F= '$1=="avg_operator_ms" {print $2}' "${log}" | tail -n1)"
    input_ct="$(awk -F= '$1=="input_ciphertexts" {print $2}' "${log}" | tail -n1)"
    output_ct="$(awk -F= '$1=="output_ciphertexts" {print $2}' "${log}" | tail -n1)"
    input_bytes="$(awk -F= '$1=="input_ciphertext_bytes" {print $2}' "${log}" | tail -n1)"
    output_bytes="$(awk -F= '$1=="output_ciphertext_bytes" {print $2}' "${log}" | tail -n1)"
    pt_muls="$(awk -F= '$1=="plaintext_multiplications" {print $2}' "${log}" | tail -n1)"
    cmuls="$(awk -F= '$1=="ciphertext_multiplications" {print $2}' "${log}" | tail -n1)"
    rotations="$(awk -F= '$1=="rotations" {print $2}' "${log}" | tail -n1)"
    validity="$(awk -F= '$1=="benchmark_validity" {print $2}' "${log}" | tail -n1)"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${implementation}" "${stage}" "${model}" "${n}" "${scale}" \
        "${REPEAT}" "${omp_threads}" "${blas_threads}" "${avg}" \
        "${input_ct}" "${output_ct}" "${input_bytes}" "${output_bytes}" \
        "${pt_muls:-NA}" "${cmuls:-NA}" "${rotations:-NA}" \
        "${validity:-full_kernel}" >> "${SUMMARY}"
}

# Run sequentially so the two implementations never compete for CPU or memory.
run_case project_r qkv bert_base_128 \
    "${PROJECT_R_BUILD}/project_r_qkv_bert_base_128" 43 1
run_case project_r qkv bert_large_128 \
    "${PROJECT_R_BUILD}/project_r_qkv_bert_large_128" 43 1
run_case project_r score bert_base_128 \
    "${PROJECT_R_BUILD}/project_r_score_bert_base_128" 64 1
run_case project_r score bert_large_128 \
    "${PROJECT_R_BUILD}/project_r_score_bert_large_128" 64 1
run_case blb qkv bert_base_128 \
    "${BLB_BUILD}/bin/blb_qkv_bert_base_128" 64 1
run_case blb qkv bert_large_128 \
    "${BLB_BUILD}/bin/blb_qkv_bert_large_128" 64 1
run_case blb score bert_base_128 \
    "${BLB_BUILD}/bin/blb_score_bert_base_128" 64 1
run_case blb score bert_large_128 \
    "${BLB_BUILD}/bin/blb_score_bert_large_128" 64 1

echo "summary: ${SUMMARY}"
