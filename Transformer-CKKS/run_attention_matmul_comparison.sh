#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/root/Project-R-main/Transformer-CKKS
BLB_ROOT=/root/CKKS-MPC-main
OUT=${OUT:-/root/Project-R-main/OUTPUT/attention_matmul_comparison}
REPEATS=${REPEATS:-3}

mkdir -p "$OUT"

run_case() {
    local implementation=$1
    local stage=$2
    local model=$3
    local root=$4
    local executable=$5
    local name="${implementation}_${stage}_${model}"
    local log="$OUT/${name}.log"

    echo "running $name"
    (
        cd "$root"
        /usr/bin/time -f 'wall_seconds=%e\nmax_rss_kb=%M' \
            env OMP_NUM_THREADS=64 \
                OMP_THREAD_LIMIT=64 \
                OMP_DYNAMIC=FALSE \
                OPENBLAS_NUM_THREADS=1 \
                MKL_NUM_THREADS=1 \
                "$executable" "--repeat=$REPEATS"
    ) >"$log" 2>&1
}

if [[ ${SUMMARIZE_ONLY:-0} != 1 ]]; then
    run_case project_r qk bert_base_128 \
        "$PROJECT_ROOT" ./build-sci/project_r_score_bert_base_128
    run_case project_r softmax_vh bert_base_128 \
        "$PROJECT_ROOT" ./build-sci/project_r_softmax_vh_bert_base_128
    run_case blb qk bert_base_128 \
        "$BLB_ROOT" ./SCI/build/bin/blb_score_bert_base_128
    run_case blb softmax_vh bert_base_128 \
        "$BLB_ROOT" ./SCI/build/bin/blb_softmax_vh_bert_base_128
    run_case project_r qk bert_large_128 \
        "$PROJECT_ROOT" ./build-sci/project_r_score_bert_large_128
    run_case project_r softmax_vh bert_large_128 \
        "$PROJECT_ROOT" ./build-sci/project_r_softmax_vh_bert_large_128
    run_case blb qk bert_large_128 \
        "$BLB_ROOT" ./SCI/build/bin/blb_score_bert_large_128
    run_case blb softmax_vh bert_large_128 \
        "$BLB_ROOT" ./SCI/build/bin/blb_softmax_vh_bert_large_128
fi

field() {
    local key=$1
    local file=$2
    local value
    value=$(awk -F= -v key="$key" '$1 == key { print $2; exit }' "$file")
    printf '%s' "${value:-NA}"
}

summary="$OUT/summary.tsv"
printf 'implementation\tstage\tmodel\trepeats\tN\tscale_bits\tcoeff_modulus_bits\tavg_operator_ms\tsetup_ms\tinput_ct\toutput_ct\tinput_bytes\toutput_bytes\tct_multiplications\trotations\tpacked_64x64_products\twall_seconds\tmax_rss_kb\n' >"$summary"

for entry in \
    'project_r qk bert_base_128' \
    'project_r softmax_vh bert_base_128' \
    'blb qk bert_base_128' \
    'blb softmax_vh bert_base_128' \
    'project_r qk bert_large_128' \
    'project_r softmax_vh bert_large_128' \
    'blb qk bert_large_128' \
    'blb softmax_vh bert_large_128'; do
    read -r implementation stage model <<<"$entry"
    log="$OUT/${implementation}_${stage}_${model}.log"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$implementation" "$stage" "$model" "$REPEATS" \
        "$(field poly_modulus_degree "$log")" \
        "$(field scale_bits "$log")" \
        "$(field coeff_modulus_bits "$log")" \
        "$(field avg_operator_ms "$log")" \
        "$(field setup_keygen_encode_encrypt_ms "$log")" \
        "$(field input_ciphertexts "$log")" \
        "$(field output_ciphertexts "$log")" \
        "$(field input_ciphertext_bytes "$log")" \
        "$(field output_ciphertext_bytes "$log")" \
        "$(field ciphertext_multiplications "$log")" \
        "$(field rotations "$log")" \
        "$(field packed_64x64_products "$log")" \
        "$(field wall_seconds "$log")" \
        "$(field max_rss_kb "$log")" >>"$summary"
done

echo "summary: $summary"
