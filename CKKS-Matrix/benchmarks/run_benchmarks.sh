#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CKKS_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${CKKS_ROOT}/.." && pwd)"
BUILD_PRESET="${BUILD_PRESET:-release}"
BUILD_DIR="${CKKS_ROOT}/build/release"
THREADS="${THREADS:-8}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d-%H%M%S)}"
OUT_DIR="${OUT_DIR:-${CKKS_ROOT}/benchmarks/results/${RUN_ID}}"
RAW_DIR="${OUT_DIR}/raw"

mkdir -p "${RAW_DIR}"

GIT_COMMIT="$(cd "${PROJECT_ROOT}" && git rev-parse --short HEAD 2>/dev/null || true)"
if [[ -z "${GIT_COMMIT}" ]]; then
    GIT_COMMIT="uncommitted"
fi

{
    echo "run_id,timestamp,thread_count,build_preset,git_commit,project_root"
    printf '%s,%s,%s,%s,%s,%s\n' \
        "${RUN_ID}" "$(date -Is)" "${THREADS}" "${BUILD_PRESET}" "${GIT_COMMIT}" "${PROJECT_ROOT}"
} > "${OUT_DIR}/metadata.csv"

echo "run_id,command,status,elapsed_seconds,raw_log" > "${OUT_DIR}/command_runs.csv"

run_and_log() {
    local name="$1"
    local workdir="$2"
    shift 2

    local log_path="${RAW_DIR}/${name}.log"
    local start_ns end_ns elapsed_ns elapsed_seconds status
    start_ns="$(date +%s%N)"
    (
        cd "${workdir}" || exit 1
        "$@"
    ) > "${log_path}" 2>&1
    status=$?
    end_ns="$(date +%s%N)"
    elapsed_ns=$((end_ns - start_ns))
    elapsed_seconds="$(awk -v ns="${elapsed_ns}" 'BEGIN { printf "%.3f", ns / 1000000000 }')"

    printf '%s,%s,%s,%s,%s\n' "${RUN_ID}" "${name}" "${status}" "${elapsed_seconds}" "${log_path}" \
        >> "${OUT_DIR}/command_runs.csv"
    return "${status}"
}

failures=0

run_and_log "configure" "${CKKS_ROOT}" cmake --preset "${BUILD_PRESET}" || failures=$((failures + 1))
run_and_log "build" "${CKKS_ROOT}" cmake --build --preset "${BUILD_PRESET}" -j "${THREADS}" || failures=$((failures + 1))
run_and_log "ctest" "${BUILD_DIR}" env OMP_NUM_THREADS="${THREADS}" OPENBLAS_NUM_THREADS="${THREADS}" ctest --output-on-failure || failures=$((failures + 1))
run_and_log "demo_4" "${BUILD_DIR}" env OMP_NUM_THREADS="${THREADS}" OPENBLAS_NUM_THREADS="${THREADS}" ./demo_4 || failures=$((failures + 1))
run_and_log "demo_4_MLWE" "${BUILD_DIR}" env OMP_NUM_THREADS="${THREADS}" OPENBLAS_NUM_THREADS="${THREADS}" ./demo_4_MLWE || failures=$((failures + 1))

python3 "${SCRIPT_DIR}/parse_benchmark_logs.py" --out-dir "${OUT_DIR}" --run-id "${RUN_ID}" --threads "${THREADS}"

if [[ "${failures}" -ne 0 ]]; then
    echo "Benchmark finished with ${failures} failed command(s). CSV files were still written to ${OUT_DIR}." >&2
    exit 1
fi

echo "Benchmark CSV files written to ${OUT_DIR}"
