#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CKKS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${CKKS_DIR}/build"
RESULT_DIR="${CKKS_DIR}/benchmarks/results/mlwe_transpose_table2"
REPEAT="${REPEAT:-10}"

mkdir -p "${RESULT_DIR}"

cmake -S "${CKKS_DIR}" -B "${BUILD_DIR}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-11 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-11
cmake --build "${BUILD_DIR}" --target demo_mlwe_transpose -j"$(nproc)"

CSV="${RESULT_DIR}/table2_reproduction.csv"
printf '%s\n' \
  'parameter,d,repeat,latency_s,accuracy_bit,key_size_mb,max_abs_error,mse,plaintext_period,large_error_count,worst_row,worst_col,worst_expected,worst_actual' \
  > "${CSV}"

for param in fst11 lt12; do
  LOG="${RESULT_DIR}/${param}_repeat${REPEAT}.txt"
  "${BUILD_DIR}/demo_mlwe_transpose" --param "${param}" --repeat "${REPEAT}" | tee "${LOG}"
  python3 - "${LOG}" "${CSV}" <<'PY'
import csv
import sys

log_path, csv_path = sys.argv[1], sys.argv[2]
summary = None
repeat = None
with open(log_path, encoding="utf-8", errors="replace") as fh:
    for line in fh:
        line = line.strip()
        if line.startswith("parameter="):
            for item in line.split(","):
                key, value = item.strip().split("=", 1)
                if key == "repeat":
                    repeat = value
        if line.startswith("mlwe_table2_reproduction,"):
            summary = {}
            for item in line.split(",")[1:]:
                key, value = item.strip().split("=", 1)
                summary[key] = value

if summary is None:
    raise SystemExit(f"no mlwe_table2_reproduction line found in {log_path}")
summary["repeat"] = repeat or ""
fields = [
    "parameter", "d", "repeat", "latency_s", "accuracy_bit", "key_size_mb",
    "max_abs_error", "mse", "plaintext_period", "large_error_count",
    "worst_row", "worst_col", "worst_expected", "worst_actual",
]
with open(csv_path, "a", newline="", encoding="utf-8") as out:
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writerow({field: summary.get(field, "") for field in fields})
PY
done

echo "Wrote ${CSV}"
