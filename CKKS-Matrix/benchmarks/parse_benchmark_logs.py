#!/usr/bin/env python3
"""Parse CKKS-Matrix benchmark raw logs into stable CSV files."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


CTEST_RE = re.compile(
    r"^\s*(?P<ordinal>\d+)/(?P<total>\d+)\s+Test\s+#(?P<index>\d+):\s+"
    r"(?P<name>\S+)\s+\.+\s+(?P<status>\S+)\s+(?P<seconds>[0-9.]+)\s+sec"
)
TIMING_RE = re.compile(r"^(?P<name>[^:]+):\s+(?P<value>[0-9]+(?:\.[0-9]+)?)\s+ms$")
MSE_RE = re.compile(r"^MSE:\s+(?P<value>[-+0-9.eE]+)")
MAX_ERROR_RE = re.compile(r"^Max abs error:\s+(?P<value>[-+0-9.eE]+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--threads", required=True, type=int)
    return parser.parse_args()


def parse_ctest(out_dir: Path, run_id: str, threads: int) -> None:
    log_path = out_dir / "raw" / "ctest.log"
    rows: list[dict[str, object]] = []
    if log_path.exists():
        for line in log_path.read_text(errors="replace").splitlines():
            match = CTEST_RE.match(line)
            if not match:
                continue
            rows.append(
                {
                    "run_id": run_id,
                    "thread_count": threads,
                    "test_index": int(match.group("index")),
                    "test_name": match.group("name"),
                    "status": match.group("status"),
                    "elapsed_seconds": match.group("seconds"),
                    "ordinal": int(match.group("ordinal")),
                    "total": int(match.group("total")),
                }
            )

    with (out_dir / "ctest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "run_id",
                "thread_count",
                "test_index",
                "test_name",
                "status",
                "elapsed_seconds",
                "ordinal",
                "total",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def parse_demo_metrics(out_dir: Path, run_id: str, threads: int) -> None:
    rows: list[dict[str, object]] = []
    for target in ("demo_4", "demo_4_MLWE"):
        log_path = out_dir / "raw" / f"{target}.log"
        if not log_path.exists():
            continue

        record_index = 0
        for line_number, line in enumerate(log_path.read_text(errors="replace").splitlines(), start=1):
            stripped = line.strip()
            timing = TIMING_RE.match(stripped)
            mse = MSE_RE.match(stripped)
            max_error = MAX_ERROR_RE.match(stripped)

            if timing:
                metric = timing.group("name")
                value = timing.group("value")
                unit = "ms"
            elif mse:
                metric = "MSE"
                value = mse.group("value")
                unit = "squared_error"
            elif max_error:
                metric = "Max abs error"
                value = max_error.group("value")
                unit = "absolute_error"
            else:
                continue

            record_index += 1
            rows.append(
                {
                    "run_id": run_id,
                    "thread_count": threads,
                    "target": target,
                    "record_index": record_index,
                    "metric": metric,
                    "value": value,
                    "unit": unit,
                    "source_line": line_number,
                }
            )

    with (out_dir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "run_id",
                "thread_count",
                "target",
                "record_index",
                "metric",
                "value",
                "unit",
                "source_line",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    parse_ctest(args.out_dir, args.run_id, args.threads)
    parse_demo_metrics(args.out_dir, args.run_id, args.threads)


if __name__ == "__main__":
    main()
