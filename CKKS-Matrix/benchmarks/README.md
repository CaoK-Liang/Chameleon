# CKKS-Matrix Benchmarks

This directory contains benchmark helpers for Hippo's CKKS-Matrix backend.

The scripts are intended for operator-level experiments rather than full
Transformer inference. For full BERT encoder runs, use
`Transformer-CKKS/run_project_r_all_networks_bert.sh`.

## Baseline Benchmark

```bash
cd /root/Project-R-main/CKKS-Matrix
THREADS=8 RUN_ID=my_run ./benchmarks/run_benchmarks.sh
```

The script configures a Release build, builds the benchmark targets, and runs:

```text
ctest --output-on-failure
demo_4
demo_4_MLWE
```

## Output Layout

Results are written under:

```text
benchmarks/results/<RUN_ID>/
```

Files:

```text
command_runs.csv   Configure/build/test/demo command status and wall time.
ctest.csv          CTest status and duration.
metrics.csv        Parsed timing, max error, and MSE from demo output.
metadata.csv       Run label, timestamp, thread count, and git commit.
raw/               Raw logs for local inspection.
```

`raw/` is local output and should not be committed.

## Thread Sweeps

Examples:

```bash
THREADS=16 RUN_ID=t16 ./benchmarks/run_benchmarks.sh
THREADS=32 RUN_ID=t32 ./benchmarks/run_benchmarks.sh
THREADS=64 RUN_ID=t64 ./benchmarks/run_benchmarks.sh
```

For full Transformer runs on the current evaluation machine, prefer:

```text
--he-threads=64
--mpc-threads=32
OMP_NUM_THREADS=64
OPENBLAS_NUM_THREADS=64
```

## Transpose Tables

The helper scripts below reproduce the local RLWE/MLWE transpose tables:

```bash
./benchmarks/run_rlwe_transpose_table2.sh
./benchmarks/run_mlwe_transpose_table2.sh
```
