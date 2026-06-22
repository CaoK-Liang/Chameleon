# Hippo CKKS-Matrix

`CKKS-Matrix` is the encrypted matrix-computation backend used by Hippo's
Transformer private inference path. It provides CKKS/RLWE/MLWE data structures,
packing utilities, PT-CT multiplication, SinC/batch-CCMM prototypes, and
low-level SEAL helpers used by `Transformer-CKKS`.

## Main Features

- Coefficient-packed RLWE and MLWE matrix representations.
- RLWE to MLWE modulus decomposition.
- MLWE to RLWE modulus packing and key-switching helpers.
- PT-CT matrix multiplication for QKV, FFN, and projection layers.
- CT-CT/SinC-style batch matrix multiplication prototypes for attention score
  and attention head evaluation.
- OpenBLAS-backed modular matrix multiplication helpers.
- RLWE and MLWE ciphertext-matrix transpose prototypes.
- Timing, error, and demo utilities for repeatable operator measurement.

## Source Layout

```text
src/algorithm2.*          PT-CT and MLWE-chain core path.
src/blas_ppmm.*           OpenBLAS modular PP-MM backend.
src/rlwe_batch_ccmm.*     SinC/batch-CCMM prototype.
src/rlwe_transpose.*      RLWE C-MT transpose.
src/mlwe_transpose.*      MLWE C-MT transpose.
src/seal_helpers.*        SEAL context and encoding helpers.
src/seal_low_level.*      SEAL NTT/RNS/key-switch helper code.
src/matrix.*              Matrix containers and numeric utilities.
src/modular_arith.*       RNS and modular arithmetic utilities.
src/options.*             Demo command-line options.
src/timing.*              Timing and reporting helpers.

demo/                     Operator demos.
benchmarks/               Benchmark drivers and output format docs.
```

## Demo Targets

```text
demo_4
demo_4_MLWE
demo_4-CT-PT
demo_rlwe_transpose
demo_mlwe_transpose
demo_rlwe_batch_ccmm
demo_test_GEMM
bench_plain_double_ops
```

## Dependencies

Build the root Hippo HE prefix first:

```text
/root/Project-R-main/local
```

This prefix should contain SEAL 4.3 and Intel HEXL. See the root
`README.md` for the full dependency build commands.

System packages:

```bash
sudo apt-get install -y build-essential cmake ninja-build libopenblas-dev
```

## Build

```bash
export HIPPO_ROOT=/root/Project-R-main
cd "$HIPPO_ROOT/CKKS-Matrix"

cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPROJECT_R_ROOT="$HIPPO_ROOT" \
  -DPROJECT_R_LOCAL_PREFIX="$HIPPO_ROOT/local"

cmake --build build --parallel 64
```

Build one target:

```bash
cmake --build build --target demo_test_GEMM --parallel 64
```

## Run

PT-CT/GEMM comparison:

```bash
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 ./build/demo_test_GEMM
```

SinC/batch-CCMM prototype:

```bash
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 ./build/demo_rlwe_batch_ccmm
```

Transpose prototypes:

```bash
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 ./build/demo_rlwe_transpose
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 ./build/demo_mlwe_transpose
```

## Relationship to Transformer-CKKS

`Transformer-CKKS` directly compiles selected files from this directory. The
main reuse points are:

- PT-CT matrix multiplication for `QKV`, `FC1`, `FC2`, and
  `Multi-head attention`.
- SinC/batch-CCMM logic for `Attention score` and `Attention head`.
- SEAL encoding, NTT, and key-switch helper code.
- Matrix containers and timing utilities.

After changing shared CKKS-Matrix code, rebuild Transformer-CKKS:

```bash
cd /root/Project-R-main/Transformer-CKKS
cmake --build build-sci --target demo_encoder_24layer --parallel 64
```
