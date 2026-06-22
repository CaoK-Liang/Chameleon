# Hippo

Hippo is an experimental system for privacy-preserving Transformer inference. The
main implementation combines CKKS matrix operators, CKKS-based nonlinear
approximations, and an EzPC/SCI two-party runtime to evaluate encrypted BERT
encoder inference under configurable network settings.

The repository was formerly developed as `Project-R`. The public project name is
now **Hippo**.

## What Hippo Contains

```text
Hippo/
  CKKS-Matrix/          CKKS/RLWE/MLWE matrix multiplication kernels.
  Transformer-CKKS/     End-to-end BERT encoder private inference demos.
  EzPC/                 Optional local EzPC/SCI checkout used by 2PC builds.
  third_party/
    SEAL-4.1-bs/        Patched SEAL 4.1 branch used by nonlinear HE operators.
    SEAL-4.3.3/         SEAL 4.3 source used by CKKS-Matrix and comparison paths.
    hexl*/              Intel HEXL sources used by SEAL builds.
  cmake/                Root smoke-test CMake helpers.
  src/                  Minimal CKKS smoke test.
```

The most important subproject is `Transformer-CKKS`. It supports:

- `bert-base` with sequence length 64 or 128 and 12 continuous encoder layers.
- `bert-large` with sequence length 128 and 24 continuous encoder layers.
- Standalone single-process measurement.
- Normal two-party interaction mode, where Alice is the server and Bob is the
  client.
- Per-stage timing and communication accounting for:
  `QKV`, `Attention score`, `Softmax`, `Attention head`,
  `Multi-head attention`, `LayerNorm1`, `FC1`, `GELU`, `FC2`, and `LayerNorm2`.
- Network emulation scripts for `NONE`, `LAN`, `WAN1`, `WAN2`, `WAN3`, `WAN4`,
  and extra RTT tests.

The current Transformer path evaluates encoder blocks only. It does not yet
implement token embedding, attention masks, pooler, or classifier heads.

## Dependency Policy

`third_party/SEAL-4.1-bs` is intentionally included in this repository because it
is a patched SEAL 4.1 branch and is not easy to recover from public package
managers. Build artifacts are not intended to be committed.

Recommended local install prefixes:

```text
<repo>/local              SEAL 4.3 + HEXL install prefix.
<repo>/local-seal41-bs    patched SEAL 4.1-bs + HEXL install prefix.
<repo>/EzPC/SCI/build/install
                          EzPC/SCI install prefix for two-party builds.
```

These install prefixes are generated locally and ignored by Git.

## System Requirements

The code has been exercised on Linux with GCC, CMake, Ninja, OpenBLAS, OpenMP,
OpenSSL, GMP, and MPFR. Install baseline packages first:

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential gcc g++ cmake ninja-build git pkg-config \
  libopenblas-dev libssl-dev libgmp-dev libmpfr-dev \
  autoconf automake libtool texinfo yasm nasm
```

The experiments in this repository typically use:

- HE/OpenMP threads: up to 64.
- MPC/SCI threads: 32 per party.
- `tc netem` on loopback for local two-party network emulation.

## Build HE Dependencies

Set a root variable:

```bash
export HIPPO_ROOT=/root/Project-R-main
```

### Build HEXL + SEAL 4.3

This prefix is used by `CKKS-Matrix` and SEAL 4.3 comparison builds.

```bash
cd "$HIPPO_ROOT/third_party/hexl"
cmake -S . -B build-project-r -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$HIPPO_ROOT/local" \
  -DHEXL_BENCHMARK=OFF \
  -DHEXL_TESTING=OFF
cmake --build build-project-r --parallel 64
cmake --install build-project-r

cd "$HIPPO_ROOT/third_party/SEAL-4.3.3"
cmake -S . -B build-project-r -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$HIPPO_ROOT/local" \
  -DCMAKE_PREFIX_PATH="$HIPPO_ROOT/local" \
  -DSEAL_USE_INTEL_HEXL=ON \
  -DSEAL_BUILD_DEPS=OFF \
  -DSEAL_BUILD_EXAMPLES=OFF \
  -DSEAL_BUILD_TESTS=OFF
cmake --build build-project-r --parallel 64
cmake --install build-project-r
```

### Build HEXL + Patched SEAL 4.1-bs

This prefix is the default nonlinear-operator dependency for
`Transformer-CKKS`.

```bash
cd "$HIPPO_ROOT/third_party/hexl-1.2.4"
cmake -S . -B build-project-r -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$HIPPO_ROOT/local-seal41-bs" \
  -DHEXL_BENCHMARK=OFF \
  -DHEXL_TESTING=OFF
cmake --build build-project-r --parallel 64
cmake --install build-project-r

cd "$HIPPO_ROOT/third_party/SEAL-4.1-bs"
cmake -S . -B build-project-r -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$HIPPO_ROOT/local-seal41-bs" \
  -DCMAKE_PREFIX_PATH="$HIPPO_ROOT/local-seal41-bs" \
  -DSEAL_USE_INTEL_HEXL=ON \
  -DSEAL_BUILD_DEPS=OFF \
  -DSEAL_BUILD_EXAMPLES=OFF \
  -DSEAL_BUILD_TESTS=OFF
cmake --build build-project-r --parallel 64
cmake --install build-project-r
```

## Build CKKS-Matrix

```bash
cd "$HIPPO_ROOT/CKKS-Matrix"
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPROJECT_R_ROOT="$HIPPO_ROOT" \
  -DPROJECT_R_LOCAL_PREFIX="$HIPPO_ROOT/local"
cmake --build build --parallel 64
```

Run a basic PT-CT/GEMM demo:

```bash
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 ./build/demo_test_GEMM
```

## Build EzPC/SCI for Two-Party Mode

Two-party Transformer inference requires a built SCI install prefix at:

```text
$HIPPO_ROOT/EzPC/SCI/build/install
```

If the prefix is missing, build SCI from the bundled EzPC checkout:

```bash
cd "$HIPPO_ROOT/EzPC/SCI"
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$HIPPO_ROOT/EzPC/SCI/build/install"
cmake --build build --parallel 64
cmake --install build
```

If `EzPC/` is absent in a fresh clone, place an EzPC checkout at that path first:

```bash
cd "$HIPPO_ROOT"
git clone https://github.com/mpc-msri/EzPC.git EzPC
```

Depending on compiler version, EzPC/SCI may require local compatibility fixes in
upstream code, such as missing standard headers in older files. The current
server tree contains the fixes used for Hippo experiments.

## Build Transformer-CKKS

### Standalone Build

Standalone builds do not support `--2pc`.

```bash
cd "$HIPPO_ROOT/Transformer-CKKS"
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPROJECT_R_ROOT="$HIPPO_ROOT" \
  -DPROJECT_R_LOCAL_PREFIX="$HIPPO_ROOT/local" \
  -DEUSTON_SEAL_BS_PREFIX="$HIPPO_ROOT/local-seal41-bs" \
  -DUSE_EUSTON_SEAL_BS=ON \
  -DTRANSFORMER_CKKS_USE_EZPC_SCI=OFF
cmake --build build --target demo_encoder_layer demo_encoder_24layer --parallel 64
```

### Two-Party Build

Use `build-sci` for real Alice/Bob interaction:

```bash
cd "$HIPPO_ROOT/Transformer-CKKS"
cmake -S . -B build-sci -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPROJECT_R_ROOT="$HIPPO_ROOT" \
  -DPROJECT_R_LOCAL_PREFIX="$HIPPO_ROOT/local" \
  -DEUSTON_SEAL_BS_PREFIX="$HIPPO_ROOT/local-seal41-bs" \
  -DUSE_EUSTON_SEAL_BS=ON \
  -DTRANSFORMER_CKKS_USE_EZPC_SCI=ON \
  -DEZPC_ROOT="$HIPPO_ROOT/EzPC" \
  -DSCI_INSTALL_PREFIX="$HIPPO_ROOT/EzPC/SCI/build/install"
cmake --build build-sci --target demo_encoder_layer demo_encoder_24layer --parallel 64
```

## Run Transformer Inference

### Standalone Encoder

```bash
cd "$HIPPO_ROOT/Transformer-CKKS"
OMP_NUM_THREADS=64 OPENBLAS_NUM_THREADS=64 \
./build/demo_encoder_24layer \
  --model=bert-base --seq=128 --layers=12 \
  --he-threads=64 --mpc-threads=32 \
  --hidden-std=1.0 --weight-std=0.02 --share-mask-std=0.003
```

### Two-Party Encoder

Alice is the server. Bob is the client. The main socket uses `--port`; the SCI
bridge uses `port + 10000`.

Alice:

```bash
cd "$HIPPO_ROOT/Transformer-CKKS"
OMP_NUM_THREADS=64 OPENBLAS_NUM_THREADS=64 \
./build-sci/demo_encoder_24layer \
  --2pc --party=1 --port=18000 \
  --model=bert-base --seq=128 --layers=12 \
  --he-threads=64 --mpc-threads=32 \
  --hidden-std=1.0 --weight-std=0.02 --share-mask-std=0.003
```

Bob:

```bash
cd "$HIPPO_ROOT/Transformer-CKKS"
OMP_NUM_THREADS=64 OPENBLAS_NUM_THREADS=64 \
./build-sci/demo_encoder_24layer \
  --2pc --party=2 --ip=127.0.0.1 --port=18000 \
  --model=bert-base --seq=128 --layers=12 \
  --he-threads=64 --mpc-threads=32 \
  --hidden-std=1.0 --weight-std=0.02 --share-mask-std=0.003
```

### One-Command Network Benchmark

The following script runs `bert-base-64`, `bert-base-128`, and `bert-large-128`
under `NONE`, `LAN`, `WAN1`, `WAN2`, `WAN3`, and `WAN4`:

```bash
cd "$HIPPO_ROOT/Transformer-CKKS"
sudo ./run_project_r_all_networks_bert.sh
```

Network presets:

```text
NONE  no tc qdisc
LAN   delay 0.25ms, rate 1gbit
WAN1  delay 2ms,    rate 400mbit
WAN2  delay 40ms,   rate 400mbit
WAN3  delay 2ms,    rate 100mbit
WAN4  delay 40ms,   rate 100mbit
```

`tc netem delay` is one-way delay on loopback, so these values correspond to
approximately double the listed delay as RTT.

## Output Files

The network benchmark writes a timestamped directory under:

```text
$HIPPO_ROOT/OUTPUT/project_r_all_networks_<timestamp>/
```

Important files:

```text
project_r_all_networks_results.tsv   Per case total time and communication.
project_r_all_networks_stages.tsv    Per stage time and communication.
project_r_all_networks_summary.txt   Human-readable case summary.
driver.log                           Script log.
run_manifest.txt                     Model, network, and thread configuration.
```

## Root Smoke Test

The root directory has a minimal CKKS smoke test:

```bash
cd "$HIPPO_ROOT"
cmake --preset release
cmake --build --preset release
./build/release/ckks_smoke
```
