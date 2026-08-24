# Chameleon CPU Private Transformer Runtime

Project repository: [CaoK-Liang/Chameleon](https://github.com/CaoK-Liang/Chameleon)

This repository contains a CPU implementation of hybrid CKKS/MPC Transformer
inference. It provides one runtime and one executable for the following model
shapes:

| Model | Sequence length | Hidden size | FFN size | Heads | Default layers |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-2 | 64 | 768 | 3072 | 12 | 12 |
| BERT-base | 128 | 768 | 3072 | 12 | 12 |
| BERT-large | 128 | 1024 | 4096 | 16 | 24 |

The executable uses deterministic synthetic inputs and weights to exercise the
private Transformer pipeline. It does not load pretrained checkpoints, tokenize
text, generate tokens, or emit model-quality metrics. Normal output is limited
to setup time, per-stage time, HE/MPC conversion time, communication, protocol
rounds, and aggregate accounting.

## Repository layout

```text
CKKS-Matrix/                  CKKS, coefficient packing, ModPack, and SinC code
Transformer-CKKS/             Transformer operators, runtime, and executable
cmake/chameleon-env.sh        Optional environment helper
scripts/run_final_models.sh   Standalone three-model runner
scripts/run_two_party_models.sh
third_party/hexl-1.2.4/       Bundled Intel HEXL source
third_party/SEAL-4.1-bs/      Bundled patched Microsoft SEAL source
```

Generated build directories and local installation prefixes are not source
directories and can be recreated with the instructions below.

## 1. Platform requirements

The current build targets 64-bit Linux and compiles with AES, RDSEED, SSE4.1,
AVX, and AVX2 instructions. Verify CPU support before building:

```bash
lscpu | grep -m1 '^Flags:'
```

The flags list must include at least `aes`, `rdseed`, and `avx2`.

On Ubuntu or Debian, install the required packages with:

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential cmake ninja-build git pkg-config \
  libopenblas-dev libssl-dev libgmp-dev libmpfr-dev \
  zlib1g-dev libzstd-dev \
  autoconf automake libtool
```

The tested toolchain uses CMake with Ninja, a C++17 compiler, OpenMP, OpenBLAS,
OpenSSL, GMP, patched SEAL 4.1-bs, and Intel HEXL 1.2.4.

## 2. Set portable paths

Run the remaining commands from the repository root. The build does not require
a fixed installation path.

```bash
cd /path/to/chameleon

export CHAMELEON_ROOT="$(pwd)"
export CHAMELEON_SEAL_PREFIX="${CHAMELEON_ROOT}/local-seal41-bs"
export CHAMELEON_OPENBLAS_ROOT="${CHAMELEON_ROOT}/local-openblas-real"
export CHAMELEON_DEPS_BUILD="${TMPDIR:-/tmp}/chameleon-deps-build"
export BUILD_JOBS="${BUILD_JOBS:-8}"
```

The optional environment helper derives the repository path from its own
location and exports the same runtime search paths:

```bash
source "${CHAMELEON_ROOT}/cmake/chameleon-env.sh"
```

## 3. Prepare OpenBLAS

`Transformer-CKKS/CMakeLists.txt` expects an OpenBLAS prefix containing
`include/cblas.h` and `lib/libopenblas.so`. The following creates a local prefix
that points to the system package without copying the library:

```bash
mkdir -p "${CHAMELEON_OPENBLAS_ROOT}"

OPENBLAS_INCLUDE_DIR="$(pkg-config --variable=includedir openblas)"
OPENBLAS_LIBRARY_DIR="$(pkg-config --variable=libdir openblas)"

test -f "${OPENBLAS_INCLUDE_DIR}/cblas.h"
test -e "${OPENBLAS_LIBRARY_DIR}/libopenblas.so"

ln -sfn "${OPENBLAS_INCLUDE_DIR}" \
  "${CHAMELEON_OPENBLAS_ROOT}/include"
ln -sfn "${OPENBLAS_LIBRARY_DIR}" \
  "${CHAMELEON_OPENBLAS_ROOT}/lib"
```

If OpenBLAS is installed in a custom prefix that already has `include/` and
`lib/`, set `CHAMELEON_OPENBLAS_ROOT` to that prefix instead.

## 4. Build bundled HEXL and patched SEAL

Install both libraries into the same local prefix. HEXL must be installed
before configuring SEAL. On a clean machine, HEXL's CMake configuration fetches
its pinned `cpu_features` dependency, so this step requires network access unless
that dependency has already been populated in the build tree.

```bash
cmake -S "${CHAMELEON_ROOT}/third_party/hexl-1.2.4" \
  -B "${CHAMELEON_DEPS_BUILD}/hexl" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${CHAMELEON_SEAL_PREFIX}" \
  -DHEXL_BENCHMARK=OFF \
  -DHEXL_TESTING=OFF

cmake --build "${CHAMELEON_DEPS_BUILD}/hexl" \
  --parallel "${BUILD_JOBS}"
cmake --install "${CHAMELEON_DEPS_BUILD}/hexl"

cmake -S "${CHAMELEON_ROOT}/third_party/SEAL-4.1-bs" \
  -B "${CHAMELEON_DEPS_BUILD}/seal" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${CHAMELEON_SEAL_PREFIX}" \
  -DCMAKE_PREFIX_PATH="${CHAMELEON_SEAL_PREFIX}" \
  -DSEAL_USE_INTEL_HEXL=ON \
  -DSEAL_USE_MSGSL=OFF \
  -DSEAL_BUILD_DEPS=OFF \
  -DSEAL_BUILD_EXAMPLES=OFF \
  -DSEAL_BUILD_TESTS=OFF \
  -DSEAL_BUILD_BENCH=OFF

cmake --build "${CHAMELEON_DEPS_BUILD}/seal" \
  --parallel "${BUILD_JOBS}"
cmake --install "${CHAMELEON_DEPS_BUILD}/seal"
```

Check the installation before configuring the Transformer runtime:

```bash
test -f "${CHAMELEON_SEAL_PREFIX}/lib/libhexl.a"
test -f "${CHAMELEON_SEAL_PREFIX}/lib/libseal-4.1.a"
test -d "${CHAMELEON_SEAL_PREFIX}/lib/cmake/SEAL-4.1"
```

## 5. Build the standalone runtime

```bash
cmake -S "${CHAMELEON_ROOT}/Transformer-CKKS" \
  -B "${CHAMELEON_ROOT}/Transformer-CKKS/build-final" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCHAMELEON_ROOT="${CHAMELEON_ROOT}" \
  -DCHAMELEON_SEAL_PREFIX="${CHAMELEON_SEAL_PREFIX}" \
  -DCHAMELEON_OPENBLAS_ROOT="${CHAMELEON_OPENBLAS_ROOT}" \
  -DTRANSFORMER_CKKS_USE_EZPC_SCI=OFF

cmake --build "${CHAMELEON_ROOT}/Transformer-CKKS/build-final" \
  --target demo_encoder_24layer \
  --parallel "${BUILD_JOBS}"
```

Run all three one-layer smoke tests:

```bash
LAYERS_MODE=smoke \
HE_THREADS="${HE_THREADS:-64}" \
MPC_THREADS="${MPC_THREADS:-32}" \
"${CHAMELEON_ROOT}/scripts/run_final_models.sh"
```

Run the default full depths with:

```bash
"${CHAMELEON_ROOT}/scripts/run_final_models.sh"
```

The standalone logs are written to
`Transformer-CKKS/build-final/final_runs/`. Override `BUILD_DIR`, `LOG_DIR`,
`HE_THREADS`, `MPC_THREADS`, or `LAYERS_MODE` through environment variables.

## 6. Build EzPC/SCI for two-party execution

EzPC is an external dependency and is not bundled in this repository. Place a
compatible EzPC checkout at any location and export its absolute path:

```bash
export EZPC_ROOT="/path/to/EzPC"
export SCI_BUILD_DIR="${EZPC_ROOT}/SCI/build"
export SCI_INSTALL_PREFIX="${SCI_BUILD_DIR}/install"
```

Build and install the SCI static libraries:

```bash
cmake -S "${EZPC_ROOT}/SCI" \
  -B "${SCI_BUILD_DIR}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${SCI_INSTALL_PREFIX}" \
  -DBUILD_TESTS=OFF \
  -DBUILD_NETWORKS=OFF \
  -DNO_REVEAL_OUTPUT=OFF

cmake --build "${SCI_BUILD_DIR}" \
  --target install \
  --parallel "${BUILD_JOBS}"
```

The two-party runtime requires these installed archives:

```text
libSCI-OT.a
libSCI-BuildingBlocks.a
libSCI-LinearOT.a
libSCI-GC.a
libSCI-Math.a
libSCI-FloatingPoint.a
```

Configure and build the SCI-enabled executable:

```bash
cmake -S "${CHAMELEON_ROOT}/Transformer-CKKS" \
  -B "${CHAMELEON_ROOT}/Transformer-CKKS/build-final-2pc" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCHAMELEON_ROOT="${CHAMELEON_ROOT}" \
  -DCHAMELEON_SEAL_PREFIX="${CHAMELEON_SEAL_PREFIX}" \
  -DCHAMELEON_OPENBLAS_ROOT="${CHAMELEON_OPENBLAS_ROOT}" \
  -DTRANSFORMER_CKKS_USE_EZPC_SCI=ON \
  -DTRANSFORMER_CKKS_USE_VOLE_OT=OFF \
  -DEZPC_ROOT="${EZPC_ROOT}" \
  -DSCI_INSTALL_PREFIX="${SCI_INSTALL_PREFIX}"

cmake --build "${CHAMELEON_ROOT}/Transformer-CKKS/build-final-2pc" \
  --target demo_encoder_24layer \
  --parallel "${BUILD_JOBS}"
```

## 7. Run the two-party simulation

The supplied runner starts Alice and Bob as two local processes. It uses three
consecutive main ports beginning at `BASE_PORT`; SCI additionally uses ports at
offsets from those main ports. Ensure the selected range is free.

```bash
LAYERS_MODE=smoke \
BASE_PORT=28000 \
HE_THREADS="${HE_THREADS:-64}" \
MPC_THREADS="${MPC_THREADS:-32}" \
"${CHAMELEON_ROOT}/scripts/run_two_party_models.sh"
```

For full-depth GPT-2, BERT-base, and BERT-large runs:

```bash
BASE_PORT=28000 \
"${CHAMELEON_ROOT}/scripts/run_two_party_models.sh"
```

Alice and Bob logs are stored separately under
`Transformer-CKKS/build-final-2pc/two_party_runs/`. The runner also accepts
`BUILD_DIR`, `LOG_DIR`, `TIMEOUT_SECONDS`, and the thread variables above.

## 8. Output and accounting

The executable reports only performance and communication fields:

- `[stage-profile]`: ten Transformer stage times and communication volumes.
- `[conversion-profile]`: individual MPC/RLWE/SinC bridge costs.
- `[phase-profile]`: HE compute versus HE/MPC conversion.
- `setup_ms`, `total(stage sum)`, and `total(measured)`.
- In two-party mode, main socket bytes and rounds plus SCI F2R/setup statistics.

`accounting_status=PASS` means all measured stage time and communication have
been assigned to HE compute or HE/MPC conversion. Communication is printed in
decimal megabytes (`1 MB = 10^6 bytes`).

## 9. Current CKKS contexts

| Operators | Polynomial degree | Coefficient modulus bits | Scale |
| --- | ---: | --- | ---: |
| QKV, MHA, FC1, FC2 | 8192 | `{60,40,60}` | `2^40` |
| Attention score/head | 4096 | `{38,32,38}` | `2^32` |
| Softmax | 32768 | `{58,38x15,42,58}` | `2^38` |
| LayerNorm1/2 | 32768 | `{58,42x6,53,53,40,58}` | `2^40` |
| GELU | 32768 | `{60,45x7,60}` | `2^45` |

The coefficient-modulus totals fit the SEAL HomomorphicEncryption.org `tc128`
bounds for their polynomial degrees. The current contexts are constructed with
`sec_level_type::none`, so this bound is not enforced automatically at runtime.

## Third-party provenance

The READMEs, copyright notices, citations, and licenses below `third_party/`
belong to their respective upstream projects and are intentionally preserved.
