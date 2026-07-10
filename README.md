# Chameleon

CPU repository: [CaoK-Liang/Chameleon](https://github.com/CaoK-Liang/Chameleon)

Chameleon is a hybrid CKKS/MPC private Transformer encoder runtime. This repository
contains the single retained CPU implementation:

- Patched Microsoft SEAL 4.1-bs for CKKS.
- Intel HEXL 1.2.4 for low-level polynomial arithmetic.
- Real OpenBLAS for the UA/PT-CT matrix path.
- Optional EzPC/SCI support for Alice/Bob execution.

The encoder data flow and operator logic match Chameleon-GPU. Only the HE and matrix
backends differ.

## Models

```text
gpt2        seq=64    default 12 layers
bert-base   seq=128   default 12 layers
bert-large  seq=128   default 24 layers
```

`gpt2-64` uses hidden size 768 and 12 attention heads.

## Retained Layout

```text
CKKS-Matrix/             CPU CKKS/ModPack/SinC implementation.
Transformer-CKKS/        Final encoder runtime and executable.
third_party/
  hexl-1.2.4/            Retained HEXL source.
  SEAL-4.1-bs/           Retained patched SEAL source.
local-seal41-bs/         Current SEAL/HEXL install prefix.
local-openblas-real/     Current real OpenBLAS install prefix.
scripts/run_final_models.sh
```

Historical SEAL 4.3, compatibility prefixes, placeholder OpenBLAS, isolated
operator demos, A/B benchmarks and old build trees have been removed.

## System Packages

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential cmake ninja-build git pkg-config \
  libssl-dev libgmp-dev libmpfr-dev \
  autoconf automake libtool
```

The retained local dependency prefixes are ready to use. To rebuild patched
SEAL and HEXL from source:

```bash
export CHAMELEON_ROOT=/root/Chameleon

cmake -S "${CHAMELEON_ROOT}/third_party/hexl-1.2.4" \
  -B /tmp/chameleon-hexl-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${CHAMELEON_ROOT}/local-seal41-bs" \
  -DHEXL_BENCHMARK=OFF -DHEXL_TESTING=OFF
cmake --build /tmp/chameleon-hexl-build -j 64
cmake --install /tmp/chameleon-hexl-build

cmake -S "${CHAMELEON_ROOT}/third_party/SEAL-4.1-bs" \
  -B /tmp/chameleon-seal-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${CHAMELEON_ROOT}/local-seal41-bs" \
  -DCMAKE_PREFIX_PATH="${CHAMELEON_ROOT}/local-seal41-bs" \
  -DSEAL_USE_INTEL_HEXL=ON \
  -DSEAL_BUILD_DEPS=OFF \
  -DSEAL_BUILD_EXAMPLES=OFF \
  -DSEAL_BUILD_TESTS=OFF
cmake --build /tmp/chameleon-seal-build -j 64
cmake --install /tmp/chameleon-seal-build
```

## Build

```bash
cd /root/Chameleon
source cmake/chameleon-env.sh

cmake -S Transformer-CKKS -B Transformer-CKKS/build-final \
  -DCMAKE_BUILD_TYPE=Release \
  -DCHAMELEON_SEAL_PREFIX=/root/Chameleon/local-seal41-bs \
  -DCHAMELEON_OPENBLAS_ROOT=/root/Chameleon/local-openblas-real \
  -DTRANSFORMER_CKKS_USE_EZPC_SCI=OFF

cmake --build Transformer-CKKS/build-final \
  --target demo_encoder_24layer -j 64
```

The final build graph contains one runtime library and one executable.

## Run

One-layer smoke tests:

```bash
cd /root/Chameleon

OMP_NUM_THREADS=64 OPENBLAS_NUM_THREADS=64 \
./Transformer-CKKS/build-final/demo_encoder_24layer \
  --model=gpt2 --seq=64 --layers=1 \
  --he-threads=64 --mpc-threads=32

OMP_NUM_THREADS=64 OPENBLAS_NUM_THREADS=64 \
./Transformer-CKKS/build-final/demo_encoder_24layer \
  --model=bert-base --seq=128 --layers=1 \
  --he-threads=64 --mpc-threads=32

OMP_NUM_THREADS=64 OPENBLAS_NUM_THREADS=64 \
./Transformer-CKKS/build-final/demo_encoder_24layer \
  --model=bert-large --seq=128 --layers=1 \
  --he-threads=64 --mpc-threads=32
```

Run all full-depth models:

```bash
scripts/run_final_models.sh
```

Use `LAYERS_MODE=smoke scripts/run_final_models.sh` for three one-layer runs.

## Reference Results

Fresh full-depth runs after the Chameleon rename and clean rebuild:

```text
model                  layers    time          communication    MSE vs plain reference
gpt2 seq=64            12        91.030 s      1485.475 MB      5.440361e-05
bert-base seq=128      12        103.462 s     2901.240 MB      3.469752e-05
bert-large seq=128     24        280.245 s     7400.748 MB      6.643660e-05
```

The 12-layer runs each produced 120 stage and 240 conversion records. The
24-layer run produced 240 stage and 480 conversion records. Every layer and
aggregate phase-accounting gate passed.

## Profiling

Every layer reports:

- `[conversion-profile]`: each MPC/RLWE/SinC bridge time and communication.
- `[phase-profile]`: HE compute versus HE/MPC conversion time.
- `[stage-profile]`: Attention layer, Attention score, Softmax, Attention
  head, Multi-head attention, LayerNorm1, FC1, GELU, FC2 and LayerNorm2.

`[phase-profile-total] ... accounting_status=PASS` means all profiled time and
communication have been classified. Setup and plaintext reference time remain
separate from the private encoder stage totals.

## Two-Party Build

SCI is an optional build configuration of the same source, not a separate code
version. Place EzPC at `/root/Chameleon/EzPC`, then configure with:

```bash
cmake -S Transformer-CKKS -B Transformer-CKKS/build-final-2pc \
  -DCMAKE_BUILD_TYPE=Release \
  -DTRANSFORMER_CKKS_USE_EZPC_SCI=ON \
  -DEZPC_ROOT=/root/Chameleon/EzPC \
  -DSCI_INSTALL_PREFIX=/root/Chameleon/EzPC/SCI/build/install
cmake --build Transformer-CKKS/build-final-2pc \
  --target demo_encoder_24layer -j 64
```
