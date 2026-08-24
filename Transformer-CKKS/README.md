# Transformer-CKKS CPU Runtime

This directory contains the single retained CPU encoder implementation.
`demo_encoder_24layer` supports one or more continuous encoder layers:

- `gpt2 --seq=64`
- `bert-base --seq=128`
- `bert-large --seq=128`

The executable reports every HE/MPC conversion, the HE-versus-conversion time
split, the ten encoder stages, setup time, communication, protocol rounds, and
aggregate accounting. Accuracy diagnostics are not emitted. The implementation
uses patched SEAL 4.1-bs and OpenBLAS.

Configure and build:

```bash
cd /path/to/chameleon
export CHAMELEON_ROOT="$(pwd)"

cmake -S "${CHAMELEON_ROOT}/Transformer-CKKS" \
  -B "${CHAMELEON_ROOT}/Transformer-CKKS/build-final" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCHAMELEON_ROOT="${CHAMELEON_ROOT}" \
  -DCHAMELEON_SEAL_PREFIX="${CHAMELEON_ROOT}/local-seal41-bs" \
  -DCHAMELEON_OPENBLAS_ROOT="${CHAMELEON_ROOT}/local-openblas-real" \
  -DTRANSFORMER_CKKS_USE_EZPC_SCI=OFF
cmake --build "${CHAMELEON_ROOT}/Transformer-CKKS/build-final" \
  --target demo_encoder_24layer --parallel 8
```

See the root `README.md` for dependency setup and all run commands.
