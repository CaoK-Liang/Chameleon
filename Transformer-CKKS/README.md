# Transformer-CKKS CPU Runtime

This directory contains the single retained CPU encoder implementation.
`demo_encoder_24layer` supports one or more continuous encoder layers:

- `gpt2 --seq=64`
- `bert-base --seq=128`
- `bert-large --seq=128`

The executable reports every HE/MPC conversion, the HE-versus-conversion time
split, the ten encoder stages, communication and MSE. The implementation uses
patched SEAL 4.1-bs and real OpenBLAS.

Configure and build:

```bash
cmake -S /root/Chameleon/Transformer-CKKS \
  -B /root/Chameleon/Transformer-CKKS/build-final \
  -DCMAKE_BUILD_TYPE=Release \
  -DTRANSFORMER_CKKS_USE_EZPC_SCI=OFF
cmake --build /root/Chameleon/Transformer-CKKS/build-final \
  --target demo_encoder_24layer -j 64
```

See the root `README.md` for dependency setup and all run commands.
