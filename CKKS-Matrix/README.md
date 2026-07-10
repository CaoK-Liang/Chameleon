# CKKS-Matrix CPU Runtime

This directory is the internal CKKS/RLWE/MLWE implementation used by the final
Chameleon CPU Transformer encoder. It is compiled by
`Transformer-CKKS/CMakeLists.txt` and no longer exposes historical standalone
demos or benchmark variants.

The retained source implements:

- OpenBLAS-backed PT-CT matrix multiplication and ModPack.
- SinC/batch-CCMM for attention score and attention head.
- Patched-SEAL encoding, NTT/RNS, key switching and conversion helpers.
- Matrix, modular arithmetic and timing utilities.

Build and run the project using the repository root `README.md`.
