# Hippo Transformer-CKKS

`Transformer-CKKS` is the main Hippo implementation for privacy-preserving
Transformer encoder inference. It connects CKKS matrix multiplication kernels,
HE approximations for nonlinear operators, and an EzPC/SCI two-party runtime.

The code currently evaluates continuous encoder blocks:

- `bert-base`, sequence length 64, 12 encoder layers.
- `bert-base`, sequence length 128, 12 encoder layers.
- `bert-large`, sequence length 128, 24 encoder layers.

The current implementation does not yet include embedding lookup, attention
masking, pooler, or classifier heads.

## Pipeline

Each encoder layer is measured in the following stages:

```text
QKV
Attention score
softmax_euston
Attention head
Multi-head attention
LayerNorm 1
FC1
GELU
FC2
LayerNorm 2
```

High-level data flow:

- Linear layers use MPC shares at the public API boundary and CKKS/coefficient
  RLWE internally.
- `QKV`, `Multi-head attention`, `FC1`, and `FC2` use PT-CT matrix
  multiplication.
- `Attention score` and `Attention head` use the CKKS-Matrix SinC/batch-CCMM
  path.
- `softmax_euston`, `layernorm_euston`, and `gelu_moai` use HE approximations
  derived from Euston/MOAI-style nonlinear operators.
- `coeff-RLWE -> MPC` conversion uses the batched SCI field-to-ring bridge in
  two-party mode.

## Source Layout

```text
src/linear/
  linear_QKV.*              Q/K/V projection.
  linear_score.*            Attention score K * Q^T.
  attention_head.*          Softmax * V attention head.
  multi_head_attention.*    Output projection after attention heads.
  linear_fc1.*              First FFN layer.
  linear_fc2.*              Second FFN layer.
  mpc_types.hpp             Share containers and per-stage stats.

src/nolinear/
  softmax_euston.*          HE softmax approximation.
  layernorm_euston.*        HE LayerNorm approximation.
  gelu_moai.*               HE GELU polynomial approximation.

src/runtime/
  two_party_runtime.hpp     Alice/Bob socket runtime and SEAL object sync.
  sci_bridge.hpp            EzPC/SCI field-to-ring bridge.
  coefficient_bridge.hpp    MPC share <-> coefficient RLWE bridge.

demo/
  demo_encoder_layer.cpp    Single encoder layer.
  demo_encoder_24layer.cpp  Continuous multi-layer encoder path.
  demo_linear_*.cpp         Isolated linear-operator measurements.
  demo_nolinear_*.cpp       Isolated nonlinear-operator measurements.
```

## Dependencies

Recommended local layout:

```text
/root/Project-R-main/local
    SEAL 4.3 + HEXL.
/root/Project-R-main/local-seal41-bs
    patched SEAL 4.1-bs + HEXL 1.2.4.
/root/Project-R-main/EzPC/SCI/build/install
    EzPC/SCI libraries for --2pc builds. If EzPC is not included in the clone,
    fetch https://github.com/mpc-msri/EzPC.git into /root/Project-R-main/EzPC.
```

`third_party/SEAL-4.1-bs` is included in the Hippo repository. Build it into
`local-seal41-bs` before configuring Transformer-CKKS with
`USE_EUSTON_SEAL_BS=ON`.

## Build Standalone Mode

Standalone mode is useful for local functional checks. It does not support
`--2pc`.

```bash
export HIPPO_ROOT=/root/Project-R-main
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

Run BERT-base-128 for 12 continuous encoder layers:

```bash
OMP_NUM_THREADS=64 OPENBLAS_NUM_THREADS=64 \
./build/demo_encoder_24layer \
  --model=bert-base --seq=128 --layers=12 \
  --he-threads=64 --mpc-threads=32 \
  --hidden-std=1.0 --weight-std=0.02 --share-mask-std=0.003
```

## Build Two-Party Mode

Two-party mode requires EzPC/SCI and must use a separate `build-sci` directory.

```bash
export HIPPO_ROOT=/root/Project-R-main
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

If `--2pc` is used with a non-SCI build, the program exits with:

```text
two-party runtime requires EzPC/SCI support
```

## Two-Party Execution

Alice is the server and listens first. Bob is the client and connects to Alice.
The main protocol uses `--port`; the SCI bridge uses `port + 10000`.

Alice:

```bash
cd /root/Project-R-main/Transformer-CKKS
OMP_NUM_THREADS=64 OPENBLAS_NUM_THREADS=64 \
./build-sci/demo_encoder_24layer \
  --2pc --party=1 --port=18000 \
  --model=bert-base --seq=128 --layers=12 \
  --he-threads=64 --mpc-threads=32 \
  --hidden-std=1.0 --weight-std=0.02 --share-mask-std=0.003
```

Bob:

```bash
cd /root/Project-R-main/Transformer-CKKS
OMP_NUM_THREADS=64 OPENBLAS_NUM_THREADS=64 \
./build-sci/demo_encoder_24layer \
  --2pc --party=2 --ip=127.0.0.1 --port=18000 \
  --model=bert-base --seq=128 --layers=12 \
  --he-threads=64 --mpc-threads=32 \
  --hidden-std=1.0 --weight-std=0.02 --share-mask-std=0.003
```

For two physical machines, replace `127.0.0.1` with Alice's IP address and open
both `port` and `port + 10000`.

## Network Benchmark Script

Run all default Project-R/Hippo Transformer cases:

```bash
cd /root/Project-R-main/Transformer-CKKS
sudo ./run_project_r_all_networks_bert.sh
```

The script runs these model cases:

```text
bert_base_seq64     bert-base, seq=64, 12 layers
bert_base_seq128    bert-base, seq=128, 12 layers
bert_large_seq128   bert-large, seq=128, 24 layers
```

and these network cases:

```text
NONE  no tc qdisc
LAN   delay 0.25ms, rate 1gbit
WAN1  delay 2ms,    rate 400mbit
WAN2  delay 40ms,   rate 400mbit
WAN3  delay 2ms,    rate 100mbit
WAN4  delay 40ms,   rate 100mbit
```

`tc netem delay` is one-way delay on loopback.

Outputs are written to:

```text
/root/Project-R-main/OUTPUT/project_r_all_networks_<timestamp>/
```

Key files:

```text
project_r_all_networks_results.tsv
project_r_all_networks_stages.tsv
project_r_all_networks_summary.txt
driver.log
run_manifest.txt
```

## RTT Test Labels

The lower-level runner also supports:

```text
RTT20  delay 20ms, rate 400mbit
RTT60  delay 60ms, rate 400mbit
```

Example:

```bash
sudo env \
  OUTPUT_DIR=/root/Project-R-main/OUTPUT/rtt_test \
  RUN_NETWORKS="RTT20 RTT60" \
  RUN_MODELS="bert_base_seq128" \
  ./run_encoder_multilayer_netbench.sh
```

## Threading

Recommended settings on the evaluation server:

```text
--he-threads=64
--mpc-threads=32
OMP_NUM_THREADS=64
OPENBLAS_NUM_THREADS=64
```

HE work runs mainly on Alice. MPC/SCI work is performed by both parties; using
32 MPC threads per party keeps the two-party run near a combined 64-thread
budget.

## Output Counters

The two-party logs include:

```text
total(measured) ... comm_MB=...
two_party_socket_comm_MB=... rounds=...
main_runtime_rounds=...
sci_f2r_rounds=...
sci_f2r_calls=...
```

`stage_comm` is logical per-stage accounting. `socket_comm` is measured socket
traffic in the Hippo runtime. For publication tables, use one metric consistently
and state which one is reported.
