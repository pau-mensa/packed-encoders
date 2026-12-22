# Qwen3.5 CPU runtime

`pe.pack()` selects `Qwen35CPU` for FP32 CPU Qwen3.5 text backbones and the
topk embedding wrapper. It supports inference over independent complete
sequences. Autoregressive decoding with a KV cache uses the original forward.

```python
import torch
import packed_encoders as pe
from transformers import Qwen3_5TextModel

torch.set_num_threads(8)  # PyTorch SDPA and projection fallback
model = Qwen3_5TextModel.from_pretrained(
    "Qwen/Qwen3.5-0.8B", dtype=torch.float32, attn_implementation="sdpa"
).eval()
pe.pack(model, engine=pe.Qwen35CPU(threads=8), precision="fp32")
with torch.no_grad():
    hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
pe.unpack(model)
```

Use Transformers 5.9, the version used by this branch's Qwen implementation.
CPU inference does not need CUDA, Triton, or flash-linear-attention. Linux native
kernels require GCC and reuse PyTorch's loaded OpenMP runtime. macOS requires
Xcode Command Line Tools and Accelerate.

The engine merges QKV/gate and MLP gate/up projections in private storage,
removes right padding, and runs causal depthwise convolution, delta recurrence,
and gated RMSNorm in native C. Full attention uses CPU SDPA and batches
consecutive sequences of equal length. Fused residual RMSNorm, SwiGLU, and Q/K
normalization with partial RoPE reduce intermediate allocations. Causal and
bidirectional full attention follow the model's configuration; the convolution
and delta recurrence remain causal in both cases.

Linux compiles for the current host with `-march=native`. AVX-512 and AVX2 delta
recurrence tiles retain delta/output values in registers across the key
reduction. Other widths and CPUs use the generic recurrence. These paths retain
the FP32 operation order with floating-point contraction disabled. The native
build cache includes compiler target macros and source hashes. Multi-worker FP32
projections reuse ModernBERT's AVX-512 GEMM and cache-aware register tile
selection, reading the merged weights directly. Single-worker AVX-512 engines
prepare private FP32 weights as `[N/64, K, 64]` panels and use a six-row,
64-column outer-product tile. Ordinary weight updates refresh these panels.
This adds about 1.86 GiB for the measured 0.8B backbone. Single-token projections
use the existing direct-weight GEMM. AVX2 CPUs and
unavailable native projection builds use PyTorch. Full attention continues to
use SDPA, independently of the projection backend.

On x86 glibc, native SwiGLU and the standard-width GDN gates use libmvec's
vector `expf` through OpenMP SIMD declarations, without enabling fast-math or
reducing matrix precision. Unusual GDN head widths retain scalar exponentials.
AVX-512 additionally vectorizes the width-four depthwise convolution. SIMD
exponentials can round differently from scalar libm; validation compares them
with independent references rather than assuming bitwise equality of the entire
nonlinear pipeline.

`threads` controls native workers, capped at 16. The default respects Linux
affinity and physical cores. The engine leaves PyTorch's process thread settings
alone. `max_tokens` (default 32768) bounds packed microbatches without splitting
a sequence. `prepack_weights=False` disables prepared FP32 projection backends;
on Apple SME2, short projections otherwise use prepared SME weights. On Linux,
the same flag enables the AVX-512 projection backends. The selected backend is
available as `pe.get_engine(model).state.projection_backend`.

`precision="int8"` uses per-channel symmetric weights and per-token dynamic
activations after a shared orthogonal rotation. It requires Linux AVX512-VNNI
or Apple SME2. Convolution, recurrence, attention and normalization remain FP32.
FP32 merged weights refresh after ordinary in-place updates; INT8 updates
require unpacking and repacking. Training, autograd, CPU autocast, requests for
extra HF outputs, and unsupported masks retain the original forward. Parameter
replacement, config changes and dtype/device changes require repacking.

## Reproducible ONNX comparison

Install benchmark dependencies in the CPU environment:

```bash
uv pip install --python .venv/bin/python --no-sources --torch-backend cpu \
  -e . 'transformers>=5.9,<5.10' pytest onnx onnxruntime onnxscript
```

Start with FP32 only:

```bash
taskset -c 0-7 .venv/bin/python benchmarks/cpu/qwen35_bench.py \
  --model Qwen/Qwen3.5-0.8B --threads 8 \
  --engine-precision fp32 --onnx-int8 '' --time-hf \
  --dir benchmarks/data_cache/qwen35_onnx \
  --out benchmarks/results/qwen35-x86/fp32-t8.json
```

`--model` also accepts a local topk checkpoint directory containing `config.json`
and safetensors weights. The benchmark loads only its Qwen text backbone into
the standard HF text model, without importing topk's CUDA wrapper. It preserves
the checkpoint's attention configuration. This measures backbone hidden states,
excluding topk's projection head, normalization and tokenization.
Use `--no-prepack-weights` to retain PyTorch FP32 projections when measuring
the effect of the native GEMM separately from the recurrence changes.

The ONNX export uses ordinary operators, an independently implemented chunked
delta rule, an explicit sequence width and dynamic batch size. FP32 external
weights are shared across widths. Each implementation must pass HF numerical
parity before timing. Only valid tokens are compared. FP32 requires minimum
token cosine >= 0.99999 and relative L2 <= 2e-4; INT8 requires median cosine
>= 0.99 and relative L2 <= 0.25. These measure numerical drift, not retrieval
quality.

Defaults are three warmups and nine measured trials, reporting median latency,
all samples and spread. Model loading, preparation, export and reference forwards
are excluded. ORT uses CPUExecutionProvider, sequential execution, all graph
optimizations and both spinning settings; compare against the faster setting
per workload. Ragged native inputs are packed; the ordinary ONNX batch includes
padding. `--rowtrim` additionally measures the sum of independently warmed ONNX
row medians as a favorable lower bound for ORT.

Use fresh processes for thread counts, with affinity restricted to physical
cores. On this Ryzen 9950X, CPUs 0–7 share one CCD, 8–15 the other; 16–31 are
SMT siblings. Repeat with `--threads 1` / `taskset -c 0` and `--threads 16` /
`taskset -c 0-15`. Do not run competing benchmarks concurrently.

JSON records CPU details, affinity, selected environment settings, package
versions, Git commit/diff fingerprint and runtime/benchmark source hashes.
Use a new output path after changing code, affinity or measurement settings.
`--stage engine`, `export`, and `onnx` split work; reuse an ONNX directory only
for the same model/config. Omit the precision flags to include both native INT8
and ONNX dynamic INT8 / MatMulNBits W8A8.

## Ryzen 9950X baseline, 2026-11-10

The first measurements use the locally cached `topk-embed-v1-xsmall` checkpoint
at revision `210ebf2a25fb7128480f9b9c8f228e8d65c433a7`: its 24-layer Qwen3.5
0.8B text backbone with bidirectional full attention. This is not the original
causal Qwen checkpoint. GCC 16.2.1, PyTorch 2.11.0, Transformers 5.9.0, ONNX Runtime 1.29.0,
eight threads pinned to CPUs 0–7, FP32. Times are milliseconds.

| Workload | Original Linux engine | Native target + tiled recurrence | + AVX-512 GEMM | ONNX FP32, best spin |
|---|---:|---:|---:|---:|
| 1 × 32 | 84.94 | 81.92 | 41.99 | 49.82 |
| 8 × 32 | 353.43 | 335.50 | 200.17 | 194.34 |
| 1 × 128 | 197.27 | 187.57 | 101.07 | 99.50 |
| Ragged 8 × 128, 349 real tokens | 465.61 | 444.59 | 272.60 | 803.03 |

Artifacts: `benchmarks/results/qwen35-x86/baseline-t8.json`, `simd-t8.json`,
and `native-fp32-t8.json`
(ignored local files). The original Linux engine is the branch's generic C
implementation with PyTorch FP32 projections. Native targeting/recurrence
improves these measurements by about 4–5%; adding the reused GEMM brings the
total improvement to 1.7–2.0x. Native and ONNX have relative L2
error around 2e-6 against HF. Generic, AVX2 and AVX-512 recurrence results are
bitwise identical in the tested cases on this host; AVX2 execution here is not
validation on an AVX2-only CPU.

An instrumented follow-up attributed about 72 of 81 ms on the 32-token query to
PyTorch FP32 projections and 4.3 ms to GatedDeltaNet. Reusing ModernBERT's native
GEMM roughly halved projection time. The resulting engine is faster than ONNX
on the short query and ragged batch, and within about 3% on the two uniform
larger workloads at eight threads. Keep these stages as comparisons for later
changes, including INT8 kernel tuning and larger sequence lengths.

Using all 16 physical cores improves the native engine further. ORT prefers
eight threads on the uniform workloads and 16 on the padded batch in this
sweep. Comparing each against its best measured thread/spinning choice:

| Workload | Native FP32, 16 threads | Best ONNX FP32 | Speedup |
|---|---:|---:|---:|
| 1 × 32 | 39.01 | 49.82 (8 threads) | 1.28x |
| 8 × 32 | 137.33 | 194.34 (8 threads) | 1.42x |
| 1 × 128 | 72.13 | 99.50 (8 threads) | 1.38x |
| Ragged 8 × 128 | 190.23 | 694.58 (16 threads) | 3.65x |

The native 16-thread trials have 1.2–3.5% max-to-min spread. The ragged
comparison includes the native engine's padding removal; it does not compare
against the optional ONNX row-trimmed lower bound. The 16-thread artifact is
`benchmarks/results/qwen35-x86/native-fp32-t16.json`.

The one-core native FP32 run takes 179.33 / 1369.32 / 677.66 / 1882.57 ms for
the same workloads (`native-fp32-t1.json`). ORT at one core takes
139.91 / 946.18 / 496.46 / 3956.81 ms (`simd-t1.json`, best spinning setting).
The native GEMM improves on PyTorch projections at one core, but remains slower
than ORT on the uniform workloads there. These results favor using all 16
physical cores for this engine on the measured inputs.

## One-core INT8, 2026-11-10

The same checkpoint, inputs, CPU 0 affinity, three warmups and nine trials with
native AVX512-VNNI projections:

| Workload | Native FP32 | Native INT8 | INT8 speedup over native FP32 |
|---|---:|---:|---:|
| 1 × 32 | 179.33 | 61.06 | 2.94x |
| 8 × 32 | 1369.32 | 456.79 | 3.00x |
| 1 × 128 | 677.66 | 234.85 | 2.89x |
| Ragged 8 × 128 | 1882.57 | 640.95 | 2.94x |

Native INT8 median token cosine is 0.99867–0.99877, relative L2 is 0.0515–0.0584,
and minimum token cosine is 0.9870–0.9977 against HF FP32. All pass the existing
INT8 accuracy gate. INT8 applies to projections; recurrence and attention remain
FP32. Packing takes 5.08 seconds, excluded from the forward timings.
The FP32 and INT8 measurements are separate runs. The INT8 artifact is
`benchmarks/results/qwen35-x86/int8-t1.json`.

ONNX dynamic INT8 (per-channel weights, default dynamic activation quantization)
fails the existing accuracy gate on all four workloads: median cosine is
0.9436–0.9760 and relative L2 is 0.2261–0.3615. Its failed outputs are not timed
as valid comparisons. The standard runner stops at the first failure; the
saved diagnostic script `benchmarks/results/qwen35-x86/int8_ort_probe.py`
records every failure and checks MatMulNBits W8A8 independently, preserving the
same inputs, HF reference, affinity, warmups, trials and accuracy thresholds.
Its complete output is `int8-t1-comparison.json` in the same results directory.

ONNX MatMulNBits W8A8 passes on all workloads. Best spinning setting per row,
one pinned physical core for both engines, milliseconds:

| Workload | Native INT8 | ONNX W8A8 | Native speedup |
|---|---:|---:|---:|
| 1 × 32 | 61.06 | 88.71 | 1.45x |
| 8 × 32 | 456.79 | 662.75 | 1.45x |
| 1 × 128 | 234.85 | 347.58 | 1.48x |
| Ragged 8 × 128 | 640.95 | 2867.08 | 4.47x |

W8A8 median token cosine is 0.99844–0.99876 and relative L2 is 0.0505–0.0648,
similar to the native INT8 numerical drift. These quantization recipes differ;
both meet the same accuracy gate. The ragged comparison includes padding
removal by the native engine and a padded ONNX batch, without the optional
row-trimmed lower bound. Native INT8 trial spread is below 2%; W8A8 spread at
the selected spinning settings is below 1%. Summary: `int8-summary-t1.json`.

## Single-core FP32 follow-up

The target is now beating ONNX FP32 on one physical core, without quantizing
the model. Profiling the original single-core runtime attributed about 81% to
projections, 14% to GatedDeltaNet, and 2.5% to SwiGLU. The useful changes were:

1. Prepare FP32 output-channel panels and use a six-row by 64-column GEMM tile.
   The largest gain comes from replacing horizontal dot-product reductions and
   reusing each weight vector across multiple input rows. Larger K panels avoid
   repeatedly spilling partial outputs; 4096-wide panels beat the initial
   128-wide panels on these shapes.
2. Vectorize exponentials in SwiGLU, convolution activation and gated RMSNorm
   with glibc's SIMD ABI. The build keeps FP contraction disabled for GDN and
   does not enable fast-math. Four-vector recurrence tiles increase independent
   work while preserving each channel's arithmetic order.
3. Vectorize width-four depthwise convolution over 16 channels, retaining
   causal boundaries, convolution bias and the original tap accumulation order.

Larger register tiles for the old direct-weight GEMM improved probes by about
7–12%, but did not close the gap. A prepared PyTorch oneDNN probe did not beat
ONNX on the uniform workloads either. The selected prepared native GEMM and
vector row kernels are enabled automatically for one-worker AVX-512 engines;
multi-worker projections retain the existing direct-weight GEMM.

Fresh full comparison on CPU 0, three warmups, nine trials, same model and inputs
as above. All values are milliseconds; ORT uses its best spinning setting:

| Workload | Previous native FP32 | Optimized native FP32 | Fresh ONNX FP32 | Speedup over ONNX |
|---|---:|---:|---:|---:|
| 1 × 32 | 179.33 | 131.01 | 141.55 | 1.08x |
| 8 × 32 | 1369.32 | 906.96 | 947.54 | 1.04x |
| 1 × 128 | 677.66 | 470.20 | 499.03 | 1.06x |
| Ragged 8 × 128 | 1882.57 | 1241.91 | 3979.44 | 3.20x |

This improves native FP32 by about 1.37–1.52x and beats ONNX on all four
measured workloads. The uniform wins are modest; the ragged result includes
padding removal. Native trial spread is 0.14–0.31%. Relative L2 against HF is
3.16e-6–3.65e-6, passing the unchanged FP32 gate. The runtime remains FP32.

Prepared projection copies add about 1.86 GiB; model packing took 2.20 seconds
with a warm native build cache, excluded from forward timing. Disable prepared
backends with `prepack_weights=False` to save memory, retaining the documented
PyTorch projection fallback. Weight updates refresh prepared copies; model
parameters and storage remain untouched.

Validation: 159 CPU tests passed, including FP64 matrix/recurrence references,
row and K-panel tails, worker/row independence, live updates, inference-mode
preparation, buffer ownership, compiler fallback, and existing ModernBERT/INT8
checks. The exact recurrence-order test uses scalar exponentials in both builds
to isolate it from vector-libm rounding. Physical AVX2-only hardware and longer
pretrained sequences were not measured in this follow-up.

Artifacts: `benchmarks/results/qwen35-x86/optimized-fp32-t1.json` and
`optimized-fp32-summary-t1.json`. Reproduce with `qwen35_bench.py --threads 1
--engine-precision fp32 --onnx-int8 ''`, pinned with `taskset -c 0`, using the
same checkpoint directory and a fresh output path.
