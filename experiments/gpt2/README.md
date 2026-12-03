# GPT-2 inference workload

## Current status

Pretrained GPT-2 executes in NPU Eager and full-graph Compile mode.
Numerical acceptance remains unresolved: raw-logit comparisons fail at
rtol=0.01 and atol=0.01. Execution success is not a correctness pass.

No GPT-2 performance benchmark is reported yet.

## Configuration

- Model: openai-community/gpt2
- Revision: 607a30d783dfa663caf39e06633721c8d4cfcd7e
- Batch size: 1
- Sequence length: 64
- NPU precision: BF16
- Token and position IDs: int32
- Attention: explicit eager attention implementation
- Causal mask: prepared on CPU and transferred to NPU
- CPU fallback: disabled
- KV cache: disabled
- Compile: default, fullgraph=True, dynamic=False
- transformers: 4.57.1
- torch: 2.10.0+cpu
- furiosa-torch: 2026.4.0

## Inputs

gpt2_fixed_inputs_seq64.json contains five fixed text samples, their
exact token IDs, attention masks and hashes. Each sample is truncated
to 64 tokens without padding. These are diagnostic texts without
ground-truth labels, not an accuracy benchmark.

Use identical saved inputs and model weights across execution modes.

## Reusable module

gpt2_workload.py provides:
- build_gpt2_pair(): independent CPU FP32 reference and BF16 candidate.
- make_gpt2_inputs(sample): CPU input preparation.
- GPT2Workload: one forward pass returning logits.

Importing the module does not load weights or access the NPU.

## Download pinned weights

In the provided NPU environment, from this directory:

    python download_gpt2_weights.py

The module and diagnostic runner expect the weights to be cached.

## Run the five-input diagnostic

From this directory:

    mkdir -p ../../results/gpt2-runs
    python -u diagnose_gpt2_five_inputs.py --output ../../results/gpt2-runs/run-001.json

Use a new output filename for each run. The runner refuses to overwrite
an existing result.

The diagnostic records CPU BF16, NPU Eager and NPU Compile comparisons,
using the original pretrained CPU FP32 model as an additional reference.
A completed diagnostic does not mean numerical correctness passed.

## Verification and limitations

The CPU causal-mask rewrite matched standard CPU outputs for all five
samples. The reusable module reproduced saved CPU and NPU outputs for
the original diagnostic sample.

These tests do not establish classification accuracy, generation quality,
performance, or support for other batch sizes and sequence lengths.

CPU mask preparation must be documented in any future timing protocol.

## AI assistance

ChatGPT assisted with code drafting, debugging and workflow guidance.
Aitegin executed the experiments and collected the results.

## Benchmark update: December 3, 2026

GPT-2 warm inference benchmarking is now complete for batch size 1
and sequence length 64.

### Measurement method

- Pretrained GPT-2 at the pinned model revision.
- Same five fixed, unpadded inputs for both modes.
- BF16 precision; CPU fallback disabled.
- Compile mode: default, fullgraph=True, dynamic=False.
- Three timing rounds per input in one process.
- Each mode/round: 10 untimed warm-ups and 50 timed calls.
- Alternate which mode runs first.
- 1,500 individual timings: 750 Eager and 750 Compile.
- Timing includes full-forward execution and BF16 output transfer to CPU.
- Model loading, compilation, warm-up and input transfer are excluded.
- KV cache is disabled.

### Results

| Input | Eager mean (ms) | Compile mean (ms) | Speedup |
|---|---:|---:|---:|
| original_diagnostic | 33.099 | 2.940 | 11.259x |
| campus | 32.883 | 2.976 | 11.049x |
| travel | 32.599 | 2.851 | 11.436x |
| cooking | 32.502 | 2.853 | 11.391x |
| science | 32.550 | 2.866 | 11.358x |

Across all timings, Eager averaged 32.727 ms and Compile averaged
2.897 ms, giving approximately 11.30x speedup.

### Numerical diagnostics and limitations

- Full-logit allclose remains false at rtol=0.01 and atol=0.01.
- Exact top-1 agreement with CPU BF16: Eager 294/320 positions;
  Compile 300/320 positions.
- Both modes select tokens within one BF16 step of the CPU BF16
  reference's best logit at all 320 positions.
- Final-position predictions agree with CPU BF16 for all five inputs.
- The BF16 logit-gap measure is an additional diagnostic;
  no overall numerical acceptance pass is assigned.
- These results measure fixed-length forward inference.
- Timing rounds share one process and compiler cache.
- Effective PE configuration was not queried.

Detailed timings and diagnostics:
[Benchmark JSON](../../results/2026-12-03/gpt2_benchmark_20261203T021413Z.json)

Run in the provided Furiosa NPU environment from the repository root:

    python -u experiments/gpt2/benchmark_gpt2_json.py --warmup 10 --runs 50 --repeats 3

