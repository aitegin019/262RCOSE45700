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
