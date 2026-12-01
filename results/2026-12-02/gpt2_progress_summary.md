# GPT-2 integration and numerical diagnostics

Model: openai-community/gpt2
Revision: 607a30d783dfa663caf39e06633721c8d4cfcd7e

## Tested configuration
- Batch 1, sequence length 64, five fixed text inputs.
- BF16 NPU execution with CPU fallback disabled.
- Compile: default mode, fullgraph=True, dynamic=False.
- int32 token/position IDs and a prebuilt causal mask.
- CPU mask-rewrite checks passed for all five inputs.

## Diagnostic averages
| Comparison | Mean KL | Mean TV | Top-token agreement |
|---|---:|---:|---:|
| CPU_BF16_vs_FP32 | 0.010733 | 0.045668 | 93.75% |
| Eager_vs_FP32 | 0.010962 | 0.046058 | 90.94% |
| Compile_vs_FP32 | 0.010235 | 0.044910 | 91.88% |
| Compile_vs_Eager | 0.011982 | 0.044044 | 94.06% |

## Current status
Both NPU modes execute, but raw-logit comparisons fail at rtol=0.01 and atol=0.01. No overall correctness pass is assigned.

Acceptance criteria are awaiting mentor guidance. These five inputs are diagnostic samples, not a labeled accuracy dataset.

Performance benchmarking has not been completed for GPT-2.
