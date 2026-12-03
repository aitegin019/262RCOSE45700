# 262RCOSE45700

# PyTorch Eager vs Compile Mode on the Furiosa RNGD NPU

2026 실전SW프로젝트 — industry project with Furiosa AI.

We compare PyTorch **Eager mode** and **Compile mode** (`torch.compile` with the
Furiosa backend) for inference on the **Furiosa RNGD NPU**. For each model and
batch size we check that both modes produce matching outputs, then measure how
much faster Compile mode is.

**Workloads:** SmallCNN, modified (chunked) ResNet-18, an attention core,
and pretrained GPT-2.

📊 **Dashboard:** https://nuramirahalya.github.io/262RCOSE45700/

---

## Current Status (updated 2026-12-03)

| Area | Status | Evidence |
|---|---|---|
| Environment and BF16 operations | ✅ Working | `results/2026-10-27/` |
| SmallCNN correctness, batches 1/4/8/16 (CPU fallback off) | ✅ 60/60 comparisons pass | `results/2026-11-09/smallcnn_*` |
| Original ResNet-18 on NPU Compile | ❌ Compiler error on 512-channel convolutions | `results/2026-10-27/conv512.log` |
| Modified (chunked) ResNet-18, batch 1 | ✅ 15/15 comparisons pass | `results/2026-11-09/resnet_multi_input*` |
| Modified ResNet-18, batch 4 | ❌ `insufficient sequencer entries: required 9` (known issue, confirmed by mentor 11/20) | `results/2026-11-09/resnet_batch4.log` |
| SmallCNN + ResNet-18 repeated benchmark (5 fresh processes) | ✅ Done 11/19 | `results/2026-11-19/repeated-*` |
| Attention core correctness, seq 64/128 | ✅ 30/30 comparisons pass | `results/2026-11-23/` |
| Attention core repeated benchmark | ✅ Done 11/26 | `results/2026-11-26/` |
| Profiling scripts and dashboard | 🟡 Tools ready, not yet run on the NPU | `experiments/profiling/` |
| GPT-2 (pretrained) execution, Eager and Compile | ✅ Runs with CPU fallback off | `results/2026-12-02/` |
| GPT-2 numerical acceptance | 🟡 Raw-logit check fails at rtol/atol 0.01; acceptance criteria awaiting mentor | `results/2026-12-02/gpt2_progress_summary.md` |
| GPT-2 warm benchmark (batch 1, seq 64) | ✅ Done 12/3 | `results/2026-12-03/` |
| Memory usage and first-run (compile) time | ⬜ Not started | — |

### Results

All results: BF16, CPU fallback disabled, warm calls only (compilation excluded).

**SmallCNN and modified ResNet-18** — 5 fresh processes × 50 timed calls (11/19)

| Model | Batch | Eager (ms) | Compile (ms) | Speedup | Run-mean CV |
|---|---:|---:|---:|---:|---:|
| ResNet-18 (chunked) | 1 | 11.955 | 6.265 | 1.91× | ≤ 1.22% |
| SmallCNN | 1 | 0.878 | 0.426 | 2.06× | ≤ 1.18% |
| SmallCNN | 4 | 1.181 | 0.646 | 1.83× | ≤ 0.89% |
| SmallCNN | 8 | 1.812 | 1.100 | 1.65× | ≤ 1.08% |
| SmallCNN | 16 | 2.906 | 1.979 | 1.47× | ≤ 1.03% |

ResNet-18 throughput: 83.7 → 159.6 images/s.

**Attention core** — batch 1, 4 heads, head dim 64; 5 fresh processes × 50 timed calls (11/26)

| Sequence | Eager (ms) | Compile (ms) | Speedup | Run-mean CV |
|---:|---:|---:|---:|---:|
| 64 | 0.462 | 0.180 | 2.57× | ≤ 1.28% |
| 128 | 0.456 | 0.182 | 2.51× | ≤ 3.08% |

**GPT-2** — batch 1, seq 64, five fixed inputs; 3 rounds × 50 timed calls in one process (12/3)

| | Eager (ms) | Compile (ms) | Speedup |
|---|---:|---:|---:|
| All 750 + 750 timings | 32.727 | 2.897 | 11.30× |

GPT-2 speedup is consistent across inputs (11.05×–11.44×). Its numerical
agreement is reported separately and has no overall pass yet; see
[experiments/gpt2/README.md](experiments/gpt2/README.md).

**Observations so far**

- Compile mode is faster for every workload tested.
- For SmallCNN, the speedup shrinks as batch size grows (2.06× → 1.47×).
- GPT-2 has the largest speedup (≈11×), probably because Eager runs many
  small operations one at a time. Profiling is planned to confirm this.

> The October 27 SmallCNN numbers that used to be here were measured
> without disabling CPU fallback and have been replaced by the 11/19 results.

---

## Project Environment

| Component | Version |
|---|---|
| Hardware | Furiosa RNGD NPU (provided server) |
| Python | 3.12.3 |
| PyTorch | 2.10.0+cpu |
| torchvision | 0.25.0+cpu |
| transformers | 4.57.1 (GPT-2 only) |
| furiosa-torch | 2026.4.0 |
| Precision | BF16 |

All experiments require the provided Furiosa NPU environment. Local machines
are used only for editing and Git.

---

## How to Run

Run every command from the repository root on the NPU server. Use a new
output file or directory for each run; the scripts refuse to overwrite results.

### 1. Verify the shared models

```bash
python models/verify_project_models.py --model smallcnn
python models/verify_project_models.py --model resnet18_chunked
```

### 2. Repeated benchmarks (SmallCNN, ResNet-18, attention)

```bash
python experiments/ai-baseline/repeat_benchmarks.py --output-dir run-results
python experiments/ai-baseline/repeat_benchmarks.py --models attention_core --output-dir attention-results
python experiments/ai-baseline/summarize_benchmarks.py attention-results
```

Single SmallCNN run: `python experiments/ai-baseline/benchmark_smallcnn_json.py --output smallcnn-results.json`.
The scripts exit with an error if any correctness check fails.

### 3. GPT-2

```bash
python experiments/gpt2/download_gpt2_weights.py      # once, caches pinned weights
python -u experiments/gpt2/benchmark_gpt2_json.py --warmup 10 --runs 50 --repeats 3
```

Diagnostics and details: [experiments/gpt2/README.md](experiments/gpt2/README.md).

### 4. Profiling and dashboard

See [experiments/profiling/README.md](experiments/profiling/README.md).
The dashboard is rebuilt and published by `.github/workflows/dashboard.yml`.

### 5. Use the models in your own script

```python
from models.project_models import build_model_pair, make_input

reference, model = build_model_pair("smallcnn", seed=42)   # or "resnet18_chunked"
x = make_input("smallcnn", batch=1, seed=43)
```

See [models/README.md](models/README.md) for the full Eager/Compile example.

---

## Methodology

Every experiment follows the same order: **check correctness first, then measure speed.**

- **Correctness:** the CPU reference, NPU Eager and NPU Compile outputs are
  compared pairwise with `rtol=0.01`, `atol=0.01`. GPT-2 also uses token
  agreement and KL/TV diagnostics, because its raw logits do not pass this check.
- **CPU fallback disabled:** `config.cpu_fallback(False)`, so unsupported
  operations fail visibly instead of silently running on the CPU.
- **Timing:** 10 warm-up calls, then 50 timed calls per mode. Includes the model
  call and output transfer to CPU. Excludes input transfer and first compilation.
- **Repetition:** SmallCNN, ResNet-18 and attention run in 5 fresh processes;
  CV is the standard deviation of the 5 run means divided by their mean.
  GPT-2 runs 3 rounds per input in one process, alternating which mode goes first.
- **Limitations:** SmallCNN, ResNet-18 and attention use random weights and
  synthetic inputs, so matching outputs show numerical agreement, not
  classification accuracy. Compiler cache state is not controlled, so
  first-call times are exploratory only.

### ResNet-18 workaround

Convolutions with 512 output channels fail to compile. Following the mentor's
advice, `ChunkedConv2d` splits each one into four 128-channel convolutions and
concatenates the results. BatchNorm is fused into the convolutions first. Five
layers in ResNet-18 are replaced (`models/project_models.py`).

---

## Project Structure

```
262RCOSE45700/
├── models/                     # Shared models (SmallCNN, chunked ResNet-18) + verification
├── experiments/
│   ├── ai-baseline/            # Benchmark runner, repeated runs, summary tool
│   ├── compiler-issues/        # Conv2d / ResNet compiler error reproductions + workaround
│   ├── attention/              # Attention core and its NPU correctness tests
│   ├── gpt2/                   # GPT-2 workload, diagnostics and benchmark
│   └── profiling/              # Trace recording, analysis and dashboard builder
├── results/<YYYY-MM-DD>/       # Logs, JSON and CSV, one folder per experiment date
└── .github/workflows/          # CI and dashboard deployment
```

---

## Roadmap

- [x] Run MLP and SmallCNN in Eager and Compile modes
- [x] Reproduce the ResNet-18 compiler error and apply the chunking workaround
- [x] Validate SmallCNN and chunked ResNet-18 with CPU fallback disabled
- [x] Benchmark runner with JSON output (#4, #5)
- [x] Repeated benchmarks for SmallCNN and ResNet-18 batch 1 (#8, #10, #12)
- [x] Attention core correctness and benchmark (#13, #17)
- [x] Profiling scripts and dashboard (#14, #15)
- [x] GPT-2 workload, numerical diagnostics and warm benchmark (#18)
- [ ] Run profiling on the NPU: NPU busy time vs host/transfer time
- [ ] Compare 1, 2 and 4 PE configurations (mentor suggestion, 11/20)
- [ ] Agree GPT-2 numerical acceptance criteria with the mentor
- [ ] Memory usage and first-run (compile) time with the compiler cache controlled
- [ ] Document ResNet-18 batch > 1 as a limitation
- [ ] Final analysis and report

---

## Team

| Name | GitHub | Role |
|---|---|---|
| Nur Amirah Alya | @nuramirahalya | Project manager, profiling tools, dashboard, documentation |
| TODO | @aitegin019 | Models, compiler investigation, attention and GPT-2 workloads |
| TODO | @aiteginkk | Benchmark runner, repeated benchmarks, attention benchmark |

---

## Team Rules

### Repository

- **Main repository: https://github.com/nuramirahalya/262RCOSE45700**
- **Integration branch:** `develop`
- **Per-student repositories:**

### Branches

| Branch | Purpose |
|---|---|
| `main` | Stable, deliverable version |
| `develop` | Integration branch |
| `feature/<issue#>-<name>` | One feature or fix per Issue |
| `model/<name>` | ML experiment branches |

### Rules

- Do not push directly to `main` or `develop`. All changes go through a Pull Request.
- Every PR needs at least 1 review and passing CI checks before merging.
- One Issue per task, one purpose per PR.
- Commit messages describe what changed (no `update` or `final`).
- Every member commits under their own GitHub account.
- AI-generated code must be reviewed and understood by a team member before committing.
- Never commit `.venv/`, `__pycache__/`, `.env`, API keys or large raw result files.
- Each experiment PR includes the script, its log/CSV in `results/<date>/`, and a note on what was tested and its limits.
