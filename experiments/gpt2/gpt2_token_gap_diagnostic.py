"""Fixed-input GPT-2 token diagnostics; does not assign numerical acceptance.

Run beside gpt2_workload.py and gpt2_fixed_inputs_seq64.json on the NPU server.
The BF16 logit-gap diagnostic is adapted from the mentor's Qwen3 test_model.py.
This checks fixed-prefix predictions in one forward pass, without generation
or a KV cache. It does not reproduce the Qwen generation test's entire protocol.
"""

import argparse
import copy
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np


def bf16_upward_spacing(values):
    """Return spacing to the next BF16 value toward +infinity, in FP32.

    Inputs must be finite FP32 representations of BF16 numbers. This implements
    the mentor's nextafter(best, +inf) spacing without requiring BF16 NumPy.
    """
    values = np.ascontiguousarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Cannot compute BF16 spacing for nonfinite values.")
    bits = values.view(np.uint32)
    if np.any(bits & np.uint32(0xFFFF)):
        raise ValueError("The spacing diagnostic requires a BF16 reference.")
    words = bits >> np.uint32(16)
    negative = (words & np.uint32(0x8000)) != 0
    next_words = words.copy()
    next_words[negative] -= np.uint32(1)
    next_words[~negative] += np.uint32(1)
    next_words[values == 0] = np.uint32(1)  # includes negative zero
    next_values = (next_words << np.uint32(16)).view(np.float32)
    spacing = next_values - values
    if not np.isfinite(spacing).all() or not (spacing > 0).all():
        raise ValueError("No finite, positive upward BF16 spacing at this value.")
    return spacing


def token_metrics(reference, actual, *, reference_is_bf16=False):
    """Measure agreement with a reference prediction, not labelled accuracy."""
    reference = np.asarray(reference, dtype=np.float32)
    actual = np.asarray(actual, dtype=np.float32)
    if reference.shape != actual.shape or reference.ndim != 3:
        raise ValueError("Expected matching [batch, sequence, vocabulary] logits.")
    if reference.shape[:2] != (1, 64):
        raise ValueError("This diagnostic supports batch=1, sequence_length=64.")
    finite = bool(np.isfinite(reference).all() and np.isfinite(actual).all())
    if not finite:
        raise FloatingPointError("Nonfinite reference or candidate logits.")

    ref_ids = reference.argmax(axis=-1)
    actual_ids = actual.argmax(axis=-1)
    ref_best = np.take_along_axis(reference, ref_ids[..., None], axis=-1)[..., 0]
    chosen_ref = np.take_along_axis(reference, actual_ids[..., None], axis=-1)[..., 0]
    gaps = ref_best - chosen_ref
    agreement = ref_ids == actual_ids
    difference = np.abs(actual - reference)
    result = {
        "finite": finite,
        "raw_outputs_close": bool(np.allclose(actual, reference, rtol=0.01, atol=0.01)),
        "raw_max_abs_diff": float(difference.max()),
        "raw_mean_abs_diff": float(difference.mean()),
        "positions": int(agreement.size),
        "top1_agreement_count": int(agreement.sum()),
        "top1_agreement_fraction": float(agreement.mean()),
        "max_reference_logit_gap": float(gaps.max()),
        "mean_reference_logit_gap": float(gaps.mean()),
        "last_position": {
            "position": 63,
            "reference_top1_token_id": int(ref_ids[0, -1]),
            "candidate_top1_token_id": int(actual_ids[0, -1]),
            "top1_agrees": bool(agreement[0, -1]),
            "reference_logit_gap": float(gaps[0, -1]),
        },
        "per_position": [
            {
                "position": i,
                "reference_top1_token_id": int(ref_ids[0, i]),
                "candidate_top1_token_id": int(actual_ids[0, i]),
                "top1_agrees": bool(agreement[0, i]),
                "reference_logit_gap": float(gaps[0, i]),
            }
            for i in range(reference.shape[1])
        ],
    }
    if reference_is_bf16:
        spacing = bf16_upward_spacing(ref_best)
        within = gaps <= spacing
        result["one_bf16_step_diagnostic"] = {
            "within_count": int(within.sum()),
            "outside_count": int((~within).sum()),
            "within_fraction": float(within.mean()),
            "last_position_within": bool(within[0, -1]),
            "last_position_spacing": float(spacing[0, -1]),
            "acceptance_status": "diagnostic_only_not_an_agreed_GPT2_threshold",
        }
        for i, row in enumerate(result["per_position"]):
            row["reference_upward_bf16_spacing"] = float(spacing[0, i])
            row["within_one_bf16_step"] = bool(within[0, i])
    return result


def load_samples(path, model_id, revision):
    data = json.loads(path.read_text())
    samples = data
    if isinstance(data, dict):
        for key in ("model_id", "revision"):
            expected = model_id if key == "model_id" else revision
            if key in data and data[key] != expected:
                raise ValueError(f"Input manifest {key} does not match the workload.")
        samples = next((data[key] for key in ("inputs", "samples") if key in data), data)
    if isinstance(samples, dict):
        samples = [dict(sample, name=name) for name, sample in samples.items()
                   if isinstance(sample, dict)]
    required = {"input_ids", "attention_mask", "input_ids_sha256"}
    if (not isinstance(samples, list) or len(samples) != 5
            or not all(isinstance(s, dict) and required <= s.keys() for s in samples)):
        raise ValueError("Expected five input records under 'inputs' or 'samples'; "
                         "each needs input_ids, attention_mask, input_ids_sha256.")
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("gpt2_fixed_inputs_seq64.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    import torch
    import furiosa.torch
    from furiosa.torch import config
    from gpt2_workload import MODEL_ID, MODEL_REVISION, build_gpt2_pair, make_gpt2_inputs

    samples = load_samples(args.inputs, MODEL_ID, MODEL_REVISION)
    # Validate all input hashes and shapes before loading weights or running NPU work.
    prepared = [make_gpt2_inputs(sample) for sample in samples]
    started = datetime.now(timezone.utc)
    output = args.output or Path(f"gpt2_token_gap_{started:%Y%m%dT%H%M%S%fZ}.json")
    report = {
        "status": "running",
        "numerical_acceptance": "not_assigned",
        "purpose": "Additional token-level diagnostics, not a benchmark or accuracy evaluation",
        "protocol": "Same five fixed, unpadded inputs; one full forward per mode; no generation",
        "metric_reference": "Mentor Qwen3 tests/test_model.py logit-gap idea adapted to fixed GPT-2 prefixes",
        "one_bf16_step_status": "Illustrative diagnostic, not an agreed GPT-2 pass threshold",
        "created_utc": started.isoformat(),
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "batch_size": 1,
        "sequence_length": 64,
        "dtype": "bfloat16",
        "cpu_fallback": False,
        "compile_mode": "default",
        "compile_fullgraph": True,
        "compile_dynamic": False,
        "use_cache": False,
        "raw_allclose_rtol": 0.01,
        "raw_allclose_atol": 0.01,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "furiosa_torch": version("furiosa-torch"),
            "transformers": version("transformers"),
        },
        "inputs": [],
    }
    # Exclusively reserve a fresh result path. Existing results are never overwritten.
    with output.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")

    def save():
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    def array(logits):
        return logits.detach().cpu().float().numpy()

    try:
        print("Loading the same fixed GPT-2 weights...", flush=True)
        reference_fp32, candidate = build_gpt2_pair()
        reference_bf16 = copy.deepcopy(candidate).eval()
        with config.cpu_fallback(False), torch.inference_mode():
            candidate = candidate.to("furiosa:0")
            compiled = torch.compile(candidate, backend=furiosa.torch.backend,
                                     mode="default", fullgraph=True, dynamic=False)
            for number, (sample, cpu_inputs) in enumerate(zip(samples, prepared), 1):
                name = str(sample.get("name", sample.get("id", f"input_{number}")))
                print(f"\nInput {number}/5: {name}", flush=True)
                fp32 = array(reference_fp32(**cpu_inputs))
                bf16_logits = reference_bf16(**cpu_inputs)
                if bf16_logits.dtype != torch.bfloat16:
                    raise TypeError("The CPU BF16 reference did not return BF16 logits.")
                bf16 = array(bf16_logits)
                npu_inputs = {key: value.to("furiosa:0") for key, value in cpu_inputs.items()}
                print("Running NPU Eager...", flush=True)
                eager = array(candidate(**npu_inputs))
                print("Running NPU Compile (first call may take time)...", flush=True)
                compile_output = array(compiled(**npu_inputs))
                comparisons = {
                    "CPU_BF16_vs_CPU_FP32": token_metrics(fp32, bf16),
                    "Eager_vs_CPU_FP32": token_metrics(fp32, eager),
                    "Compile_vs_CPU_FP32": token_metrics(fp32, compile_output),
                    "Eager_vs_CPU_BF16": token_metrics(bf16, eager, reference_is_bf16=True),
                    "Compile_vs_CPU_BF16": token_metrics(bf16, compile_output, reference_is_bf16=True),
                    "Compile_vs_Eager": token_metrics(eager, compile_output),
                }
                report["inputs"].append({
                    "name": name,
                    "input_ids_sha256": sample["input_ids_sha256"],
                    "comparisons": comparisons,
                })
                save()
                for label in ("Eager_vs_CPU_BF16", "Compile_vs_CPU_BF16"):
                    metrics = comparisons[label]
                    step = metrics["one_bf16_step_diagnostic"]
                    last = metrics["last_position"]
                    print(f"{label}: top1={metrics['top1_agreement_count']}/64, "
                          f"within_one_BF16_step={step['within_count']}/64, "
                          f"raw_allclose={metrics['raw_outputs_close']}", flush=True)
                    print(f"  Last position: top1_agrees={last['top1_agrees']}, "
                          f"reference_gap={last['reference_logit_gap']:.6f}, "
                          f"BF16_spacing={step['last_position_spacing']:.6f}", flush=True)
        report["status"] = "diagnostics_completed"
        save()
    except Exception as error:
        report["status"] = "execution_failed"
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        save()
        raise
    print(f"\nSaved: {output}", flush=True)
    print("Diagnostics completed. No overall correctness pass assigned.", flush=True)


if __name__ == "__main__":
    main()
