"""Warm GPT-2 Eager/Compile benchmarking with numerical diagnostics.

Run beside gpt2_workload.py, gpt2_token_gap_diagnostic.py, and the fixed-input
manifest. Timings include one full forward plus copying BF16 logits to CPU.
This measures fixed-length forward inference, not autoregressive generation.
Existing full-logit allclose failures are recorded and do not become passes.
Nonfinite outputs or execution errors stop the run and preserve partial results.
"""

import argparse
import copy
import json
import math
import platform
import statistics
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from gpt2_token_gap_diagnostic import load_samples, token_metrics


def summarize_ms(samples):
    """Descriptive timing statistics; no independence or confidence claim."""
    values = sorted(float(x) for x in samples)
    if not values or any(not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError("Timings must be a nonempty list of finite positive values.")
    rank = 0.95 * (len(values) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    p95 = values[lower] + (rank - lower) * (values[upper] - values[lower])
    return {
        "count": len(values),
        "mean_ms": statistics.mean(values),
        "median_ms": statistics.median(values),
        "p95_ms": p95,
        "sample_stddev_ms": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min_ms": values[0],
        "max_ms": values[-1],
    }


def measure_warm(model_fn, inputs, *, warmup, runs, clock=time.perf_counter_ns):
    """Caller supplies inference mode. Copies complete outputs to CPU per call."""
    if warmup < 1 or runs < 1:
        raise ValueError("Warm-up and timed iteration counts must be positive.")
    output = None
    for _ in range(warmup):
        output = model_fn(**inputs).detach().cpu()
    samples = []
    for _ in range(runs):
        start = clock()
        output = model_fn(**inputs).detach().cpu()
        elapsed_ms = (clock() - start) / 1_000_000
        if not math.isfinite(elapsed_ms) or elapsed_ms <= 0:
            raise RuntimeError("The clock produced an invalid elapsed time.")
        samples.append(elapsed_ms)
    return samples, output


def compact_metrics(metrics):
    return {key: value for key, value in metrics.items() if key != "per_position"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path,
                        default=Path(__file__).with_name("gpt2_fixed_inputs_seq64.json"))
    parser.add_argument("--output", type=Path,
                        help="New JSON path; existing files are refused.")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=3,
                        help="Timing rounds in the same process, not independent cold trials.")
    args = parser.parse_args()
    if min(args.warmup, args.runs, args.repeats) < 1:
        parser.error("--warmup, --runs, and --repeats must be positive.")

    import numpy as np
    import torch
    import furiosa.torch
    from furiosa.torch import config
    from gpt2_workload import MODEL_ID, MODEL_REVISION, build_gpt2_pair, make_gpt2_inputs

    samples = load_samples(args.inputs, MODEL_ID, MODEL_REVISION)
    prepared = [make_gpt2_inputs(sample) for sample in samples]
    started = datetime.now(timezone.utc)
    output_path = args.output or Path(f"gpt2_benchmark_{started:%Y%m%dT%H%M%S%fZ}.json")
    expected_timings = len(samples) * args.repeats * args.runs * 2
    report = {
        "status": "running",
        "numerical_acceptance": "not_assigned",
        "created_utc": started.isoformat(),
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "device": "furiosa:0",
        "dtype": "bfloat16",
        "batch_size": 1,
        "sequence_length": 64,
        "use_cache": False,
        "cpu_fallback": False,
        "compile_mode": "default",
        "compile_fullgraph": True,
        "compile_dynamic": False,
        "warmup_iterations_per_mode_per_round": args.warmup,
        "timed_iterations_per_mode_per_round": args.runs,
        "timing_rounds_per_input": args.repeats,
        "repetition_protocol": "Timing rounds share one process, model and compiler cache; not independent trials",
        "mode_order": "Alternates Eager-first and Compile-first across inputs and rounds",
        "expected_individual_timings": expected_timings,
        "timing_scope": "Host wall-clock full model forward plus complete BF16 logits copy to CPU",
        "excluded_from_timing": [
            "model loading and device placement", "CPU input and mask preparation",
            "input transfer to NPU", "initial calls and compilation",
            "warm-up calls", "numerical diagnostics and JSON serialization",
        ],
        "cache_state": "Uncontrolled before startup; initial calls and warm-up precede timed calls",
        "pe_configuration": {"overridden_by_script": False, "effective_value": "not_queried"},
        "raw_allclose_rtol": 0.01,
        "raw_allclose_atol": 0.01,
        "validation_policy": "Record finite numerical differences while measuring; stop on nonfinite output or execution failure",
        "output_check_protocol": "Full numerical diagnostics before timing and on the last output of each mode/round; other timed outputs are not individually checked",
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "torchvision": version("torchvision"),
            "transformers": version("transformers"), "furiosa_torch": version("furiosa-torch"),
            "cpu_threads": torch.get_num_threads(),
        },
        "results": [],
    }
    with output_path.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")

    def save():
        report["updated_utc"] = datetime.now(timezone.utc).isoformat()
        output_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    def array(logits):
        return logits.detach().cpu().float().numpy()

    print(f"Output: {output_path}", flush=True)
    print(f"5 inputs, {args.repeats} rounds, {args.warmup} warm-ups + {args.runs} timed calls per mode/round.", flush=True)
    print(f"Expected individual timings: {expected_timings}. Numerical acceptance is recorded separately.", flush=True)
    try:
        print("Loading fixed GPT-2 weights...", flush=True)
        reference_fp32, candidate = build_gpt2_pair()
        reference_bf16 = copy.deepcopy(candidate).eval()
        with config.cpu_fallback(False), torch.inference_mode():
            candidate = candidate.to("furiosa:0")
            compiled = torch.compile(candidate, backend=furiosa.torch.backend,
                                     mode="default", fullgraph=True, dynamic=False)
            models = {"Eager": candidate, "Compile": compiled}
            for index, (sample, cpu_inputs) in enumerate(zip(samples, prepared)):
                name = str(sample.get("name", sample.get("id", f"input_{index + 1}")))
                row = {
                    "name": name, "input_ids_sha256": sample["input_ids_sha256"],
                    "status": "running", "stage": "numerical_diagnostics", "rounds": [],
                }
                report["results"].append(row)
                save()
                print(f"\nInput {index + 1}/5: {name}; checking initial outputs...", flush=True)
                fp32 = array(reference_fp32(**cpu_inputs))
                bf16_logits = reference_bf16(**cpu_inputs)
                if bf16_logits.dtype != torch.bfloat16:
                    raise TypeError("The CPU BF16 reference did not return BF16 logits.")
                bf16 = array(bf16_logits)
                npu_inputs = {key: value.to("furiosa:0") for key, value in cpu_inputs.items()}
                initial_outputs = {}
                for mode in ("Eager", "Compile"):
                    print(f"Initial {mode} call (untimed)...", flush=True)
                    logits = models[mode](**npu_inputs).detach().cpu()
                    if logits.dtype != torch.bfloat16:
                        raise TypeError(f"{mode} did not return BF16 logits; transfer scope would differ.")
                    initial_outputs[mode] = array(logits)
                eager = initial_outputs["Eager"]
                compiled_output = initial_outputs["Compile"]
                row["diagnostics"] = {
                    "CPU_BF16_vs_CPU_FP32": token_metrics(fp32, bf16),
                    "Eager_vs_CPU_FP32": token_metrics(fp32, eager),
                    "Compile_vs_CPU_FP32": token_metrics(fp32, compiled_output),
                    "Eager_vs_CPU_BF16": token_metrics(bf16, eager, reference_is_bf16=True),
                    "Compile_vs_CPU_BF16": token_metrics(bf16, compiled_output, reference_is_bf16=True),
                    "Compile_vs_Eager": token_metrics(eager, compiled_output),
                }
                save()
                for mode in ("Eager", "Compile"):
                    metrics = row["diagnostics"][f"{mode}_vs_CPU_BF16"]
                    print(f"{mode} vs CPU BF16: raw_allclose={metrics['raw_outputs_close']}, "
                          f"top1={metrics['top1_agreement_count']}/64, "
                          f"within_one_BF16_step={metrics['one_bf16_step_diagnostic']['within_count']}/64", flush=True)

                row["stage"] = "warm_timing"
                pooled = {"Eager": [], "Compile": []}
                for repeat in range(args.repeats):
                    order = ["Eager", "Compile"] if (index + repeat) % 2 == 0 else ["Compile", "Eager"]
                    trial = {"round": repeat + 1, "mode_order": order, "modes": {}}
                    row["rounds"].append(trial)
                    save()
                    for mode in order:
                        print(f"Round {repeat + 1}/{args.repeats}, {mode}: "
                              f"{args.warmup} warm-ups, {args.runs} timed calls...", flush=True)
                        timings, last_output = measure_warm(models[mode], npu_inputs,
                                                           warmup=args.warmup, runs=args.runs)
                        # These checks happen after the timer has stopped.
                        last = array(last_output)
                        checked = token_metrics(bf16, last, reference_is_bf16=True)
                        trial["modes"][mode] = {
                            "samples_ms": timings,
                            "summary": summarize_ms(timings),
                            "last_output_vs_CPU_BF16": compact_metrics(checked),
                            "last_output_exact_match_to_initial": bool(np.array_equal(last, initial_outputs[mode])),
                        }
                        pooled[mode].extend(timings)
                        save()
                        print(f"  {mode} mean: {statistics.mean(timings):.3f} ms", flush=True)
                    trial["compile_speedup_ratio_of_mean_latencies"] = (
                        trial["modes"]["Eager"]["summary"]["mean_ms"] /
                        trial["modes"]["Compile"]["summary"]["mean_ms"])
                    save()

                row["warm_summary"] = {mode: summarize_ms(pooled[mode]) for mode in models}
                row["round_mean_samples_ms"] = {
                    mode: [trial["modes"][mode]["summary"]["mean_ms"] for trial in row["rounds"]]
                    for mode in models
                }
                row["compile_speedup_ratio_of_mean_latencies"] = (
                    row["warm_summary"]["Eager"]["mean_ms"] /
                    row["warm_summary"]["Compile"]["mean_ms"])
                row["status"] = "timings_recorded"
                row["stage"] = "complete"
                save()

        count = sum(len(mode["samples_ms"]) for row in report["results"]
                    for trial in row["rounds"] for mode in trial["modes"].values())
        if count != expected_timings:
            raise RuntimeError(f"Expected {expected_timings} timings, saved {count}.")
        report["individual_timings_saved"] = count
        report["all_initial_raw_allclose"] = all(
            metrics["raw_outputs_close"] for row in report["results"]
            for metrics in row["diagnostics"].values())
        report["status"] = "benchmark_completed"
        save()
    except (Exception, KeyboardInterrupt) as error:
        report["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "execution_failed"
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        save()
        print(f"Partial results saved: {output_path}", flush=True)
        raise

    print("\nSUMMARY: warm full-forward latency, including BF16 output copy to CPU", flush=True)
    print("Input,Eager_mean_ms,Compile_mean_ms,Compile_speedup", flush=True)
    for row in report["results"]:
        print(f"{row['name']},{row['warm_summary']['Eager']['mean_ms']:.3f},"
              f"{row['warm_summary']['Compile']['mean_ms']:.3f},"
              f"{row['compile_speedup_ratio_of_mean_latencies']:.3f}x", flush=True)
    print(f"Saved {report['individual_timings_saved']} individual timings to {output_path}", flush=True)
    print(f"Original raw allclose checks all true: {report['all_initial_raw_allclose']}", flush=True)
    print("Benchmark completed. No overall numerical correctness pass assigned.", flush=True)


if __name__ == "__main__":
    main()
