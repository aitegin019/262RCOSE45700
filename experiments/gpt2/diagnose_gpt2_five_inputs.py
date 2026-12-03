import argparse
import copy
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import torch
import furiosa.torch
from furiosa.torch import config
from transformers import GPT2LMHeadModel

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

input_path = Path("gpt2_fixed_inputs_seq64.json")
dataset = json.loads(input_path.read_text())

report = {
    "status": "running",
    "purpose": "Numerical diagnostics; no overall acceptance verdict",
    "model_id": dataset["model_id"],
    "revision": dataset["revision"],
    "input_file_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
    "batch_size": 1,
    "sequence_length": 64,
    "npu_dtype": "bfloat16",
    "cpu_fallback": False,
    "fullgraph": True,
    "dynamic": False,
    "compile_mode": "default",
    "use_cache": False,
    "mask_preparation": "Explicit additive causal mask on CPU",
    "rtol": 0.01,
    "atol": 0.01,
    "versions": {
        name: version(name)
        for name in ["torch", "furiosa-torch", "transformers"]
    },
    "samples": [],
}

# Refuse to overwrite an existing experiment.
with args.output.open("x") as file:
    json.dump(report, file, indent=2)

def save():
    args.output.write_text(json.dumps(report, indent=2) + "\n")

def forward(network, inputs):
    return network(
        **inputs, use_cache=False, return_dict=False
    )[0].detach().cpu().float()

def compare(label, actual, reference):
    assert actual.shape == reference.shape
    finite = bool(
        torch.isfinite(actual).all()
        and torch.isfinite(reference).all()
    )
    if not finite:
        raise ArithmeticError(f"{label}: non-finite output")

    difference = (actual - reference).abs()
    centered_actual = actual - actual.mean(-1, keepdim=True)
    centered_reference = reference - reference.mean(-1, keepdim=True)

    log_p = torch.log_softmax(reference, dim=-1)
    log_q = torch.log_softmax(actual, dim=-1)
    p, q = log_p.exp(), log_q.exp()
    kl = (p * (log_p - log_q)).sum(-1)
    tv = 0.5 * (p - q).abs().sum(-1)
    top1 = actual.argmax(-1) == reference.argmax(-1)

    result = {
        "comparison": label,
        "finite": finite,
        "max_abs_diff": difference.max().item(),
        "mean_abs_diff": difference.mean().item(),
        "centered_mean_abs_diff": (
            centered_actual - centered_reference
        ).abs().mean().item(),
        "outputs_close": bool(
            torch.allclose(actual, reference, rtol=0.01, atol=0.01)
        ),
        "mean_KL_reference_to_output": kl.mean().item(),
        "mean_total_variation": tv.mean().item(),
        "max_total_variation": tv.max().item(),
        "top1_agreement_fraction": top1.float().mean().item(),
        "top1_agreement_per_position": top1.squeeze(0).tolist(),
        "total_variation_per_position": tv.squeeze(0).tolist(),
    }
    print(
        f"{label}: close={result['outputs_close']}, "
        f"KL={result['mean_KL_reference_to_output']:.6f}, "
        f"TV={result['mean_total_variation']:.6f}, "
        f"top1={result['top1_agreement_fraction']:.6f}",
        flush=True,
    )
    return result

try:
    print("Loading fixed pretrained weights...", flush=True)
    cpu_fp32 = GPT2LMHeadModel.from_pretrained(
        dataset["model_id"],
        revision=dataset["revision"],
        use_safetensors=True,
        attn_implementation="eager",
        local_files_only=True,
    ).float().eval()

    cpu_bf16 = copy.deepcopy(cpu_fp32).to(dtype=torch.bfloat16)

    with config.cpu_fallback(False), torch.inference_mode():
        npu_model = copy.deepcopy(cpu_bf16).to("furiosa:0")
        compiled = torch.compile(
            npu_model,
            backend=furiosa.torch.backend,
            mode="default",
            fullgraph=True,
            dynamic=False,
        )

        length = dataset["sequence_length"]
        positions = torch.arange(length, dtype=torch.int32).unsqueeze(0)
        future = torch.triu(
            torch.ones(length, length, dtype=torch.bool), diagonal=1
        )
        mask = torch.zeros((1, 1, length, length), dtype=torch.bfloat16)
        mask.masked_fill_(future, torch.finfo(torch.bfloat16).min)

        for sample in dataset["samples"]:
            print(f"\nINPUT: {sample['name']}", flush=True)
            row = {
                "name": sample["name"],
                "input_ids_sha256": sample["input_ids_sha256"],
                "status": "running",
                "comparisons": [],
            }
            report["samples"].append(row)
            save()

            ids64 = torch.tensor(sample["input_ids"], dtype=torch.int64)
            digest = hashlib.sha256(
                ids64.contiguous().numpy().tobytes()
            ).hexdigest()
            assert digest == sample["input_ids_sha256"]
            assert ids64.shape == (1, length)
            padding_mask = torch.tensor(
                sample["attention_mask"], dtype=torch.bool
            )
            assert padding_mask.shape == ids64.shape
            assert bool(padding_mask.all())

            standard_inputs = {
                "input_ids": ids64.to(torch.int32),
                "position_ids": positions,
                "attention_mask": padding_mask,
            }
            fp32_output = forward(cpu_fp32, standard_inputs)
            bf16_output = forward(cpu_bf16, standard_inputs)

            prepared_inputs = {
                **standard_inputs,
                "attention_mask": mask,
            }
            prepared_output = forward(cpu_bf16, prepared_inputs)
            torch.testing.assert_close(
                prepared_output, bf16_output, rtol=0, atol=0
            )
            row["cpu_mask_rewrite_max_diff"] = (
                prepared_output - bf16_output
            ).abs().max().item()
            row["comparisons"].append(
                compare("CPU_BF16_vs_FP32", bf16_output, fp32_output)
            )
            save()

            npu_inputs = {
                name: tensor.to("furiosa:0")
                for name, tensor in prepared_inputs.items()
            }

            print("Running NPU Eager...", flush=True)
            eager_output = forward(npu_model, npu_inputs)
            for label, reference in [
                ("Eager_vs_CPU_BF16", bf16_output),
                ("Eager_vs_FP32", fp32_output),
            ]:
                row["comparisons"].append(
                    compare(label, eager_output, reference)
                )
            save()

            print("Running NPU Compile...", flush=True)
            compile_output = forward(compiled, npu_inputs)
            for label, reference in [
                ("Compile_vs_CPU_BF16", bf16_output),
                ("Compile_vs_FP32", fp32_output),
                ("Compile_vs_Eager", eager_output),
            ]:
                row["comparisons"].append(
                    compare(label, compile_output, reference)
                )
            row["status"] = "diagnostic_completed"
            save()

    report["status"] = "diagnostic_completed"
    save()
    print(f"\nSaved all five input diagnostics to {args.output}")
    print("No overall correctness pass assigned.")

except Exception as error:
    report["status"] = "execution_failed"
    report["error"] = f"{type(error).__name__}: {error}"
    save()
    raise
