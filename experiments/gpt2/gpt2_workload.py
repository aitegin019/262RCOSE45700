"""GPT-2 workload for numerical diagnostics and later benchmarking.

Execution tested: batch 1, sequence length 64.
Numerical acceptance remains unresolved.
Importing this module does not load weights or access the NPU.
"""

import copy
import hashlib

import torch
from transformers import GPT2LMHeadModel

MODEL_ID = "openai-community/gpt2"
MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


class GPT2Workload(torch.nn.Module):
    """One forward pass returning logits, without KV cache."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, position_ids, attention_mask):
        return self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=False,
        )[0]


def build_gpt2_pair():
    """Return independent CPU FP32 reference and CPU BF16 candidate."""
    original = GPT2LMHeadModel.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        use_safetensors=True,
        attn_implementation="eager",
        local_files_only=True,
    ).float().eval()

    reference = GPT2Workload(original).eval()
    candidate = GPT2Workload(
        copy.deepcopy(original).to(dtype=torch.bfloat16)
    ).eval()
    return reference, candidate


def make_gpt2_inputs(sample):
    """Prepare the tested unpadded input configuration on CPU."""
    ids64 = torch.tensor(sample["input_ids"], dtype=torch.int64)
    padding_mask = torch.tensor(
        sample["attention_mask"], dtype=torch.bool
    )

    if ids64.shape != (1, 64):
        raise ValueError("This initial adapter supports shape [1, 64].")
    if padding_mask.shape != ids64.shape or not bool(padding_mask.all()):
        raise ValueError("This adapter currently expects no padding.")

    digest = hashlib.sha256(
        ids64.contiguous().numpy().tobytes()
    ).hexdigest()
    if digest != sample["input_ids_sha256"]:
        raise ValueError("Input hash mismatch.")

    positions = torch.arange(64, dtype=torch.int32).unsqueeze(0)
    future = torch.triu(
        torch.ones(64, 64, dtype=torch.bool), diagonal=1
    )
    causal_mask = torch.zeros(
        (1, 1, 64, 64), dtype=torch.bfloat16
    )
    causal_mask.masked_fill_(
        future, torch.finfo(torch.bfloat16).min
    )

    return {
        "input_ids": ids64.to(torch.int32),
        "position_ids": positions,
        "attention_mask": causal_mask,
    }
