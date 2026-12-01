from transformers import AutoTokenizer, GPT2LMHeadModel
from gpt2_workload import MODEL_ID, MODEL_REVISION

print("Downloading/caching:", MODEL_ID, MODEL_REVISION, flush=True)
AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
model = GPT2LMHeadModel.from_pretrained(
    MODEL_ID,
    revision=MODEL_REVISION,
    use_safetensors=True,
    attn_implementation="eager",
)
print("SUCCESS: pinned GPT-2 weights and tokenizer are cached.")
