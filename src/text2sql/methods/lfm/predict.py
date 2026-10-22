"""Run LFM2.5 on WikiSQL questions and turn its replies into official-scorer prediction lines."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from text2sql.sql import parse_sql

MODEL_NAME = "LiquidAI/LFM2.5-1.2B-Instruct"


def load_model(name: str = MODEL_NAME):
    """Tokenizer and model on the Mac GPU (MPS), an NVIDIA GPU, or the CPU, ready for batched generation."""
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.padding_side = "left"  # every prompt ends in the same column, so new tokens line up
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
    return model, tokenizer


def generate(model, tokenizer, conversations: list[list[dict]], batch_size: int = 16, max_new_tokens: int = 256) -> list[str]:
    """Greedy replies to each conversation, in order. Each reply stops at <|im_end|> or max_new_tokens."""
    replies = []
    for start in range(0, len(conversations), batch_size):
        batch = conversations[start:start + batch_size]
        texts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in batch]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = output[:, inputs["input_ids"].shape[1]:]
        replies.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
    return replies


def to_prediction(reply: str, header: list[str]) -> dict:
    """{"query": {sel, agg, conds}} for a parseable reply, else {"error": reason}. Only parser errors are caught."""
    try:
        return {"query": parse_sql(reply, header)}
    except ValueError as error:
        return {"error": str(error)}
