"""Run LFM2.5 on WikiSQL questions and turn its replies into official-scorer prediction lines.

load_model once, generate replies to build_messages conversations, then to_prediction each reply.
"""
from collections.abc import Callable
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from text2sql.methods.lfm import MODEL_NAME
from text2sql.sql import parse_sql


def load_model(name: str = MODEL_NAME, adapter: str | Path | None = None) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Tokenizer and model on the Mac GPU (MPS), an NVIDIA GPU, or the CPU, ready for batched generation.

    :param name: a Hugging Face model id or a local model folder
    :param adapter: a LoRA adapter folder saved by train(), or None for the base model
    :return: (model, tokenizer), the model in eval mode on the best available device
    """
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    # bfloat16 on the Mac, float16 on NVIDIA (a Colab T4 has no bfloat16), float32 on the CPU
    dtype = {"mps": torch.bfloat16, "cuda": torch.float16, "cpu": torch.float32}[device]
    tokenizer = AutoTokenizer.from_pretrained(name)
    # [pad pad prompt A] over [prompt B......]: every prompt ends in the same column, so new tokens line up
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    # W + B·A -> one matrix per layer, so the fine-tuned model generates as fast as the base model
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    return model.to(device).eval(), tokenizer


def generate(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, conversations: list[list[dict]],
             batch_size: int = 16, max_new_tokens: int = 256, num_beams: int = 1,
             on_batch: Callable[[int, int], None] | None = None) -> list[list[str]]:
    """Each conversation's replies, best first: one greedy reply, or num_beams beam-search replies.

    Each reply stops at <|im_end|> or max_new_tokens.

    :param model: from load_model
    :param tokenizer: from load_model
    :param conversations: one list of chat messages per question, from build_messages
    :param batch_size: how many conversations generate together
    :param max_new_tokens: the longest reply allowed
    :param num_beams: 1 for greedy; more keeps that many partial replies at each step and returns them all
    :param on_batch: called after each batch with (questions answered so far, total), e.g. to report progress
    :return: per conversation, its replies as text, best first
    """
    candidates = []
    for start in range(0, len(conversations), batch_size):
        batch = conversations[start:start + batch_size]
        # messages -> '<|startoftext|><|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n'
        texts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in batch]
        # the template already wrote <|startoftext|>, so the tokenizer must not add a second one
        inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                    num_beams=num_beams, num_return_sequences=num_beams)
        # [prompt | reply] -> reply: after left padding, every prompt has the same width
        replies = tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        # [q1 best, q1 2nd, ..., q2 best, ...] -> one list per question: the library keeps each question's beams together
        candidates.extend(replies[i:i + num_beams] for i in range(0, len(replies), num_beams))
        if on_batch is not None:
            on_batch(len(candidates), len(conversations))
    return candidates


def to_prediction(reply: str, header: list[str]) -> dict:
    """{"query": {sel, agg, conds}} for a parseable reply, else {"error": reason}. Only parser errors are caught.

    :param reply: one model reply from generate
    :param header: the question's table columns, in order
    :return: one line for the official scorer; an {"error": ...} line is scored as wrong
    """
    try:
        return {"query": parse_sql(reply, header)}
    except ValueError as error:
        return {"error": str(error)}
