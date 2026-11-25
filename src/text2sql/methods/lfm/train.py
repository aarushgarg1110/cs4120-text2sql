"""Fine-tune LFM2.5 on WikiSQL with LoRA: training data in TRL's prompt-completion format, and the training run.

Follows Unsloth's LFM2.5 fine-tuning guide (https://unsloth.ai/docs/models/lfm2.5) and its SFT LoRA notebook,
changed where we measured something better: no gradient checkpointing (it fits), batch 8 without accumulation,
padding to multiples of 64 without packing, answer-only loss via TRL's prompt-completion format, max_length 640.
"""
import os
import shutil
import time
from pathlib import Path

from text2sql.methods.lfm import MODEL_NAME, Progress, format_duration, log
from text2sql.methods.lfm.prompt import build_messages
from text2sql.sql import to_sql

# LoRA adapters: rank 16, scale alpha/r = 1. Unsloth adds them to the attention and MLP layers named here
# (9.14M parameters) and skips the conv layers' in_proj and out_proj.
LORA = {"r": 16, "lora_alpha": 16, "lora_dropout": 0, "bias": "none",
        "target_modules": ["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"]}
# Where the adapters go. Unsloth narrows a list to the attention and MLP layers but passes a regex through as it
# is, so attention_mlp_conv also reaches the 10 conv blocks' in_proj and out_proj (11.11M parameters).
LORA_TARGETS = {
    "attention_mlp": LORA["target_modules"],
    "attention_mlp_conv": r".*\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|out_proj)|conv\.(in_proj|out_proj)"
                          r"|feed_forward\.(w1|w2|w3))",
}
# One epoch of batch-8 steps at 2e-4, warming up over the first 3%. max_length 640 holds the longest v2 training
# example (635 tokens); padding to multiples of 64 keeps batch shapes few, so Unsloth doesn't recompile.
TRAINING = {"per_device_train_batch_size": 8, "gradient_accumulation_steps": 1, "learning_rate": 2e-4,
            "num_train_epochs": 1, "warmup_steps": 0.03, "lr_scheduler_type": "linear", "optim": "adamw_8bit",
            "max_length": 640, "pad_to_multiple_of": 64, "packing": False, "logging_steps": 10, "seed": 0}
# A run cut short (e.g. a Colab disconnect) resumes from its latest checkpoint, so it loses at most this many steps.
CHECKPOINT_EVERY = 500


def build_training_example(example: dict, prompt: str = "v2") -> dict:
    """{"prompt": the inference conversation, "completion": the gold SQL}. TRL trains only on the completion.

    :param example: a WikiSQL question with its table attached
    :param prompt: which system prompt, a key of SYSTEM_PROMPTS
    :return: {"prompt": [system, user] messages, "completion": [one assistant message holding the gold SQL]}
    """
    answer = to_sql(example["sql"], example["table"]["header"])
    return {"prompt": build_messages(example, prompt=prompt),
            "completion": [{"role": "assistant", "content": answer}]}


def check_lengths(data: list[dict], tokenizer, max_length: int) -> int:
    """Token count of the longest example; raises if any is longer than max_length, since TRL would cut its answer.

    :param data: examples from build_training_example
    :param tokenizer: the model's tokenizer; its chat template formats each conversation
    :param max_length: the longest example TRL keeps whole
    :return: the longest example's token count
    :raises ValueError: if any example is longer than max_length
    """
    lengths = [len(tokenizer.apply_chat_template(d["prompt"] + d["completion"], tokenize=True,
                                                 return_dict=True)["input_ids"]) for d in data]
    too_long = sum(length > max_length for length in lengths)
    if too_long:
        raise ValueError(f"{too_long} of {len(lengths)} examples are longer than max_length={max_length}; "
                         "TRL would cut their answers")
    return max(lengths)


def latest_checkpoint_step(folder: str | Path) -> int | None:
    """The step of the newest checkpoint the trainer saved in folder, if any.

    :param folder: a checkpoints folder holding checkpoint-<step>/ subfolders, e.g. checkpoint-500/
    :return: the highest step, compared as numbers, or None when there is nothing to resume from
    """
    steps = [int(path.name.removeprefix("checkpoint-")) for path in Path(folder).glob("checkpoint-*")]
    return max(steps, default=None)


def train(examples: list[dict], out_dir: str | Path, prompt: str = "v2", targets: str = "attention_mlp",
          checkpoint_dir: str | Path | None = None) -> dict:
    """LoRA-fine-tune LFM2.5 on the examples, save the adapter to out_dir, and return what the run measured.

    :param examples: WikiSQL training questions with their tables attached
    :param out_dir: the folder the adapter is saved to
    :param prompt: which system prompt, a key of SYSTEM_PROMPTS
    :param targets: which layers get adapters, a key of LORA_TARGETS
    :param checkpoint_dir: where to save a checkpoint every CHECKPOINT_EVERY steps and resume from one; deleted
        once training finishes. None saves nothing until the end
    :return: the settings and measurements: steps, loss, minutes, peak memory, trainable parameters, loss curve,
        and the step a resumed run restarted from
    """
    # Unsloth must be imported before transformers and TRL so its patches apply, and it installs only on NVIDIA
    # (the `gpu` group), so these imports live here and a Mac can still import this file. Its packing is switched
    # off first: packed examples would leak into each other through the conv layers.
    os.environ["UNSLOTH_EXPERIMENTAL_HYBRID_PACKING"] = "0"
    from unsloth import FastLanguageModel
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    class Report(TrainerCallback):
        """A start line, then the loss each time training passes another tenth of its steps.

        :param examples: how many training examples the run has
        :param resumed_from: the checkpoint step a resumed run restarts from, or None for a fresh run
        """

        def __init__(self, examples: int, resumed_from: int | None):
            self.examples, self.resumed_from = examples, resumed_from

        def on_train_begin(self, args, state, control, **kwargs):
            self.progress, self.start = Progress(state.max_steps), time.time()
            resuming = f", resuming from step {self.resumed_from:,}" if self.resumed_from else ""
            log(f"training: {self.examples:,} examples, batch {args.per_device_train_batch_size}, "
                f"{state.max_steps:,} steps{resuming}")

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs and self.progress.due(state.global_step):
                log(f"step {state.global_step:,}/{state.max_steps:,}  loss {float(logs['loss']):.2f}  "
                    f"{format_duration(time.time() - self.start)}")

    # full 16-bit weights, no quantization; then A and B go into the chosen layers and everything else is frozen.
    lora = {**LORA, "target_modules": LORA_TARGETS[targets]}
    model, tokenizer = FastLanguageModel.from_pretrained(MODEL_NAME, max_seq_length=TRAINING["max_length"],
                                                         load_in_4bit=False, load_in_16bit=True)
    model = FastLanguageModel.get_peft_model(model, use_gradient_checkpointing=False, random_state=TRAINING["seed"],
                                             **lora)

    # questions -> prompt/completion pairs, checked so that no answer gets cut
    data = [build_training_example(example, prompt=prompt) for example in examples]
    longest = check_lengths(data, tokenizer, TRAINING["max_length"])

    # checkpoints (weights, optimizer, schedule, step) every CHECKPOINT_EVERY steps, only the newest kept
    if checkpoint_dir is None:
        saving = {"output_dir": str(out_dir), "save_strategy": "no"}
    else:
        saving = {"output_dir": str(checkpoint_dir), "save_strategy": "steps", "save_steps": CHECKPOINT_EVERY,
                  "save_total_limit": 1}
    resumed_from = latest_checkpoint_step(checkpoint_dir) if checkpoint_dir else None
    trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=Dataset.from_list(data),
                         args=SFTConfig(report_to="none", **saving, **TRAINING),
                         callbacks=[Report(len(examples), resumed_from)])
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    # None, not False, for a fresh run: the trainer treats any value other than None as a checkpoint to load
    result = trainer.train(resume_from_checkpoint=True if resumed_from is not None else None)
    seconds = time.time() - start
    # saves only the adapter's A and B weights (plus the tokenizer), not a new copy of the model
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    if checkpoint_dir is not None:
        shutil.rmtree(checkpoint_dir, ignore_errors=True)
    trained_steps = max(result.global_step - (resumed_from or 0), 1)
    # the mean of the full curve, not result.training_loss: after a resume the trainer divides only this
    # session's losses by every step, which understates the loss
    loss_curve = [[log["step"], log["loss"]] for log in trainer.state.log_history if "loss" in log]
    train_loss = sum(loss for _, loss in loss_curve) / len(loss_curve) if loss_curve else result.training_loss
    return {"model": MODEL_NAME, "prompt": prompt, "examples": len(examples), "steps": result.global_step,
            "resumed_from_step": resumed_from,
            "train_loss": round(train_loss, 4), "minutes": round(seconds / 60, 1),
            "seconds_per_step": round(seconds / trained_steps, 3),
            "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "longest_example_tokens": longest, "lora_targets": targets, "lora": lora, "training": TRAINING,
            "loss_curve": loss_curve}
