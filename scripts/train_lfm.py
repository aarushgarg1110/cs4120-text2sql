"""LoRA-fine-tune LFM2.5 on a fixed WikiSQL training subset; saves the adapter and the run's measurements. Needs a GPU.

    uv run python scripts/train_lfm.py --prompt v2 --subset train5k
    uv run python scripts/train_lfm.py --prompt v2 --subset train5k --limit 160   # smoke run: 20 steps
    uv run python scripts/train_lfm.py --prompt v2 --subset trainfull --targets attention_mlp_conv   # conv layers too

Writes the adapter to outputs/runs/<model>/adapter/ and the measurements to outputs/runs/<model>/train/metrics.json,
where <model> is e.g. lfm_v2_lora_train5k, or lfm_v2_lora_conv_train5k with --targets attention_mlp_conv.
A model whose adapter exists is skipped unless --force is given; a run
cut short resumes from its latest checkpoint in train/checkpoints/. --limit N trains on the first N examples only:
a smoke run, written to outputs/smoke/ and never skipped.
"""
import argparse
import json

from text2sql.methods.lfm import log, log_summary
from text2sql.methods.lfm.prompt import SYSTEM_PROMPTS
from text2sql.methods.lfm.train import LORA_TARGETS, train
from text2sql.outputs import OUTPUTS, adapter_dir, train_dir
from text2sql.subsets import SUBSETS, load_subset

TRAIN_SUBSETS = sorted(name for name, (split, _) in SUBSETS.items() if split == "train")


def main() -> None:
    """Train one adapter and save it with the run's measurements."""
    parser = argparse.ArgumentParser(description="LoRA fine-tune LFM2.5 on a WikiSQL training subset")
    parser.add_argument("--prompt", choices=sorted(SYSTEM_PROMPTS), required=True)
    parser.add_argument("--subset", choices=TRAIN_SUBSETS, required=True)
    parser.add_argument("--limit", type=int, help="only the first N examples: a smoke run in outputs/smoke/")
    parser.add_argument("--targets", choices=list(LORA_TARGETS), default="attention_mlp",
                        help="which layers get adapters; attention_mlp_conv adds the conv layers")
    parser.add_argument("--force", action="store_true", help="retrain even if this model's adapter exists")
    args = parser.parse_args()

    # e.g. lfm_v2_lora_train5k, or lfm_v2_lora_conv_train5k with the conv layers; a smoke run adds _limit160
    # and lives in outputs/smoke/
    conv = "_conv" if args.targets == "attention_mlp_conv" else ""
    name = f"lfm_{args.prompt}_lora{conv}_{args.subset}" + (f"_limit{args.limit}" if args.limit else "")
    smoke = bool(args.limit)
    adapter, record = adapter_dir(name, smoke), train_dir(name, smoke)
    if (adapter / "adapter_model.safetensors").exists() and not smoke and not args.force:
        log(f"skip: {name} is already trained ({adapter})")
        return

    examples = load_subset(args.subset)[: args.limit]
    metrics = {"subset": args.subset,
               **train(examples, adapter, prompt=args.prompt, targets=args.targets,
                       checkpoint_dir=record / "checkpoints")}
    record.mkdir(parents=True, exist_ok=True)
    (record / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    # the full record, loss curve included, is in train/metrics.json; the screen gets the summary
    rows = {
        "steps": f"{metrics['steps']:,}",
        "minutes": metrics["minutes"],
        "train loss": metrics["train_loss"],
        "peak memory": f"{metrics['peak_memory_gb']} GB",
        "trainable": f"{metrics['trainable_params']:,}",
        "saved to": f"{adapter.relative_to(OUTPUTS.parent)}/",
    }
    if metrics["resumed_from_step"] is not None:
        rows["resumed from"] = f"step {metrics['resumed_from_step']:,}"
    log_summary("done:", rows)


if __name__ == "__main__":
    main()
