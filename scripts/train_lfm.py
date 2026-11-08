"""LoRA-fine-tune LFM2.5 on a fixed WikiSQL training subset; saves the adapter and the run's measurements. Needs a GPU.

    uv run python scripts/train_lfm.py --prompt v2 --subset train5k
    uv run python scripts/train_lfm.py --prompt v2 --subset train5k --limit 160   # smoke run: 20 steps
"""
import argparse
import json
from pathlib import Path

from text2sql.methods.lfm.prompt import SYSTEM_PROMPTS
from text2sql.methods.lfm.train import train
from text2sql.subsets import SUBSETS, load_subset

REPO = Path(__file__).resolve().parents[1]
TRAIN_SUBSETS = sorted(name for name, (split, _) in SUBSETS.items() if split == "train")


def main() -> None:
    """Train one adapter and save it with the run's measurements."""
    parser = argparse.ArgumentParser(description="LoRA fine-tune LFM2.5 on a WikiSQL training subset")
    parser.add_argument("--prompt", choices=sorted(SYSTEM_PROMPTS), required=True)
    parser.add_argument("--subset", choices=TRAIN_SUBSETS, required=True)
    parser.add_argument("--limit", type=int, help="only the first N examples: a smoke run, never saved as metrics")
    args = parser.parse_args()

    # e.g. lfm_v2_lora_train5k; a smoke run adds _limit160 and keeps its metrics out of outputs/metrics/
    name = f"lfm_{args.prompt}_lora_{args.subset}" + (f"_limit{args.limit}" if args.limit else "")
    metrics = {"subset": args.subset,
               **train(load_subset(args.subset)[: args.limit], REPO / "adapters" / name, prompt=args.prompt)}
    metrics_dir = REPO / "outputs" / ("predictions" if args.limit else "metrics")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / f"train_{name}.json").write_text(json.dumps(metrics, indent=2) + "\n")
    # the loss curve goes to the file only; the screen gets the summary
    print(json.dumps({key: value for key, value in metrics.items() if key != "loss_curve"}, indent=2))


if __name__ == "__main__":
    main()
