"""LFM2.5 on a fixed WikiSQL subset, prompted (zero- or 3-shot) or fine-tuned (a LoRA adapter), scored with the
official WikiSQL evaluator.

    uv run python scripts/run_lfm.py --prompt v2 --shots 0
    uv run python scripts/run_lfm.py --prompt v2 --shots 3 --subset devfull
    uv run python scripts/run_lfm.py --prompt v2 --shots 0 --adapter adapters/lfm_v2_lora_train5k

Writes outputs/predictions/<name>.jsonl (plus <name>_gold.jsonl and <name>_raw.jsonl) and
outputs/metrics/<name>.json, where <name> is e.g. lfm_v2_3shot_devfull.
--limit N keeps only the first N questions: a smoke run, written only to outputs/predictions/.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from text2sql.load_data import PATH_TO_DATA, connect_questions_to_table
from text2sql.methods.lfm import MODEL_NAME
from text2sql.methods.lfm.predict import generate, load_model, to_prediction
from text2sql.methods.lfm.prompt import SYSTEM_PROMPTS, build_messages, pick_shots
from text2sql.subsets import SUBSETS, load_subset

REPO = Path(__file__).resolve().parents[1]
EVALUATOR = REPO / "official_evaluator" / "wikisql"
MAX_NEW_TOKENS = 256


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write one JSON object per line, creating the folder if needed.

    :param path: the file to write
    :param rows: the objects, in order
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _official_scores(gold: Path, db: Path, predictions: Path) -> dict:
    """Run WikiSQL's own evaluate.py (it must run from its folder) and read the JSON it prints.

    :param gold: the subset's questions with their gold queries, one per line
    :param db: the split's SQLite database, e.g. data/wikisql/raw/dev.db
    :param predictions: one prediction line per gold line, in the same order
    :return: {"ex_accuracy": fraction, "lf_accuracy": fraction}
    """
    result = subprocess.run([sys.executable, "evaluate.py", str(gold), str(db), str(predictions)],
                            cwd=EVALUATOR, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def main() -> None:
    """Run one configuration end to end and save its predictions and metrics."""
    parser = argparse.ArgumentParser(description="LFM2.5, prompted or fine-tuned, on a fixed WikiSQL subset")
    parser.add_argument("--prompt", choices=sorted(SYSTEM_PROMPTS), required=True)
    parser.add_argument("--shots", type=int, choices=[0, 3], required=True)
    parser.add_argument("--subset", choices=sorted(SUBSETS), default="dev500")
    parser.add_argument("--adapter", type=Path, help="a LoRA adapter folder from scripts/train_lfm.py")
    parser.add_argument("--limit", type=int, help="only the first N questions: a smoke run, never saved as metrics")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    # subset name -> questions -> chat conversations, with 3 solved shots or none
    examples = load_subset(args.subset)[: args.limit]
    shots = pick_shots(connect_questions_to_table("train")) if args.shots else []
    conversations = [build_messages(example, shots, prompt=args.prompt) for example in examples]

    # conversations -> replies (timed) -> one prediction line per question
    model, tokenizer = load_model(adapter=args.adapter)
    start = time.time()
    replies = generate(model, tokenizer, conversations, batch_size=args.batch_size, max_new_tokens=MAX_NEW_TOKENS)
    seconds = time.time() - start
    lines = [to_prediction(reply, example["table"]["header"]) for reply, example in zip(replies, examples)]

    # e.g. lfm_v2_3shot_devfull, or lfm_v2_lora_train5k_0shot_devfull for an adapter
    base = args.adapter.name if args.adapter else f"lfm_{args.prompt}"
    name = f"{base}_{args.shots}shot_{args.subset}" + (f"_limit{args.limit}" if args.limit else "")

    # evaluate.py pairs gold and prediction lines in order, so the subset's gold questions get their own file
    out = REPO / "outputs" / "predictions"
    gold, predictions = out / f"{name}_gold.jsonl", out / f"{name}.jsonl"
    _write_jsonl(gold, [{key: example[key] for key in ("table_id", "question", "sql")} for example in examples])
    _write_jsonl(predictions, lines)
    _write_jsonl(out / f"{name}_raw.jsonl", [{"question": example["question"], "reply": reply, **line}
                                             for example, reply, line in zip(examples, replies, lines)])

    # official fractions -> metrics; a smoke run's metrics stay out of the committed outputs/metrics/
    split = SUBSETS[args.subset][0]
    scores = _official_scores(gold, Path(PATH_TO_DATA) / f"{split}.db", predictions)
    n, unparseable = len(examples), sum("error" in line for line in lines)
    correct = round(scores["ex_accuracy"] * n)
    metrics = {
        "model": MODEL_NAME, "adapter": args.adapter.name if args.adapter else None,
        "prompt": args.prompt, "shots": args.shots, "subset": args.subset, "n": n,
        "decoding": "greedy", "max_new_tokens": MAX_NEW_TOKENS, "batch_size": args.batch_size,
        "device": str(model.device),
        "ex_accuracy": scores["ex_accuracy"], "lf_accuracy": scores["lf_accuracy"],
        "correct": correct, "valid_but_wrong": n - correct - unparseable, "unparseable": unparseable,
        "seconds_total": round(seconds, 1), "seconds_per_question": round(seconds / n, 3),
    }
    metrics_dir = out if args.limit else REPO / "outputs" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / f"{name}.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
