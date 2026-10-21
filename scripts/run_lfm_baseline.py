"""Zero-shot or 3-shot LFM2.5 on a fixed subset, scored with the official WikiSQL evaluator.

    uv run python scripts/run_lfm_baseline.py --prompt v1 --shots 0
    uv run python scripts/run_lfm_baseline.py --prompt v2 --shots 3
    uv run python scripts/run_lfm_baseline.py --prompt v2 --shots 0 --limit 10   # smoke run, written only to outputs/predictions/
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from text2sql.load_data import connect_questions_to_table
from text2sql.methods.lfm.predict import MODEL_NAME, generate, load_model, to_prediction
from text2sql.methods.lfm.prompt import SYSTEM_PROMPTS, build_messages, pick_shots
from text2sql.subsets import load_subset

REPO = Path(__file__).resolve().parents[1]
EVALUATOR = REPO / "official_evaluator" / "wikisql"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _official_scores(gold: Path, db: Path, predictions: Path) -> dict:
    """Run WikiSQL's own evaluate.py (it must run from its folder) and read the JSON it prints."""
    result = subprocess.run([sys.executable, "evaluate.py", str(gold), str(db), str(predictions)],
                            cwd=EVALUATOR, capture_output=True, text=True, check=True)
    return json.loads(result.stdout[result.stdout.index("{"):])


def main() -> None:
    parser = argparse.ArgumentParser(description="LFM2.5 baseline on a fixed WikiSQL subset")
    parser.add_argument("--prompt", choices=sorted(SYSTEM_PROMPTS), required=True)
    parser.add_argument("--shots", type=int, choices=[0, 3], required=True)
    parser.add_argument("--subset", type=Path, default=REPO / "data" / "subsets" / "dev500.json")
    parser.add_argument("--limit", type=int, help="only the first N questions: a smoke run, never saved as metrics")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    examples = load_subset(args.subset)[: args.limit]
    split = json.loads(args.subset.read_text())["split"]
    shots = pick_shots(connect_questions_to_table("train")) if args.shots else []
    conversations = [build_messages(example, shots, prompt=args.prompt) for example in examples]

    model, tokenizer = load_model()
    start = time.time()
    replies = generate(model, tokenizer, conversations, batch_size=args.batch_size)
    seconds = time.time() - start
    lines = [to_prediction(reply, example["table"]["header"]) for reply, example in zip(replies, examples)]

    name = f"lfm_{args.prompt}_{args.shots}shot_{args.subset.stem}" + (f"_limit{args.limit}" if args.limit else "")
    out = REPO / "outputs" / "predictions"
    gold, predictions = out / f"{name}_gold.jsonl", out / f"{name}.jsonl"
    _write_jsonl(gold, [{key: example[key] for key in ("table_id", "question", "sql")} for example in examples])
    _write_jsonl(predictions, lines)
    _write_jsonl(out / f"{name}_raw.jsonl", [{"question": example["question"], "reply": reply, **line}
                                             for example, reply, line in zip(examples, replies, lines)])

    scores = _official_scores(gold, REPO / "data" / "wikisql" / "raw" / f"{split}.db", predictions)
    n, unparseable = len(examples), sum("error" in line for line in lines)
    correct = round(scores["ex_accuracy"] * n)
    metrics = {
        "model": MODEL_NAME, "prompt": args.prompt, "shots": args.shots, "subset": args.subset.stem, "n": n,
        "decoding": "greedy", "max_new_tokens": 256, "batch_size": args.batch_size, "device": str(model.device),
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
