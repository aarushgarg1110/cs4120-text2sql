"""LFM2.5 on a fixed WikiSQL subset, prompted (zero- or 3-shot) or fine-tuned (a LoRA adapter), scored with the
official WikiSQL evaluator.

    uv run python scripts/run_lfm.py --prompt v2 --shots 0
    uv run python scripts/run_lfm.py --prompt v2 --shots 3 --subset devfull
    uv run python scripts/run_lfm.py --prompt v2 --shots 0 --subset devfull --adapter lfm_v2_lora_train5k

Writes metrics.json, predictions.jsonl and raw.jsonl to outputs/runs/<model>/<subset>/, e.g.
outputs/runs/lfm_v2_3shot/devfull/, and the subset's gold queries once to outputs/gold/<subset>.jsonl.
A run whose metrics.json exists is skipped unless --force is given.
--limit N keeps only the first N questions: a smoke run, written to outputs/smoke/ and never skipped.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

from text2sql.load_data import PATH_TO_DATA, connect_questions_to_table
from text2sql.methods.lfm import MODEL_NAME, Progress, format_duration, log, log_summary
from text2sql.methods.lfm.predict import generate, load_model, to_prediction
from text2sql.methods.lfm.prompt import SYSTEM_PROMPTS, build_messages, pick_shots
from text2sql.outputs import adapter_dir, eval_dir, gold_path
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


def _find_adapter(model: str) -> Path:
    """The adapter folder of a trained model, looked up by name in outputs/runs/, then outputs/smoke/.

    :param model: e.g. "lfm_v2_lora_train5k", or "lfm_v2_lora_train5k_limit160" for a smoke run's adapter
    :return: that model's adapter/ folder
    """
    for smoke in (False, True):
        if adapter_dir(model, smoke).is_dir():
            return adapter_dir(model, smoke)
    raise SystemExit(f"no adapter named {model!r} in outputs/runs/ or outputs/smoke/")


def main() -> None:
    """Run one configuration end to end and save its predictions and metrics."""
    parser = argparse.ArgumentParser(description="LFM2.5, prompted or fine-tuned, on a fixed WikiSQL subset")
    parser.add_argument("--prompt", choices=sorted(SYSTEM_PROMPTS), required=True)
    parser.add_argument("--shots", type=int, choices=[0, 3], required=True)
    parser.add_argument("--subset", choices=sorted(SUBSETS), default="dev500")
    parser.add_argument("--adapter", help="a trained model's name, e.g. lfm_v2_lora_train5k, from scripts/train_lfm.py")
    parser.add_argument("--limit", type=int, help="only the first N questions: a smoke run in outputs/smoke/")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--force", action="store_true", help="rerun even if this evaluation's metrics.json exists")
    args = parser.parse_args()

    # e.g. lfm_v2_3shot / devfull, or lfm_v2_lora_train5k / devfull; a smoke run: <subset>_limit<N> in outputs/smoke/
    if args.adapter:
        name = args.adapter + (f"_{args.shots}shot" if args.shots else "")
    else:
        name = f"lfm_{args.prompt}_{args.shots}shot"
    smoke = bool(args.limit)
    evaluation = args.subset + (f"_limit{args.limit}" if smoke else "")
    out = eval_dir(name, evaluation, smoke)
    if (out / "metrics.json").exists() and not smoke and not args.force:
        log(f"skip: {name} on {evaluation} is already evaluated ({out / 'metrics.json'})")
        return

    # subset name -> questions -> chat conversations, with 3 solved shots or none
    examples = load_subset(args.subset)[: args.limit]
    shots = pick_shots(connect_questions_to_table("train")) if args.shots else []
    conversations = [build_messages(example, shots, prompt=args.prompt) for example in examples]
    log(f"evaluate {name} on {evaluation}: {len(examples):,} questions")

    # conversations -> replies (timed, reported every tenth) -> one prediction line per question
    model, tokenizer = load_model(adapter=_find_adapter(args.adapter) if args.adapter else None)
    progress, start = Progress(len(conversations)), time.time()

    def report(done: int, total: int) -> None:
        if progress.due(done):
            log(f"answered {done:,}/{total:,}  {format_duration(time.time() - start)}")

    # peak GPU memory while answering = the loaded model plus generation's working memory (NVIDIA only)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    replies = [candidates[0] for candidates in generate(model, tokenizer, conversations, batch_size=args.batch_size,
                                                        max_new_tokens=MAX_NEW_TOKENS, on_batch=report)]
    seconds = time.time() - start
    peak_gb = round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None
    lines = [to_prediction(reply, example["table"]["header"]) for reply, example in zip(replies, examples)]

    # evaluate.py pairs gold and prediction lines in order; every model's run on this subset shares one gold file
    gold, predictions = gold_path(evaluation, smoke), out / "predictions.jsonl"
    _write_jsonl(gold, [{key: example[key] for key in ("table_id", "question", "sql")} for example in examples])
    _write_jsonl(predictions, lines)
    _write_jsonl(out / "raw.jsonl", [{"question": example["question"], "reply": reply, **line}
                                     for example, reply, line in zip(examples, replies, lines)])

    # official fractions -> metrics.json beside the predictions
    split = SUBSETS[args.subset][0]
    scores = _official_scores(gold, Path(PATH_TO_DATA) / f"{split}.db", predictions)
    n, unparseable = len(examples), sum("error" in line for line in lines)
    correct = round(scores["ex_accuracy"] * n)
    metrics = {
        "model": MODEL_NAME, "adapter": args.adapter,
        "prompt": args.prompt, "shots": args.shots, "subset": args.subset, "n": n,
        "decoding": "greedy", "max_new_tokens": MAX_NEW_TOKENS, "batch_size": args.batch_size,
        "device": str(model.device),
        "ex_accuracy": scores["ex_accuracy"], "lf_accuracy": scores["lf_accuracy"],
        "correct": correct, "valid_but_wrong": n - correct - unparseable, "unparseable": unparseable,
        "seconds_total": round(seconds, 1), "seconds_per_question": round(seconds / n, 3),
        "peak_memory_gb": peak_gb,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    rows = {
        "execution": f"{scores['ex_accuracy']:.1%}",
        "exact match": f"{scores['lf_accuracy']:.1%}",
        "unparseable": f"{unparseable:,}",
        "s/question": metrics["seconds_per_question"],
    }
    if peak_gb is not None:
        rows["peak memory"] = f"{peak_gb} GB"
    log_summary("done:", {**rows, "saved to": f"{out.relative_to(REPO)}/"})


if __name__ == "__main__":
    main()
