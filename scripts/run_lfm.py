"""LFM2.5 on a fixed WikiSQL subset, prompted (zero- or 3-shot) or fine-tuned (a LoRA adapter), scored with the
official WikiSQL evaluator.

    uv run python scripts/run_lfm.py --prompt v2 --shots 0
    uv run python scripts/run_lfm.py --prompt v2 --shots 3 --subset devfull
    uv run python scripts/run_lfm.py --prompt v2 --shots 0 --subset devfull --adapter lfm_v2_lora_train5k
    uv run python scripts/run_lfm.py ... --decoding beam5                     # 5 replies per question, on the GPU
    uv run python scripts/run_lfm.py ... --decoding beam5_skip_empty_equals   # a rule over beam5's replies, no GPU

Writes metrics.json and predictions.jsonl to outputs/runs/<model>/<subset>/ for greedy decoding (with raw.jsonl),
or to <subset>_<decoding>/ otherwise, e.g. outputs/runs/lfm_v2_3shot/devfull_beam5/ (with candidates.jsonl: every
reply). The subset's gold queries are written once to outputs/gold/<subset>.jsonl, shared by every decoding.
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
from text2sql.methods.lfm.decoding import DECODINGS, choose_by_rule, evaluation_name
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


def _answer_with_model(args: argparse.Namespace, decoding: dict, examples: list[dict], out: Path) -> tuple[list[dict], dict]:
    """Generate every question's replies on the GPU and save them: raw.jsonl for greedy, candidates.jsonl for beam search.

    :param args: the parsed command line
    :param decoding: an entry of DECODINGS with num_beams
    :param examples: the subset's questions
    :param out: this evaluation's folder
    :return: (one prediction line per question, from its first reply; the run's settings and cost for metrics.json)
    """
    # subset name -> questions -> chat conversations, with 3 solved shots or none
    shots = pick_shots(connect_questions_to_table("train")) if args.shots else []
    conversations = [build_messages(example, shots, prompt=args.prompt) for example in examples]

    # conversations -> replies (timed, reported every tenth) -> one prediction line per reply
    model, tokenizer = load_model(adapter=_find_adapter(args.adapter) if args.adapter else None)
    progress, start = Progress(len(conversations)), time.time()

    def report(done: int, total: int) -> None:
        if progress.due(done):
            log(f"answered {done:,}/{total:,}  {format_duration(time.time() - start)}")

    # peak GPU memory while answering = the loaded model plus generation's working memory (NVIDIA only)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    candidates = generate(model, tokenizer, conversations, batch_size=args.batch_size, max_new_tokens=MAX_NEW_TOKENS,
                          num_beams=decoding["num_beams"], on_batch=report)
    seconds = time.time() - start
    peak_gb = round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None
    candidate_lines = [[to_prediction(reply, example["table"]["header"]) for reply in replies]
                       for replies, example in zip(candidates, examples)]

    if decoding["num_beams"] == 1:
        _write_jsonl(out / "raw.jsonl", [{"question": example["question"], "reply": replies[0], **lines[0]}
                                         for example, replies, lines in zip(examples, candidates, candidate_lines)])
    else:
        _write_jsonl(out / "candidates.jsonl", [{"question": example["question"], "replies": replies, "predictions": lines}
                                                for example, replies, lines in zip(examples, candidates, candidate_lines)])
    cost = {
        "num_beams": decoding["num_beams"], "max_new_tokens": MAX_NEW_TOKENS, "batch_size": args.batch_size,
        "device": str(model.device),
        "seconds_total": round(seconds, 1), "seconds_per_question": round(seconds / len(examples), 3),
        "peak_memory_gb": peak_gb,
    }
    return [lines[0] for lines in candidate_lines], cost


def _answer_by_rule(name: str, args: argparse.Namespace, decoding: dict, examples: list[dict],
                    smoke: bool) -> tuple[list[dict], dict]:
    """Pick every question's answer from its beam run's saved candidates with an execution rule; no model is loaded.

    :param name: the model's name, e.g. "lfm_v2_lora_trainfull"
    :param args: the parsed command line
    :param decoding: an entry of DECODINGS with "from" (the beam decoding) and "rule"
    :param examples: the subset's questions
    :param smoke: True for a --limit run
    :return: (one prediction line per question; the rule and how many answers it changed, for metrics.json)
    """
    source = eval_dir(name, evaluation_name(args.subset, decoding["from"], args.limit), smoke) / "candidates.jsonl"
    if not source.exists():
        raise SystemExit(f"no {source.relative_to(REPO)}: run --decoding {decoding['from']} first")
    candidates = [json.loads(line)["predictions"] for line in source.open()]
    if len(candidates) != len(examples):
        raise SystemExit(f"{source.relative_to(REPO)} has {len(candidates):,} questions, not {len(examples):,}")

    start = time.time()
    lines, switched = choose_by_rule(candidates, [example["table_id"] for example in examples],
                                     SUBSETS[args.subset][0], decoding["rule"])
    seconds = time.time() - start
    details = {
        "from": decoding["from"], "rule": decoding["rule"], "switched": switched,
        "seconds_total": round(seconds, 1), "seconds_per_question": round(seconds / len(examples), 3),
    }
    return lines, details


def main() -> None:
    """Run one configuration end to end and save its predictions and metrics."""
    parser = argparse.ArgumentParser(description="LFM2.5, prompted or fine-tuned, on a fixed WikiSQL subset")
    parser.add_argument("--prompt", choices=sorted(SYSTEM_PROMPTS), required=True)
    parser.add_argument("--shots", type=int, choices=[0, 3], required=True)
    parser.add_argument("--subset", choices=sorted(SUBSETS), default="dev500")
    parser.add_argument("--adapter", help="a trained model's name, e.g. lfm_v2_lora_train5k, from scripts/train_lfm.py")
    parser.add_argument("--limit", type=int, help="only the first N questions: a smoke run in outputs/smoke/")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--decoding", choices=list(DECODINGS), default="greedy",
                        help="greedy, beam5 or beam10 (keeps every reply), or <beam>_<rule>: a rule over that beam run's replies")
    parser.add_argument("--force", action="store_true", help="rerun even if this evaluation's metrics.json exists")
    args = parser.parse_args()

    # e.g. lfm_v2_3shot / devfull_beam5, or lfm_v2_lora_train5k / devfull; a smoke run: <subset>_limit<N>... in outputs/smoke/
    if args.adapter:
        name = args.adapter + (f"_{args.shots}shot" if args.shots else "")
    else:
        name = f"lfm_{args.prompt}_{args.shots}shot"
    decoding, smoke = DECODINGS[args.decoding], bool(args.limit)
    evaluation = evaluation_name(args.subset, args.decoding, args.limit)
    out = eval_dir(name, evaluation, smoke)
    if (out / "metrics.json").exists() and not smoke and not args.force:
        log(f"skip: {name} on {evaluation} is already evaluated ({out / 'metrics.json'})")
        return

    examples = load_subset(args.subset)[: args.limit]
    log(f"evaluate {name} on {evaluation}: {len(examples):,} questions")
    if "rule" in decoding:
        lines, details = _answer_by_rule(name, args, decoding, examples, smoke)
    else:
        lines, details = _answer_with_model(args, decoding, examples, out)

    # evaluate.py pairs gold and prediction lines in order; every model and decoding of a subset shares one gold file
    gold = gold_path(evaluation_name(args.subset, "greedy", args.limit), smoke)
    predictions = out / "predictions.jsonl"
    _write_jsonl(gold, [{key: example[key] for key in ("table_id", "question", "sql")} for example in examples])
    _write_jsonl(predictions, lines)

    # official fractions -> metrics.json beside the predictions
    split = SUBSETS[args.subset][0]
    scores = _official_scores(gold, Path(PATH_TO_DATA) / f"{split}.db", predictions)
    n, unparseable = len(examples), sum("error" in line for line in lines)
    correct = round(scores["ex_accuracy"] * n)
    metrics = {
        "model": MODEL_NAME, "adapter": args.adapter,
        "prompt": args.prompt, "shots": args.shots, "subset": args.subset, "n": n, "decoding": args.decoding,
        "ex_accuracy": scores["ex_accuracy"], "lf_accuracy": scores["lf_accuracy"],
        "correct": correct, "valid_but_wrong": n - correct - unparseable, "unparseable": unparseable,
        **details,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    rows = {
        "execution": f"{scores['ex_accuracy']:.1%}",
        "exact match": f"{scores['lf_accuracy']:.1%}",
        "unparseable": f"{unparseable:,}",
        "s/question": details["seconds_per_question"],
    }
    if details.get("peak_memory_gb") is not None:
        rows["peak memory"] = f"{details['peak_memory_gb']} GB"
    if "switched" in details:
        rows["switched"] = f"{details['switched']:,} of {n:,} answers"
    log_summary("done:", {**rows, "saved to": f"{out.relative_to(REPO)}/"})


if __name__ == "__main__":
    main()
