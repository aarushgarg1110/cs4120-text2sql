"""run a trained seq2seq model (lstm or transformer) from its saved checkpoint on a subset, and score it with the official
evaluator 
decoding names and folders are LFM2.5's (methods/lfm/decoding.py):

    uv run python scripts/run_seq2seq.py --run transformer_trainfull_layers3 --decoding beam5                     beam search, 5 beams
    uv run python scripts/run_seq2seq.py --run transformer_trainfull_layers3 --decoding beam5_skip_crashes        a rule over beam5's candidates
    uv run python scripts/run_seq2seq.py --run transformer_trainfull_layers3 --subset testfull --decoding greedy  the test run
    uv run python scripts/run_seq2seq.py --run transformer_train20k --decoding beam5 --limit 200          quick check (outputs/smoke/)

greedy and beam5/beam10 load outputs/runs/<run>/train/checkpoints/best.pt (checkpoints aren't committed: in Colab
they're on Drive). A rule (<beam>_skip_crashes, _skip_empty, _skip_empty_equals; see text2sql/execution.py) loads
no model: it reads that beam run's candidates.jsonl and keeps each question's best candidate the rule doesn't skip.

Writes outputs/runs/<run>/<subset>/ for greedy (what training writes for devfull), <subset>_beam5/ with
candidates.jsonl, or <subset>_beam5_skip_crashes/: predictions.jsonl and metrics.json in each.
"""
import argparse
import inspect
import json
import os
import sys
import time
from pathlib import Path


if not any(os.environ.get(key) for key in ("LANGUAGE", "LC_ALL", "LC_NUMERIC", "LANG")):
    os.environ["LC_NUMERIC"] = "en_US"

import torch 

from text2sql.methods.seq2seq.LSTM_model import LSTM  # noqa: E402
from text2sql.methods.seq2seq.LSTM_train import predict_and_score, save_and_score
from text2sql.methods.seq2seq.decoding import DECODINGS, choose_by_rule, evaluation_name
from text2sql.methods.seq2seq.transformer import TransformerSeq2Seq
from text2sql.outputs import eval_dir, train_dir
from text2sql.subsets import SUBSETS, load_subset


def load_model(checkpoint_path):
    """rebuild a trained model from its checkpoint: {model_state, config, vocab}, written by train_and_evaluate"""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint.get("config") or {"model": "lstm"}
    vocab = checkpoint["vocab"]

    if config["model"] == "lstm":
        # the starting matrix only sets the embedding's shape: the trained weights come from the checkpoint
        model = LSTM(torch.zeros(len(vocab), 300))
    else:
        # the config holds the constructor's arguments plus how the run was trained
        arguments = inspect.signature(TransformerSeq2Seq).parameters
        model = TransformerSeq2Seq(**{key: value for key, value in config.items() if key in arguments})

    model.load_state_dict(checkpoint["model_state"])
    return model, vocab


def decode_by_rule(args, decoding, eval_questions):
    """an execution rule over a beam run's saved candidates: no model is loaded"""
    smoke = args.limit is not None
    source = eval_dir(args.run, evaluation_name(args.subset, decoding["from"], args.limit), smoke) / "candidates.jsonl"
    if not source.exists():
        sys.exit(f"no {source}: run --decoding {decoding['from']} first")
    candidates = [json.loads(line)["predictions"] for line in source.open(encoding="utf8")]
    if len(candidates) != len(eval_questions):
        sys.exit(f"{source} has {len(candidates)} questions, not {len(eval_questions)}")

    start_time = time.time()
    predictions, switched = choose_by_rule(candidates, [q["table_id"] for q in eval_questions],
                                           SUBSETS[args.subset][0], decoding["rule"])
    seconds = time.time() - start_time
    details = {"from": decoding["from"], "rule": decoding["rule"], "switched": switched,
               "seconds_total": round(seconds, 1), "seconds_per_question": round(seconds / len(eval_questions), 4)}
    save_and_score(args.run, eval_questions, args.subset, args.limit, args.decoding, predictions, details)


def main():
    parser = argparse.ArgumentParser(description="Decode a trained seq2seq run from its checkpoint and score it")
    parser.add_argument("--run", required=True, help="a trained run in outputs/runs/, e.g. transformer_trainfull")
    parser.add_argument("--subset", choices=sorted(SUBSETS), default="devfull")
    parser.add_argument("--decoding", choices=list(DECODINGS), default="beam5",
                        help="greedy, beam5 or beam10 (saves every candidate), or <beam>_<rule>: a rule over that beam run's candidates")
    parser.add_argument("--limit", type=int, help="only the first N questions: a quick check in outputs/smoke/")
    parser.add_argument("--checkpoint", help="default: outputs/runs/<run>/train/checkpoints/best.pt")
    parser.add_argument("--force", action="store_true", help="rerun even if this evaluation's metrics.json exists")
    args = parser.parse_args()

    smoke = args.limit is not None
    evaluation = evaluation_name(args.subset, args.decoding, args.limit)
    if (eval_dir(args.run, evaluation, smoke) / "metrics.json").exists() and not args.force:
        print(f"skip: {args.run}/{evaluation} already has results (use --force to rerun it)")
        return

    decoding = DECODINGS[args.decoding]
    eval_questions = load_subset(args.subset)[:args.limit]
    print(f"{args.run}: {args.decoding} on {evaluation}, {len(eval_questions)} questions", flush=True)
    if "rule" in decoding:
        decode_by_rule(args, decoding, eval_questions)
        return

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else train_dir(args.run) / "checkpoints" / "best.pt"
    if not checkpoint_path.exists():
        sys.exit(f"no checkpoint at {checkpoint_path}: train {args.run} first (checkpoints are only on Drive)")
    model, vocab = load_model(checkpoint_path)
    predict_and_score(model, args.run, vocab, eval_questions, eval_subset=args.subset, limit=args.limit,
                      decoding=args.decoding)


if __name__ == "__main__":
    main()
