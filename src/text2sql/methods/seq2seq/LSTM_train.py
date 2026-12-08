"""
Train LSTM:
    uv run python src/text2sql/methods/seq2seq/LSTM_train.py
    uv run python src/text2sql/methods/seq2seq/LSTM_train.py --train-subset train5k
    uv run python src/text2sql/methods/seq2seq/LSTM_train.py --limit 200      (quick smoke run, outputs/smoke/)
Train transformer: scripts/train_transformer.py, which calls train_and_evaluate below.

Writes (text2sql/outputs.py):
    outputs/runs/<name>/train/metrics.json              config, dev loss per epoch, time, parameters, memory
    outputs/runs/<name>/train/checkpoints/best.pt       best weights + config + vocab (not committed)
    outputs/runs/<name>/<eval subset>/predictions.jsonl
    outputs/runs/<name>/<eval subset>/metrics.json      official execution / exact-match accuracy, speed
Beam search and execution-guided decoding of a trained run: scripts/run_seq2seq.py, which calls predict_and_score below.

"""
import argparse
import copy
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

from text2sql.load_data import PATH_TO_DATA, connect_questions_to_table
from text2sql.methods.seq2seq.LSTM_data_prep import build_vocab, make_examples, make_glove_matrix, make_prediction_batch, make_training_batch, numbers_to_sql, prediction
from text2sql.methods.seq2seq.LSTM_model import LSTM
from text2sql.methods.seq2seq.decoding import DECODINGS, LENGTH_PENALTY, beam_search, evaluation_name
from text2sql.outputs import eval_dir, gold_path, train_dir
from text2sql.subsets import SUBSETS, load_subset

BATCH_SIZE = 64
MAX_EPOCH = 20
PATIENCE = 3
LEARNING_RATE = 0.001
SEED = 48

repo_folder = Path(__file__).resolve().parents[4]
evaluator_folder = str(repo_folder / "official_evaluator" / "wikisql")

if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

loss_function = nn.NLLLoss(ignore_index=0)


def get_loss(probabilities, targets):
    log_probabilities = torch.log(probabilities + 1e-10)
    number_of_choices = probabilities.shape[2]
    return loss_function(log_probabilities.reshape(-1, number_of_choices), targets.reshape(-1))


#everything a training run needs: the vocab (always from the full training set, so every run shares it),
#the training examples, and the questions to early-stop on and to predict
def load_data(train_subset="trainfull", eval_subset="devfull", limit=None):
    vocab = build_vocab(connect_questions_to_table("train"))
    train_questions = load_subset(train_subset)[:limit]
    eval_questions = load_subset(eval_subset)[:limit]
    return vocab, make_examples(train_questions, vocab), eval_questions


#average loss over examples, with no training
def average_loss(model, examples):
    model.eval()
    total_loss = 0
    number_of_batches = 0

    with torch.no_grad():
        for start in range(0, len(examples), BATCH_SIZE):
            batch = make_training_batch(examples[start : start + BATCH_SIZE], device)
            total_loss = total_loss + get_loss(model(batch), batch["targets"]).item()
            number_of_batches = number_of_batches + 1

    return total_loss / number_of_batches


#one prediction line per question, in order, with greedy decoding
def predict(model, question_objects, vocab):
    model.eval()
    predictions = []

    with torch.no_grad():
        for start in range(0, len(question_objects), BATCH_SIZE):
            questions = question_objects[start : start + BATCH_SIZE]
            outputs = model.greedy_decode(make_prediction_batch(questions, vocab, device))
            for index in range(len(outputs)):
                predictions.append(prediction(outputs[index], questions[index]))

    return predictions


#beam search: one prediction line per question (its best candidate), and every question's candidates
#best first, as rows for candidates.jsonl: the sql of each, its prediction line and its score
def predict_beam(model, question_objects, vocab, beam_size):
    model.eval()
    predictions = []
    candidate_rows = []

    with torch.no_grad():
        for start in range(0, len(question_objects), BATCH_SIZE):
            questions = question_objects[start : start + BATCH_SIZE]
            candidate_lists = beam_search(model, make_prediction_batch(questions, vocab, device), beam_size)
            for index in range(len(candidate_lists)):
                question = questions[index]
                candidates = candidate_lists[index]
                lines = [prediction(numbers, question) for numbers, score in candidates]
                predictions.append(lines[0])
                candidate_rows.append({"question": question["question"],
                                       "replies": [numbers_to_sql(numbers, question) for numbers, score in candidates],
                                       "predictions": lines,
                                       "scores": [round(score, 4) for numbers, score in candidates]})

    return predictions, candidate_rows


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "w", encoding="utf8")
    for row in rows:
        f.write(json.dumps(row) + "\n")
    f.close()


#run the official evaluator, which prints {"ex_accuracy": ..., "lf_accuracy": ...}
def official_scores(gold_file, split, predictions_file):
    #the evaluator reads numbers with Babel, which needs a locale; Linux/Colab set one, Windows doesn't
    env = dict(os.environ)
    if not any(env.get(key) for key in ("LANGUAGE", "LC_ALL", "LC_NUMERIC", "LANG")):
        env["LC_NUMERIC"] = "en_US"

    result = subprocess.run([sys.executable, "evaluate.py", str(gold_file), PATH_TO_DATA + split + ".db", str(predictions_file)],
                            cwd=evaluator_folder, capture_output=True, text=True, env=env)
    if result.returncode != 0:
        raise RuntimeError("official evaluator failed:\n" + result.stderr[-2000:])
    return json.loads(result.stdout)


def peak_memory_gb():
    if device == "cuda":
        return round(torch.cuda.max_memory_allocated() / 2**30, 2)
    return None


#train model, keep the epoch with the lowest dev loss, then predict and score the eval subset
#scheduler: optional learning-rate schedule stepped after every batch (the Transformer's warmup)
#clip_norm: optional gradient clipping
#config: how the model was built, saved with the checkpoint and the metrics so the run can be rebuilt
def train_and_evaluate(model, optimizer, name, vocab, train_examples, eval_questions,
                       train_subset="trainfull", eval_subset="devfull", limit=None,
                       scheduler=None, clip_norm=None, max_epoch=MAX_EPOCH, patience=PATIENCE, config=None):
    smoke = limit is not None
    eval_examples = make_examples(eval_questions, vocab)  #for the dev loss (questions it can't copy are left out)

    model = model.to(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    best_dev_loss = None
    best_model_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    epoch = 0
    loss_curve = []
    start_time = time.time()

    #training loop going through one epoch at a time
    while epochs_without_improvement < patience and epoch < max_epoch:
        epoch = epoch + 1

        model.train()
        random.shuffle(train_examples)
        total_train_loss = 0
        number_of_batches = 0

        #train the model one batch at a time
        for start in range(0, len(train_examples), BATCH_SIZE):
            batch = make_training_batch(train_examples[start : start + BATCH_SIZE], device)
            loss = get_loss(model(batch), batch["targets"])
            optimizer.zero_grad()
            loss.backward()
            if clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            total_train_loss = total_train_loss + loss.item()
            number_of_batches = number_of_batches + 1

        #evaluating the model on the dev set
        train_loss = total_train_loss / number_of_batches
        dev_loss = average_loss(model, eval_examples)
        minutes = (time.time() - start_time) / 60
        loss_curve.append({"epoch": epoch, "train_loss": round(train_loss, 4), "dev_loss": round(dev_loss, 4)})
        print("Epoch " + str(epoch) + ", train loss : " + str(round(train_loss, 4)) + ", dev loss : " + str(round(dev_loss, 4))
              + ", " + str(round(minutes, 1)) + " min", flush=True)

        #saving best model
        if best_dev_loss is None or dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            best_model_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement = epochs_without_improvement + 1

    training_minutes = (time.time() - start_time) / 60
    training_peak_memory = peak_memory_gb()

    #save best model with what is needed to rebuild it
    train_folder = train_dir(name, smoke)
    checkpoint_path = train_folder / "checkpoints" / "best.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": best_model_state, "config": config, "vocab": vocab}, checkpoint_path)

    parameters = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    train_metrics = {
        "name": name, "config": config, "train_subset": train_subset, "examples": len(train_examples),
        "early_stopping": eval_subset + " loss", "epochs": epoch, "best_epoch": best_epoch,
        "best_dev_loss": round(best_dev_loss, 4), "minutes": round(training_minutes, 1),
        "minutes_per_epoch": round(training_minutes / epoch, 2), "parameters": parameters,
        "trainable_parameters": trainable, "device": device, "peak_memory_gb": training_peak_memory,
        "batch_size": BATCH_SIZE, "clip_norm": clip_norm, "seed": SEED, "loss_curve": loss_curve,
    }
    (train_folder / "metrics.json").write_text(json.dumps(train_metrics, indent=2) + "\n")

    #predict and score the eval subset with the best model
    model.load_state_dict(best_model_state)
    return predict_and_score(model, name, vocab, eval_questions, eval_subset=eval_subset, limit=limit)


#predict eval_questions with a trained model and score them with the official evaluator
#decoding: "greedy", "beam5" or "beam10" (see decoding.py); greedy writes outputs/runs/<name>/<eval subset>/,
#beam5 writes <eval subset>_beam5/ with candidates.jsonl, which the execution rules in scripts/run_seq2seq.py read
def predict_and_score(model, name, vocab, eval_questions, eval_subset="devfull", limit=None, decoding="greedy"):
    beam_size = DECODINGS[decoding]["num_beams"]

    model = model.to(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start_time = time.time()
    if beam_size == 1:
        predictions = predict(model, eval_questions, vocab)
        candidate_rows = None
    else:
        predictions, candidate_rows = predict_beam(model, eval_questions, vocab, beam_size)
    seconds = time.time() - start_time

    details = {"device": device, "seconds_total": round(seconds, 1), "seconds_per_question": round(seconds / len(eval_questions), 4),
               "peak_memory_gb": peak_memory_gb()}
    if beam_size > 1:
        details = {"num_beams": beam_size, "length_penalty": LENGTH_PENALTY, **details}
    return save_and_score(name, eval_questions, eval_subset, limit, decoding, predictions, details, candidate_rows)


#write one decoding's predictions (and a beam run's candidates), score them with the official evaluator,
#and write metrics.json
def save_and_score(name, eval_questions, eval_subset, limit, decoding, predictions, details, candidate_rows=None):
    smoke = limit is not None
    split = SUBSETS[eval_subset][0]
    out = eval_dir(name, evaluation_name(eval_subset, decoding, limit), smoke)

    #evaluate.py pairs gold and prediction lines in order 
    # every model and decoding of this subset shares one gold file
    gold_file = gold_path(evaluation_name(eval_subset, "greedy", limit), smoke)
    predictions_file = out / "predictions.jsonl"
    write_jsonl(gold_file, [{"table_id": q["table_id"], "question": q["question"], "sql": q["sql"]} for q in eval_questions])
    write_jsonl(predictions_file, predictions)
    if candidate_rows is not None:
        write_jsonl(out / "candidates.jsonl", candidate_rows)

    #run the evaluator on the model
    scores = official_scores(gold_file, split, predictions_file)
    n = len(eval_questions)
    unparseable = sum("error" in line for line in predictions)
    correct = round(scores["ex_accuracy"] * n)
    metrics = {
        "name": name, "subset": eval_subset, "n": n, "decoding": decoding,
        "ex_accuracy": scores["ex_accuracy"], "lf_accuracy": scores["lf_accuracy"],
        "correct": correct, "valid_but_wrong": n - correct - unparseable, "unparseable": unparseable,
        **details,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    print("execution accuracy: " + str(round(100 * scores["ex_accuracy"], 1)) + "%, exact match: "
          + str(round(100 * scores["lf_accuracy"], 1)) + "%, unparseable: " + str(unparseable)
          + ", saved to " + str(out.relative_to(repo_folder)))
    return metrics


# command-line options for training scripts
def add_training_arguments(parser):
    parser.add_argument("--train-subset", choices=sorted(SUBSETS), default="trainfull")
    parser.add_argument("--eval-subset", choices=sorted(SUBSETS), default="devfull")
    parser.add_argument("--max-epoch", type=int, default=MAX_EPOCH)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--limit", type=int, help="only the first N train and eval questions: a smoke run in outputs/smoke/")
    parser.add_argument("--name", help="run name for outputs/runs/<name>/ (default: built from the model and subset)")


def set_seed():
    random.seed(SEED)
    torch.manual_seed(SEED)


def main():
    parser = argparse.ArgumentParser(description="Train the LSTM encoder-decoder and score it with the official evaluator")
    add_training_arguments(parser)
    parser.add_argument("--no-glove", action="store_true", help="random embeddings instead of GloVe")
    args = parser.parse_args()
    set_seed()

    vocab, train_examples, eval_questions = load_data(args.train_subset, args.eval_subset, args.limit)
    name = args.name or "lstm_" + args.train_subset + ("_random" if args.no_glove else "")

    #the LSTM always starts from a 300-d matrix: GloVe, or random vectors (row 0 is <pad>, kept at zero)
    if args.no_glove:
        embedding_matrix = torch.randn(len(vocab), 300)
        embedding_matrix[0] = 0
    else:
        embedding_matrix = make_glove_matrix(vocab)

    model = LSTM(embedding_matrix)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    config = {"model": "lstm", "glove": not args.no_glove, "learning_rate": LEARNING_RATE}

    train_and_evaluate(model, optimizer, name, vocab, train_examples, eval_questions,
                       train_subset=args.train_subset, eval_subset=args.eval_subset, limit=args.limit,
                       max_epoch=args.max_epoch, patience=args.patience, config=config)


if __name__ == "__main__":
    main()
