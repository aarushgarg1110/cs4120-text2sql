"""Train and score KNN versions on WikiSQL; writes predictions and metrics to outputs/knn_week4_and_up/.

    uv run python scripts/run_knn.py --variants all --train-sets all            # every version on dev500 and dev
    uv run python scripts/run_knn.py --train-sets trainfull --eval-sets test    # the final version on test

--variants and --train-sets take one or more names, or "all" (default: v4_small_fixes on trainfull). --eval-sets
picks what gets scored (default: dev500 and dev); add test only for final runs, one training set per command, so the
lemma cache starts cold and the times are comparable.
"""
import argparse
import json
import time
from pathlib import Path

try:
    import resource
except ImportError:  # Windows has no resource module; peak memory is then not recorded
    resource = None

from text2sql.methods.knn.knn import run_predict, run_train
from text2sql.shared_scorer import shared_scorer
from text2sql.subsets import load_subset

TRAIN_SETS = ["train1k", "train5k", "train20k", "trainfull"]

EVAL_SETS = {
    "dev500": {"subset": "dev500", "split": "dev"},
    "dev":    {"subset": "devfull", "split": "dev"},
    "test":   {"subset": "testfull", "split": "test"},
}

# every KNN version so far, as which parts of the method are on:
# lemmas + where_rules (week 2), ngram_range (1, 2) = bigrams and k = 5 vote (week 3), all_values + longest_first (week 4)
# the week 5 switches (operator_words, ...) are off unless a version turns them on, so older versions stay the same
VARIANTS = {
    "v0":               {"lemmas": False, "where_rules": False, "ngram_range": (1, 1), "k": 1, "all_values": False, "longest_first": False},
    "v0_lemmas":        {"lemmas": True,  "where_rules": False, "ngram_range": (1, 1), "k": 1, "all_values": False, "longest_first": False},
    "v0_lemmas_where":  {"lemmas": True,  "where_rules": True,  "ngram_range": (1, 1), "k": 1, "all_values": False, "longest_first": False},
    "v0_bigrams":       {"lemmas": True,  "where_rules": True,  "ngram_range": (1, 2), "k": 1, "all_values": False, "longest_first": False},
    "v1_unigrams":      {"lemmas": True,  "where_rules": True,  "ngram_range": (1, 1), "k": 5, "all_values": False, "longest_first": False},
    "v1_bigrams":       {"lemmas": True,  "where_rules": True,  "ngram_range": (1, 2), "k": 5, "all_values": False, "longest_first": False},
    "v2_all_values":    {"lemmas": True,  "where_rules": True,  "ngram_range": (1, 2), "k": 5, "all_values": True,  "longest_first": False},
    "v3_longest_first": {"lemmas": True,  "where_rules": True,  "ngram_range": (1, 2), "k": 5, "all_values": True,  "longest_first": True},
    "v4_small_fixes":   {"lemmas": True,  "where_rules": True,  "ngram_range": (1, 2), "k": 5, "all_values": True,  "longest_first": True,
                         "operator_words": True, "aggregation_words": True},
}
REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "outputs" / "knn_week4_and_up"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
METRICS_DIR = RESULTS_DIR / "metrics"

# one JSON line per question, the format load_predictions reads
def write_predictions(predictions, predictions_path):
    predictions_path.parent.mkdir(parents=True, exist_ok=True)

    with open(predictions_path, "w", encoding="utf8") as predictions_file:
        for prediction in predictions:
            predictions_file.write(json.dumps(prediction) + "\n")


# predict on set, save preds and scores
def evaluate_and_save(variant, train_set, eval_name, eval_questions, split, tfidf_vectorizer, tfidf_matrix, sql_templates, train_seconds):
    method_name = f"knn_{variant}_{train_set}"
    settings = VARIANTS[variant]
    predict_start = time.perf_counter()
    predictions = run_predict(eval_questions, tfidf_vectorizer, tfidf_matrix, sql_templates, settings)
    predict_seconds = time.perf_counter() - predict_start

    write_predictions(predictions, PREDICTIONS_DIR / f"{method_name}_{eval_name}.jsonl")
    scores = shared_scorer(eval_questions, predictions, split)

    num_errors = 0
    for prediction in predictions:
        if "error" in prediction:
            num_errors += 1

    metrics = {
        "method": method_name,
        "train_set": train_set,
        "settings": settings,
        "eval_set": eval_name,
        "num_questions": len(eval_questions),
        "execution_accuracy": round(scores["execution_accuracy"], 4),
        "exact_match_accuracy": round(scores["exact_match_accuracy"], 4),
        "num_errors": num_errors,
        "num_train_templates": len(sql_templates),
        "device": "cpu", # running on my mac only
        "train_minutes": round(train_seconds / 60, 2),
        "seconds_total": round(predict_seconds, 1),
        "seconds_per_question": round(predict_seconds / len(eval_questions), 4),
        "peak_memory_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2) if resource else None, # RAM, macOS reports bytes
        "tfidf_features": len(tfidf_vectorizer.vocabulary_),
        "accuracy_by_aggregation": scores["accuracy_by_aggregation"],
        "accuracy_by_num_conditions": scores["accuracy_by_num_conditions"],
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_DIR / f"{method_name}_{eval_name}.json", "w", encoding="utf8") as metrics_file:
        metrics_file.write(json.dumps(metrics, indent=2) + "\n")

    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS) + ["all"], default=["v4_small_fixes"])
    parser.add_argument("--train-sets", nargs="+", choices=TRAIN_SETS + ["all"], default=["trainfull"])
    parser.add_argument("--eval-sets", nargs="+", choices=list(EVAL_SETS), default=["dev500", "dev"])
    args = parser.parse_args()

    variants = args.variants
    if "all" in variants:
        variants = list(VARIANTS)

    train_sets = args.train_sets
    if "all" in train_sets:
        train_sets = TRAIN_SETS

    eval_questions_by_name = {}
    for eval_name in args.eval_sets:
        eval_questions_by_name[eval_name] = load_subset(EVAL_SETS[eval_name]["subset"])

    # each train set is loaded once, then every variant trains on it and scores every eval set
    for train_set in train_sets:
        training_questions = load_subset(train_set)

        for variant in variants:
            train_start = time.perf_counter()
            tfidf_vectorizer, tfidf_matrix, sql_templates = run_train(training_questions, VARIANTS[variant])
            train_seconds = time.perf_counter() - train_start

            for eval_name, eval_questions in eval_questions_by_name.items():
                split = EVAL_SETS[eval_name]["split"]
                evaluate_and_save(variant, train_set, eval_name, eval_questions, split, tfidf_vectorizer, tfidf_matrix, sql_templates, train_seconds)


if __name__ == "__main__":
    main()
