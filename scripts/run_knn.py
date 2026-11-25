import json
from pathlib import Path

from text2sql.methods.knn.knn import run_predict, run_train
from text2sql.shared_scorer import shared_scorer
from text2sql.subsets import load_subset

TRAIN_SET = "trainfull" # all options to uncomment per run: train1k, train5k, train20k or trainfull
METHOD_NAME = f"knn_v3_longest_first_{TRAIN_SET}"
NGRAM_RANGE = (1, 2) # words AND pairs
K = 5 # k = 1 from v0, week 3 changes this to 5
REPO_ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_DIR = REPO_ROOT / "outputs" / "predictions"
METRICS_DIR = REPO_ROOT / "outputs" / "metrics"

# one JSON line per question, the format load_predictions reads
def write_predictions(predictions, predictions_path):
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_file = open(predictions_path, "w")

    for prediction in predictions:
        predictions_file.write(json.dumps(prediction) + "\n")

    predictions_file.close()


# predict on set, save preds and scores
def evaluate_and_save(eval_name, eval_questions, split, tfidf_vectorizer, tfidf_matrix, sql_templates):
    predictions = run_predict(eval_questions, tfidf_vectorizer, tfidf_matrix, sql_templates, K)

    write_predictions(predictions, PREDICTIONS_DIR / f"{METHOD_NAME}_{eval_name}.jsonl")
    scores = shared_scorer(eval_questions, predictions, split)

    num_errors = 0
    for prediction in predictions:
        if "error" in prediction:
            num_errors += 1

    metrics = {
        "method": METHOD_NAME,
        "train_set": TRAIN_SET,
        "eval_set": eval_name,
        "num_questions": len(eval_questions),
        "execution_accuracy": round(scores["execution_accuracy"], 4),
        "exact_match_accuracy": round(scores["exact_match_accuracy"], 4),
        "num_errors": num_errors,
        "num_train_templates": len(sql_templates),
        "accuracy_by_aggregation": scores["accuracy_by_aggregation"],
        "accuracy_by_num_conditions": scores["accuracy_by_num_conditions"],
    }

    metrics_file = open(METRICS_DIR / f"{METHOD_NAME}_{eval_name}.json", "w")
    metrics_file.write(json.dumps(metrics, indent=2) + "\n")
    metrics_file.close()

    print(json.dumps(metrics, indent=2))




# usage: uv run python scripts/run_knn.py (trains once, then scores dev500 and the full dev set)
def main():
    training_questions = load_subset(TRAIN_SET)
    tfidf_vectorizer, tfidf_matrix, sql_templates = run_train(training_questions, NGRAM_RANGE)

    dev500_questions = load_subset("dev500")
    evaluate_and_save("dev500", dev500_questions, "dev", tfidf_vectorizer, tfidf_matrix, sql_templates)

    full_dev_questions = load_subset("devfull")
    evaluate_and_save("dev", full_dev_questions, "dev", tfidf_vectorizer, tfidf_matrix, sql_templates)





if __name__ == "__main__":
    main()
