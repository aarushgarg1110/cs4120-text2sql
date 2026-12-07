"""Sample the dev questions LFM2.5 still gets wrong after everything, for a hand check of which reading is right.

    uv run python scripts/hard_questions.py

Hard means execution-wrong for all four greedy LoRA models (1k, 5k, 20k, full) and for the final setup (full +
beam5 + skip_empty_equals). A seeded sample of them goes to outputs/analysis/lfm_hard_questions.csv, one row per
question, with blank right_reading and note columns to fill in by hand: right_reading names whose query answers the
question as written (gold, model, ambiguous or neither). Rerunning writes an identical file.
"""
import csv
import json
import random
from pathlib import Path

from text2sql.load_data import PATH_TO_DATA
from text2sql.shared_scorer import DBEngine, Query, error_part, grade_one_question
from text2sql.sql import to_sql
from text2sql.subsets import load_subset

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "outputs" / "runs"
GREEDY = [RUNS / f"lfm_v2_lora_{subset}" / "devfull" / "predictions.jsonl"
          for subset in ("train1k", "train5k", "train20k", "trainfull")]
FINAL = RUNS / "lfm_v2_lora_trainfull" / "devfull_beam5_skip_empty_equals" / "predictions.jsonl"
CANDIDATES = RUNS / "lfm_v2_lora_trainfull" / "devfull_beam5" / "candidates.jsonl"
KNN = REPO / "outputs" / "knn_week4_and_up" / "predictions" / "knn_v3_longest_first_trainfull_dev.jsonl"
OUT = REPO / "outputs" / "analysis" / "lfm_hard_questions.csv"
SAMPLE_SIZE, SEED = 100, 0
ANSWER_CHARS = 80
COLUMNS = ["line", "question", "headers", "gold_sql", "gold_answer", "model_sql", "model_answer", "error_part",
           "right_rank", "right_sql", "knn_right", "right_reading", "note"]


def _read_jsonl(path: Path) -> list[dict]:
    """Every line of a JSONL file, parsed.

    :param path: the file
    :return: one dict per line, in order
    """
    return [json.loads(line) for line in path.read_text().splitlines()]


def _execution_correct(db: DBEngine, questions: list[dict], predictions: list[dict]) -> list[bool]:
    """Whether each prediction returns its gold answer, graded by shared_scorer.

    :param db: the split's database
    :param questions: the subset's questions, with their gold queries
    :param predictions: one prediction line per question, in the same order
    :return: one flag per question
    """
    return [grade_one_question(db, question, prediction)[0] for question, prediction in zip(questions, predictions)]


def _sql(prediction: dict, header: list[str]) -> str:
    """A prediction written as SQL, or the reason it couldn't be parsed.

    :param prediction: {"query": {...}} or {"error": "..."}
    :param header: the question's table columns
    :return: e.g. SELECT "Player" FROM table WHERE "No." = 5
    """
    return to_sql(prediction["query"], header) if "query" in prediction else f"(unparseable: {prediction['error']})"


def _answer(db: DBEngine, table_id: str, prediction: dict) -> str:
    """What a prediction's query returns on its table, shortened to ANSWER_CHARS.

    :param db: the split's database
    :param table_id: the question's table
    :param prediction: {"query": {...}} or {"error": "..."}
    :return: the values joined by commas, "(nothing)" for no rows or only NULL, or why it has no answer
    """
    if "query" not in prediction:
        return "(unparseable)"
    try:
        result = db.execute_query(table_id, Query.from_dict(prediction["query"]), lower=True)
    except Exception as error:
        return f"(crashes: {type(error).__name__})"
    text = ", ".join(str(value) for value in result) if any(value is not None for value in result) else "(nothing)"
    return text if len(text) <= ANSWER_CHARS else text[: ANSWER_CHARS - 3] + "..."


def main() -> None:
    """Find the hard questions, sample them, and write the CSV for the hand check."""
    dev = load_subset("devfull")
    db = DBEngine(PATH_TO_DATA + "dev.db")

    # each model's dev predictions -> execution-correct flags -> the questions all five get wrong
    greedy_correct = [_execution_correct(db, dev, _read_jsonl(path)) for path in GREEDY]
    final = _read_jsonl(FINAL)
    final_correct = _execution_correct(db, dev, final)
    hard = [i for i in range(len(dev)) if not final_correct[i] and not any(flags[i] for flags in greedy_correct)]

    # hard questions -> a seeded sample, in dev order
    sample = sorted(random.Random(SEED).sample(hard, SAMPLE_SIZE))
    candidates, knn = _read_jsonl(CANDIDATES), _read_jsonl(KNN)

    # each sampled question -> one row: both queries, their answers, and where a right reply sat in the beam
    rows = []
    for i in sample:
        question, header = dev[i], dev[i]["table"]["header"]
        beam = candidates[i]["predictions"]
        right = [rank for rank, reply in enumerate(beam, start=1) if grade_one_question(db, question, reply)[0]]
        rows.append({
            "line": i,
            "question": question["question"].strip(),
            "headers": " | ".join(header),
            "gold_sql": to_sql(question["sql"], header),
            "gold_answer": _answer(db, question["table_id"], {"query": question["sql"]}),
            "model_sql": _sql(final[i], header),
            "model_answer": _answer(db, question["table_id"], final[i]),
            "error_part": error_part(final[i], question["sql"]),
            "right_rank": right[0] if right else "",
            "right_sql": _sql(beam[right[0] - 1], header) if right else "",
            "knn_right": "yes" if grade_one_question(db, question, knn[i])[0] else "no",
            "right_reading": "",
            "note": "",
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    in_beam = sum(row["right_rank"] != "" for row in rows)
    knn_right = sum(row["knn_right"] == "yes" for row in rows)
    print(f"hard questions   {len(hard):,} of {len(dev):,} (wrong for the 4 greedy LoRA models and the final setup)")
    print(f"sampled          {len(rows)} (seed {SEED}) -> {OUT.relative_to(REPO)}")
    print(f"right in top 5   {in_beam} of {len(rows)}")
    print(f"KNN v3 right     {knn_right} of {len(rows)}")


if __name__ == "__main__":
    main()
