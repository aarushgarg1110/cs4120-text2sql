"""Per-question analysis of saved runs: load a run, grade every question, compare two runs, check beam replies."""
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

from text2sql.load_data import PATH_TO_DATA
from text2sql.outputs import eval_dir
from text2sql.shared_scorer import DBEngine, error_part, get_query_type, grade_one_question


def load_run(model: str, evaluation: str) -> tuple[dict, list[dict]]:
    """A saved evaluation's metrics and its predictions, checked to have one prediction per question.

    :param model: the model's name, e.g. "lfm_v2_lora_trainfull"
    :param evaluation: e.g. "devfull" or "testfull_beam5_skip_empty_equals"
    :return: (metrics.json as a dict, one prediction per question in subset order)
    :raises ValueError: if the predictions file has a different number of lines than metrics["n"]
    """
    folder = eval_dir(model, evaluation)
    metrics = json.loads((folder / "metrics.json").read_text())
    return metrics, _read_lines(folder, "predictions.jsonl", metrics["n"])


def load_candidates(model: str, evaluation: str) -> list[list[dict]]:
    """A beam run's replies per question, as predictions, best first, checked to have one list per question.

    :param model: the model's name, e.g. "lfm_v2_lora_trainfull"
    :param evaluation: a beam evaluation, e.g. "testfull_beam5"
    :return: per question, its replies as predictions ({"query": ...} or {"error": ...}), best first
    :raises ValueError: if candidates.jsonl has a different number of lines than metrics["n"]
    """
    folder = eval_dir(model, evaluation)
    n = json.loads((folder / "metrics.json").read_text())["n"]
    return [row["predictions"] for row in _read_lines(folder, "candidates.jsonl", n)]


def grade_questions(questions: list[dict], predictions: list[dict], split: str) -> pd.DataFrame:
    """One row per question: whether the prediction is right, and if not, which part of the query is wrong.

    :param questions: the subset's questions in order, with their gold queries (load_subset)
    :param predictions: one prediction per question, in the same order (load_run)
    :param split: "dev" or "test", which picks the database the queries run on
    :return: columns execution (bool), exact (bool), error_part (a part of ERROR_PARTS, or None when the query
        matches gold), aggregation (the gold query's, e.g. "none" or "COUNT") and conditions (how many the gold has)
    :raises ValueError: if there are not as many predictions as questions
    """
    if len(questions) != len(predictions):
        raise ValueError(f"{len(predictions)} predictions for {len(questions)} questions")
    db = DBEngine(PATH_TO_DATA + split + ".db")

    # each (question, prediction) -> graded the way the official evaluator grades, plus the gold query's type
    rows = []
    for question, prediction in zip(questions, predictions):
        execution, exact = grade_one_question(db, question, prediction)
        aggregation, conditions = get_query_type(question["sql"])
        rows.append({"execution": execution, "exact": exact, "error_part": error_part(prediction, question["sql"]),
                     "aggregation": aggregation, "conditions": conditions})
    return pd.DataFrame(rows)


def paired_test(before: Sequence[bool], after: Sequence[bool]) -> dict:
    """How two runs on the same questions differ: questions fixed, questions broken, and an exact sign test.

    :param before: per question, whether the first run was right (e.g. greedy)
    :param after: per question, whether the second run was right (e.g. the final setup), in the same order
    :return: {"fixed": right only after, "broke": right only before, "net": fixed - broke,
        "p": the two-sided exact sign test on the disagreements, 1.0 when there are none}
    :raises ValueError: if the two runs cover different numbers of questions
    """
    if len(before) != len(after):
        raise ValueError(f"{len(before)} questions before but {len(after)} after")

    # only disagreements carry evidence: with no real difference, each one is a coin flip
    pairs = list(zip(before, after))
    fixed = sum(1 for was, now in pairs if now and not was)
    broke = sum(1 for was, now in pairs if was and not now)
    p = float(binomtest(fixed, fixed + broke, 0.5).pvalue) if fixed + broke else 1.0
    return {"fixed": fixed, "broke": broke, "net": fixed - broke, "p": p}


def any_correct(questions: list[dict], candidates: list[list[dict]], split: str) -> list[bool]:
    """Per question, whether any of its beam replies returns the gold answer: the most a rule picking among them could reach.

    Counts by execution, so a reply that is right by luck (e.g. an empty answer to an empty gold) counts too;
    that makes this an upper bound.

    :param questions: the subset's questions in order, with their gold queries
    :param candidates: per question, its replies as predictions, best first (load_candidates)
    :param split: "dev" or "test", which picks the database
    :return: one flag per question
    :raises ValueError: if there are not as many candidate lists as questions
    """
    if len(questions) != len(candidates):
        raise ValueError(f"{len(candidates)} candidate lists for {len(questions)} questions")
    db = DBEngine(PATH_TO_DATA + split + ".db")
    return [any(grade_one_question(db, question, reply)[0] for reply in replies)
            for question, replies in zip(questions, candidates)]


def _read_lines(folder: Path, filename: str, n: int) -> list[dict]:
    """Every line of one of a run's JSONL files, parsed, checked to have one line per question.

    :param folder: the evaluation's folder
    :param filename: e.g. "predictions.jsonl"
    :param n: how many questions the evaluation has, metrics["n"]
    :return: one dict per line, in order
    :raises ValueError: if the file has a different number of lines than n
    """
    rows = [json.loads(line) for line in (folder / filename).read_text().splitlines()]
    if len(rows) != n:
        raise ValueError(f"{folder / filename}: {len(rows)} lines but metrics.json says n = {n}")
    return rows
