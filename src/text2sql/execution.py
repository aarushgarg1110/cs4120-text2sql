"""Run candidate queries on their tables and pick one by execution, for execution-guided decoding.

Every method ranks several candidates per question (beam search, or KNN's nearest neighbors).
execution_status says what running one candidate gives, without looking at the gold answer, and
choose returns the best-ranked candidate that a rule in RULES doesn't skip.
"""
import sys
from pathlib import Path

from text2sql.load_data import PATH_TO_DATA
from text2sql.sql import COND_OPS

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "official_evaluator" / "wikisql"))
from lib.dbengine import DBEngine
from lib.query import Query

RULES = {
    "skip_crashes": {"unparseable", "crashes"},
    "skip_empty": {"unparseable", "crashes", "empty", "empty_range"},
    "skip_empty_equals": {"unparseable", "crashes", "empty"},
}

_RANGE_OPS = {COND_OPS.index(">"), COND_OPS.index("<")}
_engines = {}


def _engine(split: str) -> DBEngine:
    """The split's database, opened on first use and reused after that."""
    if split not in _engines:
        _engines[split] = DBEngine(PATH_TO_DATA + split + ".db")
    return _engines[split]


def execution_status(prediction: dict, table_id: str, split: str) -> str:
    """What running one prediction on its table gives: 'ok', 'unparseable', 'crashes', 'empty' or 'empty_range'.

    'empty' means no rows (or only NULL) with every condition '='; 'empty_range' means no rows with a '>' or '<'.

    :param prediction: {"query": {...}} or {"error": "..."}, the shared prediction format
    :param table_id: the question's table, e.g. "1-10015132-11"
    :param split: "train", "dev" or "test", which picks the .db file
    :return: one of the five statuses
    """
    if "query" not in prediction:
        return "unparseable"
    try:
        result = _engine(split).execute_query(table_id, Query.from_dict(prediction["query"]), lower=True)
    except Exception:
        return "crashes"
    if any(value is not None for value in result):
        return "ok"
    has_range = any(op in _RANGE_OPS for _, op, _ in prediction["query"]["conds"])
    return "empty_range" if has_range else "empty"


def choose(candidates: list[dict], table_id: str, split: str, rule: str) -> dict:
    """The first candidate, in the method's own ranking, whose status the rule doesn't skip.

    :param candidates: one or more predictions, best first (beam order, or nearest neighbor first)
    :param table_id: the question's table
    :param split: "train", "dev" or "test"
    :param rule: a key of RULES
    :return: that candidate, or candidates[0] when the rule skips every one
    """
    skip = RULES[rule]
    for candidate in candidates:
        if execution_status(candidate, table_id, split) not in skip:
            return candidate
    return candidates[0]
