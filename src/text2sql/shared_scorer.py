import json
import sys
from pathlib import Path
from text2sql.load_data import PATH_TO_DATA
REPO_ROOT = Path(__file__).resolve().parents[2]
# the official evaluator's lib/ isn't an installable package, so put its folder on the import path
sys.path.insert(0, str(REPO_ROOT / "official_evaluator" / "wikisql"))
from lib.dbengine import DBEngine
from lib.query import Query

AGGR_TYPES = ["none", "MAX", "MIN", "COUNT", "SUM", "AVG"]
ERROR_PARTS = ["select column", "aggregation", "number of conditions", "condition column", "operator", "value",
               "unparseable"]

# gold query's aggregation type and how many WHERE conditions it has.
# This is part of week 3, scorer should group by query type.
def get_query_type(sql):
    aggregation = AGGR_TYPES[sql["agg"]]
    num_conditions = len(sql["conds"])

    return aggregation, num_conditions

# add one graded question to its group's counts, creating the group the first time it shows up
def add_to_tally(tally, query_type, is_execution_correct, is_exact_match):
    if query_type not in tally:
        tally[query_type] = {"num_questions": 0, "num_execution_correct": 0, "num_exact_match": 0}

    tally[query_type]["num_questions"] += 1
    tally[query_type]["num_execution_correct"] += is_execution_correct
    tally[query_type]["num_exact_match"] += is_exact_match


# Turn each group counts into accuracies 
def calc_accuracies_from_tally(tally_by_query_type):
    accuracies_by_query_type = {}

    for query_type in tally_by_query_type:
        counts_for_query_type = tally_by_query_type[query_type]
        num_questions_of_type = counts_for_query_type["num_questions"]

        accuracies_by_query_type[query_type] = {
            "num_questions": num_questions_of_type,
            "execution_accuracy": counts_for_query_type["num_execution_correct"] / num_questions_of_type,
            "exact_match_accuracy": counts_for_query_type["num_exact_match"] / num_questions_of_type,
        }

    return accuracies_by_query_type

def grade_one_question(db, question_obj, pred):
    # similar to existing evaluate.py
    real_query = Query.from_dict(question_obj["sql"])
    real_result = db.execute_query(question_obj["table_id"], real_query, lower=True)

    if "error" in pred:
        return False, False

    try:
        predicted_query = Query.from_dict(pred["query"])
        predicted_result = db.execute_query(question_obj["table_id"], predicted_query, lower=True)

    except Exception:
        return False, False

    is_execution_correct = predicted_result == real_result
    is_exact_match = predicted_query == real_query

    return is_execution_correct, is_exact_match


def error_part(prediction: dict, gold_sql: dict) -> str | None:
    """The first part of a predicted query that differs from the gold query, checked in the order of ERROR_PARTS.

    Compares the queries, not their answers, so a query can have a wrong part and still return the right answer.

    :param prediction: {"query": {...}} or {"error": "..."}, the shared prediction format
    :param gold_sql: the question's gold query, its "sql" field
    :return: one of ERROR_PARTS, or None when the queries match the way WikiSQL compares them
    """
    if "query" not in prediction:
        return "unparseable"
    predicted = prediction["query"]
    if Query.from_dict(predicted) == Query.from_dict(gold_sql):
        return None
    if predicted["sel"] != gold_sql["sel"]:
        return "select column"
    if predicted["agg"] != gold_sql["agg"]:
        return "aggregation"

    # conditions compared as multisets, coarse to fine: how many -> which columns -> (column, operator) pairs
    predicted_conds, gold_conds = predicted["conds"], gold_sql["conds"]
    if len(predicted_conds) != len(gold_conds):
        return "number of conditions"
    if sorted(column for column, _, _ in predicted_conds) != sorted(column for column, _, _ in gold_conds):
        return "condition column"
    if sorted((column, op) for column, op, _ in predicted_conds) != sorted((column, op) for column, op, _ in gold_conds):
        return "operator"
    return "value"

def shared_scorer(question_objs, predictions, split):
    if len(question_objs) != len(predictions):
        raise ValueError("question objects and preds need to match")

    database = DBEngine(PATH_TO_DATA + split + ".db") # dev, test, or train db files
    num_right_execution_res = 0
    num_exact_match_res = 0

    # week 3, scoring on added groupings
    group_by_aggregation = {}
    group_by_condition_counts = {}

    for i in range(len(question_objs)):
        is_execution_correct, is_exact_match = grade_one_question(database, question_objs[i], predictions[i])
        num_right_execution_res += is_execution_correct
        num_exact_match_res += is_exact_match

        aggregation, num_conditions = get_query_type(question_objs[i]["sql"])                   
        add_to_tally(group_by_aggregation, aggregation, is_execution_correct, is_exact_match)
        add_to_tally(group_by_condition_counts, num_conditions, is_execution_correct, is_exact_match)

    num_questions = len(question_objs)
    return {
        "execution_accuracy": num_right_execution_res / num_questions,
        "exact_match_accuracy": num_exact_match_res / num_questions,
        "accuracy_by_aggregation": calc_accuracies_from_tally(group_by_aggregation),
        "accuracy_by_num_conditions": calc_accuracies_from_tally(group_by_condition_counts),
        }

def load_predictions(method_preds_path):
    predictions = []

    with open(method_preds_path, encoding="utf8") as method_preds_file:
        for line in method_preds_file:
            predictions.append(json.loads(line))

    return predictions