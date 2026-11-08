"""Chat messages for prompting and fine-tuning LFM2.5 on WikiSQL.

One conversation per question: the system prompt, then optionally solved examples as
(user, assistant) turns, then the question with its table's columns. Fine-tuning uses the
same messages with no examples, so the model is trained on the prompt it is evaluated with.
"""
import random
from collections.abc import Sequence

from text2sql.sql import COND_OPS, quote_name, to_sql

_V1 = (
    "Write one SQLite query that answers the question. Use the table name `table`, put column names in double "
    "quotes and text values in single quotes, and reply with the SQL only."
)
SYSTEM_PROMPTS = {
    "v1": _V1,
    # v2 adds WikiSQL's limits: on dev500 zero-shot, unparseable replies 94 -> 42 (unknown columns 71 -> 26).
    "v2": _V1 + (
        ' The query must fit this pattern: SELECT "column" or AGG("column") FROM table '
        '[WHERE "column" op value [AND ...]], where AGG is MAX, MIN, COUNT, SUM or AVG and op is =, > or <. '
        "Select exactly one column, use only the listed column names spelled exactly as written, "
        "and do not use OR, LIKE, ORDER BY, GROUP BY or LIMIT."
    ),
}

# The few-shot query shapes, together 83% of train (53.5%, 15.0%, 14.5%):
#   plain lookup    SELECT "Opponent" FROM table WHERE "Rockets score" = 107
#   aggregation     SELECT COUNT("Stations") FROM table WHERE "Travel time" = '15 minutes'
#   two conditions  SELECT "Player" FROM table WHERE "To par" = '+1' AND "Score" = '75-68=143'
_SHAPES = {
    "plain lookup": lambda sql: sql["agg"] == 0 and len(sql["conds"]) == 1 and COND_OPS[sql["conds"][0][1]] == "=",
    "aggregation": lambda sql: sql["agg"] != 0 and len(sql["conds"]) == 1,
    "two conditions": lambda sql: sql["agg"] == 0 and len(sql["conds"]) == 2,
}


def build_messages(example: dict, shots: Sequence[dict] = (), prompt: str = "v2") -> list[dict]:
    """[system, (user, assistant) for each solved shot, user]: the conversation LFM2.5's chat template expects.

    :param example: a WikiSQL question with its table attached, as load_data returns it
    :param shots: solved examples to show first (pick_shots), or none for zero-shot
    :param prompt: which system prompt, a key of SYSTEM_PROMPTS
    :return: chat messages, each {"role": "system" | "user" | "assistant", "content": text}
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPTS[prompt]}]
    # each shot -> a user turn with its table and question, then an assistant turn with its gold SQL
    for shot in shots:
        messages.append({"role": "user", "content": _user_content(shot)})
        messages.append({"role": "assistant", "content": to_sql(shot["sql"], shot["table"]["header"])})
    messages.append({"role": "user", "content": _user_content(example)})
    return messages


def _user_content(example: dict) -> str:
    """The part that changes per question: that table's columns with their types, then the question.

    :param example: a WikiSQL question with its table attached
    :return: two lines, e.g. 'Table columns: "Player" (text), "No." (real)' then 'Question: Who wears no. 5?'
    """
    table = example["table"]
    columns = ", ".join(f"{quote_name(name)} ({kind})" for name, kind in zip(table["header"], table["types"]))
    return f"Table columns: {columns}\nQuestion: {example['question'].strip()}"


def pick_shots(train_examples: Sequence[dict], seed: int = 0) -> list[dict]:
    """One example of each shape in _SHAPES, each from a different table, drawn at random with a fixed seed.

    :param train_examples: WikiSQL training questions with their tables attached
    :param seed: the shuffle's seed; the same seed always picks the same shots
    :return: one example per shape, in _SHAPES order: [plain lookup, aggregation, two conditions]
    :raises ValueError: if some shape has no example on a table not used yet
    """
    candidates = list(train_examples)
    random.Random(seed).shuffle(candidates)

    # shuffled train -> the first example of each shape, each from a new table
    chosen, used_tables = {}, set()
    for example in candidates:
        shape = _shape(example["sql"])
        if shape and shape not in chosen and example["table_id"] not in used_tables:
            chosen[shape] = example
            used_tables.add(example["table_id"])
        if len(chosen) == len(_SHAPES):
            break

    if len(chosen) < len(_SHAPES):
        raise ValueError(f"no example found for {[name for name in _SHAPES if name not in chosen]}")
    return [chosen[name] for name in _SHAPES]


def _shape(sql: dict) -> str | None:
    """Name the shape in _SHAPES that a query has; shapes never overlap (no train query matches two).

    :param sql: a WikiSQL query
    :return: the shape's name, or None for a query outside the few-shot shapes
    """
    return next((name for name, matches in _SHAPES.items() if matches(sql)), None)
