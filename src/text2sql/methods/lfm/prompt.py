"""Chat messages for prompting and fine-tuning LFM2.5 on WikiSQL."""
import random
from collections.abc import Sequence

from text2sql.sql import quote_name, to_sql

_V1 = (
    "Write one SQLite query that answers the question. Use the table name `table`, put column names in double "
    "quotes and text values in single quotes, and reply with the SQL only."
)
SYSTEM_PROMPTS = {
    "v1": _V1,
    # v2 adds WikiSQL's limits, aimed at v1's zero-shot parse failures (70 of 94 were unknown columns).
    "v2": _V1 + (
        ' The query must fit this pattern: SELECT "column" or AGG("column") FROM table '
        '[WHERE "column" op value [AND ...]], where AGG is MAX, MIN, COUNT, SUM or AVG and op is =, > or <. '
        "Select exactly one column, use only the listed column names spelled exactly as written, "
        "and do not use OR, LIKE, ORDER BY, GROUP BY or LIMIT."
    ),
}


def build_messages(example: dict, shots: Sequence[dict] = (), prompt: str = "v2") -> list[dict]:
    """[system, (user, assistant) for each solved shot, user]: the conversation LFM2.5's chat template expects."""
    messages = [{"role": "system", "content": SYSTEM_PROMPTS[prompt]}]
    for shot in shots:
        messages.append({"role": "user", "content": _user_content(shot)})
        messages.append({"role": "assistant", "content": to_sql(shot["sql"], shot["table"]["header"])})
    messages.append({"role": "user", "content": _user_content(example)})
    return messages


_SHAPES = {
    "plain lookup": lambda sql: sql["agg"] == 0 and len(sql["conds"]) == 1 and sql["conds"][0][1] == 0,
    "aggregation": lambda sql: sql["agg"] != 0 and len(sql["conds"]) == 1,
    "two conditions": lambda sql: sql["agg"] == 0 and len(sql["conds"]) == 2,
}


def pick_shots(train_examples: Sequence[dict], seed: int = 0) -> list[dict]:
    """One example of each shape in _SHAPES, each from a different table, drawn at random with a fixed seed."""
    candidates = list(train_examples)
    random.Random(seed).shuffle(candidates)
    chosen, used_tables = {}, set()
    for example in candidates:
        shape = next((name for name, matches in _SHAPES.items() if name not in chosen and matches(example["sql"])), None)
        if shape and example["table_id"] not in used_tables:
            chosen[shape] = example
            used_tables.add(example["table_id"])
        if len(chosen) == len(_SHAPES):
            break
    if len(chosen) < len(_SHAPES):
        raise ValueError(f"no example found for {[name for name in _SHAPES if name not in chosen]}")
    return [chosen[name] for name in _SHAPES]


def _user_content(example: dict) -> str:
    """The part that changes per question: that table's columns with their types, then the question."""
    table = example["table"]
    columns = ", ".join(f"{quote_name(name)} ({kind})" for name, kind in zip(table["header"], table["types"]))
    return f"Table columns: {columns}\nQuestion: {example['question'].strip()}"
