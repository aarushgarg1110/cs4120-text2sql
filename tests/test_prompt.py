"""Tests for methods/lfm/prompt.py: building LFM2.5 chat messages for text-to-SQL."""
import pytest

from text2sql.methods.lfm.prompt import SYSTEM_PROMPTS, build_messages, pick_shots
from text2sql.sql import to_sql


def _example(question, header, types, sql, table_id="t1", rows=()):
    """A WikiSQL example in the same shape the shared loader returns."""
    return {"question": question, "sql": sql, "table_id": table_id,
            "table": {"header": header, "types": types, "rows": [list(r) for r in rows]}}


# Dev table 1-10015132-11. The question ends in a space, as real WikiSQL questions can.
RAPTORS = _example(
    "What position does the player who played for butler cc (ks) play? ",
    ["Player", "No.", "Nationality", "Position", "Years in Toronto", "School/Club Team"],
    ["text", "real", "text", "text", "text", "text"],
    {"sel": 3, "agg": 0, "conds": [[5, 0, "Butler CC (KS)"]]},
    table_id="1-10015132-11",
    rows=[["Antonio Lang", 21, "United States", "Guard-Forward", "1999-2000", "Duke"]],
)
SHOTS = [
    _example("Tell me the notes for Victoria", ["State", "Notes"], ["text", "text"],
             {"sel": 1, "agg": 0, "conds": [[0, 0, "Victoria"]]}, table_id="a"),
    _example("How many players are from Canada?", ["Player", "Nationality"], ["text", "text"],
             {"sel": 0, "agg": 3, "conds": [[1, 0, "Canada"]]}, table_id="b"),
    _example("What is the population of Mayo in 2011?", ["County", "Year", "Population"], ["text", "real", "real"],
             {"sel": 2, "agg": 0, "conds": [[0, 0, "Mayo"], [1, 0, 2011]]}, table_id="c"),
]


class TestBuildMessages:
    """build_messages(example, shots=(), prompt="v2") -> [system, (user, assistant) for each shot, user]."""

    def test_zero_shot_is_system_then_user(self):
        """the fixed instructions go in the system message, stated once; the question is the user turn."""

        messages = build_messages(RAPTORS)
        assert [m["role"] for m in messages] == ["system", "user"]
        assert messages[0]["content"] == SYSTEM_PROMPTS["v2"]

    def test_prompt_version_changes_only_the_system_message(self):
        """v1 vs v2 is a one-variable comparison: same schema, question and shots, different instructions."""

        v1 = build_messages(RAPTORS, shots=SHOTS, prompt="v1")
        v2 = build_messages(RAPTORS, shots=SHOTS, prompt="v2")
        assert v2[0]["content"] == SYSTEM_PROMPTS["v2"]
        assert v2[1:] == v1[1:]

    def test_unknown_prompt_version_raises(self):
        """a typo in --prompt should stop the run, not fall back to another prompt."""

        with pytest.raises(KeyError):
            build_messages(RAPTORS, prompt="v3")

    def test_columns_listed_in_order_with_types(self):
        """the schema is the menu of columns, quoted the same way to_sql quotes them, with types for numbers."""

        user = build_messages(RAPTORS)[-1]["content"]
        assert ('Table columns: "Player" (text), "No." (real), "Nationality" (text), "Position" (text), '
                '"Years in Toronto" (text), "School/Club Team" (text)') in user

    def test_question_is_stripped(self):
        """WikiSQL questions can end in a space; the prompt shouldn't carry it."""

        user = build_messages(RAPTORS)[-1]["content"]
        assert user.endswith("Question: What position does the player who played for butler cc (ks) play?")

    def test_table_rows_are_not_in_the_prompt(self):
        """every WHERE value appears in the question, so rows would only cost tokens."""

        user = build_messages(RAPTORS)[-1]["content"]
        assert "Duke" not in user and "Guard-Forward" not in user

    def test_shots_come_before_the_question(self):
        """3-shot is three solved turns, then the real question last."""

        messages = build_messages(RAPTORS, shots=SHOTS)
        assert [m["role"] for m in messages] == ["system"] + ["user", "assistant"] * 3 + ["user"]
        assert messages[-1] == build_messages(RAPTORS)[-1]

    def test_shot_answers_are_gold_sql(self):
        """each shot's answer is its gold query written by to_sql, so the shots show our exact SQL style."""

        messages = build_messages(RAPTORS, shots=SHOTS)
        answers = [m["content"] for m in messages if m["role"] == "assistant"]
        assert answers == [to_sql(s["sql"], s["table"]["header"]) for s in SHOTS]


def _shape(example):
    """Which of the three shot shapes an example is, or None."""
    sql = example["sql"]
    if sql["agg"] == 0 and len(sql["conds"]) == 1 and sql["conds"][0][1] == 0:
        return "plain lookup"
    if sql["agg"] != 0 and len(sql["conds"]) == 1:
        return "aggregation"
    if sql["agg"] == 0 and len(sql["conds"]) == 2:
        return "two conditions"
    return None


# Three candidates of each shape spread over five tables, so the "different tables" rule has work to do.
POOL = [
    _example(f"q{i}", ["A", "B", "C"], ["text", "text", "real"], sql, table_id=table)
    for i, (sql, table) in enumerate([
        ({"sel": 0, "agg": 0, "conds": [[1, 0, "x"]]}, "t1"),
        ({"sel": 0, "agg": 3, "conds": [[1, 0, "x"]]}, "t1"),
        ({"sel": 0, "agg": 0, "conds": [[1, 0, "x"], [2, 1, 5]]}, "t1"),
        ({"sel": 1, "agg": 0, "conds": [[0, 0, "y"]]}, "t2"),
        ({"sel": 2, "agg": 1, "conds": [[0, 0, "y"]]}, "t3"),
        ({"sel": 1, "agg": 0, "conds": [[0, 0, "y"], [2, 0, 7]]}, "t4"),
        ({"sel": 0, "agg": 0, "conds": [[1, 0, "z"]]}, "t5"),
        ({"sel": 2, "agg": 5, "conds": [[1, 0, "z"]]}, "t5"),
        ({"sel": 0, "agg": 0, "conds": [[1, 0, "z"], [2, 2, 9]]}, "t2"),
        ({"sel": 0, "agg": 0, "conds": []}, "t3"),  # no condition: not one of the three shapes
    ])
]


class TestPickShots:
    """pick_shots(train_examples) -> [plain lookup, aggregation, two conditions], each from a different table."""

    def test_one_of_each_shape_from_different_tables(self):
        """the three most common query shapes, so the model sees each pattern once."""

        shots = pick_shots(POOL)
        assert [_shape(s) for s in shots] == ["plain lookup", "aggregation", "two conditions"]
        assert len({s["table_id"] for s in shots}) == 3

    def test_same_shots_every_time(self):
        """a fixed seed makes the choice a rule, not a choice tuned on dev results."""

        assert pick_shots(POOL) == pick_shots(POOL)

    def test_input_list_is_not_reordered(self):
        """the seeded shuffle works on a copy, because the training list is reused later."""

        pool = list(POOL)
        pick_shots(pool)
        assert pool == POOL
