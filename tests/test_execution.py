"""Tests for execution.py: running candidate queries on their tables, and picking one by a rule."""
from pathlib import Path

import pytest

from text2sql.execution import RULES, choose, execution_status

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (REPO / "data" / "wikisql" / "raw" / "dev.db").exists(),
                                reason="run `uv run python scripts/setup_data.py` first")

# dev question 0: "What position does the player who played for butler cc (ks) play?"
PLAYER_TABLE = "1-10015132-11"
GOLD = {"query": {"sel": 3, "agg": 0, "conds": [[5, 0, "Butler CC (KS)"]]}}
WRONG_VALUE = {"query": {"sel": 3, "agg": 0, "conds": [[5, 0, "no such school"]]}}
NO_SUCH_COLUMN = {"query": {"sel": 99, "agg": 0, "conds": []}}
UNPARSEABLE = {"error": "no SELECT in the reply"}

# dev question 6293: "What is the total of Apparent magnitudes for an NGC number larger than 3293?" (no row is larger)
NGC_TABLE = "2-11097691-3"
NGC_GOLD = {"query": {"sel": 5, "agg": 4, "conds": [[0, 1, 3293]]}}
NGC_LOWER_THRESHOLD = {"query": {"sel": 5, "agg": 4, "conds": [[0, 1, 3000]]}}


class TestExecutionStatus:
    """execution_status(prediction, table_id, split) -> 'ok', 'unparseable', 'crashes', 'empty' or 'empty_range'."""

    def test_gold_query_is_ok(self):
        """the gold query returns the player's position."""

        assert execution_status(GOLD, PLAYER_TABLE, "dev") == "ok"

    def test_error_line_is_unparseable(self):
        """an {"error"} line has no query to run."""

        assert execution_status(UNPARSEABLE, PLAYER_TABLE, "dev") == "unparseable"

    def test_missing_column_crashes(self):
        """selecting a column the table doesn't have makes the database raise."""

        assert execution_status(NO_SUCH_COLUMN, PLAYER_TABLE, "dev") == "crashes"

    def test_equals_with_no_matching_row_is_empty(self):
        """'=' on a value no cell has returns nothing: usually the wrong column or value."""

        assert execution_status(WRONG_VALUE, PLAYER_TABLE, "dev") == "empty"

    def test_range_with_no_matching_row_is_empty_range(self):
        """a '>' that no row passes returns NULL, which here is the true answer."""

        assert execution_status(NGC_GOLD, NGC_TABLE, "dev") == "empty_range"


class TestChoose:
    """choose(candidates, table_id, split, rule) -> the best-ranked candidate whose status the rule doesn't skip."""

    def test_skip_empty_passes_over_crash_and_empty(self):
        """the first two candidates are skipped, so the third, which runs, is chosen."""

        assert choose([NO_SUCH_COLUMN, WRONG_VALUE, GOLD], PLAYER_TABLE, "dev", "skip_empty") == GOLD

    def test_skip_crashes_keeps_an_empty_answer(self):
        """skip_crashes only skips candidates that can't run, so the empty one is chosen."""

        assert choose([NO_SUCH_COLUMN, WRONG_VALUE, GOLD], PLAYER_TABLE, "dev", "skip_crashes") == WRONG_VALUE

    def test_skip_empty_equals_keeps_an_empty_range_answer(self):
        """an empty '>' answer can be right, so the hybrid keeps it where skip_empty moves on."""

        candidates = [NGC_GOLD, NGC_LOWER_THRESHOLD]
        assert choose(candidates, NGC_TABLE, "dev", "skip_empty_equals") == NGC_GOLD
        assert choose(candidates, NGC_TABLE, "dev", "skip_empty") == NGC_LOWER_THRESHOLD

    def test_falls_back_to_first_when_every_candidate_is_skipped(self):
        """with nothing left, the method's own top choice stands."""

        assert choose([UNPARSEABLE, NO_SUCH_COLUMN], PLAYER_TABLE, "dev", "skip_empty") == UNPARSEABLE

    def test_every_rule_skips_what_cannot_run(self):
        """no rule ever keeps a candidate that is unparseable or crashes."""

        assert all({"unparseable", "crashes"} <= skip for skip in RULES.values())
