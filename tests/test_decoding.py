"""Tests for methods/lfm/decoding.py: the decoding registry, its folder names, and picking answers by a rule."""
from pathlib import Path

import pytest

from text2sql.execution import RULES
from text2sql.methods.lfm.decoding import DECODINGS, choose_by_rule, evaluation_name

REPO = Path(__file__).resolve().parents[1]

# dev question 0: "What position does the player who played for butler cc (ks) play?"
PLAYER_TABLE = "1-10015132-11"
GOLD = {"query": {"sel": 3, "agg": 0, "conds": [[5, 0, "Butler CC (KS)"]]}}
NO_SUCH_COLUMN = {"query": {"sel": 99, "agg": 0, "conds": []}}


class TestEvaluationName:
    """evaluation_name(subset, decoding, limit=None) -> the folder name of one decoding of a subset."""

    def test_greedy_keeps_the_subset_name(self):
        """greedy adds nothing, so every earlier run's folder (devfull/) still means greedy."""

        assert evaluation_name("devfull", "greedy") == "devfull"

    def test_other_decodings_add_their_name(self):
        """each decoding gets its own folder next to greedy's."""

        assert evaluation_name("devfull", "beam5") == "devfull_beam5"
        assert evaluation_name("devfull", "beam5_skip_empty") == "devfull_beam5_skip_empty"

    def test_smoke_run_keeps_its_limit(self):
        """a --limit run's folder says how many questions it used, before the decoding."""

        assert evaluation_name("dev500", "beam5", limit=16) == "dev500_limit16_beam5"


class TestDecodings:
    """DECODINGS: greedy, beam5, and one beam5_<rule> per execution rule."""

    def test_every_rule_has_a_decoding(self):
        """adding a rule to execution.RULES adds its decoding, with no other change."""

        assert {f"beam5_{rule}" for rule in RULES} <= set(DECODINGS)

    def test_rule_decodings_read_the_beam_run(self):
        """a rule picks from beam5's saved replies, so it never needs its own GPU run."""

        rule_decodings = [decoding for decoding in DECODINGS.values() if "rule" in decoding]
        assert rule_decodings and all(decoding["from"] == "beam5" for decoding in rule_decodings)
        assert all(DECODINGS[decoding["from"]]["num_beams"] > 1 for decoding in rule_decodings)


@pytest.mark.skipif(not (REPO / "data" / "wikisql" / "raw" / "dev.db").exists(),
                    reason="run `uv run python scripts/setup_data.py` first")
class TestChooseByRule:
    """choose_by_rule(candidates, table_ids, split, rule) -> (one answer per question, how many moved off #1)."""

    def test_rule_moves_off_a_candidate_that_crashes(self):
        """#1 crashes and #2 runs, so skip_crashes answers with #2 and counts one switch."""

        answers, switched = choose_by_rule([[NO_SUCH_COLUMN, GOLD]], [PLAYER_TABLE], "dev", "skip_crashes")
        assert answers == [GOLD] and switched == 1

    def test_working_first_candidate_is_kept(self):
        """when #1 already runs, the rule changes nothing."""

        answers, switched = choose_by_rule([[GOLD, NO_SUCH_COLUMN], [NO_SUCH_COLUMN, GOLD]],
                                           [PLAYER_TABLE, PLAYER_TABLE], "dev", "skip_crashes")
        assert answers == [GOLD, GOLD] and switched == 1
