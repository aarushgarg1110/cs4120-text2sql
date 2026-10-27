"""Tests for methods/lfm/predict.py: turning model replies into official-scorer prediction lines."""
import pytest

from text2sql.methods.lfm.predict import to_prediction

RAPTORS = ["Player", "No.", "Nationality", "Position", "Years in Toronto", "School/Club Team"]


class TestToPrediction:
    """to_prediction(reply, header) -> {"query": {sel, agg, conds}} or {"error": reason}; never raises."""

    def test_valid_sql_becomes_a_query(self):
        """a parseable reply, even wrapped in a code fence, becomes the line the official scorer reads."""

        reply = """```sql\nSELECT "Position" FROM table WHERE "School/Club Team" = 'Butler CC (KS)';\n```"""
        line = to_prediction(reply, RAPTORS)
        assert line == {"query": {"sel": 3, "agg": 0, "conds": [[5, 0, "Butler CC (KS)"]]}}

    @pytest.mark.parametrize("reply", [
        pytest.param("I don't know.", id="no SQL"),
        pytest.param('SELECT "Points" FROM table', id="unknown column"),
        pytest.param('SELECT "Player" FROM table ORDER BY "No." DESC LIMIT 1', id="SQL WikiSQL can't express"),
    ])
    def test_unparseable_reply_becomes_an_error(self, reply):
        """the run keeps going; the scorer counts the line as wrong and the reason is kept for error analysis."""

        line = to_prediction(reply, RAPTORS)
        assert set(line) == {"error"} and line["error"]
