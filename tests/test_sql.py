"""Tests for sql.py: converting between WikiSQL's structured queries and SQL text."""
import sys
from pathlib import Path

import pytest

from text2sql.load_data import connect_questions_to_table
from text2sql.sql import clean_output, parse_sql, to_sql

REPO = Path(__file__).resolve().parents[1]
# The official evaluator imports its own package as `lib`, so its folder has to be on the path.
sys.path.insert(0, str(REPO / "official_evaluator" / "wikisql"))
from lib.query import Query  # noqa: E402

# Real WikiSQL headers: train table 1-1000181-1 and dev table 1-10015132-11.
PLATES = ["State/territory", "Text/background colour", "Format", "Current slogan", "Current series", "Notes"]
RAPTORS = ["Player", "No.", "Nationality", "Position", "Years in Toronto", "School/Club Team"]
# Two columns from a real train table, one with double quotes in its name.
EURO = ['Price per "Within" Day', "Price in Euro"]
# Real column names that contain "from" (63 in the data), "and" (148) and "=" (34).
TRICKY = ["Acquired From", "Musical guest and song", "1 Euro ="]


class TestToSql:
    """to_sql(query, header) -> SQL text with quoted column names."""

    def test_plain_lookup(self):
        """one column and one = condition, the most common query shape (53.5% of train)."""

        query = {"sel": 5, "agg": 0, "conds": [[3, 0, "SOUTH AUSTRALIA"]]}
        sql = to_sql(query, PLATES)
        assert sql == """SELECT "Notes" FROM table WHERE "Current slogan" = 'SOUTH AUSTRALIA'"""

    def test_aggregation_wraps_column_and_conditions_join_with_and(self):
        """the aggregation goes around the column; WikiSQL only ever joins conditions with AND."""

        query = {"sel": 0, "agg": 3, "conds": [[2, 0, "United States"], [3, 0, "Guard"]]}
        sql = to_sql(query, RAPTORS)
        assert sql == """SELECT COUNT("Player") FROM table WHERE "Nationality" = 'United States' AND "Position" = 'Guard'"""

    @pytest.mark.parametrize("query, header, expected", [
        pytest.param({"sel": 1, "agg": 0, "conds": [[0, 0, "Patrick O'Bryant"]]}, RAPTORS,
                     """SELECT "No." FROM table WHERE "Player" = 'Patrick O''Bryant'""",
                     id="single quote in a value"),
        pytest.param({"sel": 1, "agg": 4, "conds": [[0, 0, "&0 8"]]}, EURO,
                     """SELECT SUM("Price in Euro") FROM table WHERE "Price per ""Within"" Day" = '&0 8'""",
                     id="double quote in a column name"),
    ])
    def test_quotes_inside_names_and_values_are_doubled(self, query, header, expected):
        """SQL escapes a quote inside quotes by doubling it (449 values have ', 8 names have ")."""

        sql = to_sql(query, header)
        assert sql == expected

    def test_number_value_is_not_quoted(self):
        """numbers stay bare, as in real SQL, so the model learns correctly typed SQL."""

        query = {"sel": 0, "agg": 0, "conds": [[1, 1, 5]]}
        sql = to_sql(query, RAPTORS)
        assert sql == """SELECT "Player" FROM table WHERE "No." > 5"""

    def test_no_conditions_means_no_where(self):
        """0.8% of questions have no condition, so there is no WHERE clause at all."""

        query = {"sel": 0, "agg": 0, "conds": []}
        sql = to_sql(query, RAPTORS)
        assert sql == """SELECT "Player" FROM table"""


class TestCleanOutput:
    """clean_output(model reply) -> one SQL statement on one line; ValueError if there is no SELECT."""

    @pytest.mark.parametrize("reply, expected", [
        pytest.param("SELECT Position FROM table WHERE No. = 5",
                     "SELECT Position FROM table WHERE No. = 5",
                     id="already clean"),
        pytest.param("```sql\nSELECT Position FROM table WHERE No. = 5;\n```",
                     "SELECT Position FROM table WHERE No. = 5",
                     id="code fence and semicolon"),
        pytest.param('Here is the query:\nSELECT "Notes"\nFROM table\nWHERE "State" = \'South Australia\'\n\nThis selects the notes.',
                     """SELECT "Notes" FROM table WHERE "State" = 'South Australia'""",
                     id="text before and after, SQL over several lines"),
    ])
    def test_extracts_the_statement(self, reply, expected):
        """whatever a chat model wraps around its SQL is removed (the smoke test saw fences and ;)."""

        statement = clean_output(reply)
        assert statement == expected

    def test_quoted_text_kept_exactly(self):
        """a ; inside a value (40 values have one) and double spaces inside quotes are not touched."""

        reply = """SELECT "Years" FROM table WHERE "Team" = '1989-92; 1994-95' AND "Player" = 'A  and  B';"""
        statement = clean_output(reply)
        assert statement == """SELECT "Years" FROM table WHERE "Team" = '1989-92; 1994-95' AND "Player" = 'A  and  B'"""

    def test_no_select_raises(self):
        """a reply with no SQL is an error, so the run counts it as unparseable."""

        reply = "I cannot answer that."
        with pytest.raises(ValueError):
            clean_output(reply)


class TestParseSql:
    """parse_sql(model reply, header) -> {sel, agg, conds}; ValueError for anything WikiSQL can't express."""

    def test_quoted_names_and_value(self):
        """the style to_sql writes, including an escaped quote inside the value."""

        reply = """SELECT "Position" FROM table WHERE "Player" = 'Patrick O''Bryant'"""
        query = parse_sql(reply, RAPTORS)
        assert query == {"sel": 3, "agg": 0, "conds": [[0, 0, "Patrick O'Bryant"]]}

    @pytest.mark.parametrize("reply, expected", [
        pytest.param("SELECT Position FROM table WHERE No. = 5",
                     {"sel": 3, "agg": 0, "conds": [[1, 0, "5"]]},
                     id="unquoted names"),
        pytest.param("select `position` from table where `no.` = 5",
                     {"sel": 3, "agg": 0, "conds": [[1, 0, "5"]]},
                     id="backticks and lowercase names"),
        pytest.param("""select count("player") from table where "nationality" = 'Canada'""",
                     {"sel": 0, "agg": 3, "conds": [[2, 0, "Canada"]]},
                     id="lowercase aggregation"),
    ])
    def test_quoting_style_and_case_do_not_matter(self, reply, expected):
        """a model may leave names unquoted or use backticks (both seen in the smoke test), in any case."""

        query = parse_sql(reply, RAPTORS)
        assert query == expected

    @pytest.mark.parametrize("reply, header, expected", [
        pytest.param("""SELECT MIN("No.") AS lowest FROM table WHERE "Nationality" = 'Canada'""", RAPTORS,
                     {"sel": 1, "agg": 2, "conds": [[2, 0, "Canada"]]},
                     id="AS alias after an aggregation"),
        pytest.param("""SELECT COUNT(*) AS num_players FROM table WHERE "Nationality" = 'Canada'""", RAPTORS,
                     {"sel": 0, "agg": 3, "conds": [[2, 0, "Canada"]]},
                     id="AS alias after COUNT(*)"),
        pytest.param("""SELECT "Capital ( endonym)" FROM table WHERE "Country" = 'Anguilla'""", ["Country", "Capital ( endonym )"],
                     {"sel": 1, "agg": 0, "conds": [[0, 0, "Anguilla"]]},
                     id="different spacing in a column name"),
    ])
    def test_harmless_syntax_variants_are_accepted(self, reply, header, expected):
        """a result alias or a spacing slip leaves the meaning unchanged (0 tables have names that differ only by spacing)."""

        query = parse_sql(reply, header)
        assert query == expected

    def test_count_star_uses_first_column(self):
        """COUNT(*) counts rows, the same answer as counting any column, so it maps to column 0."""

        reply = """SELECT COUNT(*) FROM table WHERE "Nationality" = 'Canada'"""
        query = parse_sql(reply, RAPTORS)
        assert query == {"sel": 0, "agg": 3, "conds": [[2, 0, "Canada"]]}

    @pytest.mark.parametrize("reply, header, expected", [
        pytest.param("""SELECT "Acquired From" FROM table WHERE "Musical guest and song" = 'x' AND "1 Euro =" > 2""", TRICKY,
                     {"sel": 0, "agg": 0, "conds": [[1, 0, "x"], [2, 1, "2"]]},
                     id="names containing from, and, ="),
        pytest.param("""SELECT "Player" FROM table WHERE "School/Club Team" = 'Colorado and Southern'""", RAPTORS,
                     {"sel": 0, "agg": 0, "conds": [[5, 0, "Colorado and Southern"]]},
                     id="value containing and"),
    ])
    def test_keywords_inside_quotes_do_not_split(self, reply, header, expected):
        """FROM, AND and operators only count outside quotes (63, 148 and 34 names, 275 values contain them)."""

        query = parse_sql(reply, header)
        assert query == expected

    def test_unknown_column_raises(self):
        """a column that isn't in the table is a model error, counted as unparseable rather than guessed."""

        reply = """SELECT "Points" FROM table"""
        with pytest.raises(ValueError):
            parse_sql(reply, RAPTORS)

    @pytest.mark.parametrize("reply", [
        pytest.param("""SELECT "Player" FROM table ORDER BY "No." DESC LIMIT 1""", id="ORDER BY and LIMIT"),
        pytest.param("""SELECT "Player" FROM table WHERE "No." = 5 OR "No." = 6""", id="OR"),
        pytest.param("""SELECT "Player" FROM table WHERE "No." >= 5""", id=">= operator"),
    ])
    def test_sql_wikisql_cannot_express_is_rejected(self, reply):
        """dropping a clause WikiSQL has no slot for would silently change the query, so it's an error instead."""

        with pytest.raises(ValueError):
            parse_sql(reply, RAPTORS)


@pytest.mark.skipif(not (REPO / "data" / "wikisql" / "raw" / "train.jsonl").exists(),
                    reason="run `uv run python scripts/setup_data.py` first")
class TestRoundTrip:
    """parse_sql(to_sql(query)) -> the same query, checked with the official exact-match definition."""

    def test_every_training_query_survives(self):
        """converting to SQL and back loses nothing, so the parser alone can never cost a method accuracy."""

        examples = connect_questions_to_table("train")
        failures = []
        for example in examples:
            header = example["table"]["header"]
            sql = to_sql(example["sql"], header)
            try:
                same = Query.from_dict(parse_sql(sql, header)) == Query.from_dict(example["sql"])
            except ValueError:
                same = False
            if not same:
                failures.append(sql)
        assert not failures, f"{len(failures)} of {len(examples)} queries changed, e.g. {failures[:3]}"
