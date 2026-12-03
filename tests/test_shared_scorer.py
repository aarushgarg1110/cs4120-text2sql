"""Tests for shared_scorer.py: grading one prediction against its gold query."""
from text2sql.shared_scorer import ERROR_PARTS, error_part

# dev question 0's gold query: SELECT Position WHERE School/Club Team = 'Butler CC (KS)'
GOLD = {"sel": 3, "agg": 0, "conds": [[5, 0, "Butler CC (KS)"]]}
# a two-condition gold query: SELECT col 0 WHERE col 1 = 'Smith' AND col 2 > 1990
TWO_CONDITIONS = {"sel": 0, "agg": 0, "conds": [[1, 0, "Smith"], [2, 1, 1990]]}


def predict(sel: int = 3, agg: int = 0, conds: list | None = None) -> dict:
    """A prediction in the shared format, the same as GOLD unless a part is given."""
    return {"query": {"sel": sel, "agg": agg, "conds": GOLD["conds"] if conds is None else conds}}


class TestErrorPart:
    """error_part(prediction, gold_sql) -> the first wrong part of the query, or None when it matches."""

    def test_wrong_select_column(self):
        """selecting another column is a select error."""

        assert error_part(predict(sel=2), GOLD) == "select column"

    def test_wrong_aggregation(self):
        """the right column with COUNT instead of no aggregation is an aggregation error."""

        assert error_part(predict(agg=3), GOLD) == "aggregation"

    def test_wrong_number_of_conditions(self):
        """dropping the WHERE condition is a condition-count error."""

        assert error_part(predict(conds=[]), GOLD) == "number of conditions"

    def test_wrong_condition_column(self):
        """the same value tested on another column is a condition-column error."""

        assert error_part(predict(conds=[[4, 0, "Butler CC (KS)"]]), GOLD) == "condition column"

    def test_wrong_operator(self):
        """the right column and value with > instead of = is an operator error."""

        assert error_part(predict(conds=[[5, 1, "Butler CC (KS)"]]), GOLD) == "operator"

    def test_wrong_value(self):
        """everything right except the value is a value error."""

        assert error_part(predict(conds=[[5, 0, "Butler"]]), GOLD) == "value"

    def test_first_wrong_part_is_named(self):
        """wrong select and wrong aggregation together count as a select error, the first part checked."""

        assert error_part(predict(sel=2, agg=3), GOLD) == "select column"

    def test_reordered_conditions_match(self):
        """conditions in another order are the same query, as WikiSQL's own comparison treats them."""

        prediction = {"query": {**TWO_CONDITIONS, "conds": TWO_CONDITIONS["conds"][::-1]}}
        assert error_part(prediction, TWO_CONDITIONS) is None

    def test_value_case_does_not_matter(self):
        """'butler cc (ks)' matches 'Butler CC (KS)', since WikiSQL compares values in lower case."""

        assert error_part(predict(conds=[[5, 0, "butler cc (ks)"]]), GOLD) is None

    def test_unparseable_prediction(self):
        """a reply that never became a query is unparseable."""

        assert error_part({"error": "no SELECT in the reply"}, GOLD) == "unparseable"

    def test_every_answer_is_a_listed_part(self):
        """each error part returned is in ERROR_PARTS, the order tallies are printed in."""

        predictions = [predict(sel=2), predict(agg=3), predict(conds=[]), predict(conds=[[4, 0, "Butler CC (KS)"]]),
                       predict(conds=[[5, 1, "Butler CC (KS)"]]), predict(conds=[[5, 0, "Butler"]]), {"error": "x"}]
        assert [error_part(p, GOLD) for p in predictions] == ERROR_PARTS
