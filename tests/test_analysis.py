"""Tests for analysis.py: per-question analysis of saved runs."""
import json
from pathlib import Path

import pytest

from text2sql.analysis import any_correct, grade_questions, load_candidates, load_run, paired_test
from text2sql.load_data import connect_questions_to_table

REPO = Path(__file__).resolve().parents[1]
needs_data = pytest.mark.skipif(not (REPO / "data" / "wikisql" / "raw" / "dev.db").exists(),
                                reason="run `uv run python scripts/setup_data.py` first")

# one parseable prediction (dev question 0's gold query) and one that never became a query
PREDICTIONS = [{"query": {"sel": 3, "agg": 0, "conds": [[5, 0, "Butler CC (KS)"]]}}, {"error": "no SELECT in the reply"}]
# dev question 0 asked about a school that isn't in its table: valid SQL that returns nothing
WRONG_VALUE = {"query": {"sel": 3, "agg": 0, "conds": [[5, 0, "no such school"]]}}
# two questions' beam replies, best first
CANDIDATES = [[PREDICTIONS[0], PREDICTIONS[1]], [PREDICTIONS[1]]]


def write_run(root, model, evaluation, metrics, predictions):
    """A fake saved evaluation under root/runs/<model>/<evaluation>/, the layout run_lfm.py writes."""
    folder = root / "runs" / model / evaluation
    folder.mkdir(parents=True)
    (folder / "metrics.json").write_text(json.dumps(metrics))
    (folder / "predictions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in predictions))
    return folder


def write_beam_run(root, model, evaluation, n, rows):
    """A fake beam evaluation: metrics.json with n, and candidates.jsonl with each question's replies."""
    folder = root / "runs" / model / evaluation
    folder.mkdir(parents=True)
    (folder / "metrics.json").write_text(json.dumps({"n": n}))
    (folder / "candidates.jsonl").write_text("".join(json.dumps({"question": "q", "replies": [], "predictions": r}) + "\n" for r in rows))
    return folder


class TestLoadRun:
    """load_run(model, evaluation) -> (metrics, predictions) from outputs/runs/<model>/<evaluation>/."""

    def test_returns_metrics_and_predictions_in_order(self, tmp_path, monkeypatch):
        """the metrics come back as a dict and the predictions in file order."""
        monkeypatch.setattr("text2sql.outputs.OUTPUTS", tmp_path)

        write_run(tmp_path, "m", "devfull", {"n": 2, "ex_accuracy": 0.5}, PREDICTIONS)
        metrics, predictions = load_run("m", "devfull")
        assert metrics == {"n": 2, "ex_accuracy": 0.5}
        assert predictions == PREDICTIONS

    def test_partly_written_predictions_are_refused(self, tmp_path, monkeypatch):
        """a predictions file shorter than metrics' n, like a half-synced copy, raises instead of scoring fewer questions."""
        monkeypatch.setattr("text2sql.outputs.OUTPUTS", tmp_path)

        write_run(tmp_path, "m", "devfull", {"n": 2}, PREDICTIONS[:1])
        with pytest.raises(ValueError, match="devfull"):
            load_run("m", "devfull")

    def test_missing_evaluation_raises(self, tmp_path, monkeypatch):
        """an evaluation that was never run is an error, not an empty result."""
        monkeypatch.setattr("text2sql.outputs.OUTPUTS", tmp_path)

        with pytest.raises(FileNotFoundError):
            load_run("m", "testfull")

    def test_reads_a_committed_run(self):
        """the final model's committed test predictions load whole."""

        metrics, predictions = load_run("lfm_v2_lora_trainfull", "testfull")
        assert metrics["subset"] == "testfull"
        assert len(predictions) == 15878


@pytest.fixture(scope="module")
def dev():
    """The dev questions with their tables attached, loaded once for this file."""
    return connect_questions_to_table("dev")


@needs_data
class TestGradeQuestions:
    """grade_questions(questions, predictions, split) -> one row per question: execution, exact, error_part, aggregation, conditions."""

    def test_gold_queries_are_all_right(self, dev):
        """each question's own gold query is right by execution and exact match, with no error part."""

        questions = dev[:3]
        table = grade_questions(questions, [{"query": q["sql"]} for q in questions], "dev")
        assert len(table) == 3
        assert table["execution"].all() and table["exact"].all()
        assert table["error_part"].isna().all()

    def test_wrong_value_is_named(self, dev):
        """dev question 0 with a school that isn't in the table returns nothing and is a value error."""

        table = grade_questions(dev[:1], [WRONG_VALUE], "dev")
        assert table.loc[0, ["execution", "exact", "error_part"]].tolist() == [False, False, "value"]

    def test_unparseable_prediction(self, dev):
        """a reply that never became a query is wrong both ways and unparseable."""

        table = grade_questions(dev[:1], [{"error": "no SELECT in the reply"}], "dev")
        assert table.loc[0, ["execution", "exact", "error_part"]].tolist() == [False, False, "unparseable"]

    def test_type_columns_come_from_gold(self, dev):
        """aggregation and conditions describe the question's gold query, whatever the prediction did."""

        table = grade_questions(dev[:1], [{"error": "no SELECT in the reply"}], "dev")
        assert table.loc[0, ["aggregation", "conditions"]].tolist() == ["none", 1]

    def test_mismatched_lengths_raise(self, dev):
        """two questions with one prediction is a mistake upstream, not something to grade."""

        with pytest.raises(ValueError):
            grade_questions(dev[:2], [{"error": "no SELECT in the reply"}], "dev")


class TestPairedTest:
    """paired_test(before, after) -> {"fixed", "broke", "net", "p"}: an exact sign test on the questions two runs disagree on."""

    def test_counts_fixed_and_broken(self):
        """a question goes wrong -> right (fixed) or right -> wrong (broke); questions both runs agree on don't count."""

        result = paired_test([False, False, True, True], [True, True, True, False])
        assert (result["fixed"], result["broke"], result["net"]) == (2, 1, 1)

    def test_one_sided_disagreements_are_unlikely_by_chance(self):
        """10 fixed and 0 broken: coin flips give a split that lopsided with p = 2 x 0.5^10."""

        before, after = [False] * 10 + [True] * 5, [True] * 15
        assert paired_test(before, after)["p"] == pytest.approx(2 * 0.5 ** 10)

    def test_identical_runs_have_p_one(self):
        """no disagreements means no evidence either way."""

        assert paired_test([True, False], [True, False]) == {"fixed": 0, "broke": 0, "net": 0, "p": 1.0}

    def test_different_lengths_raise(self):
        """runs on different question sets can't be paired."""

        with pytest.raises(ValueError):
            paired_test([True], [True, False])

    @needs_data
    def test_conv_lora_gain_is_noise(self, dev):
        """the conv-layer ablation on dev: 137 fixed, 117 broken, p = 0.23, as reported from notebook 1b."""

        default = grade_questions(dev, load_run("lfm_v2_lora_trainfull", "devfull")[1], "dev")
        conv = grade_questions(dev, load_run("lfm_v2_lora_conv_trainfull", "devfull")[1], "dev")
        result = paired_test(default["execution"], conv["execution"])
        assert (result["fixed"], result["broke"]) == (137, 117)
        assert round(result["p"], 2) == 0.23


class TestLoadCandidates:
    """load_candidates(model, evaluation) -> per question, its beam replies as predictions, best first."""

    def test_returns_each_questions_replies(self, tmp_path, monkeypatch):
        """each question's replies come back as a list, in beam order."""
        monkeypatch.setattr("text2sql.outputs.OUTPUTS", tmp_path)

        write_beam_run(tmp_path, "m", "devfull_beam5", 2, CANDIDATES)
        assert load_candidates("m", "devfull_beam5") == CANDIDATES

    def test_partly_written_candidates_are_refused(self, tmp_path, monkeypatch):
        """fewer candidate lines than metrics' n raises, like a partly written predictions file."""
        monkeypatch.setattr("text2sql.outputs.OUTPUTS", tmp_path)

        write_beam_run(tmp_path, "m", "devfull_beam5", 2, CANDIDATES[:1])
        with pytest.raises(ValueError, match="beam5"):
            load_candidates("m", "devfull_beam5")

    def test_reads_a_committed_beam_run(self):
        """the final model's committed test beam run has 5 replies for each of the 15,878 questions."""

        candidates = load_candidates("lfm_v2_lora_trainfull", "testfull_beam5")
        assert len(candidates) == 15878
        assert all(len(replies) == 5 for replies in candidates)


@needs_data
class TestAnyCorrect:
    """any_correct(questions, candidates, split) -> per question, whether any of its beam replies returns the gold answer."""

    def test_a_lower_ranked_right_reply_counts(self, dev):
        """the top reply is wrong but the second returns the gold answer, so the question counts as reachable."""

        assert any_correct(dev[:1], [[WRONG_VALUE, {"query": dev[0]["sql"]}]], "dev") == [True]

    def test_no_right_reply(self, dev):
        """a wrong reply and an unparseable one leave nothing for a rule to pick."""

        assert any_correct(dev[:1], [[WRONG_VALUE, {"error": "no SELECT in the reply"}]], "dev") == [False]

    def test_mismatched_lengths_raise(self, dev):
        """two questions with one candidate list is a mistake upstream."""

        with pytest.raises(ValueError):
            any_correct(dev[:2], [[WRONG_VALUE]], "dev")
