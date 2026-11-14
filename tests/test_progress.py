"""Tests for the progress helpers in methods/lfm/__init__.py: tagged lines, durations, and when to report."""
from text2sql.methods.lfm import Progress, format_duration, log, log_summary


class TestLog:
    """log(message) -> prints "[lfm] message", the only lines a notebook shows."""

    def test_line_is_tagged(self, capsys):
        """the tag lets a notebook keep these lines and hide library noise."""

        log("step 63/625")
        assert capsys.readouterr().out == "[lfm] step 63/625\n"


class TestLogSummary:
    """log_summary(title, rows) -> a tagged title line, then one aligned "label  value" line per row."""

    def test_one_item_per_line_with_aligned_values(self, capsys):
        """a summary reads down a column instead of across one long line."""

        log_summary("done:", {"execution": "47.2%", "exact match": "40.6%"})
        assert capsys.readouterr().out == ("[lfm] done:\n"
                                           "[lfm]   execution    47.2%\n"
                                           "[lfm]   exact match  40.6%\n")


class TestFormatDuration:
    """format_duration(seconds) -> "1m05s" under an hour, "1h41m" from an hour on."""

    def test_minutes_and_seconds(self):
        """a 65-second evaluation reads as minutes and seconds."""

        assert format_duration(65) == "1m05s"

    def test_hours_and_minutes(self):
        """a 1.7-hour training run drops the seconds."""

        assert format_duration(6100) == "1h41m"


class TestProgress:
    """Progress(total).due(done) -> True once each time the work passes another tenth of total."""

    def test_report_points_are_the_tenths(self):
        """625 steps report at 63, 125, 188, ...: each tenth rounded up to a whole step."""

        assert Progress(625).points == [63, 125, 188, 250, 313, 375, 438, 500, 563, 625]

    def test_short_work_reports_at_every_count(self):
        """3 batches cannot be split into tenths, so each one is reported once."""

        assert Progress(3).points == [1, 2, 3]

    def test_due_once_per_point(self):
        """reaching a point reports; staying short of the next one does not."""

        progress = Progress(625)
        assert [progress.due(done) for done in (62, 63, 64, 125)] == [False, True, False, True]

    def test_jumping_past_several_points_reports_once(self):
        """a resume or a big batch can skip tenths; one line covers them all."""

        progress = Progress(625)
        assert (progress.due(300), progress.due(310), progress.due(313)) == (True, False, True)
