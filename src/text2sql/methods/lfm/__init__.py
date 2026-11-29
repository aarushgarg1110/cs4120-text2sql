"""Method 3: LFM2.5-1.2B-Instruct, prompted and LoRA-fine-tuned to write SQL."""
import math

MODEL_NAME = "LiquidAI/LFM2.5-1.2B-Instruct"


def log(message: str) -> None:
    """Print one progress line for a reader, tagged so a notebook can show these lines and hide library noise.

    :param message: e.g. "step 63/625  loss 0.61  1m05s"
    """
    print(f"[lfm] {message}", flush=True)


def log_summary(title: str, rows: dict[str, object]) -> None:
    """Print a run's summary as tagged lines: the title, then one aligned item per line.

    :param title: e.g. "done:"
    :param rows: label -> value, e.g. {"execution": "47.2%", "exact match": "40.6%"}
    """
    log(title)
    width = max(len(label) for label in rows) + 2
    for label, value in rows.items():
        log(f"  {label:<{width}}{value}")


def format_duration(seconds: float) -> str:
    """A short, readable duration for progress lines.

    :param seconds: e.g. 65 or 6100
    :return: e.g. "1m05s" under an hour, "1h41m" from an hour on
    """
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{secs:02d}s"


class Progress:
    """When to report progress on work of a known size: once each time it passes another tenth.

    :param total: the size of the work, in steps or questions
    :param parts: how many reports to spread over it
    """

    def __init__(self, total: int, parts: int = 10):
        self.points = sorted({math.ceil(total * k / parts) for k in range(1, parts + 1)})

    def due(self, done: int) -> bool:
        """Whether to report now; points that one jump passed together count as one report.

        :param done: how much of the work is finished
        :return: True the first time done reaches a point not yet reported
        """
        reached = [point for point in self.points if point <= done]
        self.points = self.points[len(reached):]
        return bool(reached)
