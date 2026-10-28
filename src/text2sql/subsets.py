"""Fixed subsets of a WikiSQL split, saved as line numbers so every method uses the same questions."""
import json
import random
from pathlib import Path

from text2sql.load_data import connect_questions_to_table

SEED = 0
# name -> (split, size). Each subset is a prefix of one seeded shuffle of its split, so train1k ⊂ train5k ⊂ train20k.
SUBSETS = {
    "dev500": ("dev", 500),
    "train1k": ("train", 1000),
    "train5k": ("train", 5000),
    "train20k": ("train", 20000),
}

def make_subset(n_total: int, n: int, seed: int = 0) -> list[int]:
    """n sorted line numbers from range(n_total); with the same seed, a smaller n is always inside a larger one."""
    if n > n_total:
        raise ValueError(f"asked for {n} lines but the split has {n_total}")
    order = list(range(n_total))
    random.Random(seed).shuffle(order)
    return sorted(order[:n])


def save_subset(path: str | Path, split: str, indices: list[int], seed: int) -> None:
    """Write the subset as JSON, recording which split and seed it came from."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"split": split, "seed": seed, "n": len(indices), "indices": sorted(indices)}
    path.write_text(json.dumps(record) + "\n")


def load_subset(path: str | Path) -> list[dict]:
    """The examples at the subset's line numbers, in file order, with their tables attached."""
    record = json.loads(Path(path).read_text())
    examples = connect_questions_to_table(record["split"])
    return [examples[i] for i in record["indices"]]
