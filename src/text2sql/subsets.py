"""Fixed subsets of a WikiSQL split, saved as line numbers so every method uses the same questions.

WikiSQL questions have no IDs, so a question's line number in its split's file is its ID.
"""
import json
import random
from pathlib import Path

from text2sql.load_data import connect_questions_to_table

SUBSETS_DIR = Path(__file__).resolve().parents[2] / "data" / "subsets"
SEED = 0
# name -> (split, size). Each subset is a prefix of one seeded shuffle of its split,
# so dev500 ⊂ devfull and train1k ⊂ train5k ⊂ train20k ⊂ trainfull.
SUBSETS = {
    "dev500": ("dev", 500),
    "devfull": ("dev", 8421),
    "train1k": ("train", 1000),
    "train5k": ("train", 5000),
    "train20k": ("train", 20000),
    "trainfull": ("train", 56355),
    "testfull": ("test", 15878),
}


def make_subset(n_total: int, n: int, seed: int = SEED) -> list[int]:
    """n sorted line numbers from range(n_total); with the same seed, a smaller n is always inside a larger one.

    :param n_total: the number of questions in the split
    :param n: how many to keep
    :param seed: the shuffle's seed
    :return: n sorted line numbers
    :raises ValueError: if n is larger than the split
    """
    if n > n_total:
        raise ValueError(f"asked for {n} lines but the split has {n_total}")
    order = list(range(n_total))
    random.Random(seed).shuffle(order)
    return sorted(order[:n])


def save_subset(name: str, split: str, indices: list[int], seed: int) -> None:
    """Write the subset as JSON, recording which split and seed it came from.

    :param name: the subset's name, e.g. "train5k", written to SUBSETS_DIR/train5k.json
    :param split: "train", "dev" or "test"
    :param indices: the subset's line numbers
    :param seed: the seed that produced them
    """
    SUBSETS_DIR.mkdir(parents=True, exist_ok=True)
    record = {"split": split, "seed": seed, "n": len(indices), "indices": sorted(indices)}
    (SUBSETS_DIR / f"{name}.json").write_text(json.dumps(record) + "\n")


def load_subset(name: str) -> list[dict]:
    """The examples at the subset's line numbers, in file order, with their tables attached.

    :param name: a subset's name, e.g. "train5k"; works from any folder
    :return: WikiSQL examples, each with its table under "table"
    """
    record = json.loads((SUBSETS_DIR / f"{name}.json").read_text())
    examples = connect_questions_to_table(record["split"])
    return [examples[i] for i in record["indices"]]
