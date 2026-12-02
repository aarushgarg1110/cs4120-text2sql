"""Tests for subsets.py: fixed, shared subsets of a split, saved as line numbers."""
import json
from pathlib import Path

import pytest

from text2sql.load_data import connect_questions_to_table
from text2sql.subsets import SUBSETS, SUBSETS_DIR, load_subset, make_subset, save_subset

REPO = Path(__file__).resolve().parents[1]


class TestMakeSubset:
    """make_subset(n_total, n, seed=0) -> n sorted, unique line numbers in range(n_total)."""

    def test_same_seed_gives_same_subset(self):
        """a fixed seed makes the subset reproducible, so every method scores the same questions."""

        assert make_subset(8421, 500, seed=0) == make_subset(8421, 500, seed=0)

    def test_n_unique_sorted_indices_in_range(self):
        """exactly n different line numbers that exist in the split, in file order."""

        indices = make_subset(8421, 500)
        assert len(indices) == len(set(indices)) == 500
        assert indices == sorted(indices)
        assert 0 <= indices[0] and indices[-1] < 8421

    def test_smaller_subsets_are_nested_in_larger_ones(self):
        """1k is inside 5k is inside 20k, so a learning curve changes only by adding examples."""

        small, medium, large = (set(make_subset(56355, n)) for n in (1000, 5000, 20000))
        assert small <= medium <= large


class TestSaveAndLoadSubset:
    """save_subset(name, split, indices, seed) writes JSON; load_subset(name) -> the examples at those lines."""

    def test_saved_file_records_how_it_was_made(self, tmp_path, monkeypatch):
        """the file says which split, seed and size it is, so anyone can check or remake it."""
        monkeypatch.setattr("text2sql.subsets.SUBSETS_DIR", tmp_path)

        save_subset("dev3", "dev", [5, 1, 3], seed=7)
        assert json.loads((tmp_path / "dev3.json").read_text()) == {"split": "dev", "seed": 7, "n": 3, "indices": [1, 3, 5]}

    @pytest.mark.skipif(not (REPO / "data" / "wikisql" / "raw" / "dev.jsonl").exists(),
                        reason="run `uv run python scripts/setup_data.py` first")
    def test_load_returns_the_examples_at_those_lines(self, tmp_path, monkeypatch):
        """loading gives exactly those questions, in file order, with their tables attached."""
        monkeypatch.setattr("text2sql.subsets.SUBSETS_DIR", tmp_path)

        save_subset("dev3", "dev", [0, 2, 4], seed=0)
        examples = load_subset("dev3")
        dev = connect_questions_to_table("dev")
        assert examples == [dev[0], dev[2], dev[4]]


class TestCommittedSubsets:
    """data/subsets/<name>.json for each entry in SUBSETS: the shared files every method loads."""

    @pytest.mark.skipif(not (REPO / "data" / "wikisql" / "raw" / "train.jsonl").exists(),
                        reason="run `uv run python scripts/setup_data.py` first")
    @pytest.mark.parametrize("name", SUBSETS)
    def test_file_matches_the_code(self, name):
        """the committed file is exactly what make_subset gives, so the files and the code can't drift apart."""

        split, n = SUBSETS[name]
        record = json.loads((SUBSETS_DIR / f"{name}.json").read_text())
        n_total = len(connect_questions_to_table(split))
        assert record == {"split": split, "seed": 0, "n": n, "indices": make_subset(n_total, n, seed=0)}

    @pytest.mark.skipif(not (REPO / "data" / "wikisql" / "raw" / "train.jsonl").exists(),
                        reason="run `uv run python scripts/setup_data.py` first")
    @pytest.mark.parametrize("name", [name for name in SUBSETS if name.endswith("full")])
    def test_full_subsets_cover_their_whole_split(self, name):
        """a *full subset is every line of its split, so no method silently scores fewer questions."""

        split, n = SUBSETS[name]
        assert n == len(connect_questions_to_table(split))

    def test_training_subsets_are_nested(self):
        """train1k is inside train5k is inside train20k, so the learning curve only ever adds examples."""

        small, medium, large = (set(json.loads((SUBSETS_DIR / f"train{k}k.json").read_text())["indices"])
                                for k in (1, 5, 20))
        assert small <= medium <= large
