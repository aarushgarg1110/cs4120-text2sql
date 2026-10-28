"""Write the shared subset files to data/subsets/. Rerunning writes identical files."""
from pathlib import Path

from text2sql.load_data import connect_questions_to_table
from text2sql.subsets import SEED, SUBSETS, make_subset, save_subset

SUBSETS_DIR = Path(__file__).resolve().parents[1] / "data" / "subsets"


def main() -> None:
    for name, (split, n) in SUBSETS.items():
        indices = make_subset(len(connect_questions_to_table(split)), n, seed=SEED)
        save_subset(SUBSETS_DIR / f"{name}.json", split, indices, seed=SEED)
        print(f"wrote {name}.json: {n} of {split}")


if __name__ == "__main__":
    main()
