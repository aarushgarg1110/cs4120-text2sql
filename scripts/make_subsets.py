"""Write the shared subset files to data/subsets/. Rerunning writes identical files."""
from text2sql.load_data import connect_questions_to_table
from text2sql.subsets import SEED, SUBSETS, make_subset, save_subset


def main() -> None:
    """Write one file per SUBSETS entry, e.g. data/subsets/train5k.json."""
    for name, (split, n) in SUBSETS.items():
        indices = make_subset(len(connect_questions_to_table(split)), n, seed=SEED)
        save_subset(name, split, indices, seed=SEED)
        print(f"wrote {name}.json: {n} of {split}")


if __name__ == "__main__":
    main()
