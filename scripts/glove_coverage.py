"""
GloVe coverage of column-name tokens 
saves to outputs/glove_coverage.md


"""

#uv run python scripts/glove_coverage.py
import sys
from collections import Counter
from pathlib import Path

from text2sql.load_data import load_tables
from text2sql.methods.seq2seq.LSTM_data_prep import glove_path, tokenize

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs" / "glove_coverage.md"
SPLITS = ["train", "dev", "test"]
TOP_MISSING = 10


def load_glove_words():
    """Just the words in the GloVe file (the first field of each line), not the vectors."""
    with open(glove_path, encoding="utf8") as f:
        return {line.split(" ", 1)[0] for line in f}


def column_token_counts(split):
    """How often each token appears across the column names of every table in the split."""
    counts = Counter()
    for table in load_tables(split).values():
        for column_name in table["header"]:
            counts.update(tokenize(column_name))
    return counts


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # PowerShell defaults to cp1252, which can't print symbols like √
    glove_words = load_glove_words()

    coverage_rows, missing_rows, test_pct = [], [], None
    for split in SPLITS:
        counts = column_token_counts(split)
        tokens = sum(counts.values())
        pct_tokens = 100 * sum(n for word, n in counts.items() if word in glove_words) / tokens
        pct_distinct = 100 * sum(word in glove_words for word in counts) / len(counts)
        coverage_rows.append([split, f"{tokens:,}", f"{pct_tokens:.1f}", f"{len(counts):,}", f"{pct_distinct:.1f}"])

        missing = [(word, n) for word, n in counts.most_common() if word not in glove_words][:TOP_MISSING]
        missing_rows.append([split, ", ".join(f"{word} ({n:,})" for word, n in missing)])
        if split == "test":
            test_pct = pct_tokens

    report = "\n\n".join([
        "# GloVe coverage of column names",
        f"GloVe file: {Path(glove_path).name} ({len(glove_words):,} words). "

        f"**{test_pct:.1f}% of test column-name tokens are in GloVe.**",
        "## Coverage per split",
        markdown_table(["split", "column-name tokens", "% in GloVe", "distinct tokens", "% distinct in GloVe"],
                       coverage_rows),
        f"## {TOP_MISSING} most common tokens missing from GloVe (count)",
        markdown_table(["split", "missing tokens"], missing_rows),
    ])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(report + "\n", encoding="utf8")
    print(report)
    print(f"\nSaved to {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
