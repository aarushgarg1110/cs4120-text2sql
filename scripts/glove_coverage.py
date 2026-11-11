from collections import Counter
from pathlib import Path

from text2sql.load_data import load_tables
from text2sql.methods.seq2seq.LSTM_data_prep import glove_path, tokenize

# uv run python scripts/glove_coverage.py
def main():
    glove_words = set()
    with open(glove_path, encoding="utf8") as f:
        for line in f:
            glove_words.add(line.split(" ", 1)[0])

    rows = []
    for split in ["train", "dev", "test"]:
        counts = Counter()
        for table in load_tables(split).values():
            for column_name in table["header"]:
                counts.update(tokenize(column_name))
        covered = sum(n for word, n in counts.items() if word in glove_words)
        covered_types = sum(1 for word in counts if word in glove_words)
        missing = [w for w, _ in counts.most_common() if w not in glove_words][:10]
        rows.append((split, sum(counts.values()), 100 * covered / sum(counts.values()),
                     len(counts), 100 * covered_types / len(counts), ", ".join(missing)))

    print("| split | column-name tokens | % in GloVe | distinct tokens | % distinct in GloVe | most common missing |")
    print("|---|---|---|---|---|---|")
    for split, tokens, pct, types, pct_types, missing in rows:
        print(f"| {split} | {tokens:,} | {pct:.1f} | {types:,} | {pct_types:.1f} | {missing} |")
    print(f"\nGloVe file: {Path(glove_path).name}, {len(glove_words):,} words")


if __name__ == "__main__":
    main()
