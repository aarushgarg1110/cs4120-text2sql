"""Peak memory of KNN's own data, measured the way the GPU methods measure theirs; writes outputs/analysis/knn_memory.csv.

    uv run python scripts/knn_memory.py                      # the final version (v4) at every training size

LFM2.5 and the seq2seq models report torch.cuda.max_memory_allocated(): the most memory their own tensors held at
once, without the CUDA runtime or Python itself. run_knn.py's peak_memory_gb is the whole process's peak RAM
(Python, every library, spaCy, the loaded data). This script counts what KNN itself allocates instead, with
tracemalloc: the peak while training, then the peak while answering every test question (with the trained model
still in memory, as the GPU numbers keep the weights). tracemalloc slows Python down about 2x, so times stay those
of run_knn.py. Each training size runs in its own process, so the lemma cache starts empty, as in run_knn.py.
"""
import argparse
import csv
import json
import subprocess
import sys
import tracemalloc
from pathlib import Path

from run_knn import TRAIN_SETS, VARIANTS
from text2sql.methods.knn.knn import run_predict, run_train
from text2sql.outputs import OUTPUTS
from text2sql.subsets import load_subset

FINAL = "v4_small_fixes"
OUT = OUTPUTS / "analysis" / "knn_memory.csv"
COLUMNS = ["model", "training questions", "templates", "train peak MB", "answer peak MB"]


def measure(train_set: str) -> dict:
    """Train the final version on one training set and answer the test set, under tracemalloc.

    :param train_set: e.g. "train1k" or "trainfull"
    :return: one row of COLUMNS
    """
    training_questions, test_questions = load_subset(train_set), load_subset("testfull")
    settings = VARIANTS[FINAL]

    tracemalloc.start()
    model = run_train(training_questions, settings)
    train_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.reset_peak()
    run_predict(test_questions, *model, settings)
    answer_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    return {"model": f"knn_{FINAL}_{train_set}", "training questions": len(training_questions),
            "templates": len(model[2]), "train peak MB": round(train_peak / 2**20, 1),
            "answer peak MB": round(answer_peak / 2**20, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--one", choices=TRAIN_SETS, help="measure one training set and print its row (used internally)")
    args = parser.parse_args()

    if args.one:
        print(json.dumps(measure(args.one)))
        return

    rows = []
    for train_set in TRAIN_SETS:
        result = subprocess.run([sys.executable, __file__, "--one", train_set], capture_output=True, text=True, check=True)
        rows.append(json.loads(result.stdout.strip().splitlines()[-1]))
        print(rows[-1], flush=True)

    with open(OUT, "w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
