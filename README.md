# CS4120 Text-to-SQL

Final project for CS4120 (Natural Language Processing), Fall 2026. We translate natural-language questions into SQL on WikiSQL and compare three methods: KNN templates, a seq2seq model trained from scratch, and a fine-tuned LFM2.5-1.2B.

Team: Aarush Garg, Mokkh (Mike) Mitsuntisuk, Katrina Qiu, Alexander Schinkmann-Bonias

## Setup

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Clone and install. uv installs Python 3.12 and the exact package versions in `uv.lock`:
   ```
    git clone https://github.com/aarushgarg1110/cs4120-text2sql.git
    cd cs4120-text2sql
    uv sync
   ```
3. Unpack the data:
   ```
    uv run python scripts/setup_data.py
   ```

Run code with `uv run python ...`, or select `.venv` as the kernel for notebooks in VS Code or Jupyter.

### Colab (LLM fine-tuning only)

The Unsloth packages need an NVIDIA GPU, so they install only on Linux:

```
pip install uv
uv sync --group gpu
```

## Data

`data/wikisql/` holds the original [WikiSQL](https://github.com/salesforce/WikiSQL) release (Zhong et al., 2017), licensed under BSD 3-Clause (see `data/wikisql/LICENSE`). We use its official train/dev/test splits.

## Shared subsets and evaluation

Every method trains and evaluates on the same questions. Subsets in `data/subsets/` store line numbers into a split, taken from one seeded shuffle, so `train1k` ⊂ `train5k` ⊂ `train20k`.

```python
from text2sql.subsets import load_subset
examples = load_subset("train5k")   # by name, from any folder; each example has its table attached
```

The full training set is `connect_questions_to_table("train")`. To add a subset, add one line to `SUBSETS` in `src/text2sql/subsets.py` and run `uv run python scripts/make_subsets.py`.

| Set | Use it for |
|---|---|
| `dev500` | debugging and quick comparisons |
| `devfull` (8,421) | every number in the report: learning curves, decoding, choosing a configuration |
| `testfull` (15,878) | once per method, with its final configuration |

Learning curves use `train1k`, `train5k`, `train20k` and the full training set.

Predictions are one JSON line per question, in subset order: `{"query": {"sel": ..., "agg": ..., "conds": [...]}}`, or `{"error": "..."}` when a method can't produce a query, which counts as wrong. Dataset statistics: `uv run python scripts/data_stats.py` (writes `outputs/data_stats.md`).

For execution-guided decoding, `choose(candidates, table_id, split, rule)` in `src/text2sql/execution.py` returns the best-ranked candidate that runs, under one of the rules in `RULES`.

## KNN

KNN doesn't need any downloads and runs on laptop's CPU, no GPU. 

Importantly: `scripts/run_knn.py` trains and scores any version on any training set. 

To rerun every version on dev (default eval-sets are dev and dev500): `uv run python scripts/run_knn.py --variants all --train-sets all`. 

If you want to run the final version on test (one train set per run b/c of timing fairness): `uv run python scripts/run_knn.py --train-sets trainfull --eval-sets test`. 

To reproduce KNN's tables and figures, run `notebooks/knn_analysis.ipynb` with the `.venv` kernel.

## Seq2seq

The LSTM and the Transformer use GloVe 6B 300d vectors, which are too big to be put directly into the repo. Please download zip file from https://nlp.stanford.edu/data/glove.6B.zip and put `glove.6B.300d.txt` into `data/glove/`. 

`notebooks/seq2seq_runs.ipynb` trains and scores every seq2seq run on a Colab T4 GPU. To reproduce tables and figures for seq2seq run `uv run python scripts/seq2seq_analysis.py`.

## Outputs

Every run writes under `outputs/`. Commit metrics and predictions, so anyone can compare methods question by question without rerunning them. Model weights, checkpoints and logs stay out of git.

| Method | Where results go |
|---|---|
| KNN | `outputs/knn_week4_and_up/metrics/knn_<variant>_<train_set>_<eval_set>.json` and `outputs/knn_week4_and_up/predictions/knn_<variant>_<train_set>_<eval_set>.jsonl`, all from `scripts/run_knn.py` (every version on dev: `uv run python scripts/run_knn.py --variants all --train-sets all`; final test runs, one train set per run so the timing is clean: `uv run python scripts/run_knn.py --train-sets trainfull --eval-sets test`) |
| seq2seq | one folder per model, same as LFM2.5: `outputs/runs/<model>/<set>/` holds `metrics.json` and `predictions.jsonl`, and `outputs/runs/<model>/train/metrics.json` describes the training run |
| LFM2.5 | one folder per model: `outputs/runs/<model>/<set>/` holds `metrics.json`, `predictions.jsonl` and `raw.jsonl` (the model's replies), and `outputs/runs/<model>/train/metrics.json` describes the training run |

The flat `outputs/metrics/` and `outputs/predictions/` folders hold the weeks 2-3 KNN runs (v0 and v1) and are kept for history; new KNN runs go under `outputs/knn_week4_and_up/`.

Name runs so the file says what produced it, e.g. `knn_v4_small_fixes_trainfull_test.json`. The full dev and test sets are `dev` and `test` in KNN's files and `devfull` and `testfull` in `runs/`. `shared_scorer` and the official `evaluate.py` give identical scores (checked on all six LFM dev runs), so use either.
