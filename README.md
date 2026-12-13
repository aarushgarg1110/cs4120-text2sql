# CS4120 Text-to-SQL

Final project for CS4120 (Natural Language Processing), Fall 2026. We translate natural-language questions into SQL on WikiSQL and compare three methods: KNN templates, two seq2seq models trained from scratch (an LSTM and a Transformer), and a fine-tuned LFM2.5-1.2B.

Team: Aarush Garg, Mokkh (Mike) Mitsuntisuk, Katrina Qiu, Alexander Schinkmann-Bonias

The fine-tuned LoRA adapters are on Hugging Face: [aaru1011/lfm2.5-1.2b-wikisql-lora](https://huggingface.co/aaru1011/lfm2.5-1.2b-wikisql-lora).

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

Run code with `uv run python ...`. For the notebooks, select `.venv` as the kernel in VS Code, or start Jupyter with `uv run --with jupyter jupyter lab`.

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

KNN needs no downloads and runs on a laptop CPU. `scripts/run_knn.py` trains and scores any version on any training set:

- every version on dev (the default eval sets are `dev500` and `dev`): `uv run python scripts/run_knn.py --variants all --train-sets all`
- the final version on test, one training set per command so the times are comparable: `uv run python scripts/run_knn.py --train-sets trainfull --eval-sets test`

KNN's tables and figures: run `notebooks/knn_analysis.ipynb` with the `.venv` kernel.

## Seq2seq

The LSTM and the Transformer use GloVe 6B 300d vectors, which are too big for the repo: download https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip (the Stanford NLP group's copy, the one `notebooks/seq2seq_runs.ipynb` downloads) and put `glove.6B.300d.txt` in `data/glove/`.

`notebooks/seq2seq_runs.ipynb` trains and scores every seq2seq run on a Colab T4 GPU. Seq2seq's tables and figures: `uv run python scripts/seq2seq_analysis.py`.

## LFM2.5

Fine-tuning needs an NVIDIA GPU; every reported run used a Colab T4 (see Colab above). The notebooks run the scripts in order:

| Notebook | What it runs |
|---|---|
| `notebooks/lfm_1_runs.ipynb` | the 0-shot and 3-shot baselines, and LoRA on `train1k`, `train5k`, `train20k` and all of train |
| `notebooks/lfm_1b_ablations.ipynb` | LoRA on the convolution layers too, and greedy vs. beam search vs. execution-guided decoding |
| `notebooks/lfm_1c_test.ipynb` | every reported model, once, on the test set |
| `notebooks/lfm_2_analysis.ipynb` | LFM2.5's tables and figures, from the committed outputs (no GPU needed) |

To skip training, download the five trained adapters into `outputs/runs/`, then evaluate one, e.g. the final setup on dev (beam search first, then the rule over its replies). Evaluation also runs without an NVIDIA GPU, at about 0.8 s per question on a Mac, so `--limit 20` checks the first 20 dev questions in under a minute (written to `outputs/smoke/`); drop it to run all of dev:

```
uv run hf download aaru1011/lfm2.5-1.2b-wikisql-lora --include "lfm_v2_*/adapter/*" --local-dir outputs/runs
uv run python scripts/run_lfm.py --prompt v2 --shots 0 --subset devfull --adapter lfm_v2_lora_trainfull --decoding beam5 --limit 20
uv run python scripts/run_lfm.py --prompt v2 --shots 0 --subset devfull --adapter lfm_v2_lora_trainfull --decoding beam5_skip_empty_equals --limit 20
```

## Comparing the methods

`notebooks/compare_methods.ipynb` builds every cross-method table and figure in the report from the committed outputs, with no GPU: main results, learning curves, accuracy by question type, cost, error types, and head-to-head tests. `uv run python scripts/knn_memory.py` measures KNN's own peak memory with `tracemalloc`, the counterpart of the GPU methods' `torch.cuda.max_memory_allocated`.

## Outputs

Every run writes under `outputs/`. Commit metrics and predictions, so anyone can compare methods question by question without rerunning them. Model weights, checkpoints and logs stay out of git.

| Method | Where results go |
|---|---|
| KNN | `outputs/knn_week4_and_up/metrics/knn_<variant>_<train_set>_<eval_set>.json` and `outputs/knn_week4_and_up/predictions/knn_<variant>_<train_set>_<eval_set>.jsonl`, all from `scripts/run_knn.py` (every version on dev: `uv run python scripts/run_knn.py --variants all --train-sets all`; final test runs, one train set per run so the timing is clean: `uv run python scripts/run_knn.py --train-sets trainfull --eval-sets test`) |
| seq2seq | one folder per model, same as LFM2.5: `outputs/runs/<model>/<set>/` holds `metrics.json` and `predictions.jsonl`, and `outputs/runs/<model>/train/metrics.json` describes the training run |
| LFM2.5 | one folder per model: `outputs/runs/<model>/<set>/` holds `metrics.json`, `predictions.jsonl` and `raw.jsonl` (the model's replies), and `outputs/runs/<model>/train/metrics.json` describes the training run |

The flat `outputs/metrics/` and `outputs/predictions/` folders hold the weeks 2-3 KNN runs (v0 and v1) and are kept for history; new KNN runs go under `outputs/knn_week4_and_up/`.

Name runs so the file says what produced it, e.g. `knn_v4_small_fixes_trainfull_test.json`. The full dev and test sets are `dev` and `test` in KNN's files and `devfull` and `testfull` in `runs/`. `shared_scorer` and the official `evaluate.py` give identical scores (checked on all six LFM dev runs and on KNN's final test run), so use either.
