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
