"""Train the Transformer encoder-decoder with the shared seq2seq loop (LSTM_train.py) and score it with the
official evaluator
Outputs go to outputs/runs

    uv run python scripts/train_transformer.py                                   GloVe, warmup, full train set
    (warmup: the first 10% of training by default, ramping up to --lr 5e-4; --warmup N or --warmup 0 to change it)
    uv run python scripts/train_transformer.py --train-subset train5k
    uv run python scripts/train_transformer.py --limit 200 --max-epoch 2         quick smoke run (outputs/smoke/)

Week 4 comparisons:
    uv run python scripts/train_transformer.py --train-subset train20k --freeze           frozen GloVe
    uv run python scripts/train_transformer.py --train-subset train20k --no-projection    d_model 300, 6 heads
    uv run python scripts/train_transformer.py --train-subset train20k --no-glove         random embeddings
    uv run python scripts/train_transformer.py --copy-mode cross_attention
"""
import argparse
import warnings

import torch

from text2sql.methods.seq2seq.LSTM_data_prep import make_glove_matrix
from text2sql.methods.seq2seq.LSTM_train import BATCH_SIZE, add_training_arguments, load_data, set_seed, train_and_evaluate
from text2sql.methods.seq2seq.transformer import COPY_MODES, TransformerSeq2Seq, warmup_schedule

# ignore warning
warnings.filterwarnings("ignore", message="The PyTorch API of nested tensors")


def run_name(args, d_model):
    """e.g. transformer_trainfull, transformer_train20k_frozen_d300"""
    parts = ["transformer", args.train_subset]
    if args.no_glove:
        parts.append("random")
    if args.freeze:
        parts.append("frozen")
    if args.no_projection or d_model != 256:
        parts.append(f"d{d_model}")
    if args.copy_mode != "pointer":
        parts.append(args.copy_mode)
    return "_".join(parts)


def main():
    parser = argparse.ArgumentParser(description="Train the Transformer and score it with the official evaluator")
    add_training_arguments(parser)
    parser.add_argument("--no-glove", action="store_true", help="random embeddings instead of GloVe")
    parser.add_argument("--freeze", action="store_true", help="keep the embeddings fixed")
    parser.add_argument("--no-projection", action="store_true",
                        help="feed the 300-d embeddings straight in: sets d_model 300 and 6 heads")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dim-feedforward", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--copy-mode", choices=COPY_MODES, default="pointer")
    parser.add_argument("--warmup", type=int, default=None,
                        help="warmup steps (default: the first 10%% of max-epoch's steps; 0 = no warmup, fixed --lr)")
    parser.add_argument("--lr", type=float, default=5e-4, help="peak learning rate (the fixed rate with --warmup 0)")
    parser.add_argument("--clip-norm", type=float, default=1.0)
    args = parser.parse_args()
    set_seed()

    vocab, train_examples, eval_questions = load_data(args.train_subset, args.eval_subset, args.limit)
    d_model, nhead = (300, 6) if args.no_projection else (args.d_model, args.nhead)

    # config = the constructor's arguments (minus the GloVe matrix), saved with the checkpoint to rebuild the model
    config = {"vocab_size": len(vocab), "d_model": d_model, "nhead": nhead, "num_layers": args.layers,
              "dim_feedforward": args.dim_feedforward, "dropout": args.dropout,
              "freeze_embeddings": args.freeze, "use_projection": not args.no_projection,
              "copy_mode": args.copy_mode}
    glove = None if args.no_glove else make_glove_matrix(vocab)
    model = TransformerSeq2Seq(glove_matrix=glove, **config)

    # warmup scales with the run: by default the first 10% of the steps max_epoch epochs would take,
    # so a small subset (few steps per epoch) still finishes warming up early in training
    steps_per_epoch = (len(train_examples) + BATCH_SIZE - 1) // BATCH_SIZE
    warmup = args.warmup if args.warmup is not None else max(1, round(0.1 * steps_per_epoch * args.max_epoch))

    if warmup > 0:
        # betas and eps from The Annotated Transformer; the schedule ramps up to --lr, then decays
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9)
        scheduler = warmup_schedule(optimizer, warmup)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        scheduler = None
    print(f"steps per epoch {steps_per_epoch}, warmup {warmup} steps, peak learning rate {args.lr}")

    run_config = {"model": "transformer", **config, "glove": not args.no_glove,
                  "warmup_steps": warmup, "learning_rate": args.lr}
    train_and_evaluate(model, optimizer, args.name or run_name(args, d_model), vocab, train_examples, eval_questions,
                       train_subset=args.train_subset, eval_subset=args.eval_subset, limit=args.limit,
                       scheduler=scheduler, clip_norm=args.clip_norm,
                       max_epoch=args.max_epoch, patience=args.patience, config=run_config)


if __name__ == "__main__":
    main()
