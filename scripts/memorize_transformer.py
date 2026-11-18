import argparse
import random
import time
import warnings

import torch
from torch.nn.utils.rnn import pad_sequence

from text2sql.load_data import connect_questions_to_table
from text2sql.methods.seq2seq.LSTM_data_prep import (KEYWORDS, NUM_KEYWORDS, build_vocab, make_batch, make_examples, make_glove_matrix)
from text2sql.methods.seq2seq.transformer import COPY_MODES, TransformerSeq2Seq, warmup_schedule
from text2sql.subsets import load_subset

# can transformer memorize train 1k

# commands
#uv run python scripts/memorize_transformer.py             random embeddings
# uv run python scripts/memorize_transformer.py --glove    need data/glove/glove.6B.300d.txt

# options
# uv run python scripts/memorize_transformer.py --glove --freeze
# uv run python scripts/memorize_transformer.py --glove --no-projection          d_model 300, 6 heads
# uv run python scripts/memorize_transformer.py --copy-mode cross_attention
# uv run python scripts/memorize_transformer.py --warmup 400


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EOS = KEYWORDS.index("<eos>")
SOS = KEYWORDS.index("<sos>")


def make_training_batch(examples):
    """
    make_batch plus padded targets
    Padding with 0 is safe: 0 is <pad>, which is never a real target.
    
    """
    batch = make_batch(examples)
    batch["targets"] = pad_sequence([torch.tensor(e["targets"]) for e in examples], batch_first=True)
    return {key: value.to(DEVICE) for key, value in batch.items()}


def sequence_loss(probabilities, targets):
    """
    cross entropy on the mixed write and copy probabilities
    ignoring padded target positions
    """
    log_probabilities = torch.log(probabilities.clamp_min(1e-9))
    return torch.nn.functional.nll_loss(log_probabilities.transpose(1, 2), targets, ignore_index=0)


@torch.no_grad()
def greedy_decode(model, batch, max_steps=60):
    """
    output indices
    A predicted index k < NUM_KEYWORDS feeds keyword k
    back in (keywords come first in the vocab)
    copy index feeds the copied input token's id.
    """
    input_ids = batch["input_ids"]
    memory, source_padding = model.encode(input_ids)
    batch_size = input_ids.size(0)
    decoder_inputs = torch.full((batch_size, 1), SOS, dtype=torch.long, device=input_ids.device)
    outputs = [[] for _ in range(batch_size)]
    finished = [False] * batch_size

    for _ in range(max_steps):
        probabilities = model.decode(memory, source_padding, decoder_inputs)
        prediction = probabilities[:, -1].argmax(dim=-1)
        next_ids = []
        for b in range(batch_size):
            index = prediction[b].item()
            if not finished[b]:
                outputs[b].append(index)
                finished[b] = index == EOS
            next_ids.append(index if index < NUM_KEYWORDS else input_ids[b, index - NUM_KEYWORDS].item())
        decoder_inputs = torch.cat([decoder_inputs, torch.tensor(next_ids, device=input_ids.device).unsqueeze(1)], dim=1)
        if all(finished):
            break
    return outputs


def exact_match(model, examples, batch_size=64):
    model.eval()
    correct = 0
    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start + batch_size]
        for predicted, example in zip(greedy_decode(model, {k: v.to(DEVICE) for k, v in make_batch(chunk).items()}), chunk):
            correct += predicted == example["targets"]
    model.train()
    return correct / len(examples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="data/subsets/train1k.json")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--glove", action="store_true")
    parser.add_argument("--freeze", action="store_true", help="keep the embeddings fixed")
    parser.add_argument("--no-projection", action="store_true",
                        help="feed 300-d embeddings straight in: sets d_model 300 and 6 heads")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--copy-mode", choices=COPY_MODES, default="pointer")
    parser.add_argument("--warmup", type=int, default=0,
                        help="warmup steps for the Annotated Transformer schedule (0 = fixed --lr)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # built from full training set
    vocab = build_vocab(connect_questions_to_table("train"))
    examples = make_examples(load_subset(args.subset), vocab)
    print(f"vocab {len(vocab)}, {len(examples)} training examples")

    glove = make_glove_matrix(vocab) if args.glove else None
    # no dropout, only checks that the model can fit the training data
    d_model, nhead = (300, 6) if args.no_projection else (args.d_model, args.nhead)
    model = TransformerSeq2Seq(vocab_size=len(vocab), glove_matrix=glove, dropout=0.0, d_model=d_model, nhead=nhead,
                               freeze_embeddings=args.freeze, use_projection=not args.no_projection,
                               copy_mode=args.copy_mode).to(DEVICE)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"device {DEVICE}, parameters: {sum(p.numel() for p in model.parameters()):,} ({trainable:,} trainable)")

    if args.warmup > 0:
        # betas and eps from The Annotated Transformer; lr=1 means the schedule sets the rate
        optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
        scheduler = warmup_schedule(optimizer, d_model, args.warmup)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        scheduler = None

    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        random.shuffle(examples)
        total_loss = 0.0
        for start in range(0, len(examples), args.batch_size):
            batch = make_training_batch(examples[start:start + args.batch_size])
            loss = sequence_loss(model(batch), batch["targets"])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            total_loss += loss.item()
        batches = (len(examples) + args.batch_size - 1) // args.batch_size
        line = f"epoch {epoch:3d}  loss {total_loss / batches:.4f}  {time.time() - start_time:.0f}s"
        if epoch % 10 == 0 or epoch == args.epochs:
            line += f"  train exact match {exact_match(model, examples):.1%}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
