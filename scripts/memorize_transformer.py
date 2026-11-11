import argparse
import random
import time

import torch
from torch.nn.utils.rnn import pad_sequence

from text2sql.load_data import connect_questions_to_table
from text2sql.methods.seq2seq.LSTM_data_prep import (KEYWORDS, NUM_KEYWORDS, build_vocab, make_batch, make_examples, make_glove_matrix)
from text2sql.methods.seq2seq.transformer import TransformerSeq2Seq
from text2sql.subsets import load_subset

# can transformer memorize train1k

#uv run python scripts/memorize_transformer.py             random embeddings
# uv run python scripts/memorize_transformer.py --glove    needs data/glove/glove.6B.300d.txt
EOS = KEYWORDS.index("<eos>")
SOS = KEYWORDS.index("<sos>")


def make_training_batch(examples):
    """make_batch plus padded targets. Padding with 0 is safe: 0 is <pad>, which is never a real target.
    (Once "targets" is added to the shared make_batch, this function can go.)"""
    batch = make_batch(examples)
    batch["targets"] = pad_sequence([torch.tensor(e["targets"]) for e in examples], batch_first=True)
    return batch


def sequence_loss(probabilities, targets):
    """Cross-entropy on the mixed write/copy probabilities, ignoring padded target positions."""
    log_probabilities = torch.log(probabilities.clamp_min(1e-9))
    return torch.nn.functional.nll_loss(log_probabilities.transpose(1, 2), targets, ignore_index=0)


@torch.no_grad()
def greedy_decode(model, batch, max_steps=60):
    """Generate output indices one step at a time. A predicted index k < NUM_KEYWORDS feeds keyword k
    back in (keywords come first in the vocab, so its id is k); a copy index feeds the copied input token's id."""
    input_ids = batch["input_ids"]
    memory, source_padding = model.encode(input_ids)
    batch_size = input_ids.size(0)
    decoder_inputs = torch.full((batch_size, 1), SOS, dtype=torch.long)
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
        decoder_inputs = torch.cat([decoder_inputs, torch.tensor(next_ids).unsqueeze(1)], dim=1)
        if all(finished):
            break
    return outputs


def exact_match(model, examples, batch_size=64):
    model.eval()
    correct = 0
    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start + batch_size]
        for predicted, example in zip(greedy_decode(model, make_batch(chunk)), chunk):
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
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # same vocab convention as the LSTM: built from the full training set
    vocab = build_vocab(connect_questions_to_table("train"))
    examples = make_examples(load_subset(args.subset), vocab)
    print(f"vocab {len(vocab)}, {len(examples)} training examples")

    glove = make_glove_matrix(vocab) if args.glove else None
    # no dropout: this run only checks that the model can fit the training data
    model = TransformerSeq2Seq(vocab_size=len(vocab), glove_matrix=glove, dropout=0.0)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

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
            total_loss += loss.item()
        batches = (len(examples) + args.batch_size - 1) // args.batch_size
        line = f"epoch {epoch:3d}  loss {total_loss / batches:.4f}  {time.time() - start_time:.0f}s"
        if epoch % 10 == 0 or epoch == args.epochs:
            line += f"  train exact match {exact_match(model, examples):.1%}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
