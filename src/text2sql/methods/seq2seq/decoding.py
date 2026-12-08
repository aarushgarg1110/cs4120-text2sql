"""beam search for seq2seq models (lstm and transformer).

Beam search keeps the beam_size most likely partial outputs, scored by the sum of their log
probabilities, and returns the finished ones best first.

Execution-guided decoding is shared with LFM2.5 (text2sql/execution.py): a rule goes down a beam run's saved
candidates and keeps the first one whose query it doesn't skip 

The decoding names and evaluation folders are LFM2.5's too 

A model works with beam search through two methods:
    model.start_decoding(batch) -> state, a dict of tensors with one row per question
    model.next_probabilities(state, decoder_inputs) -> (rows, NUM_KEYWORDS + input length), the next output's probabilities
"""
import torch

from text2sql.methods.lfm.decoding import DECODINGS, choose_by_rule, evaluation_name  
from text2sql.methods.seq2seq.LSTM_data_prep import KEYWORDS, NUM_KEYWORDS

# candidates are ranked by (sum of log probabilities) / length ** LENGTH_PENALTY:
# 0 would be the plain sum, which favors short outputs; 1 is the avg per output
LENGTH_PENALTY = 1.0

SOS = KEYWORDS.index("<sos>")
EOS = KEYWORDS.index("<eos>")
NEGATIVE_INFINITY = float("-inf")


def repeat_rows(state, rows):
    """row i of the result is row rows[i] of each tensor in state"""
    return {key: value.index_select(0, rows.to(value.device)) for key, value in state.items()}


@torch.no_grad()
def beam_search(model, batch, beam_size, max_steps=100, length_penalty=LENGTH_PENALTY):
    """
    the candidate outputs of every question in the batch, best first: a list of (numbers, score) pairs per question.
    numbers are output indices like greedy_decode's (keyword k, or NUM_KEYWORDS + i to copy input token i), ending
    with <eos>; 
    score is the sum of their log probabilities / len(numbers) ** length_penalty.

    """
    input_ids = batch["input_ids"]
    device = input_ids.device
    questions = input_ids.size(0)
    k = beam_size
    choices_per_row = NUM_KEYWORDS + input_ids.size(1)

    # every question gets k rows, one per beam
    rows = torch.arange(questions, device=device).repeat_interleave(k)
    state = repeat_rows(model.start_decoding(batch), rows)
    row_input_ids = input_ids.index_select(0, rows)

    # padding positions in the input can't be copied
    blocked = torch.zeros(questions * k, choices_per_row, dtype=torch.bool, device=device)
    blocked[:, NUM_KEYWORDS:] = row_input_ids.eq(0)

    decoder_inputs = torch.full((questions * k, 1), SOS, dtype=torch.long, device=device)
    outputs = torch.zeros((questions * k, 0), dtype=torch.long, device=device)
    # only the first beam is live at the start, so the k beams don't all pick the same first output
    scores = torch.full((questions, k), NEGATIVE_INFINITY, device=device)
    scores[:, 0] = 0
    finished = [[] for _ in range(questions)]

    for _ in range(max_steps):
        probabilities = model.next_probabilities(state, decoder_inputs)
        log_probabilities = torch.log(probabilities.clamp_min(1e-10)).masked_fill(blocked, NEGATIVE_INFINITY)
        totals = (scores.view(-1, 1) + log_probabilities).view(questions, k * choices_per_row)
        # the best 2k extensions of each question's beams
        top_scores, top_indices = totals.topk(2 * k, dim=1)

        parents, choices, new_scores = [], [], []
        for question, (question_scores, question_indices) in enumerate(zip(top_scores.tolist(), top_indices.tolist())):
            kept = 0
            if len(finished[question]) < k:
                for rank, (score, index) in enumerate(zip(question_scores, question_indices)):
                    if score == NEGATIVE_INFINITY or kept == k:
                        break
                    beam, choice = divmod(index, choices_per_row)
                    row = question * k + beam
                    if choice == EOS:
                        # an ending counts only if it is among the k best extensions, as in standard beam search
                        if rank < k:
                            numbers = outputs[row].tolist() + [EOS]
                            finished[question].append((numbers, score / len(numbers) ** length_penalty))
                            if len(finished[question]) == k:
                                kept = 0  # the question is done, all rows dead beams
                                parents, choices, new_scores = (parents[:question * k], choices[:question * k],
                                                                new_scores[:question * k])
                                break
                    else:
                        parents.append(row)
                        choices.append(choice)
                        new_scores.append(score)
                        kept += 1
            # fill the question's remaining rows with dead beams (finished question's rows are all dead)
            for _ in range(k - kept):
                parents.append(question * k)
                choices.append(EOS)
                new_scores.append(NEGATIVE_INFINITY)

        if all(len(candidates) >= k for candidates in finished):
            break

        parents = torch.tensor(parents, device=device)
        choices = torch.tensor(choices, device=device)
        outputs = torch.cat([outputs.index_select(0, parents), choices.unsqueeze(1)], dim=1)
        # feed each choice back 
        copied_ids = row_input_ids.gather(1, (choices - NUM_KEYWORDS).clamp(min=0).unsqueeze(1)).squeeze(1)
        next_ids = torch.where(choices < NUM_KEYWORDS, choices, copied_ids)
        decoder_inputs = torch.cat([decoder_inputs.index_select(0, parents), next_ids.unsqueeze(1)], dim=1)
        scores = torch.tensor(new_scores, device=device).view(questions, k)

    results = []
    for question in range(questions):
        candidates = finished[question]
        if not candidates:
            # max_steps ran out first: the live beams, unfinished
            for beam in range(k):
                score = scores[question, beam].item()
                if score != NEGATIVE_INFINITY:
                    numbers = outputs[question * k + beam].tolist()
                    candidates.append((numbers, score / max(len(numbers), 1) ** length_penalty))
        results.append(sorted(candidates, key=lambda candidate: candidate[1], reverse=True))
    return results
