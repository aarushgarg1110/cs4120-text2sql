import copy
import json
import random
import subprocess
import sys
import torch
import torch.nn as nn
from pathlib import Path

from text2sql.load_data import PATH_TO_DATA, connect_questions_to_table
from text2sql.methods.seq2seq.LSTM_data_prep import build_vocab, make_examples, make_glove_matrix, make_prediction_batch, make_training_batch, prediction
from text2sql.methods.seq2seq.LSTM_model import LSTM

BATCH_SIZE = 64
MAX_EPOCH = 20
PATIENCE = 3
LEARNING_RATE = 0.001

repo_folder = Path(__file__).resolve().parents[4]
(repo_folder / "outputs" / "predictions").mkdir(parents=True, exist_ok=True)
predictions_path = str(repo_folder / "outputs" / "predictions" / "lstm_dev.jsonl")
evaluator_folder = str(repo_folder / "official_evaluator" / "wikisql")

if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

random.seed(48)
torch.manual_seed(48)

loss_function = nn.NLLLoss(ignore_index=0)

train = connect_questions_to_table("train")
dev = connect_questions_to_table("dev")
vocab = build_vocab(train)
train_examples = make_examples(train, vocab)
dev_examples = make_examples(dev, vocab)

model = LSTM(make_glove_matrix(vocab)).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

best_dev_loss = None
best_model_state = None
epochs_without_improvement = 0
epoch = 0

def get_loss(probabilities, targets):
    log_probabilities = torch.log(probabilities + 1e-10)
    number_of_choices = probabilities.shape[2]
    return loss_function(log_probabilities.reshape(-1, number_of_choices), targets.reshape(-1))

#the training loop going through one epoch at a time
while epochs_without_improvement < PATIENCE and epoch < MAX_EPOCH:
    epoch = epoch + 1

    model.train()
    random.shuffle(train_examples)

    #train the model one batch at a time
    for start in range(0, len(train_examples), BATCH_SIZE):
        batch = make_training_batch(train_examples[start : start + BATCH_SIZE], device)
        loss = get_loss(model(batch), batch["targets"])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    #evaluating the model on the dev set
    model.eval()
    total_dev_loss = 0
    number_of_batches = 0

    with torch.no_grad():
        for start in range(0, len(dev_examples), BATCH_SIZE):
            batch = make_training_batch(dev_examples[start : start + BATCH_SIZE], device)
            total_dev_loss = total_dev_loss + get_loss(model(batch), batch["targets"]).item()
            number_of_batches = number_of_batches + 1

    dev_loss = total_dev_loss / number_of_batches
    print("Epoch " + str(epoch) + ", dev loss : " + str(round(dev_loss, 4)))

    #saving the best model
    if best_dev_loss is None or dev_loss < best_dev_loss:
        best_dev_loss = dev_loss
        best_model_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0
    else:
        epochs_without_improvement = epochs_without_improvement + 1

#save the prediction of the best model
model.load_state_dict(best_model_state)
model.eval()
f = open(predictions_path, "w")

with torch.no_grad():
    for start in range(0, len(dev), BATCH_SIZE):
        batch = make_prediction_batch(dev[start : start + BATCH_SIZE], vocab, device)
        outputs = model.greedy_decode(batch)
        for index in range(len(outputs)):
            f.write(json.dumps(prediction(outputs[index], dev[start + index])) + "\n")

f.close()

#run the official evaluator on the model
subprocess.run([sys.executable, "evaluate.py", PATH_TO_DATA + "dev.jsonl", PATH_TO_DATA + "dev.db", predictions_path], cwd=evaluator_folder, check=True)
