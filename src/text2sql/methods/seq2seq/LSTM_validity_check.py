from text2sql.load_data import connect_questions_to_table
from text2sql.methods.seq2seq.LSTM_data_prep import build_vocab, make_batch, make_examples, make_glove_matrix
from text2sql.methods.seq2seq.LSTM_model import LSTM

#data preprocessing on all the training questions
train = connect_questions_to_table("train")
vocab = build_vocab(train)
print("Vocabulary size: " + str(len(vocab)))

#make a batch out of the first 32 training questions
batch = make_batch(make_examples(train[:32], vocab))

#build the model and run the batch through it
model = LSTM(make_glove_matrix(vocab))
probability_result = model(batch)
print("Probability shape: " + str(probability_result.shape))

#every row of probabilities should add up to 1
probability_sum = probability_result.sum(dim=2)
print("the smallest row probability sum is: " + str(probability_sum.min().item()))
print("the largest row probability sum is: " + str(probability_sum.max().item()))
