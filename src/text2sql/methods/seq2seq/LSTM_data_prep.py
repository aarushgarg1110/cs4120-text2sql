from pathlib import Path

import torch
from nltk import FreqDist
from nltk.tokenize import RegexpTokenizer
from torch.nn.utils.rnn import pad_sequence 

#The list of keywords the model can generate by itself: 
#<pad> to fill up short list, <sos> for the start of decoder, 
#<eos> for ends of SQL, <col> for column name
KEYWORDS = ["<pad>", "<unk>", "<sos>", "<eos>", "<col>", "SELECT", "WHERE", "AND", "MAX", "MIN", "COUNT", "SUM", "AVG", "EQ", "GT", "LT"]
NUM_KEYWORDS = len(KEYWORDS)

AGGREGATIONS = ["", "MAX", "MIN", "COUNT", "SUM", "AVG"]
OPERATORS = ["EQ", "GT", "LT"]

glove_path = str(Path(__file__).resolve().parents[4] / "data" / "glove" / "glove.6B.300d.txt")

def tokenize(input):
    return RegexpTokenizer(r"\w+|[^\w\s]").tokenize(str(input).lower())

#convert the copy target starting position and length into a list of index to target
def copy_target(start_index, length):
    targets = []

    for index in range(length):
        targets.append(NUM_KEYWORDS + start_index + index)

    return targets

#create what the encoder read
def make_input_tokens(question_object):
    #start with all question tokens in order
    input_tokens = tokenize(question_object["question"])
    column_starts = []

    #then follow by <col> and tokenize column name
    for column_name in question_object["table"]["header"]:
        input_tokens.append("<col>")
        column_starts.append(len(input_tokens))
        input_tokens.extend(tokenize(column_name))

    #it also return the starting index for all column name as a list
    return input_tokens, column_starts

#convert the gold WikiSQL query into target numbers for decoder
def make_targets(question_object, column_starts):
    sql = question_object["sql"]
    header = question_object["table"]["header"]
    question_tokens = tokenize(question_object["question"])

    #start with index for SELECT
    targets = [KEYWORDS.index("SELECT")]

    #if any aggregation exist in the query it would come next 
    if sql["agg"] != 0:
        aggregation = AGGREGATIONS[sql["agg"]]
        targets.append(KEYWORDS.index(aggregation))

    #copy the selected column from the column list
    selected_column = sql["sel"]
    column_length = len(tokenize(header[selected_column]))
    targets.extend(copy_target(column_starts[selected_column], column_length))

    #loop through each condition and add components of that condition to the list
    for condition_index in range(len(sql["conds"])):
        column, operator, value = sql["conds"][condition_index]

        #if it is the first condition it would be where, everything after would be and
        if condition_index == 0:
            targets.append(KEYWORDS.index("WHERE"))
        else:
            targets.append(KEYWORDS.index("AND"))

        #put in the column name index
        column_length = len(tokenize(header[column]))
        targets.extend(copy_target(column_starts[column], column_length))

        #put in the operator
        targets.append(KEYWORDS.index(OPERATORS[operator]))

        #loop through the question tokens to find the index of the value toekn to put in
        value_tokens = tokenize(value)
        value_start_index = -1
        for index in range(len(question_tokens) - len(value_tokens) + 1):
            if value_start_index == -1 and question_tokens[index : index + len(value_tokens)] == value_tokens:
                value_start_index = index

        #return None if it cannot be found
        if value_start_index == -1:
            return None

        targets.extend(copy_target(value_start_index, len(value_tokens)))

    targets.append(KEYWORDS.index("<eos>"))
    return targets

#build the vocabulary of the dataset by having the word as a key and its ID number as a value
def build_vocab(train_question_objects):
    counts = FreqDist()

    for question_object in train_question_objects:
        input_token, column_starts = make_input_tokens(question_object)
        counts.update(input_token)

    #put all keywords into the vocab first
    vocab = {}
    for index in range(len(KEYWORDS)):
        vocab[KEYWORDS[index]] = index

    #put every word that occur more than once into the vocab order by most common
    for word, count in counts.most_common():
        if count >= 2 and word not in vocab:
            vocab[word] = len(vocab)

    return vocab

#convert a list of words into corresponding id, if the word doesn't exist in vocab put unk token in instead
def word_to_id(words, vocab):
    id = []

    for word in words:
        if word in vocab:
            id.append(vocab[word])
        else:
            id.append(vocab["<unk>"])

    return id

#combined everything the model need for one question into a single dictionary
def make_example(question_object, vocab):
    input_tokens, column_starts = make_input_tokens(question_object)
    targets = make_targets(question_object, column_starts)

    #if the type of question asked cannot be handle by the model we skipped it
    if targets is None:
        return None

    #convert the target number into word
    target_words = []
    for number in targets:
        if number < NUM_KEYWORDS:
            target_words.append(KEYWORDS[number])
        else:
            target_words.append(input_tokens[number - NUM_KEYWORDS])

    example = {
        "input_tokens": input_tokens, #the input question tokenized
        "target_words": target_words, #the gold output query
        "input_ids": word_to_id(input_tokens, vocab), #the input question as word id
        "decoder_inputs": word_to_id(["<sos>"] + target_words[:-1], vocab), #the input to the decoder where each word are represented by index number
        "targets": targets, #the target number for that question
    }

    return example

#run make_example on every question
def make_examples(question_object, vocab):
    example_list = []
    for object in question_object:
        example = make_example(object, vocab)
        if example is not None:
            example_list.append(example)

    return example_list

#combined examples together into a batch tensor with padding
def make_batch(examples):
    input_ids = []
    input_lengths = []
    decoder_inputs = []

    for example in examples:
        input_ids.append(torch.tensor(example["input_ids"]))
        input_lengths.append(len(example["input_ids"]))
        decoder_inputs.append(torch.tensor(example["decoder_inputs"]))

    batch = {
        "input_ids": pad_sequence(input_ids, batch_first=True),
        "input_lengths": torch.tensor(input_lengths),
        "decoder_inputs": pad_sequence(decoder_inputs, batch_first=True),
    }

    return batch

#convert each word in the vocab into GloVe embeddings
def make_glove_matrix(vocab):
    matrix = torch.zeros(len(vocab), 300)
    count = 0

    f = open(glove_path, encoding="utf8")
    for line in f:
        vector = line.rstrip()
        vector = vector.split(" ")
        word = vector[0]

        if word in vocab:
            numbers = []
            for number in vector[1:]:
                numbers.append(float(number))
            matrix[vocab[word]] = torch.tensor(numbers)
            count = count + 1
    f.close()

    print("Out of " + str(len(vocab)) + " vocab words, GloVe recognize: " + str(count))

    return matrix
