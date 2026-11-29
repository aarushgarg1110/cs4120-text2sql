from pathlib import Path

import torch
from nltk import FreqDist
from nltk.tokenize import RegexpTokenizer
from torch.nn.utils.rnn import pad_sequence 
from text2sql.sql import COND_OPS, parse_sql, quote_name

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

#make a batch for training, add in the target for loss calculation
def make_training_batch(examples, device):
    batch = make_batch(examples)

    targets = []
    for example in examples:
        targets.append(torch.tensor(example["targets"]))

    batch["input_ids"] = batch["input_ids"].to(device)
    batch["decoder_inputs"] = batch["decoder_inputs"].to(device)
    batch["targets"] = pad_sequence(targets, batch_first=True).to(device)

    return batch

#make a batch for prediction, doesn't include any targets
def make_prediction_batch(question_objects, vocab, device):
    examples = []
    for question_object in question_objects:
        input_tokens, column_starts = make_input_tokens(question_object)
        examples.append({"input_ids": word_to_id(input_tokens, vocab), "decoder_inputs": [vocab["<sos>"]]})

    batch = make_batch(examples)
    batch["input_ids"] = batch["input_ids"].to(device)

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

#join the tokens at the specified positions together using space
def join_tokens(positions, input_tokens):
    tokens = []
    for position in positions:
        tokens.append(input_tokens[position])

    return " ".join(tokens)

#turn the decoder number output back into sql code
def numbers_to_sql(numbers, question_object):
    #find the input_tokens that the model saw to use their index as reference
    input_tokens, column_starts = make_input_tokens(question_object)

    question = str(question_object["question"]).lower()
    number_of_question_tokens = input_tokens.index("<col>") #find out how many tokens exist in the question

    #only getting the number part of the argument being put in
    if KEYWORDS.index("<eos>") in numbers:
        numbers = numbers[:numbers.index(KEYWORDS.index("<eos>"))]

    #stored the corresponding part of the sql query
    aggregation = ""
    select_positions = []
    conditions = []
    part_of_query = "select" #a tracker which indicate which part of the query we are building right now

    #go through each of the number
    for number in numbers:
        #if the number represent a keyword
        if number < NUM_KEYWORDS:
            keyword = KEYWORDS[number]
            if keyword in AGGREGATIONS:
                aggregation = keyword
            elif keyword == "WHERE" or keyword == "AND":
                conditions.append([[], "=", []])
                part_of_query = "column"
            elif keyword in OPERATORS and len(conditions) > 0:
                #changing the operator into it corresponding symbol
                conditions[-1][1] = COND_OPS[OPERATORS.index(keyword)]
                part_of_query = "value"
        else:
            #revert the position shift due to the keywords
            position = number - NUM_KEYWORDS
            if part_of_query == "select":
                select_positions.append(position)
            elif part_of_query == "column":
                conditions[-1][0].append(position)
            else:
                conditions[-1][2].append(position) #the position to copy the value from

    #put the column names and value inside a quote
    column = quote_name(join_tokens(select_positions, input_tokens))

    if aggregation != "":
        column = aggregation + "(" + column + ")"

    sql = "SELECT " + column + " FROM table"

    #go through each condition one by one
    condition_texts = []
    for column_positions, operator, value_position in conditions:
        column_name = quote_name(join_tokens(column_positions, input_tokens))
        value = join_tokens(value_position, input_tokens)

        #if the same word got split into multiple tokens, joining it back together would create unnecessary space
        #remove that space
        if len(value_position) > 0:
            first = value_position[0]
            last = value_position[-1]
            if last < number_of_question_tokens and value_position == list(range(first, last + 1)):
                search_from = 0
                for position in range(last + 1):
                    start = question.index(input_tokens[position], search_from)
                    if position == first:
                        value_start = start
                    search_from = start + len(input_tokens[position])
                value = question[value_start : search_from]

        value = "'" + value.replace("'", "''") + "'"
        condition_texts.append(column_name + " " + operator + " " + value)

    if len(condition_texts) > 0:
        sql = sql + " WHERE " + " AND ".join(condition_texts)

    return sql

#format the output in the way that fit with the official evaluator
def prediction(numbers, question_object):
    sql = numbers_to_sql(numbers, question_object)

    try:
        return{"query": parse_sql(sql, question_object["table"]["header"])}
    except ValueError as error:
        return{"error": str(error)}
