# Rough plan: 
# 
# Firstly load up training data, then:
# 1) Take the question, normalize/lemmatize it.
# 2) Take the table associated with it, grab the headers, normalize (store the {table id: normalized headers}
#    so we can check for table id and grab normalized headers quickly). 
# 3) Check for each header, if it's in the normalized text. After, also 
#    check for each word that was not marked [HEADER], check if the rows include it, then mark it 
#    as VALUE. When running on rows, build the extracted HEADER_VALUE_DICT = { HEADERS: [ all header indexes (wikisql format uses header indexes) 
#    , stored in the order we encounter them in], VALUES: [ " ...same idea... "] 
# 4) (Not here, in knn.py more likely) Take that question's associated sql, replace sel: int with which HEADER, same with replacing condition with VALUE

import math
import spacy

# should get removed from tokens
PUNCTUATION = "?,.!()'\"/:;-"

spacy_model = spacy.load("en_core_web_sm", disable=["parser", "ner"])
lemma_cache = {}

# lemma form of one word, using cache so each word only sent to spaCy once
def lemmatize_word(word):
    if word not in lemma_cache:
        lemma = ""

        for spacy_token in spacy_model(word):
            lemma += spacy_token.lemma_

        lemma_cache[word] = lemma.lower()

    return lemma_cache[word]

# lowercase, remove punctuation, lemmatize each word (v0 skips lemmas)
def normalize_tokens(text, use_lemmas):
    text = str(text).lower()

    for mark in PUNCTUATION:
        text = text.replace(mark, " ")

    if not use_lemmas:
        return text.split()

    lemmatized_words = []
    for word in text.split():
        lemmatized_words.append(lemmatize_word(word))

    return lemmatized_words

# make sure the positions of the header/value are not yet taken
def isnt_taken(taken_set, start_idx, tokens_len):
    for i in range(start_idx, start_idx + tokens_len):
        if i in taken_set:
            return False

    return True

# check if the question includes the [header/value] tokens 
def find_tokens_in_question(q_tokens, tokens, taken_set):
    tokens_len = len(tokens)
    
    for i in range(len(q_tokens) - tokens_len + 1):
        if q_tokens[i:i+tokens_len] == tokens and isnt_taken(taken_set, i, tokens_len):
            return i

    return None

# check if our question includes any of the table's headers,
# Week 4 addition: longest headers first so a short header can't take words from a longer one
def find_headers(q_tokens, table, settings):
    headers = []
    taken_set = set()

    header_tokens_by_col = []
    for col, header in enumerate(table["header"]):
        header_tokens_by_col.append((col, normalize_tokens(header, settings["lemmas"])))

    # check longest ones first so shorter headers can't be selected over multi-word ones
    if settings["longest_first"]:
        header_tokens_by_col.sort(key=lambda col_and_tokens: len(col_and_tokens[1]), reverse=True)

    for col, header_tokens in header_tokens_by_col:
        start_idx = find_tokens_in_question(q_tokens, header_tokens, taken_set)

        if start_idx is not None:
            # reserve these positions as taken for HEADER
            for i in range(start_idx, start_idx + len(header_tokens)):
                taken_set.add(i)
            
            headers.append({"type": "[HEADER]", "col": col, "start": start_idx, "size": len(header_tokens)})

    return headers, taken_set


# pretty much identical to find_headers, we're extracting values (cells in tables)
def find_values(q_tokens, table, taken_set, settings):
    values = []

    cells_with_tokens = []
    for row in table["rows"]:
        for col, cell in enumerate(row):
            cells_with_tokens.append((col, cell, normalize_tokens(cell, settings["lemmas"])))

    # longest cells first just like find_headers
    if settings["longest_first"]:
        cells_with_tokens.sort(key=lambda cell_info: len(cell_info[2]), reverse=True)

    for col, cell, cell_tokens in cells_with_tokens:
        start_idx = find_tokens_in_question(q_tokens, cell_tokens, taken_set)

        if start_idx is not None:
            for i in range(start_idx, start_idx + len(cell_tokens)):
                taken_set.add(i)

            values.append({"type": "[VALUE]", "col": col, "text": str(cell),
                           "start": start_idx, "size": len(cell_tokens)})

    return values

# Helper for dealing with values appearing in multiple cols. Every col that has a cell
# made of exactly these words, mapped to that cell's original text
def find_cols_containing(table, value_tokens, use_lemmas):
    cell_text_by_col = {}

    for row in table["rows"]:
        for col, cell in enumerate(row):

            # only care abt cell text that appeared first in col 
            if col not in cell_text_by_col and normalize_tokens(cell, use_lemmas) == value_tokens:
                cell_text_by_col[col] = str(cell)

    return cell_text_by_col

# when a value's text is in several cols, use the col whose name 
# appears closest to the value in the question
def pick_where_cols(values, headers, table, use_lemmas):
    for value in values:
        cell_text_by_col = find_cols_containing(table, normalize_tokens(value["text"], use_lemmas), use_lemmas)

        # dont need to choose between 2+ 
        if len(cell_text_by_col) < 2:
            continue

        closest_distance = math.inf

        for header in headers:
            if header["col"] in cell_text_by_col:
                distance = abs(header["start"] - value["start"])

                if distance < closest_distance:
                    closest_distance = distance

                    # update to point at correct header
                    value["col"] = header["col"]
                    value["text"] = cell_text_by_col[header["col"]]

    return values

# turn each original question into masked question using extracted headers and values
def create_masked_question(q_tokens, headers, values):
    q_list = list(q_tokens)
    all_h_and_v = headers + values

    for item in all_h_and_v:
        q_list[item["start"]] = item["type"] # replace word with [HEADER] or [VALUE]

        # because H/V could be more than one word, replace the rest of the words following 
        # start idx with None. These will be removed to get ""... [HEADER] ..."" instead of ""... [HEADER] None None ...""
        for i in range(item["start"] + 1, item["start"] + item["size"]): 
            q_list[i] = None

    while None in q_list:
        q_list.remove(None)

    return q_list



# main controlling function, settings says which parts of masking are on (VARIANTS in scripts/run_knn.py)
def mask_question(question_obj, settings):
    question = question_obj["question"]
    q_tokens = normalize_tokens(question, settings["lemmas"])
    table_ref = question_obj["table"]

    headers, taken_set = find_headers(q_tokens, table_ref, settings)
    values = find_values(q_tokens, table_ref, taken_set, settings)

    if settings["where_rules"]:
        values = pick_where_cols(values, headers, table_ref, settings["lemmas"])

    # Because we may encounter header in header list in position 0, 
    # but it really appears in the question in question's position 5, we gotta 
    # sort by position start index in question (when we drop elements into sql skeleton, 
    # we do it sequentially).
    headers.sort(key = lambda item: item["start"])
    values.sort(key = lambda item: item["start"])

    # now we take original text's tokens, where headers and values are, 
    # and return (ex) "What [HEADER] did [VALUE] ... "
    masked_question = create_masked_question(q_tokens, headers, values)

    return masked_question, headers, values