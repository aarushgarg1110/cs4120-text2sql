# Rough plan: 
# 
# Firstly load up training data, then:
# 1) Take the question, normalize/lemmatize it.
# 2) Take the table associated with it, grab the headers, normalize (store the {table id: normalized headers}
#    so we can check for table id and grab noramlized headers quickly). 
# 3) Check for each word of the question, if it's in the normalized header names. After, also 
#    check for each word that was not marked [HEADER], check if the rows include it, then mark it 
#    as VALUE. When running on rows, build the extracted HEADER_VALUE_DICT = { HEADERS: [ all header indexes (wikisql format uses header indexes) 
#    , stored in the order we encounter them in], VALUES: [ " ...same idea... "] 
# 4) Take that question's associated sql, somehow replace right elements with masked [HEADER/VALUE] (not really sure how this will be done yet) 
# 5) Make an embedding of that masked question (linked with masked sql)

# Then for testing, take question, run headers and values extraction, store them, vectorize the masked question, take the most similar's 
# modified sql and drop in the values we stored in the HEADER_VALUE_DICT into the masked-formatted sql. 
# That becomes the final answer.

# should get removed
PUNCTUATION = "?,.!()'\"/:;-"

def normalize_tokens(text):
    text = str(text).lower()

    for mark in PUNCTUATION:
        text = text.replace(mark, " ")

    return text.split()

def isnt_taken(taken_set, start_idx, tokens_len):
    for i in range(start_idx, start_idx + tokens_len):
        if i in taken_set:
            return False

    return True

def find_tokens_in_question(q_tokens, tokens, taken_set):
    tokens_len = len(tokens)
    
    for i in range(len(q_tokens) - tokens_len + 1):
        if q_tokens[i:i+tokens_len] == tokens and isnt_taken(taken_set, i, tokens_len):
            return i

    return None

def find_headers(q_tokens, table):
    headers = []
    taken_set = set()

    for col, header in enumerate(table["header"]):
        # header/cell may be multiple words 
        header_tokens = normalize_tokens(header)
        start_idx = find_tokens_in_question(q_tokens, header_tokens, taken_set)

        if start_idx is not None:
            # reserve these positions as taken for HEADER
            for i in range(start_idx, start_idx + size):
                taken_set.add(i)
            
            headers.append({"type": "[HEADER]", "col": col, "start": start_idx, "size": len(header_tokens)})

    return headers, taken_set


        

def find_values(text, table, taken_set):
    pass


def mask_question(question_obj):
    question = question_obj["question"]
    q_tokens = normalize_tokens(question)
    table_ref = question_obj["table"]

    headers, taken_set = find_headers(q_tokens, table_ref)
    values = find_values(q_tokens, table_ref, taken_set)

