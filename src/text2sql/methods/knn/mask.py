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

def mask_question(question_obj):
    q_txt = question_obj["question"]
    normalized_q_txt = normalize_q_text(question_text)
    table_ref = question_obj["table"]

    headers, taken_words = find_headers(normalized_q_txt, table_ref)
    values = find_values(normalize_q_text, table, taken_words)