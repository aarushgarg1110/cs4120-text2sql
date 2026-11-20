from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from text2sql.methods.knn.mask import mask_question

# Rough plan #2:
# 
# For training:
# 1) For each train example, take the question, run mask_question 
# 2) Part 4 in mask.py's rough plan, create the SQL template with the masked positions 
# 3) Make sure to store the SQL template to the masked question's embedding, so we can retrieve it later
# 4) Run TF-IDF on the masked questions, store the vectorized form of the masked question with the SQL template
#
# For new questions:
# 1) Take the question, run mask_question
# 2) Run TF-IDF on the masked question, retrieve the most similar masked question
# 3) Take the SQL template associated with the most similar masked question, and fill in the masked
#    positions with the values we extracted from the new question
# 4) Return the filled-in SQL template as the final answer

def create_sql_template(sql, headers, values):
    select_idx = None 

    # Ex: headers value = {'type': '[HEADER]', 'col': 5, 'start': 3, 'size': 2}, 
    #                     {'type': '[HEADER]', 'col': 3, 'start': 7, 'size': 3}
    # Ex: values value = {'type': '[VALUE]', 'col': 3, 'text': '310-329 (20)', 'start': 11, 'size': 3}
    # sql: {'sel': 5, 'conds': [[3, 0, '310-329 (20)']], 'agg': 0}

    # Check for each header if it is, we the selected column idx in the sql
    for i in range(len(headers)):
        # Check if the header's column index matches the selected column index in the SQL
        if headers[i]["col"] == sql["sel"]:
            select_idx = i
            break 

    cond_templates = [] 
    for col_num, operator_num, value in sql["conds"]:
        for i in range(len(values)):
            if values[i]["col"] == col_num:
                cond_templates.append([i, operator_num]) # look at ex above, values only element has col 3, and conds first value is 3. 
                break 
    
    return select_idx, cond_templates, sql["agg"]



def run_train(training_questions, ngram_range):
    # same idx represents that question's masked form and its associated sql template
    masked_questions = [] 
    sql_templates = []

    for question_obj in training_questions:
        sql = question_obj["sql"]

        masked_question, headers, values = mask_question(question_obj)
        select_idx, cond_templates, agg = create_sql_template(sql, headers, values)
        
        # skip questions whose SQL can't be rebuilt from what we found
        if select_idx is None or len(cond_templates) != len(sql["conds"]):
            continue

        masked_questions.append(" ".join(masked_question))
        sql_templates.append((select_idx, cond_templates, agg))

    tfidf_vectorizer = TfidfVectorizer(token_pattern=r"\S+", ngram_range=ngram_range)
    tfidf_matrix = tfidf_vectorizer.fit_transform(masked_questions)

    return tfidf_vectorizer, tfidf_matrix, sql_templates


# pretty much reverse of create_sql_template, slot numbers -> this question's cols and vals
def fill_sql_template(sql_template, headers, values):
    select_idx, cond_templates, agg = sql_template

    if select_idx >= len(headers):
        return None

    filled_conds = []
    for value_idx, operator_num in cond_templates:
        if value_idx >= len(values):
            return None

        matched_value = values[value_idx]
        filled_conds.append([matched_value["col"], operator_num, matched_value["text"]])

    select_col = headers[select_idx]["col"]
    return {"sel": select_col, "agg": agg, "conds": filled_conds}


# fill the templates of the k nearest training questions 
# then return the most common resulting query (=> the vote)
def vote_on_k_templates(nearest_train_indices, sql_templates, headers, values):
    candidate_queries = []

    for train_idx in nearest_train_indices:
        filled_query = fill_sql_template(sql_templates[train_idx], headers, values)

        if filled_query is not None:
            candidate_queries.append(filled_query)

    if len(candidate_queries) == 0:
        return None

    return max(candidate_queries, key=candidate_queries.count)



# for each question, fill the templates of its k most similar training questions and keep only the most common query
# returns one {"query": ...} or {"error": ...} per question, in the same order
def run_predict(question_objs, tfidf_vectorizer, tfidf_matrix, sql_templates, k):
    predictions = []

    for question_obj in question_objs:
        masked_question, headers, values = mask_question(question_obj)
        question_vector = tfidf_vectorizer.transform([" ".join(masked_question)])

        similarity_scores = cosine_similarity(question_vector, tfidf_matrix)[0]
        nearest_train_indices = (-similarity_scores).argsort(kind="stable")[:k] # k best
        filled_query = vote_on_k_templates(nearest_train_indices, sql_templates, headers, values)

        if filled_query is None:
            predictions.append({"error": "couldn't be filled"})
        else:
            predictions.append({"query": filled_query})

    return predictions


