"""KNN template retrieval for text-to-SQL.

Training: mask every training question (mask.py), turn its SQL into a template of slots (select header #i, where
value #j), keep the templates that can be rebuilt, and fit TF-IDF on the masked questions.
Prediction: mask the new question, rank the training questions by TF-IDF cosine similarity, keep the k nearest whose
template uses every value found (all_values), fill their templates with this question's columns and values, and vote.
The week 5 switches (operator_words, aggregation_words) then correct the comparison and the aggregation from words
in the question.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from text2sql.methods.knn.mask import mask_question, normalize_tokens
from text2sql.sql import AGG_OPS, COND_OPS

# week 5: words right before a WHERE value that say which comparison it is, e.g. "less than 25" -> <
LESS_THAN_WORDS = [["less", "than"], ["fewer", "than"], ["smaller", "than"], ["lower", "than"], ["earlier", "than"], ["under"], ["below"], ["before"]]
MORE_THAN_WORDS = [["more", "than"], ["greater", "than"], ["larger", "than"], ["bigger", "than"], ["higher", "than"], ["later", "than"], ["over"], ["above"], ["after"]]
LESS_THAN_OP = COND_OPS.index("<")
GREATER_THAN_OP = COND_OPS.index(">")

# week 5: words that say which aggregation the question wants, e.g. "lowest" -> MIN (checked in this order)
WORDS_BY_AGGREGATION = [
    ("MIN", ["lowest", "smallest", "least", "minimum", "fewest", "earliest", "min", "worst"]),
    ("MAX", ["highest", "largest", "most", "maximum", "biggest", "greatest", "max", "latest", "best", "top"]),
    ("AVG", ["average", "mean", "avg"]),
]

# instead of k nearest neighbors, search this number-of-templates
# for templates with equal number of conditions as values (meaning the candidate COULD be filled, even if filled incorrectly) 
NUM_NEIGHBORS_TO_SEARCH = 100


def create_sql_template(sql, headers, values):
    select_idx = None 

    # Ex: headers value = {'type': '[HEADER]', 'col': 5, 'start': 3, 'size': 2}, 
    #                     {'type': '[HEADER]', 'col': 3, 'start': 7, 'size': 3}
    # Ex: values value = {'type': '[VALUE]', 'col': 3, 'text': '310-329 (20)', 'start': 11, 'size': 3}
    # sql: {'sel': 5, 'conds': [[3, 0, '310-329 (20)']], 'agg': 0}

    # the slot of the matched header that is the gold query's select column
    for i in range(len(headers)):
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



def run_train(training_questions, settings):
    # same idx represents that question's masked form and its associated sql template
    masked_questions = [] 
    sql_templates = []

    for question_obj in training_questions:
        sql = question_obj["sql"]

        masked_question, headers, values = mask_question(question_obj, settings)
        select_idx, cond_templates, agg = create_sql_template(sql, headers, values)
        
        # skip questions whose SQL can't be rebuilt from what we found
        if select_idx is None or len(cond_templates) != len(sql["conds"]):
            continue

        masked_questions.append(" ".join(masked_question))
        sql_templates.append((select_idx, cond_templates, agg))

    tfidf_vectorizer = TfidfVectorizer(token_pattern=r"\S+", ngram_range = settings["ngram_range"])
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

    # ties go to the nearest neighbor: max keeps the first of equal counts, and the list is in similarity order
    return max(candidate_queries, key=candidate_queries.count)


# check training questions and keep k whose template
# uses every value masking found
def find_neighbors_using_n_vals(ranked_train_indices, sql_templates, headers, values, k):
    neighbors_using_all_values = []

    for train_idx in ranked_train_indices:
        _, cond_templates, _ = sql_templates[train_idx]
        uses_all_vals = len(cond_templates) == len(values)
        filled_sql_template = fill_sql_template(sql_templates[train_idx], headers, values)

        if uses_all_vals and filled_sql_template is not None:
            neighbors_using_all_values.append(train_idx)

            if len(neighbors_using_all_values) == k:
                break

    return neighbors_using_all_values


# week 5: if the words right before a WHERE value say "less than", "after", etc.,
# use that comparison instead of the one copied from the neighbor's template
def fix_operators_from_words(filled_query, question, values):
    question_words = normalize_tokens(question, use_lemmas=False)
    fixed_conds = []

    for col, operator_num, value_text in filled_query["conds"]:
        for value in values:
            if value["col"] == col and value["text"] == value_text:
                # value["start"] counts lemmatized tokens; each word lemmatizes to one token, so it indexes these words too
                words_before = question_words[max(0, value["start"] - 2):value["start"]]

                if words_before[-2:] in LESS_THAN_WORDS or words_before[-1:] in LESS_THAN_WORDS:
                    operator_num = LESS_THAN_OP
                elif words_before[-2:] in MORE_THAN_WORDS or words_before[-1:] in MORE_THAN_WORDS:
                    operator_num = GREATER_THAN_OP
                break

        fixed_conds.append([col, operator_num, value_text])

    return {"sel": filled_query["sel"], "agg": filled_query["agg"], "conds": fixed_conds}


# week 5: if the question has a word like "lowest" or "average" that isn't part of a matched
# column name or value, use that aggregation instead of one copied from the neighbor template
def fix_aggregation_from_words(filled_query, question, headers, values):
    question_words = normalize_tokens(question, use_lemmas=False)

    masked_positions = set()
    for header_or_value in headers + values:
        for i in range(header_or_value["start"], header_or_value["start"] + header_or_value["size"]):
            masked_positions.add(i)

    free_words = []
    # words not inside a matched column name or value
    for i, word in enumerate(question_words):
        if i not in masked_positions:
            free_words.append(word)

    for aggregation, aggregation_words in WORDS_BY_AGGREGATION:
        for word in aggregation_words:
            if word in free_words:
                return {"sel": filled_query["sel"], "agg": AGG_OPS.index(aggregation), "conds": filled_query["conds"]}

    return filled_query



# for each question, vote over its k most similar training questions
# (with all_values on, only the ones whose template uses every value it has)
def run_predict(question_objs, tfidf_vectorizer, tfidf_matrix, sql_templates, settings):
    k = settings["k"]
    predictions = []

    for question_obj in question_objs:
        masked_question, headers, values = mask_question(question_obj, settings)
        question_vector = tfidf_vectorizer.transform([" ".join(masked_question)])

        similarity_scores = cosine_similarity(question_vector, tfidf_matrix)[0]
        
        # use first n (num neighbors) to search
        ranked_train_indices = (-similarity_scores).argsort(kind="stable")[:NUM_NEIGHBORS_TO_SEARCH]

        # Week 4 work: new method to try to find the templates that have equal number 
        # of conditions as we have values so that templates can ideally be filled (even if incorrectly). 
        nearest_train_indices = []
        if settings["all_values"]:
            nearest_train_indices = find_neighbors_using_n_vals(ranked_train_indices, sql_templates, headers, values, k)

        # fall back to the k most similar if all_values is off, or there are none that have equal num values
        if len(nearest_train_indices) == 0:
            nearest_train_indices = ranked_train_indices[:k]

        filled_query = vote_on_k_templates(nearest_train_indices, sql_templates, headers, values)

        if filled_query is not None and settings.get("operator_words", False):
            filled_query = fix_operators_from_words(filled_query, question_obj["question"], values)

        if filled_query is not None and settings.get("aggregation_words", False):
            filled_query = fix_aggregation_from_words(filled_query, question_obj["question"], headers, values)

        if filled_query is None:
            predictions.append({"error": "couldn't be filled"})
        else:
            predictions.append({"query": filled_query})

    return predictions


