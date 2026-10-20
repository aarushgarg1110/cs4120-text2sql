from sklearn.feature_extraction.text import TfidfVectorizer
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


def run_train(training_questions):
    # same idx represents that question's masked form and its associated sql template
    masked_questions = [] 
    sql_templates = []

    for question_obj in training_questions:
        question = question_obj["question"]
        table = question_obj["table"]
        sql = question_obj["sql"]

        masked_question, headers, values = mask_question(question, table)
        sql_template = create_sql_template(sql, headers, values)

        masked_questions.append(masked_question)
        sql_templates.append(sql_template)

    tfidf_vectorizer = TfidfVectorizer()
    tfidf_matrix = tfidf_vectorizer.fit_transform(masked_questions)


