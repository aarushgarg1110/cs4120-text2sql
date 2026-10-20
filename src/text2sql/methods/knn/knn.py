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