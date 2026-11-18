import json
from pathlib import Path

PATH_TO_DATA = str(Path(__file__).resolve().parents[2] / "data" / "wikisql" / "raw") + "/"

def load_tables(split):
    tableids_to_tables = {}

    f = open(PATH_TO_DATA + split + ".tables.jsonl", encoding="utf8")
    
    for line in f:
        table = json.loads(line)
        tableids_to_tables[table["id"]] = table
    
    f.close()

    return tableids_to_tables

def connect_questions_to_table(split):
    tables = load_tables(split)
    question_objs = []

    f = open(PATH_TO_DATA + split + ".jsonl", encoding="utf8")

    for line in f:
        question_obj = json.loads(line)
        table_id = question_obj["table_id"]
        question_obj["table"] = tables[table_id]

        question_objs.append(question_obj)

    f.close()

    return question_objs


