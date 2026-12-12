from pathlib import Path
import csv
import json
import math
import random
import matplotlib.pyplot as plt

from text2sql.load_data import PATH_TO_DATA
from text2sql.shared_scorer import ERROR_PARTS, DBEngine, error_part, get_query_type, grade_one_question, load_predictions
from text2sql.sql import to_sql
from text2sql.subsets import load_subset

runs_folder = Path(__file__).resolve().parents[1] / "outputs" / "runs"
table_folder = Path(__file__).resolve().parents[1] / "outputs" / "analysis"
figure_folder = Path(__file__).resolve().parents[1] / "figures"

MODELS = ["LSTM", "Transformer"]
COLOR = {"LSTM": "purple", "Transformer": "green"}
MAIN_RUNS = {"LSTM": "lstm_trainfull", "Transformer": "transformer_trainfull_layers3"} #the run of each model trained on full training set

TRAIN_SIZE = [1000, 5000, 20000, 56355]
CURVE_RUNS = {"LSTM": ["lstm_train1k", "lstm_train5k","lstm_train20k", "lstm_trainfull",],
              "Transformer": ["transformer_train1k_layers3", "transformer_train5k_layers3", "transformer_train20k_layers3", "transformer_trainfull_layers3"]}

questions = {"devfull": load_subset("devfull"), "testfull": load_subset("testfull")}
databases = {"devfull": DBEngine(PATH_TO_DATA + "dev.db"), "testfull": DBEngine(PATH_TO_DATA + "test.db")}

#read the metrics.json in the run folder
def open_matrics(folder):
    f = open(runs_folder / folder / "metrics.json", encoding="utf8")
    result = json.load(f)
    f.close()
    return result

#save a list of rows as a csv table in output/analysis
def write_csv(name, rows):
    f = open(table_folder / name, "w", newline="", encoding="utf8")
    csv.writer(f, lineterminator="\n").writerows(rows)
    f.close()

#save the current figure in the figure folder and close it
def save_figure(name):
    plt.savefig(figure_folder / name, dpi=300, bbox_inches="tight")
    plt.close()

#grade every prediction in a fun folder the same way as the official evaluator does, keeping the info needed for the plot
def grade(folder):
    subset = open_matrics(folder)["subset"]
    predictions = load_predictions(runs_folder / folder / "predictions.jsonl")
    results = []

    for index in range(len(predictions)):
        question = questions[subset][index]
        correct, exact = grade_one_question(databases[subset], question, predictions[index])
        aggregation, num_conditions = get_query_type(question["sql"])

        if num_conditions <= 1:
            num_conditions = "0 or 1"
        elif num_conditions == 2:
            num_conditions = "2"
        else:
            num_conditions = "3+"

        results.append({"correct": correct, "aggregation": aggregation, "conditions": num_conditions,
                        "error": error_part(predictions[index], question["sql"]), "prediction": predictions[index]})
        
    return results

def paired_test(before, after):
    fixed = 0
    broke = 0
    for index in range(len(before)):
        if after[index]["correct"] and not before[index]["correct"]:
            fixed = fixed + 1
        if before[index]["correct"] and not after[index]["correct"]:
            broke = broke + 1
    tail = 0

    for element in range(min(fixed, broke) + 1):
        tail = tail + math.comb(fixed + broke, element)

    return [fixed, broke, fixed - broke, min(1.0, 2 * tail / 2 ** (fixed + broke))]

#summary table with one row for every LSTM and Transformer evaluation
rows = []
for path in runs_folder.glob("*/*/metrics.json"):
    run = path.parent.parent.name
    if (run.startswith("lstm") or run.startswith("transformer")) and path.parent.name != "train":
        m = open_matrics(run + "/" + path.parent.name)
        rows.append([run, m["subset"], m["decoding"], m["n"], round(100 * m["ex_accuracy"], 1), round(100 * m["lf_accuracy"], 1),
                     m["unparseable"], m.get("switched", ""), m["seconds_per_question"], m.get("peak_memory_gb", "")])

rows.sort()
write_csv("seq2seq_summary.csv", [["model", "set", "decoding", "n", "execution", "exact", "unparseable", "switched", "s_per_question", "peak_gb"]] + rows)

#cost table for every learning curve run, the cost vs accuracy table, and the learning curve figure
cost_rows = [["model", "training questions", "epochs", "minutes", "peak GB", "parameters", "dev execution"]]
point_rows = [["setup", "training minutes", "seconds per test questions", "test execution"]]
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for model in MODELS:
    minutes = []
    accuracy = []
    for run in CURVE_RUNS[model]:
        train = open_matrics(run + "/train")
        cost_rows.append([run, train["examples"], train["epochs"], train["minutes"], train["peak_memory_gb"], train["parameters"],
                          round(100 * open_matrics(run + "/devfull")["ex_accuracy"], 1)])
        minutes.append(train["minutes"])
        accuracy.append(round(100 * open_matrics(run + "/testfull")["ex_accuracy"], 1))

    run = MAIN_RUNS[model]
    final = round(100 * open_matrics(run + "/testfull_beam5_skip_empty_equals")["ex_accuracy"], 1)
    seconds = open_matrics(run + "/testfull_beam5")["seconds_per_question"] + open_matrics(run + "/testfull_beam5_skip_empty_equals")["seconds_per_question"]
    point_rows.append([model + ", greedy", minutes[-1], round(open_matrics(run + "/testfull")["seconds_per_question"], 3), accuracy[-1]])
    point_rows.append([model + ", final setup", minutes[-1], round(seconds, 3), final])

    axes[0].plot(TRAIN_SIZE, accuracy, "o-", color=COLOR[model], label=model + ", greedy")
    axes[0].plot(TRAIN_SIZE[-1], final, "*", color=COLOR[model], label=model + ", final setup")
    axes[1].plot(minutes, accuracy, "o-", color=COLOR[model])
    axes[1].plot(minutes[-1], final, "*", color=COLOR[model])

write_csv("seq2seq_cost.csv", cost_rows)
write_csv("seq2seq_cost_vs_accuracy.csv", point_rows)

axes[0].set_xscale("log")
axes[0].set_xticks(TRAIN_SIZE, ["1k", "5k", "20k", "56k"])
axes[0].set_ylim(0, 100)
axes[0].set_xlabel("training questions")
axes[0].set_ylabel("test execution accuracy (%)")
axes[0].set_title("learning curve")
axes[0].legend()
axes[1].set_xscale("log")
axes[1].set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
axes[1].set_xlabel("training minutes on a T4 GPU")
axes[1].set_title("cost vs accuracy")
save_figure("seq2seq_learning_curve_and_cost.png")

#accuracy of the final setup on test for each query type
TYPES = {"aggregation": ["none", "COUNT", "SUM", "MAX", "MIN", "AVG"], "conditions": ["0 or 1", "2", "3+"]}
type_rows = [["setup", "kind", "type", "n", "execution"]]
final_test = {}
wrong = {}
for model in MODELS:
    final_test[model] = grade(MAIN_RUNS[model] + "/testfull_beam5_skip_empty_equals")
    for kind in TYPES:
        for query_type in TYPES[kind]:
            right = []
            for result in final_test[model]:
                if result[kind] == query_type:
                    right.append(result["correct"])
            type_rows.append([model + ", final setup", kind, query_type, len(right), round(100 * (sum(right) / len(right)), 1)])

    wrong[model] = []
    for result in final_test[model]:
        if not result["correct"]:
            wrong[model].append(result["error"])

write_csv("seq2seq_by_type.csv", type_rows)

#how many wrong test answer come from each part of the query
error_rows = [["error_part", "LSTM, final setup", "LSTM, final setup, share %", "Transformer, final setup", "Transformer, final setup, share %"]]
for part in ERROR_PARTS:
    row = [part]
    for model in MODELS:
        row.append(wrong[model].count(part))
        row.append(round(100 * wrong[model].count(part) / len(wrong[model]), 1))
    error_rows.append(row)

write_csv("seq2seq_errors.csv", error_rows)

rows = [["comparison", "fixed", "broken", "net", "p"]]
for model in MODELS:
    for subset in ["dev", "test"]:
        greedy = grade(MAIN_RUNS[model] + "/" + subset + "full")
        rule = grade(MAIN_RUNS[model] + "/" + subset + "full_beam5_skip_empty_equals")
        rows.append([model + ": greedy -> rule, " + subset] + paired_test(greedy, rule))
rows.append(["LSTM: random embeddings -> GloVe, dev"] + paired_test(grade("lstm_trainfull_random/devfull"), grade("lstm_trainfull/devfull")))
rows.append(["Transformer train20k: random embeddings -> GloVe, dev"] + paired_test(grade("transformer_train20k_random/devfull"), grade("transformer_train20k/devfull")))
rows.append(["LSTM -> Transformer, final setup, test"] + paired_test(final_test["LSTM"], final_test["Transformer"]))
write_csv("seq2seq_paired_tests.csv", rows)

#100 wrong dev answers of each model's final setup to read through by hand, with the gold and model sql
rows = []
for model in MODELS:
    dev = grade(MAIN_RUNS[model] + "/devfull_beam5_skip_empty_equals")
    wrong_lines = []
    for line in range(len(dev)):
        if not dev[line]["correct"]:
            wrong_lines.append(line)   

    random.seed(0)
    for line in random.sample(wrong_lines, 100):
        question = questions["devfull"][line]
        header = question["table"]["header"]
        if "query" in dev[line]["prediction"]:
            model_sql = to_sql(dev[line]["prediction"]["query"], header)
        else:
            model_sql = "unparseable: " + dev[line]["prediction"]["error"]
        rows.append([model, dev[line]["error"], line, question["question"], to_sql(question["sql"], header), model_sql])
rows.sort()
write_csv("seq2seq_error_sample.csv", [["model", "error type", "dev line", "question", "gold SQL", "model SQL"]] + rows)
