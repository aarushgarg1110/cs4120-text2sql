"""WikiSQL statistics for the report's Data section, printed as markdown tables and saved to outputs/data_stats.md.

    uv run python scripts/data_stats.py
"""
from pathlib import Path

import duckdb

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "wikisql" / "raw"
OUT = REPO / "outputs" / "data_stats.md"
SPLITS = ["train", "dev", "test"]
# title -> query over the tables _load builds. Printed in this order, one markdown table each.
STATS = {
    "Size per split": """
        SELECT split, count(*) AS questions, count(DISTINCT table_id) AS tables,
               round(count(*) / count(DISTINCT table_id), 2) AS questions_per_table,
               median(len(string_split(trim(question), ' '))) AS median_words,
               max(len(string_split(trim(question), ' '))) AS max_words
        FROM questions GROUP BY split ORDER BY split_order(split)
    """,
    "Columns per table (tables with questions)": """
        SELECT s.split, min(len(s.header)) AS min_columns, median(len(s.header)) AS median_columns,
               max(len(s.header)) AS max_columns,
               round(100.0 * avg(len(list_filter(s.types, lambda x: x = 'real')) / len(s.types)), 1) AS pct_numeric_columns
        FROM schemas s SEMI JOIN questions q ON q.table_id = s.id AND q.split = s.split
        GROUP BY s.split ORDER BY split_order(s.split)
    """,
    "Aggregation, % of questions": """
        PIVOT (
            SELECT split, agg_name(sql.agg) AS aggregation,
                   round(100.0 * count(*) / sum(count(*)) OVER (PARTITION BY split), 1) AS pct
            FROM questions GROUP BY split, aggregation
        ) ON split IN ('train', 'dev', 'test') USING first(pct)
        ORDER BY train DESC
    """,
    "WHERE conditions per question, % of questions": """
        PIVOT (
            SELECT split, json_array_length(sql.conds) AS where_conditions,
                   round(100.0 * count(*) / sum(count(*)) OVER (PARTITION BY split), 1) AS pct
            FROM questions GROUP BY split, where_conditions
        ) ON split IN ('train', 'dev', 'test') USING first(pct)
        ORDER BY where_conditions
    """,
    "Condition operators, % of conditions": """
        PIVOT (
            SELECT split, op_name(op) AS operator,
                   round(100.0 * count(*) / sum(count(*)) OVER (PARTITION BY split), 1) AS pct
            FROM conditions GROUP BY split, operator
        ) ON split IN ('train', 'dev', 'test') USING first(pct)
        ORDER BY train DESC
    """,
    "Query templates in train (aggregation + sorted operators)": """
        WITH ranked AS (
            SELECT count(*) AS n, row_number() OVER (ORDER BY count(*) DESC) AS top
            FROM templates WHERE split = 'train' GROUP BY template
        )
        SELECT count(*) AS templates,
               round(100.0 * sum(n) FILTER (WHERE top <= 5) / sum(n), 1) AS pct_covered_by_top5,
               round(100.0 * sum(n) FILTER (WHERE top <= 20) / sum(n), 1) AS pct_covered_by_top20
        FROM ranked
    """,
    "Most common templates in train": """
        SELECT template, count(*) AS questions, round(100.0 * count(*) / sum(count(*)) OVER (), 1) AS pct
        FROM templates WHERE split = 'train' GROUP BY template ORDER BY questions DESC LIMIT 6
    """,
    "Select column named in the question, % of questions": """
        SELECT q.split,
               round(100.0 * avg((strpos(lower(q.question), lower(s.header[q.sql.sel + 1])) > 0)::INT), 1)
                   AS pct_select_column_in_question
        FROM questions q JOIN schemas s ON s.id = q.table_id AND s.split = q.split
        GROUP BY q.split ORDER BY split_order(q.split)
    """,
    "WHERE values found in the question (ignoring case)": """
        SELECT split, count(*) AS conditions,
               count(*) FILTER (WHERE strpos(lower(question), lower(val)) = 0) AS values_not_found,
               round(100.0 * avg((strpos(question, val) = 0 AND strpos(lower(question), lower(val)) > 0)::INT), 1)
                   AS pct_found_only_ignoring_case
        FROM conditions GROUP BY split ORDER BY split_order(split)
    """,
    "Conditions on numeric columns, % of conditions": """
        SELECT c.split, round(100.0 * avg((s.types[c.col + 1] = 'real')::INT), 1) AS pct_numeric_column,
               round(100.0 * avg((c.op > 0)::INT), 1) AS pct_greater_or_less
        FROM conditions c JOIN schemas s ON s.id = c.table_id AND s.split = c.split
        GROUP BY c.split ORDER BY split_order(c.split)
    """,
    "Tables shared between splits": """
        WITH used AS (SELECT DISTINCT split, table_id FROM questions),
             pairs(a, b) AS (VALUES ('train', 'dev'), ('train', 'test'), ('dev', 'test'))
        SELECT p.a || ' & ' || p.b AS splits,
               (SELECT count(*) FROM used x JOIN used y ON x.table_id = y.table_id
                WHERE x.split = p.a AND y.split = p.b) AS shared_tables
        FROM pairs p
    """,
}


def _load(con: duckdb.DuckDBPyConnection) -> None:
    """What every statistic reads: one row per question, per table (schema), per WHERE condition and per
    question template, plus macros that turn WikiSQL's numbers into names."""
    con.execute("CREATE MACRO agg_name(i) AS ['none', 'MAX', 'MIN', 'COUNT', 'SUM', 'AVG'][i + 1]")
    con.execute("CREATE MACRO op_name(i) AS ['=', '>', '<'][i + 1]")
    con.execute(f"CREATE MACRO split_order(s) AS list_position({SPLITS}, s)")
    question_files = [str(RAW / f"{split}.jsonl") for split in SPLITS]
    table_files = [str(RAW / f"{split}.tables.jsonl") for split in SPLITS]
    con.execute(f"""
        CREATE TABLE questions AS
        SELECT row_number() OVER () AS qid, split_part(parse_filename(filename), '.', 1) AS split, table_id, question, sql
        FROM read_json({question_files}, format='newline_delimited', filename=true,
                       columns={{table_id: 'VARCHAR', question: 'VARCHAR', sql: 'STRUCT(sel INT, conds JSON, agg INT)'}})
    """)
    con.execute(f"""
        CREATE TABLE schemas AS
        SELECT split_part(parse_filename(filename), '.', 1) AS split, id, header, types
        FROM read_json({table_files}, format='newline_delimited', filename=true,
                       columns={{id: 'VARCHAR', header: 'VARCHAR[]', types: 'VARCHAR[]'}})
    """)
    con.execute("""
        CREATE TABLE conditions AS
        SELECT q.qid, q.split, q.question, q.table_id, (cond->>0)::INT AS col, (cond->>1)::INT AS op, cond->>2 AS val
        FROM questions q, unnest(from_json(q.sql.conds, '["JSON"]')) AS u(cond)
    """)
    # A template ignores which columns and values a query uses: "COUNT with = AND >".
    con.execute("""
        CREATE TABLE templates AS
        SELECT q.qid, q.split, agg_name(q.sql.agg) || ' with ' || coalesce(
                   (SELECT string_agg(op_name(c.op), ' AND ' ORDER BY c.op) FROM conditions c WHERE c.qid = q.qid),
                   'no WHERE') AS template
        FROM questions q
    """)


def _markdown(result: duckdb.DuckDBPyRelation) -> str:
    """A query result as a markdown table; whole numbers get thousands separators."""
    lines = ["| " + " | ".join(result.columns) + " |", "|" + "---|" * len(result.columns)]
    for row in result.fetchall():
        lines.append("| " + " | ".join(f"{v:,}" if isinstance(v, int) else str(v) for v in row) + " |")
    return "\n".join(lines)


def main() -> None:
    con = duckdb.connect()
    _load(con)
    report = "\n\n".join(f"## {title}\n{_markdown(con.sql(query))}" for title, query in STATS.items())
    OUT.write_text(f"# WikiSQL statistics\nWritten by scripts/data_stats.py.\n\n{report}\n")
    print(report)


if __name__ == "__main__":
    main()
