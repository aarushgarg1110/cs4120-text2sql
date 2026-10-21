"""Convert between WikiSQL's structured queries and SQL text.

A WikiSQL query is a dict: {"sel": column index, "agg": index into AGG_OPS,
"conds": [[column index, index into COND_OPS, value], ...]}.
"""
import re

AGG_OPS = ["", "MAX", "MIN", "COUNT", "SUM", "AVG"]  # same order as the official lib/query.py
COND_OPS = ["=", ">", "<"]


def to_sql(query: dict, header: list[str]) -> str:
    """Write a query as SQL with real column names, e.g. SELECT COUNT("Player") FROM table WHERE "Team" = 'Toronto'."""
    column = _quote_name(header[query["sel"]])
    select = f"{AGG_OPS[query['agg']]}({column})" if query["agg"] else column
    conditions = [f"{_quote_name(header[col])} {COND_OPS[op]} {_quote_value(value)}" for col, op, value in query["conds"]]
    where = " WHERE " + " AND ".join(conditions) if conditions else ""
    return f"SELECT {select} FROM table{where}"


def _quote_name(name: str) -> str:
    """Column names go in double quotes; a quote inside a name is doubled, as SQL requires."""
    return '"' + name.replace('"', '""') + '"'


def _quote_value(value: str | int | float) -> str:
    """Numbers stay bare; text goes in single quotes, with inner single quotes doubled."""
    if isinstance(value, (int, float)):
        return str(value)
    return "'" + str(value).replace("'", "''") + "'"


_QUOTED = re.compile(r"""('(?:[^']|'')*'|"(?:[^"]|"")*")""")


def _split_outside_quotes(text: str, separator: str) -> list[str]:
    """Split on a regex, but never inside '...' or "..." (SQL text values and column names)."""
    pieces = [""]
    for i, part in enumerate(_QUOTED.split(text)):
        if i % 2:  # odd parts are quoted strings: keep them whole
            pieces[-1] += part
        else:
            first, *rest = re.split(separator, part, flags=re.IGNORECASE)
            pieces[-1] += first
            pieces.extend(rest)
    return pieces


def clean_output(text: str) -> str:
    """Pull one SQL statement out of a model's reply: drop code fences and chatter, keep the first statement."""
    text = text.replace("```sql", " ").replace("```", " ")
    start = re.search(r"\bSELECT\b", text, flags=re.IGNORECASE)
    if start is None:
        raise ValueError("no SELECT in output")
    statement = _split_outside_quotes(text[start.start():], r";|\n\s*\n")[0]
    parts = _QUOTED.split(statement)
    return "".join(p if i % 2 else re.sub(r"\s+", " ", p) for i, p in enumerate(parts)).strip()
