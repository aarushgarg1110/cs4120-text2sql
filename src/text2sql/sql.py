"""Convert between WikiSQL's structured queries and SQL text.

A WikiSQL query is a dict: {"sel": column index, "agg": index into AGG_OPS,
"conds": [[column index, index into COND_OPS, value], ...]}.
"""
import re

AGG_OPS = ["", "MAX", "MIN", "COUNT", "SUM", "AVG"]  # same order as the official lib/query.py
COND_OPS = ["=", ">", "<"]


def to_sql(query: dict, header: list[str]) -> str:
    """Write a query as SQL with real column names, e.g. SELECT COUNT("Player") FROM table WHERE "Team" = 'Toronto'."""
    column = quote_name(header[query["sel"]])
    select = f"{AGG_OPS[query['agg']]}({column})" if query["agg"] else column
    conditions = [f"{quote_name(header[col])} {COND_OPS[op]} {_quote_value(value)}" for col, op, value in query["conds"]]
    where = " WHERE " + " AND ".join(conditions) if conditions else ""
    return f"SELECT {select} FROM table{where}"


def quote_name(name: str) -> str:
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


_UNSUPPORTED = r"\b(?:ORDER\s+BY|GROUP\s+BY|HAVING|LIMIT|JOIN|UNION|OR)\b"


def parse_sql(text: str, header: list[str]) -> dict:
    """Parse a model's SQL into WikiSQL's structure. Raises ValueError for anything WikiSQL can't express."""
    statement = clean_output(text)
    if len(_split_outside_quotes(statement, _UNSUPPORTED)) > 1:
        raise ValueError("uses SQL that WikiSQL can't express")
    select_part, *rest = _split_outside_quotes(statement, r"\s+FROM\s+")
    if not rest:
        raise ValueError("no FROM clause")
    agg, sel = _parse_select(re.sub(r"^SELECT\s+", "", select_part, flags=re.IGNORECASE), header)
    where = _split_outside_quotes(rest[0], r"\s+WHERE\s+")
    conditions = _split_outside_quotes(where[1], r"\s+AND\s+") if len(where) > 1 else []
    return {"sel": sel, "agg": agg, "conds": [_parse_condition(c, header) for c in conditions]}


def _parse_select(text: str, header: list[str]) -> tuple[int, int]:
    """'COUNT("Player") AS n' -> (aggregation index, column index). A bare column means no aggregation."""
    text = re.sub(r"\s+AS\s+\w+$", "", text.strip(), flags=re.IGNORECASE)  # a result alias changes nothing
    match = re.fullmatch(r"(MAX|MIN|COUNT|SUM|AVG)\s*\((.+)\)", text, flags=re.IGNORECASE)
    if match is None:
        return 0, _find_column(text, header)
    inner = match.group(2).strip()
    column = 0 if inner == "*" else _find_column(inner, header)  # COUNT(*) counts rows, like any column
    return AGG_OPS.index(match.group(1).upper()), column


_NAME_AT_START = re.compile(r'"(?:[^"]|"")*"|`[^`]*`|\[[^\]]*\]')
_OPERATOR = re.compile(r">=|<=|!=|<>|=|>|<")


def _parse_condition(text: str, header: list[str]) -> list:
    """'"Team" = 'Toronto'' -> [column index, operator index, value]."""
    text = text.strip()
    name = _NAME_AT_START.match(text)  # a quoted name may itself contain =, < or >
    op = _OPERATOR.search(text, name.end() if name else 0)
    if op is None:
        raise ValueError(f"no operator in {text!r}")
    if op.group() not in COND_OPS:
        raise ValueError(f"unsupported operator {op.group()!r}")
    return [_find_column(text[:op.start()], header), COND_OPS.index(op.group()), _unquote(text[op.end():])]


def _find_column(text: str, header: list[str]) -> int:
    """Match a column reference, quoted or not, to its position in the header, ignoring case and whitespace."""
    name = _squash(_unquote(text))
    squashed = [_squash(h) for h in header]
    if name not in squashed:
        raise ValueError(f"unknown column {_unquote(text)!r}")
    return squashed.index(name)


def _squash(name: str) -> str:
    """Lowercase with all whitespace removed, the way the official lib/query.py compares column names."""
    return re.sub(r"\s+", "", name).lower()


def _unquote(text: str) -> str:
    """Strip one layer of SQL quotes ('...', "...", `...`, [...]) and undo doubled quotes inside."""
    text = text.strip()
    if len(text) >= 2 and (text[0], text[-1]) in {("'", "'"), ('"', '"'), ("`", "`"), ("[", "]")}:
        inner = text[1:-1]
        return inner.replace(text[0] * 2, text[0]) if text[0] in "'\"" else inner
    return text
