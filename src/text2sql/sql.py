"""Convert between WikiSQL's structured queries and SQL text.

WikiSQL stores a query as numbers, {"sel": column index, "agg": index into AGG_OPS,
"conds": [[column index, index into COND_OPS, value], ...]}, and the official evaluator
scores those numbers. A language model reads and writes SQL text instead. This module
is the bridge in both directions, and nothing in it is specific to one model.

AGG_OPS and COND_OPS keep the order of the official lib/query.py, because the
stored numbers are positions in these lists.
"""
import re

AGG_OPS = ["", "MAX", "MIN", "COUNT", "SUM", "AVG"]
COND_OPS = ["=", ">", "<"]

# A quoted string, inner quotes doubled: 'O''Neal' or "Height ""ft""".
_QUOTED = re.compile(r"""('(?:[^']|'')*'|"(?:[^"]|"")*")""")
# A quoted column name at the start of a condition: "No.", `No.` or [No.].
_NAME_AT_START = re.compile(r'"(?:[^"]|"")*"|`[^`]*`|\[[^\]]*\]')
# A comparison operator, longest first, so ">=" is read whole and not as ">".
_OPERATOR = re.compile(r">=|<=|!=|<>|=|>|<")
# SQL that WikiSQL's format can't express.
_UNSUPPORTED = re.compile(r"\b(?:ORDER\s+BY|GROUP\s+BY|HAVING|LIMIT|JOIN|UNION|OR)\b", re.IGNORECASE)


def to_sql(query: dict, header: list[str]) -> str:
    """Write a query as SQL with real column names, e.g. SELECT COUNT("Player") FROM table WHERE "Team" = 'Toronto'.

    :param query: {"sel": column index, "agg": index into AGG_OPS, "conds": [[column index, index into COND_OPS, value], ...]}
    :param header: the table's column names in order; the query's column indices point into it
    :return: one SQL statement on a table named `table`, with names in double quotes, text values in
        single quotes and numbers bare
    """
    column = quote_name(header[query["sel"]])
    select = f"{AGG_OPS[query['agg']]}({column})" if query["agg"] else column
    conditions = [f"{quote_name(header[col])} {COND_OPS[op]} {_quote_value(value)}" for col, op, value in query["conds"]]
    where = " WHERE " + " AND ".join(conditions) if conditions else ""
    return f"SELECT {select} FROM table{where}"


def quote_name(name: str) -> str:
    """Column names go in double quotes; a quote inside a name is doubled, as SQL requires.

    :param name: a column name from the table's header
    :return: the name in double quotes, with any double quote inside it doubled
    """
    return '"' + name.replace('"', '""') + '"'


def _quote_value(value: str | int | float) -> str:
    """Numbers stay bare; text goes in single quotes, with inner single quotes doubled.

    :param value: a condition's value from a WikiSQL query, text or a number
    :return: the value written as SQL
    """
    if isinstance(value, (int, float)):
        return str(value)
    return "'" + value.replace("'", "''") + "'"


def _tag_quoted(text: str) -> list[tuple[bool, str]]:
    """Cut text into bare text and '...' or "..." strings, each tagged with whether it is quoted.

    _QUOTED has exactly one capturing group, so re.split keeps every quoted string in its result,
    always at an odd position: bare, quoted, bare, ..., bare, with empty strings filling the gaps.

    :param text: SQL text
    :return: (is_quoted, part) pairs, in order, that join back into text
    """
    return [(i % 2 == 1, part) for i, part in enumerate(_QUOTED.split(text))]


def _split_outside_quotes(text: str, separator: str) -> list[str]:
    """Split on a regex, but never inside '...' or "..." (SQL text values and column names).

    :param text: SQL text
    :param separator: a regex to split on, matched ignoring case
    :return: the pieces between separators, with quoted strings kept whole
    """
    pieces = [""]
    for quoted, part in _tag_quoted(text):
        if quoted:
            pieces[-1] += part
        else:
            # 'Team = 5 AND No > 3' -> 'Team = 5' joins the current piece, 'No > 3' starts a new one
            first, *rest = re.split(separator, part, flags=re.IGNORECASE)
            pieces[-1] += first
            pieces.extend(rest)
    return pieces


def clean_output(text: str) -> str:
    """Pull one SQL statement out of a model's reply: drop code fences and chatter, keep the first statement.

    :param text: a model's raw reply
    :return: the statement from SELECT up to the first ";" or blank line, with whitespace collapsed
        outside quotes
    :raises ValueError: if the reply has no SELECT
    """
    # 'Sure!\n```sql\nSELECT ...' -> 'SELECT ...'
    text = text.replace("```sql", " ").replace("```", " ")
    start = re.search(r"\bSELECT\b", text, flags=re.IGNORECASE)
    if start is None:
        raise ValueError("no SELECT in output")

    # 'SELECT ...;\n\nThis counts them.' -> 'SELECT ...'
    statement = _split_outside_quotes(text[start.start():], r";|\n\s*\n")[0]

    # 'SELECT  "Player"\nFROM table' -> 'SELECT "Player" FROM table', with spacing inside quotes kept
    parts = [part if quoted else re.sub(r"\s+", " ", part) for quoted, part in _tag_quoted(statement)]
    return "".join(parts).strip()


def parse_sql(text: str, header: list[str]) -> dict:
    """Parse a model's SQL into WikiSQL's structure. Raises ValueError for anything WikiSQL can't express.

    :param text: a model's raw reply; code fences, chatter and a trailing ";" are fine
    :param header: the table's column names in order; column references are matched against these
    :return: {"sel": column index, "agg": index into AGG_OPS, "conds": [[column index, index into COND_OPS, value], ...]},
        with condition values left as text (the evaluator converts numbers itself)
    :raises ValueError: no SELECT or FROM, an unknown column, or SQL WikiSQL can't express (ORDER BY, OR, >=, ...)
    """
    statement = clean_output(text)
    # 'SELECT ... ORDER BY "No."' is rejected, but ORDER BY inside a quoted value is fine
    if any(_UNSUPPORTED.search(part) for quoted, part in _tag_quoted(statement) if not quoted):
        raise ValueError("uses SQL that WikiSQL can't express")

    # 'SELECT COUNT("player") AS n FROM table WHERE ...' -> 'SELECT COUNT("player") AS n' + 'table WHERE ...'
    select_part, *rest = _split_outside_quotes(statement, r"\s+FROM\s+")
    if not rest:
        raise ValueError("no FROM clause")
    agg, sel = _parse_select(re.sub(r"^SELECT\s+", "", select_part, flags=re.IGNORECASE), header)

    # 'table WHERE "Team" = 'Toronto' AND "No." > 5' -> ['"Team" = 'Toronto'', '"No." > 5']
    where = _split_outside_quotes(rest[0], r"\s+WHERE\s+")
    conditions = _split_outside_quotes(where[1], r"\s+AND\s+") if len(where) > 1 else []
    return {"sel": sel, "agg": agg, "conds": [_parse_condition(c, header) for c in conditions]}


def _parse_select(text: str, header: list[str]) -> tuple[int, int]:
    """'COUNT("Player") AS n' -> (aggregation index, column index). A bare column means no aggregation.

    :param text: the SELECT clause without the word SELECT
    :param header: the table's column names in order
    :return: (index into AGG_OPS, column index)
    :raises ValueError: if the column is not in the header
    """
    # 'COUNT("Player") AS n' -> 'COUNT("Player")': an alias only names the result
    text = re.sub(r"\s+AS\s+\w+$", "", text.strip(), flags=re.IGNORECASE)

    # 'COUNT("Player")' -> 'COUNT' + '"Player"'; a bare column like '"Player"' doesn't match
    match = re.fullmatch(r"(MAX|MIN|COUNT|SUM|AVG)\s*\((.+)\)", text, flags=re.IGNORECASE)
    if match is None:
        return 0, _find_column(text, header)

    # COUNT(*) names no column, but WikiSQL's structure needs one, so it becomes column 0
    inner = match.group(2).strip()
    column = 0 if inner == "*" else _find_column(inner, header)
    return AGG_OPS.index(match.group(1).upper()), column


def _parse_condition(text: str, header: list[str]) -> list:
    """Turn one condition, e.g. "Team" = 'Toronto', into [column index, operator index, value].

    :param text: one condition from the WHERE clause
    :param header: the table's column names in order
    :return: [column index, index into COND_OPS, value without its quotes]
    :raises ValueError: no operator, an operator other than =, > or <, or an unknown column
    """
    text = text.strip()
    # '"Inflation Index (2000=100)" > 120' -> the operator search starts after the quoted name
    name = _NAME_AT_START.match(text)
    op = _OPERATOR.search(text, name.end() if name else 0)
    if op is None:
        raise ValueError(f"no operator in {text!r}")
    # '"No." >= 5' is rejected: WikiSQL has no >=, and reading it as > would change the answer
    if op.group() not in COND_OPS:
        raise ValueError(f"unsupported operator {op.group()!r}")
    column = _find_column(text[:op.start()], header)
    return [column, COND_OPS.index(op.group()), _unquote(text[op.end():])]


def _find_column(text: str, header: list[str]) -> int:
    """Match a column reference, quoted or not, to its position in the header, ignoring case and whitespace.

    :param text: a column reference as the model wrote it, e.g. "player" or `School/Club Team`
    :param header: the table's column names in order
    :return: the column's index in header
    :raises ValueError: if no column matches
    """
    name = _unquote(text)
    wanted = _squash(name)
    squashed = [_squash(h) for h in header]
    if wanted not in squashed:
        raise ValueError(f"unknown column {name!r}")
    return squashed.index(wanted)


def _squash(name: str) -> str:
    """Lowercase with all whitespace removed, the way the official lib/query.py compares column names.

    :param name: a column name or a reference to one
    :return: the squashed name, e.g. "School/Club Team" -> "school/clubteam"
    """
    return re.sub(r"\s+", "", name).lower()


def _unquote(text: str) -> str:
    """Strip one layer of SQL quotes ('...', "...", `...`, [...]) and undo doubled quotes inside.

    :param text: a name or value as the model wrote it, e.g. 'O''Neal' or [No.]
    :return: the text inside the quotes, e.g. O'Neal or No.; unquoted text comes back stripped of spaces
    """
    text = text.strip()
    if len(text) >= 2 and (text[0], text[-1]) in {("'", "'"), ('"', '"'), ("`", "`"), ("[", "]")}:
        inner = text[1:-1]
        return inner.replace(text[0] * 2, text[0]) if text[0] in "'\"" else inner
    return text
