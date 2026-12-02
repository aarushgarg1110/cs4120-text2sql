"""How LFM2.5 turns its replies into one answer per question: greedy, beam search, or beam search plus an execution rule.

Each decoding gets its own evaluation folder, e.g. devfull_beam5/. A rule decoding needs no GPU: it reads the
candidates its beam run saved and keeps, per question, the best-ranked one the rule doesn't skip.
"""
from text2sql.execution import RULES, choose

BEAMS = {"beam5": 5, "beam10": 10}
DECODINGS = {
    "greedy": {"num_beams": 1},
    **{beam: {"num_beams": n} for beam, n in BEAMS.items()},
    **{f"{beam}_{rule}": {"from": beam, "rule": rule} for beam in BEAMS for rule in RULES},
}


def evaluation_name(subset: str, decoding: str, limit: int | None = None) -> str:
    """The folder name for one decoding of a subset: the subset (with _limit<N> for a smoke run), then the decoding.

    :param subset: e.g. "devfull"
    :param decoding: a key of DECODINGS; greedy adds nothing, so earlier runs keep their folders
    :param limit: N for a --limit smoke run, else None
    :return: e.g. "devfull", "devfull_beam5" or "dev500_limit16_beam5_skip_empty"
    """
    name = subset + (f"_limit{limit}" if limit else "")
    return name if decoding == "greedy" else f"{name}_{decoding}"


def choose_by_rule(candidates: list[list[dict]], table_ids: list[str], split: str, rule: str) -> tuple[list[dict], int]:
    """Each question's answer under an execution rule, and how many questions it moved off their first candidate.

    :param candidates: per question, its prediction lines best first, as saved in candidates.jsonl
    :param table_ids: per question, its table, in the same order
    :param split: "train", "dev" or "test"
    :param rule: a key of RULES
    :return: (one prediction line per question, how many of those differ from the question's first candidate)
    """
    answers = [choose(lines, table_id, split, rule) for lines, table_id in zip(candidates, table_ids)]
    switched = sum(answer != lines[0] for answer, lines in zip(answers, candidates))
    return answers, switched
