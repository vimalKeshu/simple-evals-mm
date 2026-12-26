"""Scoring helpers for document tasks. Keep text normalization specific to each benchmark."""

import re
from decimal import Decimal, InvalidOperation

from simple_evals_mm.models import Task


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance using Myers' bit-vector recurrence (one bit per reference character)."""
    if len(a) > len(b):
        a, b = b, a
    if not a:
        return len(b)
    masks = {}
    for i, c in enumerate(a):
        masks[c] = masks.get(c, 0) | (1 << i)
    score = len(a)
    last = 1 << (len(a) - 1)
    positive, negative = -1, 0
    for c in b:
        equal = masks.get(c, 0)
        vertical = equal | negative
        horizontal = (((equal & positive) + positive) ^ positive) | equal
        plus = negative | ~(horizontal | positive)
        minus = positive & horizontal
        score += bool(plus & last) - bool(minus & last)
        plus = (plus << 1) | 1
        positive = (minus << 1) | ~(vertical | plus)
        negative = plus & vertical
    return score


def score_anls(task: Task, response: str) -> tuple:
    """Best normalized edit similarity across accepted references, zero below 0.5."""
    refs = task.answer if isinstance(task.answer, list) else [task.answer]
    if not refs or any(ref is None for ref in refs):
        raise ValueError(f"{task.id}: missing reference")
    answer = response.strip().lower()
    best = 0.0
    for ref in refs:
        target = str(ref).strip().lower()
        length = max(len(target), len(answer))
        best = max(best, 1 - edit_distance(answer, target) / length if length else 1.0)
    return best if best >= 0.5 else 0.0, answer, {"best_similarity": best}


def _number(text: str) -> Decimal | None:
    value = text.strip()
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?%?", value):
        return None
    try:
        number = Decimal(value.removesuffix("%"))
        return number / 100 if value.endswith("%") else number
    except InvalidOperation:
        return None


def score_chart(task: Task, response: str) -> tuple:
    reference, answer = str(task.answer).strip(), response.strip()
    target, pred = _number(reference), _number(answer)
    if target is None:
        return float(reference.lower() == answer.lower()), answer, {"kind": "text"}
    # Includes exactly 5%, with no nonzero tolerance when the reference is zero.
    correct = pred is not None and abs(pred - target) * 20 <= abs(target)
    return float(correct), answer, {"kind": "number", "parse_ok": pred is not None}
