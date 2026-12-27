"""JaWildText receipt KIE. One token per nonempty normalized field/value pair."""

import json
import re
import unicodedata
from collections import Counter

from simple_evals_mm.models import Task

HEADERS = ("store_name", "store_address", "receipt_id", "date", "time", "total_amount", "tax_amount")
ITEM_KEYS = ("item_name", "item_price", "item_quantity")
# Only unwrap a single standalone code block. Never search for a plausible answer inside prose.
_FENCE = re.compile(r"```[ \t]*(?:json[ \t]*)?\r?\n(.*)\n[ \t]*```", re.IGNORECASE | re.DOTALL)


def reference(fields: dict) -> dict:
    """Only the annotation value is a target. Never grade polygon identifiers."""
    def values(row, keys):
        return {key: (row.get(key) or {}).get("value") for key in keys}

    return {**values(fields, HEADERS), "line_items": [values(row, ITEM_KEYS) for row in fields["line_items"] or []]}


def _normalize(value) -> str:
    if value is None or isinstance(value, (bool, dict, list)):
        return ""
    text = unicodedata.normalize("NFKC", str(value)).lower().replace("¥", "")
    return " ".join(re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text).split())


def _unique(pairs):
    obj = {}
    for k, value in pairs:
        if k in obj:
            raise ValueError(f"duplicate JSON key {k}")
        obj[k] = value
    return obj


def _invalid_constant(text):
    raise ValueError(text)


def _items(obj: dict) -> list:
    rows = obj.get("line_items")
    return rows if isinstance(rows, list) else []


def _schema_ok(obj: dict) -> bool:
    def scalar(v):
        return v is None or isinstance(v, str)

    return (set(obj) == {*HEADERS, "line_items"} and all(scalar(obj[k]) for k in HEADERS)
            and isinstance(obj["line_items"], list)
            and all(isinstance(row, dict) and set(row) <= set(ITEM_KEYS) and all(map(scalar, row.values()))
                    for row in obj["line_items"]))


def _tokens(obj: dict) -> Counter:
    # Each repeated item contributes again. Key scopes keep item prices separate from totals.
    tokens = Counter()
    for k, value in obj.items():
        if k != "line_items" and (v := _normalize(value)):
            tokens[(k, v)] += 1
    for item in _items(obj):
        if isinstance(item, dict):
            for k, value in item.items():
                if v := _normalize(value):
                    tokens[("line_items", k, v)] += 1
    return tokens


def score_receipt(task: Task, response: str) -> tuple:
    gold = task.answer
    fence = _FENCE.fullmatch(response.strip())
    payload = fence[1] if fence else response
    try:
        parsed = json.loads(payload, object_pairs_hook=_unique, parse_constant=_invalid_constant)
        json_valid = fence is None  # Raw JSON compliance, independent of extraction.
    except (ValueError, RecursionError):
        parsed, json_valid = None, False
    object_parsed = isinstance(parsed, dict)
    pred = parsed if object_parsed else {}
    expected, observed = _tokens(gold), _tokens(pred)
    tp = (expected & observed).total()
    nf, nt = observed.total(), expected.total()
    reward = 2 * tp / (nf + nt) if nt + nf else float(object_parsed)
    fields = {k: _normalize(gold.get(k)) == _normalize(pred.get(k))
              for k in HEADERS if _normalize(gold.get(k))}
    swapped = (fields.get("total_amount") is False and fields.get("tax_amount") is False
               and _normalize(pred.get("total_amount")) == _normalize(gold["tax_amount"])
               and _normalize(pred.get("tax_amount")) == _normalize(gold["total_amount"]))
    details = {"json_valid": json_valid, "fenced_json": fence is not None and object_parsed,
               "schema_valid": _schema_ok(pred), "field_correct": fields,
               "matched": tp, "missing": nt - tp, "extra": nf - tp, "possible_total_tax_swap": swapped,
               "expected_items": len(_items(gold)), "predicted_items": len(_items(pred))}
    return reward, payload.strip() if object_parsed else None, details
