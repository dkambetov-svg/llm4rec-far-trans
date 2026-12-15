"""Replay a single model response against its ordered P2 candidate pool."""
import json
import re


def parse_array(raw):
    """Return the decoded list and whether its JSON wrapper was repaired."""
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw.strip(), re.I | re.S)
        fragment = fence[1] if fence else raw[raw.find("["):raw.rfind("]") + 1]
        try:
            value = json.loads(fragment)
        except json.JSONDecodeError:
            return None, False
        return (value, True) if isinstance(value, list) else (None, False)
    return (value, False) if isinstance(value, list) else (None, False)


def recover(raw, candidates):
    pool = list(candidates)
    allowed = set(pool)
    if len(pool) < 10 or len(allowed) != len(pool):
        raise ValueError("P2 must contain at least ten unique candidates and no duplicates")
    values, repaired = parse_array(raw)
    kept = list(dict.fromkeys(x for x in values or [] if isinstance(x, str) and x in allowed))[:10]
    valid = len(values or []) == len(kept) == 10
    selected = set(kept)
    extra = [x for x in pool if x not in selected][:10 - len(kept)]
    ordered = [x for x in pool if x in selected]
    return {
        "A": kept if valid else pool[:10],
        "B": kept + extra,
        "D": kept.copy() if valid else ordered + extra,
        "syntax_repaired": repaired,
        "valid": valid,
        "retained": len(kept),
    }
