"""Local feature projection. Neither client IDs nor instrument IDs leave this module."""
from datetime import date
import hashlib
import re
import string

LABELS = string.ascii_uppercase + string.ascii_lowercase[:24]


def key(seed, row, asset, domain):
    return hashlib.sha256(f"{domain}|{seed}|{row['cutoff']}|{row['user_id']}|{asset}".encode()).digest()


def project(row, assets, variant="base", *, permutation_seed=43):
    if variant not in ("base", "labels", "rows"):
        raise ValueError("variant")
    pool = row["candidates"]
    if len(set(pool)) != 50 or len(pool) != 50:
        raise ValueError("pool")
    seed = permutation_seed if variant == "labels" else 42
    mapping = sorted(pool, key=lambda a: key(seed, row, a, "label"))
    today = date.fromisoformat(row["cutoff"])
    last = {}
    recent = []
    for day, asset, kind in sorted(row["events"]):
        age = (today - date.fromisoformat(day)).days
        if age <= 0:
            raise ValueError("future event")
        if kind == "Buy":
            last[asset] = age
            recent.append([age, mapping.index(asset) if asset in mapping else -1])
    positions = list(enumerate(pool, 1))
    if variant == "rows":
        positions.sort(key=lambda pair: key(permutation_seed, row, pair[1], "row"))
    table = []
    for rank, asset in positions:
        card = assets[asset]
        if card["timestamp"][:10] >= row["cutoff"]:
            raise ValueError("future metadata")
        name = re.sub("[^A-Za-z0-9 ]", " ", card.get("assetShortName") or card["assetName"])
        name = " ".join(name.split())[:22]
        table.append([mapping.index(asset), rank, card["assetCategory"], name,
                      row["history"].get(asset, 0), last.get(asset, -1)])
    body = {"table":table, "recent":recent[-15:]}
    validate_body(body)
    return body, mapping


def validate_body(body):
    if set(body) != {"table", "recent"} or len(body["recent"]) > 15:
        raise ValueError("unexpected data")
    table = body["table"]
    if sorted(x[0] for x in table) != list(range(50)) or sorted(x[1] for x in table) != list(range(1,51)):
        raise ValueError("invalid permutation")
    for idx, rank, category, name, count, age in table:
        if category not in ("Stock","Bond","MTF") or not re.fullmatch("[a-zA-Z0-9 ]{0,22}",name):
            raise ValueError("invalid metadata")
        if not all(type(v) is int for v in (idx,rank,count,age)) or count < 0 or age < -1:
            raise ValueError("invalid counts")
    for age, idx in body["recent"]:
        if type(age) is not int or type(idx) is not int or age <= 0 or not -1 <= idx < 50:
            raise ValueError("invalid Buy")
