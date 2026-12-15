"""Three purchase-history orders over the 50 candidates of pool P2.

Every order permutes the same 50 candidates. Equal scores keep the P2 position,
then ISIN. Assets never bought before the cutoff get the lowest score, so they
stay behind all bought assets in their P2 order. Labels are never read here.

    python -m methods.classical.classical            # records the May runs
"""
import json
import time
from collections import Counter
from datetime import date
from pathlib import Path

from shared.protocol import OUT, sha
from shared.runs import record, snapshot

HALF_LIFE_DAYS = 30


def past_buys(events, cutoff):
    """Sorted (day, ISIN) Buy events strictly before the cutoff, repeats kept."""
    return sorted((day[:10], isin) for day, isin, kind in events
                  if kind == "Buy" and day[:10] < cutoff)


def last_buy(buys, cutoff):
    """Day number of the latest Buy."""
    latest = {}
    for day, isin in buys:
        latest[isin] = max(latest.get(isin, 0), date.fromisoformat(day).toordinal())
    return latest


def buy_count(buys, cutoff):
    """Number of Buy events over the whole history."""
    return Counter(isin for _, isin in buys)


def decay30(buys, cutoff):
    """Sum of 2^(-age/30), the same score that builds the P2 prefix."""
    today, scores = date.fromisoformat(cutoff), Counter()
    for day, isin in buys:
        scores[isin] += 2 ** (-(today - date.fromisoformat(day)).days / HALF_LIFE_DAYS)
    return scores


METHODS = {"last_buy": last_buy, "buy_count": buy_count, "decay30": decay30}


def rank(candidates, scores):
    """Permute candidates by score, missing = lowest, ties by position, then ISIN."""
    if len(set(candidates)) != len(candidates):
        raise ValueError("Repeated candidates")
    position = {isin: i for i, isin in enumerate(candidates)}
    return sorted(candidates, key=lambda i: (-scores.get(i, 0), position[i], i))


def orders(rows, name):
    """Full order of the 50 candidates for every user."""
    return {uid: rank(row["candidates"],
                      METHODS[name](past_buys(row["events"], row["cutoff"]), row["cutoff"]))
            for uid, row in rows.items()}


def save_order(run, full):
    """Private full order for the fusion role, LF and UTF-8 on every platform."""
    path = OUT / "classical" / "artifacts" / run / "order.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(full, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    return path


def main(split="may", version="v1"):
    for name in METHODS:
        start = time.perf_counter()
        meta, rows, _ = snapshot(split, "P2")
        full = orders(rows, name)
        seconds = time.perf_counter() - start
        run = f"{split}_{name}_{version}"
        path = save_order(run, full)
        config = dict(order=name, pool_sha=meta["pools"]["P2"], order_sha256=sha(path),
                      code_sha256=sha(Path(__file__)), ties="P2 position, then ISIN",
                      missing="lowest",
                      half_life_days=HALF_LIFE_DAYS if name == "decay30" else None)
        print(record("classical", run, split, "P2", name + "_P2",
                     {uid: ids[:10] for uid, ids in full.items()}, config,
                     {"generation_s": seconds}), sha(path))


if __name__ == "__main__":
    # These heuristics are diagnostic controls. The plan evaluates them on May only.
    main()
