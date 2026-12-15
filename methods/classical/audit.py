"""Independent checks of the May inputs and anonymous comparison of the saved runs.

Reads May labels, so it is an evaluation script: no model or order may import it.
Prints aggregates only. Run after classical.py and `shared score`.

    python -m methods.classical.audit
"""
import json
import math
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from shared.protocol import DATA, OUT, sha, starter
from shared.runs import inspect_run, load_csv, read, snapshot

RUNS = ("P2", "last_buy_v1", "buy_count_v1", "decay30_v1")


def ndcg(ranking, truth):
    """Written from the formula, without starter.ndcg10."""
    if not truth:
        return 0.0
    dcg = math.fsum(1 / math.log2(place + 1)
                    for place, isin in enumerate(ranking[:10], 1) if isin in truth)
    return dcg / math.fsum(1 / math.log2(place + 1)
                           for place in range(1, min(10, len(truth)) + 1))


def raw_buys(cutoff, end, assets):
    """Own pass over transactions.csv: past Buy events and targets by user."""
    seen, past, future = set(), defaultdict(list), defaultdict(set)
    for row in starter.rows(DATA / "transactions.csv"):
        key = tuple(row.values())
        if key in seen:
            continue
        seen.add(key)
        day, isin = row["timestamp"][:10], row["ISIN"]
        if int(row["transactionID"]) < 0 or row["transactionType"] != "Buy" or isin not in assets:
            continue
        if day < cutoff:
            past[row["customerID"]].append((day, isin))
        elif day < end:
            future[row["customerID"]].add(isin)
    return past, future


def check_inputs(meta, rows, assets, labels):
    """Rebuild history, targets, P0-P2 prefixes from raw rows. Returns mismatch counts."""
    past, future = raw_buys(meta["cutoff"], meta["end_exclusive"], assets)
    today, bad = date.fromisoformat(meta["cutoff"]), Counter()
    for uid, row in rows.items():
        buys = past[uid]
        latest, weights = {}, defaultdict(list)
        for day, isin in buys:
            latest[isin] = max(latest.get(isin, ""), day)
            weights[isin].append(2 ** (-(today - date.fromisoformat(day)).days / 30))
        by_date = sorted(latest, key=lambda i: (-date.fromisoformat(latest[i]).toordinal(), i))
        decay = {i: math.fsum(w) for i, w in weights.items()}
        p1, p2 = by_date[:10], sorted(decay, key=lambda i: (-decay[i], i))[:20]
        bad["history"] += Counter(i for _, i in buys) != Counter(row["history"])
        bad["targets"] += future[uid] != set(labels[uid])
        bad["P0_is_CBF"] += row["pools"]["P0"][:10] != row["controls"]["cbf"]
        bad["P1_prefix"] += row["pools"]["P1"][:len(p1)] != p1
        bad["P2_prefix"] += row["pools"]["P2"][:len(p2)] != p2
    return bad


def describe(rows, labels, rankings, base):
    """Aggregates of one run against P2, with hits split into repeat and new targets."""
    out = Counter()
    deltas = []
    for uid, row in rows.items():
        truth, ids = set(labels[uid]), rankings[uid]
        hits = truth & set(ids)
        out["repeat"] += len(hits & row["history"].keys())
        out["new"] += len(hits - row["history"].keys())
        out["changed"] += ids != base[uid]
        out["set_changed"] += set(ids) != set(base[uid])
        delta = ndcg(ids, truth) - ndcg(base[uid], truth)
        out["better"] += delta > 1e-12
        out["worse"] += delta < -1e-12
        deltas.append(delta)
    out["delta"] = math.fsum(deltas) / len(deltas)
    return out


def worksheet(meta, rows, labels, rankings):
    """Private sheet for the student's own calculation. Rule: first user in slice order
    with at least 3 targets and both a hit and a miss, plus the first empty user."""
    case = next(u for u in rows if len(labels[u]) >= 3
                and 0 < len(set(labels[u]) & set(rankings[u])) < len(labels[u]))
    empty = next(u for u in rows if not labels[u])
    raw = [r for r in starter.rows(DATA / "transactions.csv") if r["customerID"] == case
           and "2021-03-01" <= r["timestamp"][:10] < meta["end_exclusive"]]
    path = OUT / "classical" / "artifacts" / "manual_check_may.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(
        note="Private. Compute DCG and IDCG by hand first, then open per_user.json of may_P2.",
        cutoff=meta["cutoff"], end_exclusive=meta["end_exclusive"], user_id=case,
        top10_P2=rankings[case], targets=labels[case],
        events_before_cutoff=rows[case]["events"][-15:],
        raw_transactions_since_march=sorted(raw, key=lambda r: r["timestamp"]),
        empty_user_id=empty), ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return path, len(labels[case])


def main():
    meta, rows, assets = snapshot("may", "P2")
    path = OUT / "slices" / "may" / "labels.json"
    if sha(path) != meta["files"]["labels.json"]:
        raise ValueError("Labels changed")
    labels = read(path)
    print("Расхождения с независимым пересчётом по исходным строкам, пользователей из", len(rows))
    for name, count in check_inputs(meta, rows, assets, labels).items():
        print(f"- {name}: {count}")

    loaded = {}
    for name in RUNS:
        folder = OUT / "classical" / ("may_" + name)
        manifest = inspect_run(folder)
        loaded[name] = load_csv(folder / "predictions.csv", manifest["method"])
        mine = math.fsum(ndcg(loaded[name][u], set(labels[u])) for u in rows) / len(rows)
        if abs(mine - read(folder / "metrics.json")["ndcg_at_10"]) > 1e-12:
            raise ValueError("nDCG differs from shared score: " + name)
    print("- nDCG по собственной формуле: совпал для", len(RUNS), "запусков\n")

    repeat = sum(len(set(labels[u]) & r["history"].keys()) for u, r in rows.items())
    total = sum(map(len, labels.values()))
    print("| Порядок в P2 | nDCG@10 все | С целями | Δ к P2 | Лучше / хуже, чел. |"
          f" Повторы в Top-10 из {repeat} | Новые в Top-10 из {total - repeat} |"
          " Изменён порядок / состав, чел. |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name in RUNS:
        metrics = read(OUT / "classical" / ("may_" + name) / "metrics.json")
        d = describe(rows, labels, loaded[name], loaded["P2"])
        print(f"| may_{name} | {metrics['ndcg_at_10']!r} | {metrics['ndcg_at_10_nonempty']!r} |"
              f" {d['delta']:+.6f} | {d['better']} / {d['worse']} | {d['repeat']} | {d['new']} |"
              f" {d['changed']} / {d['set_changed']} |")
    bought = [len(r["history"]) for r in rows.values()]
    print("\nПользователей с более чем 10 разными купленными активами:", sum(n > 10 for n in bought),
          "· более чем 20:", sum(n > 20 for n in bought))
    sheet, targets = worksheet(meta, rows, labels, loaded["P2"])
    print(f"Лист ручного расчёта ({targets} целей): {Path(sheet).as_posix()}")


if __name__ == "__main__":
    main()
