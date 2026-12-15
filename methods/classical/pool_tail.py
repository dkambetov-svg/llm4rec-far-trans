"""Diagnostic of the P2 tail on development slices. It does not change the team pool.

Keeps the bought prefix of P2 and replaces its CBF tail by assets with the most
distinct buyers in the last 30 days. Reports all users and users with at least
three targets, which imitates the published selection rule of the GSB cohort.
Needs the train4, train5 and may slices. Prints aggregates only.

    python -m methods.classical.pool_tail
"""
from shared.protocol import DATA, OUT, sha, starter
from shared.runs import read, snapshot

from .features import recent_buyers


def popular_tail(row, tail):
    bought = row["candidates"][:min(20, len(row["history"]))]
    return list(dict.fromkeys(bought + tail))[:50]


def main():
    print("| Срез | Группа | N | Latest Buy | P2 | Популярный хвост | Потолок P2 | Потолок хвоста |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for split in ("train4", "train5", "may"):
        meta, rows, assets = snapshot(split, "P2")
        events = starter.scan_recent_events(DATA, meta["cutoff"], assets)
        buyers = recent_buyers(events, meta["cutoff"], 30)
        tail = starter.order({i: buyers[i] for i in assets})
        pools = {u: popular_tail(r, tail) for u, r in rows.items()}
        path = OUT / "slices" / split / "labels.json"
        if sha(path) != meta["files"]["labels.json"]:
            raise ValueError("Labels changed")
        labels = read(path)
        for least, title in ((0, "все"), (3, "от трёх целей")):
            users = [u for u in rows if len(labels[u]) >= least]

            def mean(lists):
                return sum(starter.ndcg10(lists(u), set(labels[u])) for u in users) / len(users)

            def ceiling(pool):
                return mean(lambda u: sorted(set(labels[u]) & set(pool(u))))

            values = (mean(lambda u: rows[u]["controls"]["latest_buy"]),
                      mean(lambda u: rows[u]["candidates"]), mean(lambda u: pools[u]),
                      ceiling(lambda u: rows[u]["candidates"]), ceiling(lambda u: pools[u]))
            print(f"| {split} | {title} | {len(users)} | " + " | ".join(f"{v:.4f}" for v in values) + " |")


if __name__ == "__main__":
    main()
