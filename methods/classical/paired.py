"""Paired comparison of two scored development runs on the same pool. Aggregates only.

    python -m methods.classical.paired outputs/classical/may_P2 outputs/classical/may_L_v1

The bootstrap follows paper/README.md: whole users, 10 000 repeats, seed 42. It is
descriptive and does not cover training, period or cohort variability.
"""
import json
import math
import random
import sys
from pathlib import Path

from shared.protocol import OUT, sha
from shared.runs import compare, inspect_run, load_csv, read, snapshot

from .audit import describe


def summary(deltas, repeats=10_000):
    n, mean = len(deltas), math.fsum(deltas) / len(deltas)
    changed = [d for d in deltas if d]
    rng = random.Random(42)
    draws = sorted(math.fsum(rng.choices(deltas, k=n)) / n for _ in range(repeats))
    top = max(deltas, key=abs)
    return dict(delta=mean, nonzero=len(changed),
                ci95=[draws[int(repeats * 0.025)], draws[int(repeats * 0.975) - 1]],
                delta_without_most_influential=(math.fsum(deltas) - top) / (n - 1))


def main(base, other):
    base, other = Path(base), Path(other)
    compare([base, other])  # same slice, same ordered pool, scored CSVs unchanged
    m = inspect_run(base)
    if m["split"] in ("july", "official"):
        raise ValueError("Development only, July stays closed until the team freezes the plan")
    meta, rows, _ = snapshot(m["split"], m["pool"])
    path = OUT / "slices" / m["split"] / "labels.json"
    if sha(path) != meta["files"]["labels.json"]:
        raise ValueError("Labels changed")
    labels = read(path)
    lists = [load_csv(f / "predictions.csv", inspect_run(f)["method"]) for f in (base, other)]
    scores = [{r["user_id"]: r["ndcg_at_10"] for r in read(f / "per_user.json")}
              for f in (base, other)]
    out = dict(base=m["run"], other=inspect_run(other)["run"], users=len(rows),
               with_targets=sum(bool(labels[u]) for u in rows),
               ndcg=[read(f / "metrics.json")["ndcg_at_10"] for f in (base, other)],
               **summary([scores[1][u] - scores[0][u] for u in rows]))
    out["base_hits"] = {k: describe(rows, labels, lists[0], lists[0])[k] for k in ("repeat", "new")}
    d = describe(rows, labels, lists[1], lists[0])
    out["other_hits"] = {k: d[k] for k in ("repeat", "new")}
    out.update({k: d[k] for k in ("better", "worse", "changed", "set_changed")})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
