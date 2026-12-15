"""Paired analysis of A/B/D on a development split and the failure case. No user IDs printed.

Run from repository root after replay and score:
    python3 -m methods.generative.analyze may outputs/generative/journals/may_journal_v1.jsonl
Prints aggregates (safe to publish) and one pseudonymised failure case.
"""
import argparse
import json
import random
from pathlib import Path

from shared import runs
from shared.protocol import OUT
from .recovery import parse_array


def per_user(split, name):
    return {r["user_id"]: r for r in runs.read(OUT / "generative" / f"{split}_{name}_v1" / "per_user.json")}


def paired(a, b, users):
    d = [b[u]["ndcg_at_10"] - a[u]["ndcg_at_10"] for u in users]
    t = [x for u, x in zip(users, d) if a[u]["relevant_count"]]
    return dict(mean=sum(d) / len(d), better=sum(x > 0 for x in d), worse=sum(x < 0 for x in d),
                equal=sum(x == 0 for x in d), nonzero_with_targets=sum(x != 0 for x in t)), d


def bootstrap(d, reps=10000, seed=42):
    rng, n = random.Random(seed), len(d)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return [means[int(0.025 * reps)], means[int(0.975 * reps) - 1]]


def main(split, journal):
    meta, rows, _ = runs.snapshot(split, "P2")
    users = list(rows)
    labels = runs.read(OUT / "slices" / split / "labels.json")
    A, B, D = (per_user(split, p) for p in "ABD")
    diag = runs.read(OUT / "generative" / f"{split}_B_v1" / "config.json")["diagnostics"]
    lists = {p: runs.load_csv(OUT / "generative" / f"{split}_{p}_v1" / "predictions.csv", p) for p in "ABD"}
    answers = {e["user_id"]: e for e in map(json.loads, Path(journal).read_text().splitlines())}

    invalid = [u for u in users if not diag[u]["valid"]]
    ba, d_ba = paired(A, B, users)
    bd, d_bd = paired(D, B, users)
    da, _ = paired(A, D, users)
    # A and B coincide on valid answers, so the whole difference comes from invalid ones.
    check = sum(B[u]["ndcg_at_10"] - A[u]["ndcg_at_10"] for u in invalid) / len(users)
    out = dict(users=len(users), with_targets=sum(A[u]["relevant_count"] > 0 for u in users),
               invalid=len(invalid), invalid_with_targets=sum(A[u]["relevant_count"] > 0 for u in invalid),
               invalid_target_in_pool=sum(bool(set(labels[u]) & set(rows[u]["candidates"])) for u in invalid),
               finish_length=sum(answers[u]["finish_reason"] == "length" for u in users),
               B_minus_A=ba, B_minus_A_from_invalid_only=check,
               decomposition_holds=abs(check - ba["mean"]) < 1e-15,
               B_minus_A_bootstrap_95=bootstrap(d_ba), B_minus_D=bd, D_minus_A=da)
    order = sorted(range(len(users)), key=lambda i: -abs(d_ba[i]))
    if d_ba[order[0]] != 0:
        rest = [x for i, x in enumerate(d_ba) if i != order[0]]
        out["B_minus_A_without_most_influential"] = sum(rest) / len(users)
    print(json.dumps(out, indent=2))

    # Failure case, rule fixed in methods/generative/README.md and paper/README.md.
    buyers = [u for u in users if A[u]["relevant_count"]]
    drops = [u for u in buyers if B[u]["ndcg_at_10"] < A[u]["ndcg_at_10"]]
    if drops:
        case, why = min(drops, key=lambda u: (B[u]["ndcg_at_10"] - A[u]["ndcg_at_10"], users.index(u))), "largest drop of B vs A"
    else:
        miss = [u for u in buyers if set(labels[u]) & set(rows[u]["candidates"])
                and B[u]["ndcg_at_10"] < 1 and not diag[u]["valid"]]
        miss = miss or [u for u in buyers if set(labels[u]) & set(rows[u]["candidates"]) and B[u]["ndcg_at_10"] < 1]
        nopool = [u for u in buyers if not set(labels[u]) & set(rows[u]["candidates"])]
        case, why = (miss[0], "no drop; first miss with a target in the pool") if miss else (nopool[0], "target not in pool")
    cand, truth = rows[case]["candidates"], set(labels[case])
    rank = lambda lst: {i: lst.index(i) + 1 for i in truth if i in lst}
    values, _ = parse_array(answers[case]["response"])
    print(json.dumps(dict(
        rule=why, pseudonym=f"{split}-user-{users.index(case) + 1:03d}", targets=len(truth),
        targets_in_pool=len(truth & set(cand)), p2_rank_of_targets=sorted(rank(cand).values()),
        rank_in_C=sorted(rank(cand[:10]).values()), rank_in_A=sorted(rank(lists["A"][case]).values()),
        rank_in_B=sorted(rank(lists["B"][case]).values()), rank_in_D=sorted(rank(lists["D"][case]).values()),
        answer_valid=diag[case]["valid"], retained=diag[case]["retained"],
        parsed=values is not None, finish_reason=answers[case]["finish_reason"],
        answer_fragment=answers[case]["response"][:240],
        ndcg=dict(A=A[case]["ndcg_at_10"], B=B[case]["ndcg_at_10"], D=D[case]["ndcg_at_10"])),
        indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["may", "july"])
    parser.add_argument("journal", type=Path)
    args = parser.parse_args()
    main(args.split, args.journal)
