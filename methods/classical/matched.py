"""Post-selection development diagnostic. Only information shown by gen_v1 at inference."""
from collections import Counter
from datetime import date
import math
import re
from time import perf_counter

import lightgbm as lgb
import numpy as np

from shared.protocol import OUT, sha
from shared.runs import snapshot, read, record, score
from methods.generative.prompts import name, details
from .train import TRAIN, PARAMS, TREES, join_labels
from .predict import orders


def features(row, assets):
    # No events, sales, other customers, target columns or history timestamps beyond the last 15.
    history = row["history"]
    recent = row["recent_buys"]
    cutoff = date.fromisoformat(row["cutoff"])
    age = {}
    for d, a in recent:
        days = (cutoff - date.fromisoformat(d)).days
        if days <= 0:
            raise ValueError("future event")
        age.setdefault(a, []).append(days)

    def tokens(a):
        return set(re.findall(r"\w+", (name(assets[a], None)+" "+details(assets[a])).lower()))

    weights = Counter()
    for a, count in history.items():
        for word in tokens(a):
            weights[word] += count
    norm = math.sqrt(sum(w*w for w in weights.values()))
    profile = []
    for field in ("customerType","riskLevel","investmentCapacity"):
        item = (row["profile"] or {}).get(field) or {}
        profile.extend([item.get("value") or "unknown",item.get("status","missing")])
    for rank, a in enumerate(row["candidates"], 1):
        words = tokens(a)
        cosine = sum(weights[w] for w in sorted(words))/(norm*math.sqrt(len(words)) or 1)
        dates = age.get(a, [])
        yield [rank,history.get(a,0),sum(history.values()),len(history),len(dates),
               min(dates,default=math.nan),sum(2**(-d/30) for d in dates),
               int(bool(recent) and a==recent[-1][1]),cosine,*profile]


def matrix(rows, assets, categories, fit=False):
    def encode(v, j):
        if not isinstance(v,str):
            return v
        if fit:
            categories.setdefault((j,v),len(categories))
        return categories.get((j,v),-1)
    return np.array([[encode(v,j) for j,v in enumerate(x)] for r in rows.values()
                     for x in features(r,assets)],dtype=float)


def main():
    categories, xs, ys = {}, [], []
    for split in TRAIN:
        meta,rows,assets = snapshot(split,"P2")
        path = OUT/"slices"/split/"labels.json"
        if sha(path)!=meta["files"]["labels.json"]:
            raise ValueError("modified labels")
        y,ok = join_labels(rows,read(path))
        useful = {u:r for (u,r),use in zip(rows.items(),ok,strict=True) if use}
        xs.append(matrix(useful,assets,categories,True))
        ys.extend(group for group,use in zip(y,ok,strict=True) if use)
    if len(ys)!=6390:
        raise ValueError("unexpected training cohort")
    data = lgb.Dataset(np.concatenate(xs), label=np.ravel(ys), group=[50]*len(ys),
                       categorical_feature=list(range(9,15)))
    model = lgb.train(PARAMS,data,num_boost_round=TREES)
    for split in ("may","july"):
        start = perf_counter()
        _,rows,assets = snapshot(split,"P2")
        full = orders(rows,model.predict(matrix(rows,assets,categories),num_threads=1))
        folder = record("classical",split+"_matched_v1",split,"P2","matched",
                        {u:v[:10] for u,v in full.items()},
                        dict(post_hoc=True,train=TRAIN,params=PARAMS,trees=TREES),
                        dict(generation_s=perf_counter()-start))
        print(split,score(folder,frozen=True)["ndcg_at_10"])


if __name__=="__main__":
    main()
