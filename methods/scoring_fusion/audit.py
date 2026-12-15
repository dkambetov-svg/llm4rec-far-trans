"""Recompute the May nDCG independently from CSVs and replay stored scores."""
import argparse
import math
import statistics
from shared.protocol import OUT,sha,digest
from shared.runs import read
from .fusion import ROOT,frozen,fuse,source
from .score import rank
from .features import project


def ndcg(order,truth):
    if not truth:
        return 0.
    weights = [1/math.log2(i+2) for i in range(10)]
    return sum(w for a,w in zip(order,weights) if a in truth)/sum(weights[:len(truth)])


def audit(run,hybrid):
    meta,rows,assets = frozen("may")
    path = OUT/"slices/may/labels.json"
    if sha(path)!=meta["files"]["labels.json"]:
        raise ValueError("labels changed")
    truth=read(path)
    base={u:r["candidates"] for u,r in rows.items()}
    direct,_,fail = source(ROOT/run,meta,rows,"H")
    combo,_,_ = source(ROOT/hybrid,meta,rows,"H")
    dest=ROOT/"artifacts"/run
    config=read(ROOT/run/"config.json")
    if sha(dest/"raw.json")!=config["raw_sha"]:
        raise ValueError("raw changed")
    raw=read(dest/"raw.json")
    groups={"base":direct,"labels":read(dest/"labels.json"),"rows":read(dest/"rows.json")}
    if digest(raw["prompts"])!=config["prompts_sha"]:
        raise ValueError("prompt hashes")
    cases = [[u,"base"] for u in rows]+[[u,v] for v in ("labels","rows") for u in list(rows)[:50]]
    if cases != read(dest/"cases.json"):
        raise ValueError("diagnostic cohort")
    bodies = []
    for (u,var),mapping,vec in zip(cases,read(dest/"mapping.json"),raw["logits"],strict=True):
        body,expected = project(rows[u],assets,var)
        bodies.append(body)
        if expected != mapping:
            raise ValueError("mapping mismatch")
        if rank(base[u],mapping,vec)!=groups[var][u]:
            raise ValueError("score replay mismatch")
    if digest(bodies)!=config["input_sha"]:
        raise ValueError("input mismatch")
    for u in rows:
        if fuse(base[u],direct[u],"H",u in fail)!=combo[u]:
            raise ValueError("fusion replay mismatch")
    def delta(a,b,u):
        return ndcg(a[u],truth[u])-ndcg(b[u],truth[u])
    for name,orders in ((run,direct),(hybrid,combo)):
        metrics=read(ROOT/name/"metrics.json")
        observed=statistics.mean(ndcg(orders[u],truth[u]) for u in rows)
        if not math.isclose(observed,metrics["ndcg_at_10"],abs_tol=1e-14):
            raise ValueError("metric mismatch")
        diffs=[delta(orders,base,u) for u in rows]
        print(name,observed,"delta",statistics.mean(diffs),"wins",sum(d>0 for d in diffs),
              "losses",sum(d<0 for d in diffs),"ties",diffs.count(0))
    ids=list(rows)[:50]
    for v,group in groups.items():
        print(v,"overlap",statistics.mean(len(set(group[u][:10]) & set(direct[u][:10])) for u in ids),
              "first",sum(group[u][0]==direct[u][0] for u in ids),
              "ndcg",statistics.mean(ndcg(group[u],truth[u]) for u in ids),
              "delta",statistics.mean(delta(group,direct,u) for u in ids))
    print("lengths",min(s[1] for s in raw["sizes"]),max(s[1] for s in raw["sizes"]),
          "truncated",sum(a!=b for a,b in raw["sizes"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("hybrid")
    audit(**vars(p.parse_args()))
