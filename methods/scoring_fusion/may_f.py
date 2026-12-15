"""May-only F audit from David's published order hash, without response logs."""
import argparse
import hashlib
import json
from pathlib import Path

from shared.protocol import OUT, digest, save, sha
from shared.runs import read
from .fusion import ROOT, check, frozen
from .transport import remote

# feature/generative b8eea4b, results/generative/may_ABD_v1.md and may_prompts_gen_v1.md
B_SHA="f4d540c9670df522b4271a81695729fb782ec45554c3e7f93ecf5f72fcafd5e5"
MAY_SHA="64e95624ea3716cf675596b6fa7c41c32d2749a79f83453e9d58a8609f502c12"
REFERENCES=(0.17192084595120116,0.17198021325499985)


def positions(rows,orders):
    if orders.keys()!=rows.keys():
        raise ValueError("wrong May roster")
    batch=[]
    for u,row in rows.items():
        pool=row["candidates"]
        check(orders[u],pool,10)
        batch.append(([pool.index(a) for a in orders[u]],False))
    return batch


def audit(order_path):
    raw=order_path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=B_SHA:
        raise ValueError("expected original may_B_v1/order.json")
    meta,rows,_=frozen("may")
    if len(rows)!=300 or digest(meta)!=MAY_SHA:
        raise ValueError("unexpected May snapshot")
    signal=json.loads(raw)
    batch=positions(rows,signal)
    result=remote("fusion",dict(kind="F",batch=batch))
    orders={}
    for u,indices in zip(rows,result["orders"],strict=True):
        check(indices,range(50),50)
        orders[u]=[rows[u]["candidates"][j] for j in indices]
    label_path=OUT/"slices/may/labels.json"
    if sha(label_path)!=meta["files"]["labels.json"]:
        raise ValueError("changed May labels")
    truth=read(label_path)
    if truth.keys()!=rows.keys():
        raise ValueError("wrong truth roster")
    candidates={u:r["candidates"] for u,r in rows.items()}
    masks=[[sum(1<<j for j,a in enumerate(rank[u][:10]) if a in truth[u])
            for u in rows] for rank in (orders,candidates,signal)]
    stats=remote("paired",dict(counts=[len(truth[u]) for u in rows],masks=masks,
                               pairs=[[0,1],[0,2]]))
    for pair,ref in zip(stats,REFERENCES,strict=True):
        if abs(pair["control"]-ref)>1e-14 or pair["score"]!=stats[0]["score"]:
            raise ValueError("reference mismatch")
    report=dict(split="may",users=len(rows),snapshot=MAY_SHA,signal_sha=B_SHA,
                changed_vs_C=result["changed"],set_changed_vs_C=result["composition"],
                F_minus_C=stats[0],F_minus_B=stats[1],order_digest=digest(orders))
    out=ROOT/"diagnostics"/"may_F_order_only"
    for filename,obj in (("order.json",orders),("report.json",report)):
        path=out/filename
        if path.exists():
            if read(path)!=obj:
                raise ValueError("existing audit differs")
        else:
            save(path,obj)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("order",type=Path,nargs="?",default=OUT/"generative/artifacts/may_B_v1/order.json")
    print(json.dumps(audit(p.parse_args().order),indent=2))
