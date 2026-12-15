"""Validate the blind July roster first. No official split support."""
import argparse
import json
from pathlib import Path
import re

from shared.protocol import OUT, digest, sha
from shared.runs import inspect_run, load_csv, read, validate
from .fusion import check, frozen
from .selection_worker import ALL, CLASSIC
from .transport import remote

DECISIONS=Path("results/DECISIONS.md")


def location(root,name):
    role=("classical" if name in CLASSIC else
          "generative" if name in ("A","B","D") else "scoring_fusion")
    suffix=name if name in CLASSIC[:-1] else "H_L_M4_v1" if name=="H" else name+"_v1"
    return root/role/("july_"+suffix)


def roster(root):
    meta,rows,assets=frozen("july")
    if len(rows)!=300:
        raise ValueError("wrong cohort")
    predictions,configs,entries={},{},{}
    for name in ALL:
        folder=location(root,name)
        pool="all" if name in CLASSIC[:4] else name if name in ("P0","P1") else "P2"
        method="C" if name in ("P0","P1","P2") else name
        m=inspect_run(folder)
        if (m["snapshot"]!=digest(meta) or m["users_sha"]!=meta["users_sha"]
                or m["split"]!="july" or m["run"]!=folder.name or m["method"]!=method
                or m["pool"]!=pool or m["pool_sha"]!=meta["pools"].get(pool)
                or not {"predictions.csv","config.json","failures.json","runtime.json"}<=m["files"].keys()):
            raise ValueError("incompatible run "+name)
        orders=load_csv(folder/"predictions.csv",method)
        cohort={u:dict(candidates=None if pool=="all" else r["pools"][pool]) for u,r in rows.items()}
        validate(orders,cohort,assets)
        if name in CLASSIC[:-1]:
            for u,r in rows.items():
                expected=r["controls"][name] if pool=="all" else r["pools"][pool][:10]
                if orders[u]!=expected:
                    raise ValueError("wrong control "+name)
        failures=read(folder/"failures.json")
        if not failures.keys()<=rows.keys():
            raise ValueError("unknown failure")
        predictions[name]=orders
        configs[name]=read(folder/"config.json")
        entries[name]=dict(run=m["run"],csv=m["files"]["predictions.csv"],
                           manifest=sha(folder/"manifest.json"),fallbacks=len(failures))
    journals={configs[n]["journal_sha256"] for n in ("A","B","D")}
    if len(journals)!=1 or not re.fullmatch("[0-9a-f]{64}",journals.pop()):
        raise ValueError("inconsistent response journals")
    for n in ("A","B","D"):
        if configs[n]["policy"]!=n:
            raise ValueError("policy mismatch")
    for n,key,other in (("H","signal","M4"),("H","control","L"),("F","signal","B")):
        src=configs[n][key]
        path=location(root,other)
        order=path.parent/"artifacts"/path.name/"order.json"
        if src["run"]!=path.name or src["order_sha256"]!=sha(order):
            raise ValueError("fusion lineage "+other)
        if other!="B" and configs[other]["order_sha256"]!=src["order_sha256"]:
            raise ValueError("source order "+other)
        full=read(order)
        for u,ids in full.items():
            check(ids,rows[u]["candidates"],10 if other=="B" else 50)
        if {u:v[:10] for u,v in full.items()}!=predictions[other]:
            raise ValueError("source CSV "+other)
    for key in ("worker_sha","input_sha","prompts_sha","revision","tokenizer_sha"):
        if configs["S0"][key]!=configs["S1"][key]:
            raise ValueError("different scoring inputs")
    for key in ("input_sha","prompts_sha","revision","tokenizer_sha"):
        if configs["S0"][key]!=configs["S5"][key]:
            raise ValueError("S5 differs from S0 inputs")
    from .adapter import PIN5
    from .public_cache import MODELS
    if (configs["S5"]["adapter_sha"]!=PIN5 or configs["M4"]["nf4"] is not False
            or configs["M4"]["revision"]!=MODELS["M4"][1]
            or configs["M4"]["input_sha"]!=configs["S0"]["input_sha"]):
        raise ValueError("unexpected finalists")
    for n in ("F","H"):
        if configs[n]["weights"]!=[0.75,0.25] or configs[n]["offset"]!=10:
            raise ValueError("fusion weights")
    return entries,predictions,meta,rows


def evaluate(root,times,local=False):
    entries,predictions,meta,rows=roster(root)
    stamp="July roster SHA-256 "+digest(entries)
    if stamp not in DECISIONS.read_text().splitlines():
        raise ValueError("missing team freeze in DECISIONS.md")
    if not times.keys()<=set(ALL) or any(type(v) not in (int,float) for v in times.values()):
        raise ValueError("invalid timing data")
    path=OUT/"slices/july/labels.json"
    if sha(path)!=meta["files"]["labels.json"]:
        raise ValueError("changed labels")
    truth={u:set(v) for u,v in read(path).items()}
    if truth.keys()!=rows.keys():
        raise ValueError("wrong truth roster")
    methods={}
    for n,orders in predictions.items():
        control=predictions["L" if n=="H" else "P2"]
        methods[n]=dict(fallbacks=entries[n]["fallbacks"],
            hits=[sum(1<<i for i,a in enumerate(orders[u]) if a in truth[u]) for u in rows],
            changes=[0 if orders[u]==control[u] else 1 if set(orders[u])==set(control[u]) else 2
                     for u in rows])
    from .selection_worker import select
    job=dict(counts=[len(truth[u]) for u in rows],methods=methods,times=times)
    result=select(job) if local else remote("selection",job)
    return dict(roster=digest(entries),comparable_times=times,result=result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=OUT)
    parser.add_argument("--frozen",action="store_true")
    parser.add_argument("--local",action="store_true")
    parser.add_argument("--times",type=Path)
    args=parser.parse_args()
    if args.frozen:
        print(json.dumps(evaluate(args.root,read(args.times) if args.times else {},local=args.local),indent=2))
    else:
        entries=roster(args.root)[0]
        print(json.dumps(entries,indent=2))
        print("July roster SHA-256 "+digest(entries))
