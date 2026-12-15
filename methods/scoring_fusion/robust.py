"""Exploratory May diagnostics only. No submission or model selection."""
import argparse
from shared.protocol import OUT,save,sha,digest
from shared.runs import read
from .features import project
from .fusion import ROOT,frozen,source,check
from .transport import run_gpu,remote


def main(method):
    dest=ROOT/"diagnostics"/("may_"+method+"_permutations_v1")
    if dest.exists():
        raise FileExistsError(dest)
    meta,rows,assets=frozen("may")
    name="may_"+method+"_v1"
    base,_,fail=source(ROOT/name,meta,rows,"H")
    if fail or len(rows)!=300:
        raise ValueError("need complete May")
    cfg=read(ROOT/name/"config.json")
    variants=[("labels",43),("labels",44),("rows",43)]
    cases=[project(row,assets,v,permutation_seed=seed) for v,seed in variants for row in rows.values()]
    adapter=ROOT/"release/s1/adapter_model.safetensors" if method=="S1" else None
    if adapter and sha(adapter)!=cfg["adapter_sha"]:
        raise ValueError("adapter mismatch")
    raw=run_gpu([b for b,_ in cases],adapter=adapter)
    if any(raw["report"][k]!=cfg[k] for k in ("revision","tokenizer_sha")):
        raise ValueError("model mismatch")
    if len(raw["orders"])!=len(cases) or any(v is None for v in raw["logits"]):
        raise ValueError("incomplete inference")
    path=OUT/"slices/may/labels.json"
    if sha(path)!=meta["files"]["labels.json"]:
        raise ValueError("labels changed")
    truth=read(path)
    previous={v:read(ROOT/"artifacts"/name/(v+".json")) for v in ("labels","rows")}
    batch=[]
    for i,(u,r) in enumerate(rows.items()):
        pool=r["candidates"]
        orders=[base[u]]
        for j,(v,seed) in enumerate(variants):
            idx=i+j*len(rows)
            mapping=cases[idx][1]
            order=[mapping[k] for k in raw["orders"][idx]]
            check(order,pool,50)
            if seed==43 and i<50 and order!=previous[v][u]:
                raise ValueError("first 50 mismatch")
            orders.append(order)
        batch.append(dict(orders=[[pool.index(a) for a in order] for order in orders],
                          hits=[j for j,a in enumerate(pool) if a in truth[u]],count=len(truth[u])))
    report=remote("robust",batch)
    if abs(report["base"]["ndcg"]-read(ROOT/name/"metrics.json")["ndcg_at_10"])>1e-14:
        raise ValueError("metric mismatch")
    save(dest/"raw.json",raw)
    save(dest/"report.json",dict(report=report,raw_sha=sha(dest/"raw.json"),input_sha=digest(cases)))
    print(method,report,raw["report"]["inference_s"],sha(dest/"report.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("method",choices=["S0","S1"])
    main(parser.parse_args().method)
