"""Reproduce the May L handoff and audit full H(L, X) rankings."""
import argparse
from pathlib import Path
import statistics
from .fusion import ROOT,frozen,source,fuse
from .summary import paired,scores
from shared.protocol import OUT,sha
from shared.runs import read

L_SHA="3468e4abc4d7d1b482e01355fc254448f70bef86ec533161ea65f7510afd11f5"
L_CSV="908a1065850238c583ca613a3355d2acfca1c373a1374b9391ecab755979113e"


def check_l(folder):
    meta,rows,_=frozen("may")
    path=OUT/"slices/may/labels.json"
    if sha(path)!=meta["files"]["labels.json"] or sha(folder/"predictions.csv")!=L_CSV:
        raise ValueError("unexpected labels or L predictions")
    truth=read(path)
    base,control,errors=source(folder,meta,rows,"K",L_SHA)
    if errors or control["method"]!="L":
        raise ValueError("invalid L")
    ref,_=scores(folder,meta,rows,truth)
    print("L",statistics.mean(ref.values()))
    observed={}
    for model in ["S0","S1"]:
        direct=ROOT/f"may_{model}_v1"
        combo=ROOT/f"may_H_L_{model}_v1"
        x,src,fail=source(direct,meta,rows,"H")
        orders,_,_=source(combo,meta,rows,"H")
        cfg=read(combo/"config.json")
        if src["order_sha256"]!=cfg["signal"]["order_sha256"] or L_SHA!=cfg["control"]["order_sha256"]:
            raise ValueError("handoff mismatch")
        if any(fuse(base[u],x[u],"H",u in fail)!=orders[u] for u in rows):
            raise ValueError("fusion replay mismatch")
        vals,_=scores(combo,meta,rows,truth)
        xvals,_=scores(direct,meta,rows,truth)
        changed=sum(orders[u][:10]!=base[u][:10] for u in rows)
        composition=sum(set(orders[u][:10])!=set(base[u][:10]) for u in rows)
        if changed!=cfg["changed_vs_control"] or composition!=cfg["set_changed_vs_control"]:
            raise ValueError("wrong control")
        observed[model]=vals
        print(combo.name,statistics.mean(vals.values()),"vs L",*paired(vals,ref),
              "vs X",statistics.mean(vals.values())-statistics.mean(xvals.values()),changed,composition)
    print("H(L,S1) vs H(L,S0)",*paired(observed["S1"],observed["S0"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    check_l(p.parse_args().folder)
