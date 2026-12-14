"""Weighted reciprocal ranks and local, hash-checked handoff."""
import argparse
from fractions import Fraction
from pathlib import Path
import re
from time import perf_counter

from shared.protocol import OUT, digest, save, sha
from shared.runs import inspect_run, load_csv, read, record, snapshot

ROOT = OUT / "scoring_fusion"


def check(ids, pool, count):
    if (len(pool) != 50 or len(set(pool)) != 50 or len(ids) != count
            or len(set(ids)) != count or not set(ids).issubset(pool)):
        raise ValueError("invalid ranking or wrong pool")


def fuse(base, signal, kind, failed=False):
    if kind not in ("F", "H"):
        raise ValueError(kind)
    check(signal, base, 10 if kind == "F" else 50)
    if failed:
        return list(base)
    ranks = {a:i for i,a in enumerate(signal,1)}
    # Exact rational arithmetic keeps mathematically tied scores tied.
    def key(pair):
        i, a = pair
        score = Fraction(3,10+i)
        if a in ranks:
            score += Fraction(1,10+ranks[a])
        return -score,i,a
    return [a for _,a in sorted(enumerate(base,1),key=key)]


def frozen(split):
    meta, rows, assets = snapshot(split,"P2")
    if read(Path("configs/frozen.json"))["snapshots"][split] != digest(meta):
        raise ValueError("snapshot not frozen")
    return meta, rows, assets


def destination(run):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*",run):
        raise ValueError("run ID")
    dest = ROOT/"artifacts"/run
    if dest.exists() or (ROOT/run).exists():
        raise FileExistsError(run)
    return dest


def publish(run,split,method,orders,config,runtime,failures):
    order = ROOT/"artifacts"/run/"order.json"
    save(order,orders)
    return record("scoring_fusion",run,split,"P2",method,
                  {u:v[:10] for u,v in orders.items()},
                  dict(config,order_sha256=sha(order)),runtime,failures)


def source(folder, meta, rows, kind, expected=None):
    m = inspect_run(folder)
    if (m["snapshot"] != digest(meta) or m["pool_sha"] != meta["pools"]["P2"]
            or m["pool"] != "P2" or m["split"] != meta["split"] or m["run"] != folder.name):
        raise ValueError("incompatible source")
    if kind == "F" and m["method"] != "B":
        raise ValueError("F requires B")
    path = folder.parent/"artifacts"/folder.name/"order.json"
    checksum = sha(path)
    config = read(folder/"config.json")
    if checksum != (expected or config.get("order_sha256")):
        raise ValueError("supply the verified handoff SHA-256")
    orders = read(path)
    predictions = load_csv(folder/"predictions.csv",m["method"])
    if orders.keys() != rows.keys() or predictions.keys() != rows.keys():
        raise ValueError("roster mismatch")
    for u,r in rows.items():
        check(orders[u],r["candidates"],10 if kind=="F" else 50)
        if orders[u][:10] != predictions[u]:
            raise ValueError("top ten mismatch")
    src = dict(run=m["run"],method=m["method"],order_sha256=checksum,
               generation_s=read(folder/"runtime.json")["generation_s"])
    return orders,src,read(folder/"failures.json")


def combine(kind,split,run,signal,k=None,signal_sha=None,k_sha=None):
    start = perf_counter()
    destination(run)
    meta,rows,_ = frozen(split)
    signals,src,failures = source(signal,meta,rows,kind,signal_sha)
    if k:
        if kind != "H":
            raise ValueError("F always uses P2")
        base,control,_ = source(k,meta,rows,"K",k_sha)
    else:
        base = {u:r["candidates"] for u,r in rows.items()}
        control = dict(method="C",order_sha256=meta["pools"]["P2"],generation_s=0)
    orders = {u:fuse(base[u],signals[u],kind,kind=="H" and u in failures) for u in rows}
    changed = sum(orders[u][:10] != base[u][:10] for u in rows)
    composition = sum(set(orders[u][:10]) != set(base[u][:10]) for u in rows)
    cfg = dict(control=control,signal=src,weights=[0.75,0.25],offset=10,
               changed_vs_control=changed,set_changed_vs_control=composition)
    seconds = perf_counter()-start
    timing = dict(fusion_s=seconds,generation_s=seconds+src["generation_s"]+control["generation_s"])
    return publish(run,split,kind,orders,cfg,timing,failures)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind",choices=["F","H"])
    p.add_argument("run")
    p.add_argument("signal",type=Path)
    p.add_argument("--split",default="may",choices=["may","july","official"])
    p.add_argument("--k",type=Path)
    p.add_argument("--signal-sha")
    p.add_argument("--k-sha")
    print(combine(**vars(p.parse_args())))
