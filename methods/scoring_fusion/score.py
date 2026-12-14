"""Single-example inference plus predeclared May robustness checks."""
import argparse
import math
from pathlib import Path
import time

from shared.protocol import save, sha, digest
from shared.runs import read
from .features import project
from .fusion import destination, frozen, publish, check
from .transport import run_gpu, WORKER


def rank(pool, mapping, values):
    check(mapping,pool,50)
    if values is None:
        return list(pool)
    if len(values) != 50 or not all(math.isfinite(x) for x in values):
        raise ValueError("bad logits")
    scores = dict(zip(mapping,values))
    return sorted(pool,key=lambda i:-scores[i])


def execute(run, split="may", adapter=None):
    start = time.perf_counter()
    dest = destination(run)
    meta,rows,assets = frozen(split)
    cases = [(u,"base") for u in rows]
    if split=="may":
        cases.extend((u,v) for v in ("labels","rows") for u in list(rows)[:50])
    bodies, mappings = zip(*(project(rows[u],assets,v) for u,v in cases))
    if adapter and read(adapter.with_name("verified.json"))["adapter_sha"] != sha(adapter):
        raise ValueError("adapter not verified")
    raw = run_gpu(bodies) if adapter is None else run_gpu(bodies,adapter=adapter)
    report = raw["report"]
    if any(len(raw[k]) != len(cases) for k in ("prompts","logits","sizes")):
        raise ValueError("incomplete inference")
    if len(set(report["label_ids"])) != 50 or max(s[1] for s in raw["sizes"]) > 2048:
        raise ValueError("invalid tokenization")
    groups = {v:{} for _,v in cases}
    failures = {}
    for (u,v),mapping,vec in zip(cases,mappings,raw["logits"]):
        groups[v][u] = rank(rows[u]["candidates"],mapping,vec)
        if vec is None:
            if v!="base":
                raise ValueError("invalid diagnostic")
            failures[u] = "nonfinite"
    save(dest/"raw.json",raw)
    save(dest/"mapping.json",mappings)
    save(dest/"cases.json",cases)
    for v in groups:
        if v!="base":
            save(dest/(v+".json"),groups[v])
    batch = []
    for i,vec in zip(raw["pair"],raw["batch"]):
        u,v = cases[i]
        one = groups[v][u]
        other = rank(rows[u]["candidates"],mappings[i],vec)
        batch.append(dict(overlap=len(set(one[:10])&set(other[:10])),first=one[0]==other[0]))
    cfg = dict(seed=42,model="Qwen/Qwen3-1.7B",revision=report["revision"],batch_size=1,
               diagnostics=len(cases)-len(rows),batch_test=batch,worker_sha=sha(WORKER),
               input_sha=digest(bodies),prompts_sha=digest(raw["prompts"]),raw_sha=sha(dest/"raw.json"),
               tokenizer_sha=report["tokenizer_sha"],fallback="C if nonfinite",pool_sha=meta["pools"]["P2"])
    if adapter:
        cfg["adapter_sha"]=sha(adapter)
    timing = dict(generation_s=time.perf_counter()-start,**report)
    return publish(run,split,"S1" if adapter else "S0",groups["base"],cfg,timing,failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--split",default="may",choices=["may","july","official"])
    parser.add_argument("--adapter",type=Path)
    print(execute(**vars(parser.parse_args())))
