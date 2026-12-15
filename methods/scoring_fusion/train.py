"""Select groups locally; only per-example positive label indices enter the training job."""
import argparse
import base64
from collections import Counter
import itertools
from pathlib import Path
import subprocess
import sys
import shlex

from shared.protocol import OUT, sha, save, digest
from shared.runs import read
from .features import project
from .fusion import frozen, ROOT
from .transport import run_gpu


def groups(limit=1024):
    by_date, stats = [], {}
    for split in ["train1","train2","train3","train4","train5"]:
        meta,rows,assets = frozen(split)
        path = OUT/"slices"/split/"labels.json"
        if sha(path)!=meta["files"]["labels.json"] or meta["end_exclusive"]>"2021-05-01":
            raise ValueError("training window")
        truth=read(path)
        candidates=[]
        for u,r in rows.items():
            inside = set(r["candidates"]) & set(truth[u])
            if not 0<len(inside)<50:
                continue
            candidates.append((split,u,r,assets,inside))
        stats[split]=dict(total=len(rows),eligible=len(candidates))
        by_date.append(sorted(candidates,key=lambda x:digest([42,split,x[1]])))
    balanced = [item for group in itertools.zip_longest(*by_date) for item in group if item]
    chosen = balanced[:limit]
    chosen.sort(key=lambda x:digest(["mix",42,x[0],x[1]]))
    return chosen,stats


PLANS={
    "S1":(1024,"base","pair"),
    "S2":(1024,"rows","pair"),
    "S3":(None,"rows","pair"),
    "S4":(1024,"base","list"),
    "S5":(None,"base","pair"),
}


def dataset(plan="S1"):
    limit,variant,loss=PLANS[plan]
    chosen,stats = groups(limit)
    bodies,targets,private = [],[],[]
    repeats = 0
    for s,u,r,a,positive in chosen:
        body,mapping = project(r,a,variant,permutation_seed=101)
        bodies.append(body)
        targets.append(sorted(mapping.index(x) for x in positive))
        private.append([s,u])
        repeats += len(positive.intersection(r["history"]))
    return bodies,targets,private,dict(dates=stats,selected=dict(Counter(x[0] for x in chosen)),
              unique_users=len({x[1] for x in chosen}),repeat_hits=repeats,
              positive_count=sum(map(len,targets)),label_counts=dict(Counter(itertools.chain(*targets))))


def main(phase,run,plan="S1"):
    if not run.isidentifier():
        raise ValueError("run")
    folder = ROOT/"training"/run
    bodies,targets,private,stats=dataset(plan)
    if phase=="full" and len(bodies)<256:
        raise ValueError("too few examples")
    if phase=="tiny":
        idx=list(range(8))
    elif phase=="bench":
        longest=max(range(8,len(bodies)),key=lambda i:len(str(bodies[i])))
        idx=[longest]+[i for i in range(8,41) if i!=longest][:31]
    else:
        idx=list(range(len(bodies)))
    subset=[bodies[i] for i in idx]
    positives=[targets[i] for i in idx]
    selected=[private[i] for i in idx]
    if folder.exists():
        if ({p.name for p in folder.iterdir()}!={"groups.json"} or
                read(folder/"groups.json")!=selected):
            raise FileExistsError(folder)
    else:
        folder.mkdir(parents=True,exist_ok=False)
        save(folder/"groups.json",selected)
    stats.update(plan=plan,loss=PLANS[plan][2],phase=phase,examples=len(idx),input_sha=digest([subset,positives]),
                 command=shlex.join(sys.orig_argv),seed=42,rank=8,alpha=16,dropout=0.05,
                 projections=["q_proj","v_proj"],lr=1e-4,weight_decay=0.01,accumulation=8,
                 git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                 dirty=bool(subprocess.check_output(["git","status","--porcelain"])))
    result = run_gpu(subset,phase,positives,loss=PLANS[plan][2])
    if phase=="full":
        path = folder/"adapter_model.safetensors"
        path.write_bytes(base64.b64decode(result.pop("adapter"),validate=True))
        stats["adapter_sha"]=sha(path)
    stats.update(result)
    save(folder/"training.json",stats)
    print({k:v for k,v in stats.items() if k not in ("label_counts","prompts","probe","losses")})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["tiny","bench","full"])
    p.add_argument("run")
    p.add_argument("--plan",choices=PLANS,default="S1")
    main(**vars(p.parse_args()))
