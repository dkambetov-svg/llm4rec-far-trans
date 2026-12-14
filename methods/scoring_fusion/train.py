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


def groups():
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
    chosen = balanced[:1024]
    chosen.sort(key=lambda x:digest(["mix",42,x[0],x[1]]))
    return chosen,stats


def dataset():
    chosen,stats = groups()
    bodies,targets,private = [],[],[]
    repeats = 0
    for s,u,r,a,positive in chosen:
        body,mapping = project(r,a)
        bodies.append(body)
        targets.append(sorted(mapping.index(x) for x in positive))
        private.append([s,u])
        repeats += len(positive.intersection(r["history"]))
    return bodies,targets,private,dict(dates=stats,selected=dict(Counter(x[0] for x in chosen)),
              unique_users=len({x[1] for x in chosen}),repeat_hits=repeats,
              positive_count=sum(map(len,targets)),label_counts=dict(Counter(itertools.chain(*targets))))


def main(phase,run):
    if not run.isidentifier():
        raise ValueError("run")
    folder = ROOT/"training"/run
    bodies,targets,private,stats=dataset()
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
    folder.mkdir(parents=True,exist_ok=False)
    save(folder/"groups.json",[private[i] for i in idx])
    stats.update(phase=phase,examples=len(idx),input_sha=digest([subset,positives]),
                 command=shlex.join(sys.orig_argv),seed=42,rank=8,alpha=16,dropout=0.05,
                 projections=["q_proj","v_proj"],lr=1e-4,weight_decay=0.01,accumulation=8,
                 git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                 dirty=bool(subprocess.check_output(["git","status","--porcelain"])))
    result = run_gpu(subset,phase,positives)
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
    main(**vars(p.parse_args()))
