"""Public checkpoint comparisons and optional controlled NF4 training."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import time

from shared.protocol import save,sha,digest
from shared.runs import read
from .features import project,validate_body
from .fusion import ROOT,frozen,destination,publish,check
from .more import compare
from .public_cache import MODELS
from .train import dataset
from .transport import remote

PLANS={"M4":("M4",False),"M4Q":("M4",True),"M8":("M8",True),"M7":("M7",True),
       "R4":("R4",False),"R8":("R8",True),"V":("V",True),"Q4":("M4",True),"Q8":("M8",True)}


def request(name,bodies,**extra):
    key,nf4=PLANS[name]
    session=(ROOT/"public_session.txt").read_text().strip()
    if not re.fullmatch("/tmp/qwen-[a-z0-9_]{8}",session):
        raise ValueError("invalid session")
    for body in bodies:
        validate_body(body)
    job=dict(key=key,nf4=nf4,rev=MODELS[key][1],cache=session,data=bodies,**extra)
    return remote("large",job)


def qlora(name):
    folder=ROOT/"training"/name
    data,targets,_,_=dataset("S1")
    if len(data)!=1024 or any(not t or sorted(set(t))!=t or not all(type(i) is int and 0<=i<50 for i in t) for t in targets):
        raise ValueError("training cohort")
    file=folder/"adapter_model.safetensors"
    if not folder.exists():
        stats=request(name,data,fit=True,targets=targets)
        raw=base64.b64decode(stats.pop("adapter"),validate=True)
        stats.update(adapter_sha=hashlib.sha256(raw).hexdigest(),input_sha=digest([data,targets]))
        save(folder/"training.json",stats)
        file.write_bytes(raw)
    stats=read(folder/"training.json")
    if sha(file)!=stats["adapter_sha"] or stats["input_sha"]!=digest([data,targets]):
        raise ValueError("training receipt")
    raw=file.read_bytes()
    size=int.from_bytes(raw[:8],"little")
    if size>65536 or len(raw)!=8+size+4*stats["trainable"]:
        raise ValueError("weight length")
    header=json.loads(raw[8:8+size])
    for key,v in header.items():
        if not re.fullmatch(r"model.layers.[0-9]{1,2}.self_attn.[qv]_proj.[ab].weight".replace(".",r"\."),key):
            raise ValueError("adapter key")
        if set(v)!={"shape","dtype","data_offsets"} or v["dtype"]!="F32":
            raise ValueError("adapter tensor")
    encoded=base64.b64encode(raw).decode()
    if not (folder/"verified.json").exists():
        probe=request(name,data[:8],adapter=encoded)
        if probe["prompts"]!=stats["prompts"][:8] or probe["logits"]!=stats["probe"]:
            raise ValueError("QLoRA restore")
        save(folder/"verified.json",dict(adapter_sha=sha(file),logits_sha=digest(probe["logits"])))
    if read(folder/"verified.json")["adapter_sha"]!=sha(file):
        raise ValueError("adapter receipt")
    return encoded,sha(file)


def vector_inputs(rows,assets):
    ids=sorted(assets)
    index={a:i for i,a in enumerate(ids)}
    texts=[]
    for a in ids:
        card=assets[a]
        text=" ".join(str(card.get(k) or "") for k in ("assetCategory","assetName","assetSubCategory","sector","industry"))
        text=" ".join(re.sub("[^a-zA-Z0-9 ]"," ",text).split())[:160]
        if a in text or not text:
            raise ValueError("asset metadata")
        texts.append(text)
    profiles=[]
    for r in rows.values():
        history=[[index[a],count] for a,count in r["history"].items() if a in index and count>0]
        if not all(type(n) is int for _,n in history):
            raise ValueError("history")
        profiles.append([[index[a] for a in r["candidates"]],history])
    return dict(texts=texts,profiles=profiles)


def run(name,split="may"):
    if split not in ("may","july","official"):
        raise ValueError("split")
    run_id=f"{split}_{name}_v1"
    if (ROOT/run_id).exists():
        if split=="may":
            compare(name)
        else:
            raise FileExistsError(run_id)
        return
    dest=destination(run_id)
    meta,rows,assets=frozen(split)
    key,nf4=PLANS[name]
    cfg=dict(model="Qwen/"+MODELS[key][0],revision=MODELS[key][1],nf4=nf4,
             seed=42,worker_sha=sha(Path(__file__).with_name("large_worker.py")))
    extra={}
    if name.startswith("Q") and split!="may" and not (ROOT/"training"/name/"verified.json").exists():
        raise ValueError("missing May adapter")
    if name.startswith("Q"):
        extra["adapter"],cfg["adapter_sha"]=qlora(name)
    if name=="V":
        extra.update(vector_inputs(rows,assets))
        bodies=[]
        maps=[r["candidates"] for r in rows.values()]
        cfg["input_sha"]=digest(extra)
    else:
        bodies,maps=zip(*(project(r,assets) for r in rows.values()))
        cfg["input_sha"]=digest(bodies)
    start=time.perf_counter()
    raw=request(name,bodies,**extra)
    timing=dict(generation_s=time.perf_counter()-start,**raw["report"])
    cfg["tokenizer_sha"]=timing["tokenizer_sha"]
    if "prompts" in raw:
        cfg["prompts_sha"]=digest(raw["prompts"])
    save(dest/"raw.json",raw)
    cfg["raw_sha"]=sha(dest/"raw.json")
    for variant,orders in ([(name,raw["orders"]),("V0",raw["tfidf"])] if name=="V" else [(name,raw["orders"])]):
        results={}
        for u,ids,indices in zip(rows,maps,orders,strict=True):
            check(indices,range(50),50)
            results[u]=[ids[j] for j in indices]
        publish(f"{split}_{variant}_v1",split,variant,results,cfg,timing,{})
        if split=="may":
            compare(variant)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("names",nargs="+",choices=PLANS)
    p.add_argument("--split",choices=["may","july","official"],default="may")
    args=p.parse_args()
    for name in args.names:
        run(name,args.split)
