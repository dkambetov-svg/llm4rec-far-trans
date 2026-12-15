"""May only. Verify paired inputs, CSVs, every per-user score and the LoRA receipt."""
import math
from pathlib import Path
import random
import statistics

from shared.protocol import OUT,sha,digest
from shared.runs import inspect_run,load_csv,read
from .audit import ndcg
from .fusion import ROOT,frozen
from .transport import adapter_bytes
from .train import dataset


def scores(folder, meta, rows, truth):
    m = inspect_run(folder)
    if m["snapshot"]!=digest(meta) or m["pool_sha"]!=meta["pools"]["P2"]:
        raise ValueError("unmatched inputs")
    path=folder/"predictions.csv"
    metrics=read(folder/"metrics.json")
    if metrics["predictions_sha256"]!=sha(path):
        raise ValueError("score provenance")
    predictions=load_csv(path,m["method"])
    per_user=read(folder/"per_user.json")
    recorded={x["user_id"]:x["ndcg_at_10"] for x in per_user}
    if set(rows)!=set(predictions) or len(per_user)!=len(rows) or recorded.keys()!=rows.keys():
        raise ValueError("user count")
    result={}
    for u,r in rows.items():
        ids=predictions[u]
        if len(set(ids))!=10 or not set(ids)<=set(r["candidates"]):
            raise ValueError("pool")
        if m["method"]=="C" and ids!=r["candidates"][:10]:
            raise ValueError("control")
        result[u]=ndcg(ids,truth[u])
        if abs(recorded[u]-result[u])>1e-14:
            raise ValueError("individual score")
    if not math.isclose(statistics.mean(result.values()),metrics["ndcg_at_10"],abs_tol=1e-14,rel_tol=0):
        raise ValueError("score")
    return result,predictions


def paired(a,b):
    if a.keys()!=b.keys() or not a:
        raise ValueError("unmatched pairs")
    diffs=[a[u]-b[u] for u in a]
    r=random.Random(42)
    boots=sorted(sum(r.choices(diffs,k=len(a)))/len(a) for _ in range(10000))
    return (statistics.mean(diffs),boots[249],boots[9749],sum(x>0 for x in diffs),
            sum(x<0 for x in diffs),diffs.count(0))


def main():
    meta,rows,_=frozen("may")
    labels=OUT/"slices/may/labels.json"
    if sha(labels)!=meta["files"]["labels.json"]:
        raise ValueError("labels")
    truth=read(labels)
    c=read(ROOT/"may_S0_v1/config.json")
    d=read(ROOT/"may_S1_v1/config.json")
    for k in ("input_sha","pool_sha","prompts_sha","tokenizer_sha","model","revision","seed","batch_size"):
        if c[k]!=d[k]:
            raise ValueError(k)
    home=ROOT/"training/lora_v1"
    stat=read(home/"training.json")
    adapter=home/"adapter_model.safetensors"
    adapter_bytes(adapter)
    if not (sha(adapter)==stat["adapter_sha"]==d["adapter_sha"]==read(home/"verified.json")["adapter_sha"]):
        raise ValueError("adapter mismatch")
    if digest(stat["probe"])!=read(home/"verified.json")["logits_sha"]:
        raise ValueError("probe mismatch")
    bodies,targets,private,_=dataset()
    if digest([bodies,targets])!=stat["input_sha"] or read(home/"groups.json")!=private:
        raise ValueError("training groups mismatch")
    paper = Path(__file__).with_name("PAPER.md").read_text()
    for field in ("total","eligible"):
        count=sum(part[field] for part in stat["dates"].values())
        if f"{count:,}".replace(","," ") not in paper:
            raise ValueError("training count differs in paper")
    results,orders={},{}
    for name in ("C","S0","H_S0","S1","H_S1"):
        path=OUT/"classical/may_P2" if name=="C" else ROOT/f"may_{name}_v1"
        results[name],orders[name]=scores(path,meta,rows,truth)
        metric = read(path/"metrics.json")
        expected=" | ".join(f"{metric[key]:.6f}".replace(".",",") for key in ("ndcg_at_10","ndcg_at_10_nonempty"))
        if expected not in paper:
            raise ValueError("missing or inconsistent table row "+name)
        print(name,statistics.mean(results[name].values()),sha(path/"predictions.csv"))
    for a,b in (("S0","C"),("H_S0","C"),("S1","C"),("H_S1","C"),("S1","S0"),
                ("H_S1","H_S0"),("H_S1","S1")):
        print(a,b,*paired(results[a],results[b]))
    u=min(rows,key=lambda uid:results["H_S1"][uid]-results["C"][uid])
    print("largest hybrid loss: targets",len(truth[u]),"in pool",len(set(truth[u]) & set(rows[u]["candidates"])))
    for name,order in orders.items():
        print(name,"hit ranks",[i for i,x in enumerate(order[u],1) if x in truth[u]],"ndcg",results[name][u])


if __name__=="__main__":
    main()
