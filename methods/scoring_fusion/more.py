"""May-only runs and comparisons. Save checked orders locally, score remotely."""
import argparse
from pathlib import Path
from shared.protocol import OUT,sha,save
from shared.runs import read
from . import train,verify,score
from .fusion import ROOT,frozen,source,combine
from .transport import remote

K=ROOT/"peers/classical/outputs/classical/may_L_v1"
K_SHA="3468e4abc4d7d1b482e01355fc254448f70bef86ec533161ea65f7510afd11f5"


def compare(name):
    meta,rows,_=frozen("may")
    direct=ROOT/f"may_{name}_v1"
    hybrid=ROOT/f"may_H_L_{name}_v1"
    if not hybrid.exists():
        combine("H","may",hybrid.name,direct,K,k_sha=K_SHA)
    labels=OUT/"slices/may/labels.json"
    if sha(labels)!=meta["files"]["labels.json"]:
        raise ValueError("labels changed")
    truth=read(labels)
    ranks=[source(folder,meta,rows,"H")[0] for folder in (direct,hybrid)]
    payload=[[(len(truth[u]),[a in truth[u] for a in order[u][:10]]) for u in rows] for order in ranks]
    result=remote("metrics",payload)
    for folder,value in zip((direct,hybrid),result,strict=True):
        report=dict(ndcg_at_10=value,users=len(rows),predictions_sha256=sha(folder/"predictions.csv"))
        path=folder/"remote_metrics.json"
        if path.exists():
            if read(path)!=report:
                raise ValueError("score changed")
        else:
            save(path,report)
        print(folder.name,value,flush=True)


def run(name):
    folder=ROOT/"training"/("extra_"+name)
    if not (folder/"training.json").exists():
        train.main("full",folder.name,name)
    if read(folder/"training.json")["plan"]!=name:
        raise ValueError("wrong adapter")
    if not (folder/"verified.json").exists():
        verify.verify(folder)
    direct=ROOT/f"may_{name}_v1"
    if not direct.exists():
        score.execute(direct.name,adapter=folder/"adapter_model.safetensors")
    compare(name)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("plans",nargs="+",choices=["S2","S3","S4","S5"])
    for plan in p.parse_args().plans:
        run(plan)
