"""Summarise additional complete May runs. Never read unofficial or official holdouts."""
import argparse
import json
import re
from shared.protocol import OUT,sha,save
from shared.runs import read
from .fusion import ROOT,frozen,source
from .more import K,K_SHA
from .transport import remote


def main(names):
    meta,rows,_=frozen("may")
    path=OUT/"slices/may/labels.json"
    if sha(path)!=meta["files"]["labels.json"]:
        raise ValueError("labels")
    truth=read(path)
    rankings={"C":{u:r["candidates"] for u,r in rows.items()},"L":source(K,meta,rows,"K",K_SHA)[0]}
    pairs=[]
    for name in names:
        if not re.fullmatch("[A-Z0-9]+",name):
            raise ValueError(name)
        h="H_L_"+name
        pairs.extend([(name,"C"),(h,"L"),(h,name),(h,"H_L_S0")])
        if name.startswith("S"):
            pairs.append((name,"S1"))
    for name in dict.fromkeys(k for p in pairs for k in p):
        if name not in rankings:
            folder=ROOT/f"may_{name}_v1"
            rankings[name]=source(folder,meta,rows,"H")[0]
    masks=[[sum(1<<j for j,a in enumerate(rank[u][:10]) if a in truth[u]) for u in rows]
           for rank in rankings.values()]
    keys=list(rankings)
    result=remote("paired",dict(counts=[len(truth[u]) for u in rows],masks=masks,
                               pairs=[[keys.index(a),keys.index(b)] for a,b in pairs]))
    for (a,b),r in zip(pairs,result,strict=True):
        folder=ROOT/f"may_{a}_v1"
        saved=read(folder/"remote_metrics.json")
        if abs(saved["ndcg_at_10"]-r["score"])>1e-14 or sha(folder/"predictions.csv")!=saved["predictions_sha256"]:
            raise ValueError("metric mismatch")
        target=folder/f"paired_{b}.json"
        if target.exists():
            if read(target)!=r:
                raise ValueError("changed result")
        else:
            save(target,r)
        print(a,b,json.dumps(r))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("names",nargs="+")
    main(parser.parse_args().names)
