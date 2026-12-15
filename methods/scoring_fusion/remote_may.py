"""Check stored May orders and nDCG on the course host."""
import argparse
from pathlib import Path
from shared.protocol import OUT,sha
from shared.runs import read
from .fusion import ROOT,frozen,source
from .transport import remote


def main(k):
    meta,rows,_=frozen("may")
    path=OUT/"slices/may/labels.json"
    if sha(path)!=meta["files"]["labels.json"]:
        raise ValueError("labels changed")
    truth=read(path)
    control,_,_=source(k,meta,rows,"K","3468e4abc4d7d1b482e01355fc254448f70bef86ec533161ea65f7510afd11f5")
    orders={"C":{u:r["candidates"] for u,r in rows.items()},"L":control}
    expected=[0.17192084595120116,0.17348704801767068]
    for x in ("S0","S1"):
        for prefix in ("","H_","H_L_"):
            name=prefix+x
            folder=ROOT/f"may_{name}_v1"
            orders[name],_,failures=source(folder,meta,rows,"H")
            expected.append(read(folder/"metrics.json")["ndcg_at_10"])
            if not prefix:
                failed=set(failures)
                continue
            base=orders["L" if prefix=="H_L_" else "C"]
            batch=[([base[u].index(a) for a in orders[x][u]],u in failed) for u in rows]
            result=remote("fusion",dict(kind="H",batch=batch))
            if result["orders"]!=[[base[u].index(a) for a in orders[name][u]] for u in rows]:
                raise ValueError(name)
    payload=[[(len(truth[u]),[a in truth[u] for a in order[u][:10]]) for u in rows]
             for order in orders.values()]
    for name,value,ref in zip(orders,remote("metrics",payload),expected,strict=True):
        if abs(value-ref)>1e-14:
            raise ValueError(name)
        print(name,value)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("k",type=Path)
    main(parser.parse_args().k)
