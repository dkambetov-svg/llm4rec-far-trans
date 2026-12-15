"""Exploratory equal-weight aggregation of already available rankings."""
from time import perf_counter
from .fusion import ROOT,frozen,source,destination,publish,check
from .more import compare
from .paired_more import main as paired
from .transport import remote

SOURCES=("S0","S1","S2","S4","M4")


def run():
    start=perf_counter()
    name="may_E_v1"
    destination(name)
    meta,rows,_=frozen("may")
    ranks=[]
    configs=[]
    for method in SOURCES:
        order,cfg,fail=source(ROOT/f"may_{method}_v1",meta,rows,"H")
        if fail:
            raise ValueError("incomplete source")
        ranks.append(order)
        configs.append(cfg)
    batch=[[[r["candidates"].index(a) for a in rank[u]] for rank in ranks] for u,r in rows.items()]
    combined=remote("ensemble",batch)
    final={}
    for u,indices in zip(rows,combined,strict=True):
        check(indices,range(50),50)
        final[u]=[rows[u]["candidates"][k] for k in indices]
    cost=perf_counter()-start
    publish(name,"may","E",final,dict(sources=configs,aggregation="mean_rank"),
            dict(combine_s=cost,generation_s=cost+sum(c["generation_s"] for c in configs)),{})
    compare("E")
    paired(["E"])


if __name__=="__main__":
    run()
