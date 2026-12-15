"""Exploratory post-review replay on development only. No official inputs or model changes."""
from shared.protocol import OUT, sha, starter
from shared.runs import load_csv, read, inspect_run
from methods.scoring_fusion.fusion import frozen


def compare(split):
    if split not in ("may","july"):
        raise ValueError("Development only")
    meta,rows,_=frozen(split)
    path=OUT/"slices"/split/"labels.json"
    if sha(path)!=meta["files"]["labels.json"]:
        raise ValueError("Changed targets")
    truth={u:set(t) for u,t in read(path).items()}
    lists={"C":{u:r["candidates"][:10] for u,r in rows.items()}}
    for policy in "ABD":
        folder=OUT/"generative"/f"{split}_{policy}_v1"
        manifest=inspect_run(folder)
        if manifest["pool_sha"]!=meta["pools"]["P2"]:
            raise ValueError("Pool mismatch")
        lists[policy]=load_csv(folder/"predictions.csv",policy)
    diag=read(OUT/"generative"/f"{split}_B_v1/config.json")["diagnostics"]
    lists["Sorted"]={}
    for u,r in rows.items():
        b=lists["B"][u]
        if set(b)!=set(lists["D"][u]):
            raise ValueError("Membership")
        lists["Sorted"][u]=b if diag[u]["valid"] else sorted(b,key=r["candidates"].index)
    print(f"\n## {split}\n")
    scores={}
    for n,order in lists.items():
        hits=[truth[u]&set(order[u]) for u in rows]
        repeat=sum(len(x&rows[u]["history"].keys()) for u,x in zip(rows,hits))
        scores[n]={u:starter.ndcg10(order[u],truth[u]) for u in rows}
        print(f"- {n} · {sum(scores[n].values())/len(rows):.9f} · repeat hits {repeat}, new hits {sum(map(len,hits))-repeat}")
    for a,b in [("B","A"),("B","D"),("Sorted","D")]:
        changed=[u for u in rows if lists[a][u]!=lists[b][u]]
        delta=[scores[a][u]-scores[b][u] for u in changed]
        print(f"- {a} − {b} · {len(changed)} changed rankings · wins/ties/losses among these "
              f"{sum(x>0 for x in delta)}/{delta.count(0)}/{sum(x<0 for x in delta)}")


if __name__=="__main__":
    print("# Post-review sensitivity check\n\nDevelopment only. Sorted reorders all ten items in B by their P2 positions only on invalid answers. No selection or official rescoring. Hits count distinct user–asset pairs.")
    for split in ("may","july"):
        compare(split)
