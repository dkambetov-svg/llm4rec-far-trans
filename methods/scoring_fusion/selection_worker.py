"""Blind inputs for July. Match starter.ndcg10 and starter.aggregate."""
import json
import math
import sys

CLASSIC = ("popularity","cbf","latest_buy","latest_buy_or_sell","P0","P1","P2","L")
CANDIDATES = ("A","B","F","S5","H")
ALL = CLASSIC + CANDIDATES + ("D","S0","S1","M4")


def metrics(counts, masks):
    scores = []
    nonempty = []
    for count,mask in zip(counts,masks,strict=True):
        if type(count) is not int or type(mask) is not int or not 0<=mask<1024 or mask.bit_count()>count:
            raise ValueError("invalid relevance")
        gain = sum(1/math.log2(i+2) for i in range(10) if mask & (1<<i))
        ideal = sum(1/math.log2(i+2) for i in range(min(10,count)))
        scores.append(gain/ideal if count else 0.)
        if count:
            nonempty.append(scores[-1])
    return dict(ndcg_at_10=sum(scores)/len(scores),nonempty_truth_users=len(nonempty),
                ndcg_at_10_nonempty=sum(nonempty)/len(nonempty) if nonempty else None)


def choose(names, table, times, llm):
    if not names:
        return {"error":"no eligible method"}
    best = max(table[n]["ndcg_at_10"] for n in names)
    tied = [n for n in names if table[n]["ndcg_at_10"]==best]
    if len(tied)>1:
        if any(type(times.get(n)) not in (int,float) or not math.isfinite(times[n])
               or times[n]<=0 for n in tied):
            return {"needs_comparable_timing":tied}
        tied.sort(key=lambda n:(times[n],table[n]["fallbacks"] if llm else 0))
    return {"winner":tied[0]}


def select(job):
    counts,methods = job["counts"],job["methods"]
    if len(counts)!=300 or set(methods)!=set(ALL):
        raise ValueError("incomplete July")
    table = {}
    for name in ALL:
        row=methods[name]
        result=metrics(counts,row["hits"])
        if len(row["changes"])!=300 or any(x not in (0,1,2) for x in row["changes"]):
            raise ValueError("invalid changes")
        table[name]=dict(result,changed=sum(x>0 for x in row["changes"]),
                         set_changed=row["changes"].count(2),fallbacks=row["fallbacks"])
    eligible=[n for n in CANDIDATES if table[n]["changed"]]
    return dict(table=table,eligible=eligible,
                llm=choose(eligible,table,job["times"],True),
                classical=choose(CLASSIC,table,job["times"],False),
                b_minus_a=table["B"]["ndcg_at_10"]-table["A"]["ndcg_at_10"])


if __name__=="__main__":
    json.dump(select(json.load(sys.stdin)),sys.stdout,allow_nan=False)
