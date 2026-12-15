"""May-only sensitivity summaries for position permutations."""
import json
import math
import sys


def calculate(data):
    weights=[1/math.log2(i+2) for i in range(10)]
    names=["base","labels43","labels44","rows43","mean_rank"]
    report={}
    for name in names:
        scores=[]
        overlap=first=0
        for row in data:
            orders=row["orders"]
            if any(sorted(o)!=list(range(50)) for o in orders) or len(orders)!=4:
                raise ValueError("invalid ranking")
            if name=="mean_rank":
                order=sorted(range(50),key=lambda i:sum(o.index(i) for o in orders[:3]))
            else:
                order=orders[names.index(name)]
            first+=order[0]==orders[0][0]
            overlap+=len(set(order[:10]) & set(orders[0][:10]))
            ideal=sum(weights[:row["count"]])
            scores.append(sum(w for i,w in zip(order,weights) if i in row["hits"])/ideal if ideal else 0.)
        if name=="base":
            base=scores
        delta=[a-b for a,b in zip(scores,base)]
        report[name]=dict(ndcg=sum(scores)/len(data),first=first,overlap=overlap/len(data),
                          wins=sum(d>0 for d in delta),losses=sum(d<0 for d in delta))
    return report


if __name__=="__main__":
    json.dump(calculate(json.load(sys.stdin)),sys.stdout)
