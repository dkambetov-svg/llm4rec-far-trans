"""Remote paired resampling for anonymised May rank masks."""
import json
import math
import random
import sys


def analyze(job):
    counts=job["counts"]
    assert len(counts)==300
    weights=[1/math.log2(i+2) for i in range(10)]
    def score(mask,n):
        if not 0<=mask<1024 or mask.bit_count()>n:
            raise ValueError("invalid rank mask")
        return sum(w for i,w in enumerate(weights) if mask & (1<<i))/sum(weights[:n]) if n else 0.
    scores=[[score(m,n) for m,n in zip(row,counts,strict=True)] for row in job["masks"]]
    report=[]
    for i,j in job["pairs"]:
        delta=[a-b for a,b in zip(scores[i],scores[j])]
        rng=random.Random(42)
        n=len(delta)
        boots=sorted(sum(rng.choices(delta,k=n))/n for _ in range(10000))
        report.append(dict(score=sum(scores[i])/n,nonempty=sum(scores[i])/sum(k>0 for k in counts),
                           control=sum(scores[j])/n,delta=sum(delta)/n,
                           wins=sum(d>0 for d in delta),losses=sum(d<0 for d in delta),ties=delta.count(0),
                           interval=[boots[249],boots[9749]],
                           leave_one_out=[(sum(delta)-x)/(n-1) for x in (max(delta),min(delta))]))
    return report


if __name__=="__main__":
    json.dump(analyze(json.load(sys.stdin)),sys.stdout,allow_nan=False)
