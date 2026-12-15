"""Binary relevance by rank, without identifiers or transaction histories."""
import json
import math
import statistics
import sys


def calculate(rows):
    weights = [1/math.log2(i+2) for i in range(10)]
    values = []
    for count,hits in rows:
        if len(hits)!=10 or not 0<=sum(hits)<=count:
            raise ValueError("invalid relevance")
        values.append(sum(w for w,h in zip(weights,hits) if h)/sum(weights[:count]) if count else 0.)
    return statistics.mean(values)


if __name__=="__main__":
    json.dump([calculate(rows) for rows in json.load(sys.stdin)],sys.stdout)
