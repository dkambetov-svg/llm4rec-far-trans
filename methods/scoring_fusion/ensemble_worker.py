"""Average complete rankings, with the original pool as deterministic tie break."""
import json
import sys


def average(batch):
    result=[]
    for group in batch:
        if len(group)<2 or any(sorted(order)!=list(range(50)) for order in group):
            raise ValueError("invalid input")
        totals=[0]*50
        for order in group:
            for rank,pos in enumerate(order):
                totals[pos]+=rank
        result.append(sorted(range(50),key=totals.__getitem__))
    return result


if __name__=="__main__":
    json.dump(average(json.load(sys.stdin)),sys.stdout)
