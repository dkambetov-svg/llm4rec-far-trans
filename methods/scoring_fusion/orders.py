import json
import sys
from fractions import Fraction


def check(ids, pool, count):
    if (len(pool) != 50 or len(set(pool)) != 50 or len(ids) != count
            or len(set(ids)) != count or not set(ids).issubset(pool)):
        raise ValueError("invalid ranking or wrong pool")


def fuse(base, signal, kind, failed=False):
    if kind not in ("F", "H"):
        raise ValueError(kind)
    check(signal, base, 10 if kind == "F" else 50)
    if failed:
        return list(base)
    ranks = {a:i for i,a in enumerate(signal,1)}
    # Exact rational arithmetic keeps mathematically tied scores tied.
    def key(pair):
        i, a = pair
        score = Fraction(3,10+i)
        if a in ranks:
            score += Fraction(1,10+ranks[a])
        return -score,i,a
    return [a for _,a in sorted(enumerate(base,1),key=key)]


def calculate(job):
    base = list(range(50))
    orders = [fuse(base,ids,job["kind"],failed) for ids,failed in job["batch"]]
    return dict(orders=orders,changed=sum(v[:10]!=base[:10] for v in orders),
                composition=sum(set(v[:10])!=set(base[:10]) for v in orders))


if __name__=="__main__":
    json.dump(calculate(json.load(sys.stdin)),sys.stdout)
