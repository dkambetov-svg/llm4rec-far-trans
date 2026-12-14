import argparse
import csv
import json
import sys
from pathlib import Path
from .prepare import prepare, WINDOWS, POOLS
from .protocol import verify
from .runs import baseline, compare, score, CONTROLS

parser = argparse.ArgumentParser()
sub = parser.add_subparsers(dest="action", required=True)
sub.add_parser("setup")
p = sub.add_parser("prepare")
p.add_argument("splits", nargs="+", choices=list(WINDOWS))
p = sub.add_parser("baseline")
p.add_argument("split", choices=list(WINDOWS))
p.add_argument("names", nargs="+", choices=(*POOLS,*CONTROLS))
p = sub.add_parser("score")
p.add_argument("folders", type=Path, nargs="+")
p.add_argument("--frozen", action="store_true")
p = sub.add_parser("compare")
p.add_argument("folders", type=Path, nargs="+")
p.add_argument("--different-pools", action="store_true")
args = parser.parse_args()
if args.action == "setup":
    verify(True)
    print("GSB v2 OK")
elif args.action == "prepare":
    for s in args.splits:
        prepare(s)
elif args.action == "baseline":
    for name in args.names:
        print(baseline(args.split,name))
elif args.action == "score":
    for path in args.folders:
        print(path, json.dumps(score(path,args.frozen)))
else:
    rows = compare(args.folders,args.different_pools)
    writer = csv.writer(sys.stdout)
    writer.writerow("run split method pool users ndcg_at_10 recall50 ceiling generation_s sha256".split())
    writer.writerows(rows)
