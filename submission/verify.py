"""Verify the exact team CSV using the course evaluator, without method filtering."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from shared.protocol import KIT, DATA, sha, verify
from shared.runs import load_csv

CSV_SHA = "37fb4414261c0d6ebe45c0211a77e78898f459072eb47b046fb9394d902b016a"
SCORE = 0.5166859256008466


def verify_file(path):
    verify()
    if sha(path) != CSV_SHA:
        raise ValueError("This is not the selected B export")
    orders = load_csv(path,"B")
    if len(orders)!=433 or any(len(v)!=10 or len(set(v))!=10 for v in orders.values()):
        raise ValueError("Invalid shape")
    tool = KIT/"fkn_final_evaluate.py"
    if sha(tool)!="f1d0db35c230da6630ed66a3005d1c8efd47f5bc0c5c2a2b41cbace205f76e1e":
        raise ValueError("Unexpected evaluator")
    result=json.loads(subprocess.check_output([sys.executable,str(tool),"--data-dir",str(DATA),
                                               "--predictions",str(path)],text=True))
    m=result["metrics"]
    if (result["method"]!="B" or result["predictions_sha256"]!=CSV_SHA
            or result["protocol_sha256"]!=sha(KIT/"protocol.json")
            or m["users"]!=433 or m["nonempty_truth_users"]!=433
            or abs(m["ndcg_at_10"]-SCORE)>1e-14):
        raise ValueError("Official score mismatch")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv",type=Path,nargs="?",default=Path("predictions.csv"))
    print(json.dumps(verify_file(parser.parse_args().csv),indent=2))
