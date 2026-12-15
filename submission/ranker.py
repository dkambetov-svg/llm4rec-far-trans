"""Audit the course Ranker independently of the single-method submission."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from shared.protocol import KIT, DATA, sha, verify
from shared.runs import snapshot

REFERENCE = Path("results/generative/official_R.json")


def reference():
    r = json.loads(REFERENCE.read_text())
    if r["protocol_sha256"] != sha(KIT/"protocol.json"):
        raise ValueError("Wrong Ranker protocol")
    for filename, expected in r["course_code"].items():
        if sha(KIT/"far_trans_llm_baselines"/filename) != expected:
            raise ValueError("Different course code")
    counts = r["counts"]
    if sum(counts.values()) != 433 or sum(counts.values())-counts["valid"] != 372:
        raise ValueError("Ranker counts do not reconcile")
    return r


def check_csv(path):
    r = reference()
    if sha(path) != r["predictions_sha256"]:
        raise ValueError("Expected the original multi-method R export")
    for method,expected in r["ndcg_at_10"].items():
        ev = json.loads(subprocess.check_output([sys.executable,str(KIT/"fkn_final_evaluate.py"),
                        "--data-dir",str(DATA),"--predictions",str(path),"--method",method]))
        if (ev["method"]!=method or ev["predictions_sha256"]!=r["predictions_sha256"]
                or ev["protocol_sha256"]!=r["protocol_sha256"] or ev["metrics"]["users"]!=433
                or abs(ev["metrics"]["ndcg_at_10"]-expected)>1e-14):
            raise ValueError("Reference score mismatch")
        print(method, ev["metrics"]["ndcg_at_10"])


def check_context(model):
    r = reference()
    sys.path.insert(0,str(KIT/"far_trans_llm_baselines"))
    import ranker
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model,local_files_only=True)
    _,rows,assets = snapshot("official","P0")
    lengths = []
    for row in rows.values():
        if row["candidates"][:10]!=row["controls"]["cbf"]:
            raise ValueError("CBF order")
        context = dict(row,candidate_assets=[dict(id=a) for a in row["candidates"]],
                       eligible_asset_ids=list(assets))
        prompt = ranker.build_prompt(context,assets,row["history"],row["events"])
        text = tok.apply_chat_template([dict(role="user",content=prompt)],tokenize=False,
                                       add_generation_prompt=True,enable_thinking=False)
        lengths.append(len(tok(text)["input_ids"]))
    exceeded = sum(n+512>8192 for n in lengths)
    if len(lengths)!=433 or exceeded!=r["counts"]["context_overflow"]:
        raise ValueError("Ranker context check failed")
    print("Users",len(lengths),"over budget",exceeded,"max tokens",max(lengths))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv",type=Path)
    source.add_argument("--tokenizer",type=Path)
    args=parser.parse_args()
    verify()
    if args.csv:
        check_csv(args.csv)
    else:
        check_context(args.tokenizer)
