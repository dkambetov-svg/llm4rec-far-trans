"""Audit private runs, emitting only publishable aggregates. No official labels."""
import json
import sys
from pathlib import Path
from shared.protocol import KIT, OUT, digest, sha
from shared.runs import inspect_run, load_csv, read, validate, diagnostics
from methods.scoring_fusion.july import ALL, CLASSIC, location, frozen
from methods.generative.recovery import parse_array, recover
from methods.generative.prompts import REVISION, build, sha_text
from methods.generative.analyze import bootstrap

sys.path.insert(0,str(KIT/"far_trans_llm_baselines"))
from ranker import parse_ranking


def check(ok, message):
    if not ok:
        raise ValueError(message)


def evidence(split):
    official = split=="official"
    meta,rows,assets = frozen(split)
    journals = OUT/"generative"/"journals"/f"{split}_journal_v1.jsonl"
    policies = {}
    errors = [0,0,0,0]
    settings = set()
    for line in journals.read_text().splitlines():
        e = json.loads(line)
        u = e["user_id"]
        pool = rows[u]["candidates"]
        check(u not in policies and digest(pool)==e["candidates_sha256"],"journal")
        check(e["prompt_sha256"]==sha_text(build(rows[u],assets,e["truncation_level"]))
              and e["settings"]["resolved_revision"]==REVISION, "prompt or model")
        settings.add(json.dumps(e["settings"],sort_keys=True))
        check(e["input_tokens"] + 512 <= 8192 and e["truncation_level"]==0, "input budget")
        result = recover(e["response"],pool)
        if not result["valid"]:
            a,_ = parse_array(e["response"])
            if a is None:
                errors[3] += 1
            else:
                check(len(a)==10 and all(isinstance(x,str) for x in a), "unexpected error category")
                duplicate = len(set(a))!=len(a)
                outside = bool(set(a)-set(pool))
                errors[2 if duplicate and outside else 0 if duplicate else 1] += 1
        try:
            a,_ = parse_ranking(e["response"],set(pool))
        except ValueError:
            a = pool[:10]
        check(a==result["A"],"course parser")
        policies[u] = result
    check(rows.keys()==policies.keys(),"incomplete")
    check(len(settings)==1,"mixed settings")
    config=json.loads(next(iter(settings)))
    check(config["dtype"]=="float16" and config["gpu"]=="Tesla T4"
          and config["batch_size"]==1 and config["max_new_tokens"]==512
          and not config["do_sample"] and not config["enable_thinking"],"unexpected generation settings")
    if not official:
        path = OUT/"slices"/split/"labels.json"
        check(sha(path)==meta["files"]["labels.json"],"labels")
        labels = read(path)
    rankings, scores, records = {}, {}, {}
    names = (*CLASSIC[:4],"P2","L","A","B","D") if official else (*ALL,"matched")
    for n in names:
        p = (OUT/"classical"/(split+"_matched_v1") if n=="matched" else
             Path(str(location(OUT,n)).replace("july_",split+"_")))
        m = inspect_run(p)
        check(m["snapshot"]==digest(meta) and m["split"]==split,"snapshot")
        csv = p/"predictions.csv"
        lists = load_csv(csv,m["method"])
        pool = m["pool"]
        cohort = {u:dict(candidates=r["pools"].get(pool)) for u,r in rows.items()}
        validate(lists,cohort,assets)
        rankings[n] = lists
        if n in ("A","B","D"):
            check(read(p/"config.json")["journal_sha256"]==sha(journals),"journal hash")
            check(all(lists[u]==policies[u][n] for u in rows),"policy")
        if official:
            ev = read(p/"evaluator.json")
            check(ev["protocol_sha256"]==sha(KIT/"protocol.json") and
                  ev["predictions_sha256"]==sha(csv) and ev["method"]==m["method"],"evaluator")
            metrics = ev["metrics"]
        else:
            metrics, rec = diagnostics({u:dict(rows[u],**cohort[u]) for u in rows},lists,labels)
            records[n] = [r["ndcg_at_10"] for r in rec]
        receipt = read(p/("metrics.json" if (p/"metrics.json").exists() else "remote_metrics.json"))
        check(receipt["predictions_sha256"]==sha(csv) and
              abs(receipt["ndcg_at_10"]-metrics["ndcg_at_10"])<1e-14,"score")
        scores[n] = metrics["ndcg_at_10"]
        print(f"| {p.name} | {scores[n]} | {metrics['ndcg_at_10_nonempty']} | "
              f"{len(read(p/'failures.json'))} | {read(p/'runtime.json')['generation_s']:.4f} | "
              f"{m['git'][:10]} | {sha(csv)} |")
    print()
    invalid = [u for u in rows if not policies[u]["valid"]]
    print("Duplicates only / out of pool only / both / no array = "+" / ".join(map(str,errors))+".")
    print(f"Course parser + fallback reproduced A on all {len(rows)} responses. "
          f"Invalid {len(invalid)}, fully discarded by B {sum(policies[u]['retained']==0 for u in invalid)}.")
    print("\n| Pair | Δ all | Lists changed | Sets changed |\n|---|---:|---:|---:|")
    for a,b in [("B","A"),("B","D"),("D","A"),("B","P2"),("B","L"),("B","latest_buy")]:
        x,y = rankings[a],rankings[b]
        print(f"| {a} − {b} | {scores[a]-scores[b]:+.10f} | {sum(x[u]!=y[u] for u in rows)} | "
              f"{sum(set(x[u])!=set(y[u]) for u in rows)} |")
    check(all(set(rankings["B"][u])==set(rankings["D"][u]) for u in rows),"B/D sets")
    if not official:
        d = [x-y for x,y in zip(records["B"],records["A"],strict=True)]
        check(all(v==0 for u,v in zip(rows,d) if u not in invalid),"valid response changed")
        lo,hi = bootstrap(d)
        print(f"\nB−A wins / losses / ties {sum(x>0 for x in d)} / {sum(x<0 for x in d)} / {d.count(0)}. "
              f"User bootstrap 95% [{lo:.9f}, {hi:.9f}]. "
              f"Mean after dropping largest absolute change {(sum(d)-max(d,key=abs))/(len(d)-1):.9f}.")


if __name__=="__main__":
    print("# Sigma Boys · Run evidence\n")
    print("C = P2. Times are recorded generation seconds with different boundaries. "
          "A/B/D share a single pass. Matched is post hoc and development only. "
          "GSB rows come from the unmodified evaluator, development from the course metric. "
          "Git IDs identify recorded revisions, including runs with working-tree edits.\n")
    may,july,official = [set(frozen(s)[1]) for s in ("may","july","official")]
    check(not (may|july)&official,"official overlap")
    print(f"May and July share {len(may&july)} users. Both exclude the official roster.\n")
    for split in ("may","july","official"):
        print(f"\n## {split}\n\n| Run | All | Buyers | Fallbacks | Seconds | Git | SHA-256 CSV |")
        print("|---|---:|---:|---:|---:|---|---|")
        evidence(split)
