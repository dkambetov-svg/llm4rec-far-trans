"""Match each numeric cell to its named run, including the two sources behind CBF/P0."""
from pathlib import Path
from shared.protocol import OUT
from shared.runs import inspect_run, read
from submission.ranker import reference

DEVELOPMENT = {
    "Popularity":"popularity", "CBF / P0":"cbf", "Latest buy":"latest_buy",
    "Latest buy or sell":"latest_buy_or_sell", "P1":"P1", "C / P2":"P2",
    "L · LambdaRank":"L_v1", "D · retained block in P2 order":"D_v1",
    "A · fallback":"A_v1", "B · recovery":"B_v1", "F · P2 + B":"F_v1",
    "S5 · 6,390 groups":"S5_v1", "H · L + M4":"H_L_M4_v1", "S0 · frozen":"S0_v1",
    "S1 · 1,024 groups":"S1_v1", "M4 · frozen":"M4_v1",
    "Matched LambdaRank · post hoc":"matched_v1",
}
OFFICIAL = {
    "Popularity":"popularity", "CBF · original order":"cbf", "Latest buy":"latest_buy",
    "Latest buy or sell":"latest_buy_or_sell", "C · original order":"P2",
    "L · LambdaRank":"L_v1", "A · discard invalid lists":"A_v1",
    "B · selected method":"B_v1", "D · reorder retained items":"D_v1",
}


def check_rows(page, header, expected):
    lines = [s.strip() for s in page.get_text().splitlines() if s.strip()]
    index = lines.index(header) + 1
    for name, numbers in expected.items():
        row = [name, *numbers]
        if lines[index:index+len(row)] != row:
            raise ValueError(f"Incorrect row in PDF: {name}")
        index += len(row)


def validate_tables(doc):
    records = {}
    for line in Path("results/EVIDENCE.md").read_text().splitlines():
        if not line.startswith(("| may_", "| july_", "| official_")):
            continue
        run, mean, buyers, fallback, seconds, git, sha = map(str.strip,line.strip("|").split("|"))
        if run in records:
            raise ValueError("Duplicate run in evidence")
        folder, = [OUT/role/run for role in ("classical","generative","scoring_fusion")
                   if (OUT/role/run).is_dir()]
        m = inspect_run(folder)
        receipt = read(folder/("metrics.json" if (folder/"metrics.json").exists() else "remote_metrics.json"))
        if (m["run"]!=run or m["files"]["predictions.csv"]!=sha or receipt["predictions_sha256"]!=sha
                or m["git"][:10]!=git or len(read(folder/"failures.json"))!=int(fallback)
                or f'{read(folder/"runtime.json")["generation_s"]:.4f}'!=seconds
                or abs(float(mean)-receipt["ndcg_at_10"])>1e-14):
            raise ValueError("Evidence mismatch for "+run)
        if run.startswith("official_"):
            ev=read(folder/"evaluator.json")
            if (ev["predictions_sha256"]!=sha or ev["method"]!=m["method"]
                    or ev["metrics"]["users"]!=433 or ev["metrics"]["ndcg_at_10"]!=float(mean)):
                raise ValueError("Official evaluator mismatch for "+run)
        n,k = {"may":(300,89),"july":(300,85),"official":(433,433)}[m["split"]]
        if abs(float(mean)*n/k-float(buyers))>1e-14:
            raise ValueError("Buyer denominator mismatch for "+run)
        records[run]=(f"{float(mean):.6f}",f"{float(buyers):.6f}",fallback)
    if len(records)!=45:
        raise ValueError("Unexpected number of runs")
    for split in ("may","july"):
        if records[split+"_cbf"]!=records[split+"_P0"]:
            raise ValueError("CBF and P0 cannot share a row")
    check_rows(doc[2],"July · buyers",{
        title:[records["may_"+key][0], *records["july_"+key][:2]]
        for title,key in DEVELOPMENT.items()})
    r = reference()
    source = Path("results/generative/official_R.md").read_text()
    if any(str(value) not in source for value in (r["predictions_sha256"],r["protocol_sha256"],
                                                  *r["ndcg_at_10"].values())):
        raise ValueError("Reference diverges from the author log")
    if read(OUT/"classical/official_cbf/evaluator.json")["metrics"]["ndcg_at_10"] != r["ndcg_at_10"]["candidate_order_first10"]:
        raise ValueError("Different CBF control")
    table={}
    for title,key in OFFICIAL.items():
        mean,_,fallback=records["official_"+key]
        table[title]=["Catalogue" if key in list(OFFICIAL.values())[:4] else "P2",
                      mean,fallback+" / 433" if key in ("A_v1","B_v1","D_v1") else "—"]
        if key=="cbf":
            table[title][0]="CBF-50"
            table["R · supplied Ranker"]=["CBF-50", f'{r["ndcg_at_10"]["llmrank"]:.6f}',
                                          f'{433-r["counts"]["valid"]} / 433']
    check_rows(doc[3],"Full fallback",table)
