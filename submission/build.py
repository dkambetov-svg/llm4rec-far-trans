"""Private offline build. With no review URL the archive is only a rehearsal."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import re
import subprocess
import sys
import os
import zipfile
from urllib.parse import urlsplit

import typst
import pymupdf
from shared.protocol import OUT, DATA, KIT, sha
from submission.verify import verify_file
from submission.check_paper import validate_tables
from submission.provenance import receipts

PRIVATE = Path("submission/private")
SOURCE = OUT/"generative/official_B_v1/predictions.csv"


def package(review=""):
    os.umask(0o077)
    PRIVATE.mkdir(parents=True,exist_ok=True)
    if review:
        u=urlsplit(review)
        if u.scheme!="https" or not u.hostname or u.username or u.password or u.hostname=="example.com":
            raise ValueError("Expected the accessible HTTPS review link")
    stem="Sigma_Boys_final" if review else "Sigma_Boys_review"
    dest=PRIVATE/("Sigma_Boys_GSB.zip" if review else "CHECK_ONLY_without_review.zip")
    pdf=typst.compile("paper/report.typ",sys_inputs={"review":review})
    with pymupdf.open(stream=pdf,filetype="pdf") as doc:
        links=[link.get('uri') for link in doc[-1].get_links()]
        if len(doc)!=4 or (review and review not in links) or "0.516686" not in doc[-1].get_text():
            raise ValueError("Check paper pagination, result and review link")
        validate_tables(doc)
    result=verify_file(SOURCE)
    if result!=json.loads((SOURCE.parent/"evaluator.json").read_text()):
        raise ValueError("Evaluator result differs")
    evidence = subprocess.check_output([sys.executable,"-m","paper.evidence"],
                                       env=dict(os.environ,PYTHONHASHSEED="0"))
    if evidence!=Path("results/EVIDENCE.md").read_bytes():
        raise ValueError("Stale run evidence")
    files={"report.pdf":pdf, "predictions.csv":SOURCE.read_bytes(),
           "README.md":Path("submission/REPRODUCE.md").read_bytes()}
    files.update(receipts())
    paths=["project/far-trans/starter.py","submission/verify.py","submission/ranker.py","paper/report.typ",
           "results/generative/official_R.json",
           "paper/evidence.py","paper/review_checks.py","results/REVIEW_CHECKS.md","configs/windows.json","configs/official.json","configs/frozen.json",
           "results/EVIDENCE.md","results/scoring_fusion/extended_results.md",
           "results/scoring_fusion/permutations.md","results/scoring_fusion/may_S1_v1.md","methods/classical/requirements.txt"]
    sources = Path("submission/source_files.txt").read_text().splitlines()
    if any(not re.fullmatch(r"(?:shared|methods/(?:generative|classical|scoring_fusion))/[a-z0-9_]+[.]py",name)
           for name in sources):
        raise ValueError("Invalid source allowlist")
    for name in paths + sources:
        path=Path(name)
        data=path.read_bytes()
        if path.is_symlink() or re.search(rb"(?i)(/Users/|BEGIN [A-Z ]*PRIVATE KEY|github_pat_|ghp_[A-Za-z0-9]{20}|hf_[A-Za-z0-9]{20}|AKIA[A-Z0-9]{16}|https?://[^/\s]+:[^/\s]+@)",data):
            raise ValueError("Unsafe bundle source "+name)
        files[name]=data
    for role, names in [("classical",["popularity","cbf","latest_buy","latest_buy_or_sell","P2","L_v1"]),
                        ("generative",["A_v1","B_v1","D_v1"])]:
        for name in names:
            folder=OUT/role/("official_"+name)
            ev=json.loads((folder/"evaluator.json").read_text())
            if ev["predictions_sha256"]!=sha(folder/"predictions.csv"):
                raise ValueError("Modified predictions")
            public={key:ev[key] for key in ["method","metrics","predictions_sha256","protocol_sha256","excluded_rows"]}
            files[f"evidence/official_{name}.json"]=json.dumps(public,indent=2).encode()
    files["SHA256SUMS"]=("".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                                   for name,data in sorted(files.items()))).encode()
    with TemporaryDirectory(dir=PRIVATE) as tmp:
        tmp=Path(tmp)
        stage=tmp/"archive.zip"
        with zipfile.ZipFile(stage,"x",compression=zipfile.ZIP_DEFLATED) as z:
            for name,data in files.items():
                z.writestr(name,data)
        root=tmp/"unpacked"
        with zipfile.ZipFile(stage) as z:
            if z.testzip() or set(z.namelist())!=set(files):
                raise ValueError("Archive verification")
            z.extractall(root)
        for name,data in files.items():
            if (root/name).read_bytes()!=data:
                raise ValueError(name)
        for p in (DATA,KIT):
            (root/p).parent.mkdir(exist_ok=True,parents=True)
            (root/p).symlink_to(p.resolve(),target_is_directory=True)
        env=dict(os.environ,PYTHONHASHSEED="0",PYTHONDONTWRITEBYTECODE="1")
        env.pop("PYTHONPATH",None)
        def run(*cmd):
            return subprocess.check_output([sys.executable,"-m",*cmd],cwd=root,env=env,text=True)
        if json.loads(run("submission.verify"))!=result:
            raise ValueError("Fresh copy mismatch")
        run("shared","prepare","official")
        run("shared.check","official")
        run("methods.generative.replay","official",
            str((OUT/"generative/journals/official_journal_v1.jsonl").resolve()))
        for n in "ABD":
            p=OUT/f"generative/official_{n}_v1/predictions.csv"
            if sha(root/p)!=sha(p):
                raise ValueError("Independent replay differs")
        if review and dest.exists():
            raise FileExistsError(dest)
        stage.replace(dest)
        (PRIVATE/(stem+".pdf")).write_bytes(pdf)
    print(dest,len(files),"files",sha(dest))


if __name__=="__main__":
    link=PRIVATE/"review_url.txt"
    package(link.read_text().strip() if link.exists() else "")
