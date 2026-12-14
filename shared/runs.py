"""Generate rankings without labels, then score saved CSVs separately."""
import csv
import json
import math
import re
import shlex
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .prepare import WINDOWS, POOLS
from .protocol import DATA, KIT, OUT, digest, save, sha, starter, verify

FIELDS = ["method", "user_id", "rank", "ISIN"]
ROLES = ("classical", "generative", "scoring_fusion")
CONTROLS = ("popularity", "cbf", "latest_buy", "latest_buy_or_sell")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def snapshot(split, pool):
    if split not in WINDOWS or pool not in (*POOLS, "all"):
        raise ValueError("Invalid snapshot")
    folder = OUT / "slices" / split
    meta = read(folder / "manifest.json")
    for name in ("contexts.jsonl", "assets.json", "popularity.json"):
        if sha(folder / name) != meta["files"][name]:
            raise ValueError(name)
    rows = {}
    for line in (folder / "contexts.jsonl").read_text(encoding="utf8").splitlines():
        obj = json.loads(line)
        obj["candidates"] = obj["pools"][pool] if pool != "all" else None
        rows[obj["user_id"]] = obj
    if digest(list(rows)) != meta["users_sha"] or meta["split"] != split:
        raise ValueError("Wrong roster")
    return meta, rows, read(folder / "assets.json")


def validate(rankings, rows, assets):
    if rankings.keys() != rows.keys():
        raise ValueError("Wrong user set")
    for u, ids in rankings.items():
        allowed = rows[u]["candidates"] or assets
        if len(ids) != 10 or len(set(ids)) != 10 or not set(ids).issubset(allowed):
            raise ValueError("Expected ten unique eligible items within the selected pool")


def load_csv(path, method):
    by_user = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError("Invalid header")
        for r in reader:
            if None in r or r["method"] != method or r["rank"] not in map(str, range(1,11)):
                raise ValueError("Invalid prediction")
            ranks = by_user.setdefault(r["user_id"], {})
            rank = int(r["rank"])
            if rank in ranks:
                raise ValueError("Repeated rank")
            ranks[rank] = r["ISIN"]
    return {u: [d[k] for k in sorted(d)] for u, d in by_user.items()}


def record(role, run, split, pool, method, rankings, config, runtime, failures=None):
    """Call after inference. failures maps affected user IDs to short status codes."""
    failures = failures or {}
    if role not in ROLES or not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", s)
                                    for s in (run, method)):
        raise ValueError("Invalid role/run/method")
    meta, rows, assets = snapshot(split, pool)
    validate(rankings, rows, assets)
    if not failures.keys() <= rows.keys() or not all(isinstance(s, str) for s in failures.values()):
        raise ValueError("Invalid failures")
    if not math.isfinite(runtime["generation_s"]) or runtime["generation_s"] < 0:
        raise ValueError("Invalid runtime")
    target = OUT / role / run
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    if Path(".git").exists():
        revision, dirty = git("rev-parse","HEAD"), bool(git("status","--porcelain"))
    else:
        # The submitted source archive has no .git directory.
        revision, dirty = "source-archive", None
    with TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp) / run
        save(folder / "config.json", config)
        save(folder / "runtime.json", runtime)
        save(folder / "failures.json", failures)
        with (folder / "predictions.csv").open("x", encoding="utf8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(FIELDS)
            for u in rows:
                writer.writerows((method, u, i, a) for i, a in enumerate(rankings[u], 1))
        save(folder / "manifest.json", dict(
            role=role, run=run, method=method, split=split, pool=pool,
            snapshot=digest(meta), users_sha=meta["users_sha"], pool_sha=meta["pools"].get(pool),
            git=revision, dirty=dirty,
            command=shlex.join(sys.orig_argv), python=sys.version,
            files={f.name: sha(f) for f in folder.iterdir()}))
        folder.rename(target)
    return target


def baseline(split, name):
    pool = name if name in POOLS else "all"
    if pool == "all" and name not in CONTROLS:
        raise ValueError(name)
    start = time.perf_counter()
    _, rows, _ = snapshot(split, pool)
    rankings = {u: r["candidates"][:10] if pool != "all" else r["controls"][name]
                for u, r in rows.items()}
    return record("classical", split+"_"+name, split, pool, "C" if pool != "all" else name,
                  rankings, {"baseline":name}, {"generation_s":time.perf_counter()-start})


def diagnostics(rows, rankings, labels):
    records, counts = [], Counter()
    for u, row in rows.items():
        truth = set(labels[u])
        score = starter.ndcg10(rankings[u], truth)
        entry = dict(user_id=u, relevant_count=len(truth), ndcg_at_10=score)
        if row["candidates"]:
            hits = truth.intersection(row["candidates"])
            counts["target_pairs"] += len(truth)
            counts["in_pool"] += len(hits)
            counts["users_hit"] += bool(hits)
            for key, group in (("repeat",truth.intersection(row["history"])),
                               ("new",truth.difference(row["history"]))):
                counts[key+"_pairs"] += len(group)
                counts[key+"_hits"] += len(hits & group)
            entry.update(ceiling=starter.ndcg10(sorted(hits), truth),
                         changed=rankings[u] != row["candidates"][:10],
                         set_changed=set(rankings[u]) != set(row["candidates"][:10]))
        records.append(entry)
    metrics = starter.aggregate(records)
    if counts:
        metrics.update(counts)
        metrics["ceiling"] = sum(x["ceiling"] for x in records)/len(records)
        metrics["recall50"] = counts["in_pool"]/counts["target_pairs"] if counts["target_pairs"] else None
        for key in ("changed","set_changed"):
            metrics[key] = sum(x[key] for x in records)
    return metrics, records


def inspect_run(folder):
    m = read(folder / "manifest.json")
    for name, expected in m["files"].items():
        if sha(folder / name) != expected:
            raise ValueError("Run modified: "+name)
    return m


def score(folder, frozen=False):
    m = inspect_run(folder)
    split = m["split"]
    if split in ("july","official") and not frozen:
        raise ValueError("Freeze the plan first, then pass --frozen")
    meta, rows, assets = snapshot(split, m["pool"])
    if digest(meta) != m["snapshot"]:
        raise ValueError("Snapshot changed")
    path = folder / "predictions.csv"
    rankings = load_csv(path, m["method"])
    validate(rankings, rows, assets)
    if split == "official":
        verify()
        command = [sys.executable, str(KIT/"fkn_final_evaluate.py"), "--data-dir", str(DATA),
                   "--predictions", str(path)]
        raw = subprocess.check_output(command, text=True)
        result = json.loads(raw)
        if result["predictions_sha256"] != sha(path):
            raise ValueError("Evaluator input mismatch")
        with (folder/"evaluator.json").open("x") as f:
            f.write(raw)
        metrics = result["metrics"]
        metrics["evaluator_command"] = shlex.join(command)
    else:
        labels = OUT / "slices" / split / "labels.json"
        if sha(labels) != meta["files"]["labels.json"]:
            raise ValueError("Labels changed")
        metrics, records = diagnostics(rows, rankings, read(labels))
        save(folder / "per_user.json", records)
    metrics["predictions_sha256"] = sha(path)
    metrics["failures"] = dict(Counter(read(folder/"failures.json").values()))
    save(folder / "metrics.json", metrics)
    return metrics


def compare(folders, different=False):
    keys, table = set(), []
    for folder in folders:
        m = inspect_run(folder)
        keys.add((m["snapshot"], None if different else m["pool_sha"]))
        metrics = read(folder/"metrics.json")
        if metrics["predictions_sha256"] != m["files"]["predictions.csv"]:
            raise ValueError("Scored different CSV")
        table.append([m["run"],m["split"],m["method"],m["pool"],metrics["users"],
                      metrics["ndcg_at_10"],metrics.get("recall50"),metrics.get("ceiling"),
                      read(folder/"runtime.json")["generation_s"],metrics["predictions_sha256"]])
    if len(keys) != 1:
        raise ValueError("Different snapshots or pools")
    return table
