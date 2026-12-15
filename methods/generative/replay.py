"""Replay JSONL rows with user_id, candidates_sha256, response and generation_s.

Run from repository root: python3 -m methods.generative.replay may responses.jsonl
The generator must raise infrastructure errors instead of logging a model response.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

from shared import runs
from shared.protocol import digest, save
from .recovery import recover


def replay(split, journal):
    meta, rows, _ = runs.snapshot(split, "P2")
    rankings = {policy: {} for policy in "ABD"}
    details = {policy: {} for policy in rankings}
    checksum = hashlib.sha256()
    seconds = 0.0
    with journal.open("rb") as stream:
        for line in stream:
            checksum.update(line)
            entry = json.loads(line)
            uid = entry["user_id"]
            if uid not in rows or uid in rankings["A"]:
                raise ValueError("Unexpected or duplicate user")
            candidates = rows[uid]["candidates"]
            if digest(candidates) != entry["candidates_sha256"]:
                raise ValueError("Ordered candidate pool changed")
            if entry.get("error") or not isinstance(entry["response"], str):
                raise ValueError("Expected a completed model response")
            elapsed = entry["generation_s"]
            if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("Invalid generation time")
            seconds += elapsed
            result = recover(entry["response"], candidates)
            for policy in rankings:
                kept = 0 if policy == "A" and not result["valid"] else result["retained"]
                rankings[policy][uid] = result[policy]
                details[policy][uid] = dict(retained=kept, added=10-kept,
                    fallback=kept == 0, valid=result["valid"],
                    syntax_repaired=result["syntax_repaired"],
                    equals_C=result[policy] == candidates[:10])
    if rankings["A"].keys() != rows.keys():
        raise ValueError("Missing users")

    base = runs.OUT / "generative"
    artifact = base / "artifacts" / f"{split}_B_v1"
    names = {p: f"{split}_{p}_v1" for p in rankings}
    config = dict(journal_sha256=checksum.hexdigest(), pool_sha=meta["pools"]["P2"])
    # record writes each run atomically. Resume only verified, identical runs.
    for p, name in names.items():
        path = base / name
        policy_config = dict(config, policy=p, users=len(rows), diagnostics=details[p])
        if path.exists():
            manifest = runs.inspect_run(path)
            if (manifest["snapshot"] != digest(meta) or runs.read(path/"config.json") != policy_config
                    or runs.load_csv(path/"predictions.csv", p) != rankings[p]):
                raise ValueError(f"Existing run differs: {name}")
            continue
        failures = {u: "full_fallback" for u, d in details[p].items() if d["fallback"]}
        runs.record("generative", name, split, "P2", p, rankings[p], policy_config,
                    {"generation_s": seconds}, failures)
    order = artifact / "order.json"
    if order.exists():
        if runs.read(order) != rankings["B"]:
            raise ValueError("Existing order differs")
    else:
        save(order, rankings["B"])
    return {p: runs.sha(base/name/"predictions.csv") for p, name in names.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["may", "july", "official"])
    parser.add_argument("journal", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.split, args.journal), indent=2))
