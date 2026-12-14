"""Generate private snapshots. No official labels are exported."""
import json
import os
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from .protocol import DATA, KIT, OFF, OUT, digest, save, sha, starter, verify

WINDOWS = json.loads(Path("configs/windows.json").read_text())
POOLS = ("P0", "P1", "P2")


def candidates(cbf, buys, cutoff):
    last, decay = {}, Counter()
    today = date.fromisoformat(cutoff)
    for day, isin in sorted(buys):
        age = (today - date.fromisoformat(day)).days
        if age <= 0:
            raise ValueError("future input")
        last[isin] = -age
        decay[isin] += 2 ** (-age / 30)
    prefixes = [[], starter.order(last)[:10], starter.order(decay)[:20]]
    pools = {p: list(dict.fromkeys(prefix + cbf))[:50] for p, prefix in zip(POOLS, prefixes)}
    if any(len(ids) != 50 for ids in pools.values()):
        raise ValueError("Need 50 candidates")
    return pools


def roster(split, profiles, history, events):
    if split == "official":
        users = starter.select_users(profiles, history, "warm", None, KIT / "users.txt")
        if len(users) != OFF["users"] or not all(history.get(u) for u in users):
            raise ValueError("Bad official cohort")
        return users
    start, cutoff = WINDOWS[split]
    users = starter.select_users(profiles, history, "warm", None, None)
    users = [u for u in users if any(start <= d < cutoff and k == "Buy"
                                    for d, _, k in events[u])]
    if split in ("may", "july"):
        _, prof, hist, *_ = starter.load_data(DATA, "2021-06-01", 0)
        exclude = set(starter.select_users(prof, hist, "warm", 100, None))
        exclude.update((KIT / "users.txt").read_text().splitlines())
        users = [u for u in users if u not in exclude][:300]
    if not users:
        raise ValueError("Empty cohort")
    return users


def prepare(split):
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("Set PYTHONHASHSEED=0 before starting Python")
    verify()
    target = OUT / "slices" / split
    if target.exists():
        raise FileExistsError(target)
    start, cutoff = WINDOWS[split]
    end = (date.fromisoformat(cutoff) + timedelta(days=60)).isoformat()
    if split == "official":
        if (start, cutoff, end) != tuple(OFF[k] for k in ("selection_history_start","cutoff","end_exclusive")):
            raise ValueError("Wrong official dates")
    elif end > OFF["cutoff"] or (split.startswith("train") and end > WINDOWS["may"][1]):
        raise ValueError("Window overlap")
    assets, profiles, history, _, _, _ = starter.load_data(DATA, cutoff, 0)
    if split == "official" and len(assets) != OFF["eligible_assets"]:
        raise ValueError("Wrong universe")
    events = starter.scan_recent_events(DATA, cutoff, assets)
    users = roster(split, profiles, history, events)
    features = {i: starter.tokens(a) for i, a in assets.items()}
    pop = starter.popularity_scores(history, assets)
    hashes = {p: [] for p in POOLS}
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp) / split
        save(folder / "assets.json", assets)
        save(folder / "popularity.json", pop)
        with (folder / "contexts.jsonl").open("x", encoding="utf8") as f:
            for uid in users:
                ctx, controls = starter.contexts_for([uid], assets, profiles, history, features,
                                                     pop, cutoff, 50, False)
                controls[uid].update(starter.recency_rankings(ctx, pop, events)[uid])
                cbf = [a["id"] for a in ctx[uid]["candidate_assets"]]
                buys = sorted((d, i) for d, i, k in events[uid] if k == "Buy")
                pools = candidates(cbf, buys, cutoff)
                for p in POOLS:
                    hashes[p].append([uid, pools[p]])
                row = dict(user_id=uid, cutoff=cutoff, profile=ctx[uid]["profile"],
                           history=history[uid], recent_buys=buys[-15:], events=sorted(events[uid]),
                           pools=pools, controls=controls[uid])
                f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        if split != "official":
            truth = starter.load_data(DATA, cutoff, 60)[3]
            save(folder / "labels.json", {u: sorted(truth[u]) for u in users})
        meta = dict(split=split, start=start, cutoff=cutoff, end_exclusive=end, users=len(users),
                    users_sha=digest(users), eligible=len(assets), protocol=OFF["protocol_id"],
                    pools={p: digest(hashes[p]) for p in POOLS},
                    files={f.name: sha(f) for f in folder.iterdir()})
        save(folder / "manifest.json", meta)
        folder.rename(target)
    print(split, len(users), len(assets), digest(meta), flush=True)
