"""Train L, one LightGBM LambdaRank on historical cutoffs. CPU, one thread, no search.

    python -m methods.classical.train L_v1 train1 train2 train3 train4 train5

Writes outputs/classical/artifacts/<name>/model.txt and train.json once.
"""
import hashlib
import platform
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from shared.protocol import OUT, digest, save, sha, verify
from shared.runs import read, snapshot

from .features import FEATURES, matrix

TRAIN = ("train1", "train2", "train3", "train4", "train5")
TREES = 100
PARAMS = dict(objective="lambdarank", label_gain=[0, 1], metric="ndcg", eval_at=[10],
              num_leaves=15, min_data_in_leaf=50, learning_rate=0.05, seed=42,
              num_threads=1, deterministic=True, force_row_wise=True, verbosity=-1)


def code_sha():
    here = Path(__file__).parent
    return {n: sha(here / n) for n in ("classical.py", "features.py", "train.py", "predict.py")}


def join_labels(rows, labels):
    """Binary labels in the row order of the matrix, plus the mask of usable groups."""
    y, usable = [], []
    for uid, row in rows.items():
        truth = set(labels[uid])
        group = [int(i in truth) for i in row["candidates"]]
        y.append(group)
        usable.append(0 < sum(group) < len(group))
    return y, usable


def fit(x, y, groups):
    if len(x) != len(y) or sum(groups) != len(y) or set(groups) != {50}:
        raise ValueError("Groups do not match the rows")
    data = lgb.Dataset(x, label=y, group=groups, feature_name=list(FEATURES))
    return lgb.train(PARAMS, data, num_boost_round=TREES)


def main(name, splits):
    if not splits or not set(splits) <= set(TRAIN) or len(set(splits)) != len(splits):
        raise ValueError("L is trained on train1-train5 only")
    target = OUT / "classical" / "artifacts" / name
    if target.exists():
        raise FileExistsError(target)
    verify()
    start = time.perf_counter()
    # All features first. Labels are opened only after every matrix is built.
    parts = []
    for split in splits:
        meta, rows, assets = snapshot(split, "P2")
        parts.append((split, meta, rows, np.array(matrix(meta, rows, assets), dtype=np.float64)))
    prepared = time.perf_counter()
    xs, ys, report = [], [], {}
    for split, meta, rows, x in parts:
        path = OUT / "slices" / split / "labels.json"
        if sha(path) != meta["files"]["labels.json"]:
            raise ValueError("Labels changed")
        y, usable = join_labels(rows, read(path))
        xs.append(x[np.repeat(usable, 50)])
        ys.extend(v for group, ok in zip(y, usable) if ok for v in group)
        report[split] = dict(
            cutoff=meta["cutoff"], snapshot=digest(meta), pool_sha=meta["pools"]["P2"],
            matrix_sha256=hashlib.sha256(x.tobytes()).hexdigest(), groups_total=len(rows),
            groups_used=sum(usable), groups_filtered=len(rows) - sum(usable),
            rows_used=50 * sum(usable),
            positives=sum(sum(g) for g, ok in zip(y, usable) if ok))
    x, y = np.concatenate(xs), np.array(ys)
    groups = [50] * (len(y) // 50)
    fitting = time.perf_counter()
    model = fit(x, y, groups)
    done = time.perf_counter()
    target.mkdir(parents=True)
    # Through a string: LightGBM itself cannot open non-ASCII Windows paths reliably.
    (target / "model.txt").write_bytes(model.model_to_string().encode("utf8"))
    save(target / "train.json", dict(
        name=name, splits=report, groups_used=len(groups), group_size=50, rows=len(y),
        positives=int(y.sum()), features=list(FEATURES), dtype="float64, NaN = missing",
        params=PARAMS, trees=model.num_trees(), model_sha256=sha(target / "model.txt"),
        train_matrix_sha256=hashlib.sha256(x.tobytes()).hexdigest(), code_sha256=code_sha(),
        gain_share={f: round(float(g), 4) for f, g in sorted(
            zip(FEATURES, model.feature_importance("gain") / model.feature_importance("gain").sum()),
            key=lambda p: -p[1])},
        versions=dict(python=platform.python_version(), lightgbm=lgb.__version__,
                      numpy=np.__version__, system=platform.platform()),
        seconds=dict(features=prepared - start, labels=fitting - prepared, fit=done - fitting)))
    print((target / "train.json").read_text(encoding="utf8"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
