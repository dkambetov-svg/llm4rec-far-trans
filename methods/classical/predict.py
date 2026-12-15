"""Load a saved L, rank the 50 candidates of P2 and record the run. No labels here.

    python -m methods.classical.predict L_v1 may may_L_v1
"""
import sys
import time

import lightgbm as lgb
import numpy as np

from shared.protocol import OUT, digest, sha
from shared.runs import read, record, snapshot

from .classical import rank, save_order
from .features import FEATURES, matrix


def load(name):
    folder = OUT / "classical" / "artifacts" / name
    info = read(folder / "train.json")
    if sha(folder / "model.txt") != info["model_sha256"]:
        raise ValueError("Model file changed")
    model = lgb.Booster(model_str=(folder / "model.txt").read_bytes().decode("utf8"))
    if model.feature_name() != list(FEATURES) or info["features"] != list(FEATURES):
        raise ValueError("Feature order changed")
    return model, info


def orders(rows, scores):
    """Higher score first, ties by P2 position, then ISIN."""
    if len(scores) != 50 * len(rows) or not np.isfinite(scores).all():
        raise ValueError("Bad scores")
    return {uid: rank(row["candidates"],
                      dict(zip(row["candidates"], scores[50 * n:50 * n + 50].tolist())))
            for n, (uid, row) in enumerate(rows.items())}


def main(name, split, run):
    start = time.perf_counter()
    model, info = load(name)
    loaded = time.perf_counter()
    meta, rows, assets = snapshot(split, "P2")
    if any(part["cutoff"] >= meta["cutoff"] for part in info["splits"].values()):
        raise ValueError("The model was trained on this date or later")
    x = np.array(matrix(meta, rows, assets), dtype=np.float64)
    featured = time.perf_counter()
    full = orders(rows, model.predict(x, num_threads=1))
    done = time.perf_counter()
    path = save_order(run, full)
    config = dict(model=name, model_sha256=info["model_sha256"], train_splits=list(info["splits"]),
                  features=list(FEATURES), params=info["params"], trees=info["trees"],
                  code_sha256=info["code_sha256"], versions=info["versions"],
                  pool_sha=meta["pools"]["P2"], snapshot=digest(meta), order_sha256=sha(path),
                  ties="P2 position, then ISIN")
    print(record("classical", run, split, "P2", "L", {u: ids[:10] for u, ids in full.items()},
                 config, dict(generation_s=done - start, load_s=loaded - start,
                              features_s=featured - loaded, predict_s=done - featured)), sha(path))


if __name__ == "__main__":
    main(*sys.argv[1:])
