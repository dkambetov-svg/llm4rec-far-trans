"""Export only the verified course adapter and a public reproduction config."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from .worker import REV

WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
PIN = "3d322e7195a342d9ca69e4135f6eb7d8e9b60690686be2dff02a835d5b85dc06"
TRAIN = dict(phase="full", rank=8, alpha=16, dropout=0.05, seed=42, steps=128,
             lr=1e-4, weight_decay=0.01, accumulation=8, examples=1024,
             trainable=1605632, revision=REV, adapter_sha=PIN)
PUBLIC = dict(TRAIN, model="Qwen/Qwen3-1.7B", format="sigma_torch_qv_v1",
              targets=["q_proj","v_proj"], layers=28, dtype="F32",
              optimizer="AdamW", warmup_steps=7, clip_norm=1.0, epochs=1,
              training_commit="c93d3961477a019b59481b0b8feaaaefd1b30d09")


def checksum(path, verified=False):
    if path.name!=WEIGHTS:
        raise ValueError("unexpected adapter name")
    config=path.with_name(CONFIG)
    if config.exists():
        if json.loads(config.read_text())!=PUBLIC:
            raise ValueError("unrecognized portable adapter")
        return PIN
    training=json.loads(path.with_name("training.json").read_text())
    expected=training["adapter_sha"]
    if verified and json.loads(path.with_name("verified.json").read_text())["adapter_sha"]!=expected:
        raise ValueError("unverified training run")
    return expected


def export(source, dest):
    from .transport import adapter_bytes
    from shared.protocol import digest
    if dest.exists():
        raise FileExistsError(dest)
    stats=json.loads((source/"training.json").read_text())
    record=json.loads((source/"verified.json").read_text())
    if (any(stats[k]!=v for k,v in TRAIN.items()) or stats["git"]!=PUBLIC["training_commit"]
            or stats["dirty"] is not False or record["adapter_sha"]!=PIN or record["examples"]!=8
            or record["logits_sha"]!=digest(stats["probe"])):
        raise ValueError("adapter provenance mismatch")
    raw=adapter_bytes(source/WEIGHTS)
    if hashlib.sha256(raw).hexdigest()!=PIN:
        raise ValueError("unrecognized weights")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        bundle=Path(tmp)/"s1"
        bundle.mkdir(mode=0o700)
        (bundle/CONFIG).write_text(json.dumps(PUBLIC,indent=2,sort_keys=True)+"\n")
        (bundle/WEIGHTS).write_bytes(raw)
        if adapter_bytes(bundle/WEIGHTS)!=raw:
            raise ValueError("adapter export mismatch")
        bundle.rename(dest)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("dest",type=Path)
    args=parser.parse_args()
    export(args.source,args.dest)
    print(PIN)
