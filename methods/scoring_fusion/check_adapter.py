"""Reproduce the original first eight May probes without the training directory."""
import argparse
from pathlib import Path
from shared.protocol import digest
from .adapter import CONFIG, WEIGHTS, PIN, checksum
from .features import project
from .fusion import frozen
from .transport import run_gpu

PROMPTS = "ec36db0d9c930d17fee4e2f696c01f3421625c89523593f33177fc313e536a06"
LOGITS = "5116c023b41e3bd6e12c00375ee4393e145399b402543f614fd2abdbe628f25d"


def check(folder):
    if {p.name for p in folder.iterdir()}!={CONFIG,WEIGHTS} or checksum(folder/WEIGHTS)!=PIN:
        raise ValueError("use a standalone adapter directory")
    _,rows,assets=frozen("may")
    bodies=[project(rows[u],assets)[0] for u in list(rows)[:8]]
    result=run_gpu(bodies,adapter=folder/WEIGHTS)
    if digest(result["prompts"])!=PROMPTS:
        raise ValueError("different prompt inputs")
    if digest(result["logits"])!=LOGITS:
        raise ValueError("different logits, check hardware, dtype and versions")
    print("S1 portable reload verified on 8 May prompts and 400 logits",LOGITS)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    check(parser.parse_args().folder)
