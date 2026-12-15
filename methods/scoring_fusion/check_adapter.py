"""Reproduce the original first eight May probes without the training directory."""
import argparse
from pathlib import Path
from shared.protocol import digest
from .adapter import CONFIG, WEIGHTS, PIN, PIN5, checksum
from .features import project
from .fusion import frozen
from .transport import run_gpu

PROMPTS = "ec36db0d9c930d17fee4e2f696c01f3421625c89523593f33177fc313e536a06"
LOGITS = "5116c023b41e3bd6e12c00375ee4393e145399b402543f614fd2abdbe628f25d"


LOGITS5="aed5d7df18243446ce9cb1422e769f9e300ad914ee00f3397a322672ef297116"


def check(folder):
    if {p.name for p in folder.iterdir()}!={CONFIG,WEIGHTS} or checksum(folder/WEIGHTS) not in (PIN,PIN5):
        raise ValueError("use a standalone adapter directory")
    _,rows,assets=frozen("may")
    bodies=[project(rows[u],assets)[0] for u in list(rows)[:8]]
    result=run_gpu(bodies,adapter=folder/WEIGHTS)
    if digest(result["prompts"])!=PROMPTS:
        raise ValueError("different prompt inputs")
    expected=LOGITS5 if checksum(folder/WEIGHTS)==PIN5 else LOGITS
    if digest(result["logits"])!=expected:
        raise ValueError("different logits, check hardware, dtype and versions")
    print("Portable reload verified on 8 May prompts and 400 logits",expected)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    check(parser.parse_args().folder)
