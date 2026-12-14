"""Cross-machine fingerprint checks, without reading any evaluation labels."""
import sys
from pathlib import Path
from .protocol import digest, OUT, verify
from .runs import read, snapshot

def main(splits):
    verify()
    expected = read(Path("configs/frozen.json"))
    for split in splits or expected["snapshots"]:
        meta, rows, assets = snapshot(split, expected["pool"])
        if digest(meta) != expected["snapshots"][split]:
            raise ValueError(f"{split} snapshot mismatch")
        if split == "official" and (OUT/"slices"/split/"labels.json").exists():
            raise ValueError("Unexpected official labels")
        for r in rows.values():
            if (r["profile"]["timestamp"][:10] >= meta["cutoff"]
                or any(d >= meta["cutoff"] for d,_,_ in r["events"])
                or r["controls"]["cbf"] != r["pools"]["P0"][:10]
                or any(len(p) != 50 or len(set(p)) != 50 or not set(p) <= assets.keys()
                       for p in r["pools"].values())):
                raise ValueError("Invalid features or pool")
        if any(a["timestamp"][:10] >= meta["cutoff"] for a in assets.values()):
            raise ValueError("Future metadata")
        print(split, len(rows), len(assets), "OK")

if __name__ == "__main__":
    main(sys.argv[1:])
