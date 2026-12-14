"""Common FAR-Trans paths and integrity checks. Run from repository root."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path("project/far-trans").resolve()))
import starter

DATA = Path("data/FAR-Trans")
KIT = Path("info/data/FAR_Trans_GSB_Final_433_v2")
OUT = Path("outputs")
OFF = json.loads(Path("configs/official.json").read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def verify(extract=False):
    if json.loads((KIT / "protocol.json").read_text()) != OFF:
        raise ValueError("Wrong GSB kit")
    if sha(KIT / "users.txt") != OFF["users_sha256"]:
        raise ValueError("Wrong users.txt")
    if sha(KIT / "far_trans_starter/starter.py") != sha(Path(starter.__file__)):
        raise ValueError("starter differs from GSB v2")
    for name, expected in OFF["source_sha256"].items():
        path = DATA / name
        if extract and not path.exists():
            with zipfile.ZipFile(DATA.with_suffix(".zip")) as z:
                content = z.read("FAR-Trans/" + name)
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(name)
            DATA.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(content)
        if sha(path) != expected:
            raise ValueError(name)
