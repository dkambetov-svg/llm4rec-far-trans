"""Public checkpoint readiness and GPU availability. No process identifiers returned."""
import json
from pathlib import Path
import re
import subprocess
import sys

cache=json.load(sys.stdin)["cache"]
if not re.fullmatch("/tmp/qwen-[a-z0-9_]{8}",cache):
    raise ValueError("invalid path")
path=Path(cache)
if not path.is_dir():
    raise RuntimeError("public session closed")
ready=[k for k in ("M4","M8","V","R4","M7","R8") if (path/k/"REVISION").is_file()]
busy=bool(subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"]).strip())
json.dump(dict(ready=ready,busy=busy),sys.stdout)
