"""Local-only offline model execution. Never connect to a remote host."""
import base64
import json
import hashlib
import re
from pathlib import Path
import sys
import tempfile
import subprocess
from .features import validate_body

WORKER = Path(__file__).with_name("worker.py")


def adapter_bytes(path):
    raw = path.read_bytes()
    header_size = int.from_bytes(raw[:8],"little")
    if len(raw) != 8+header_size+1605632*4 or header_size>32000:
        raise ValueError("adapter size")
    header = json.loads(raw[8:8+header_size])
    if len(header)!=112 or not all(re.fullmatch(r"model[.]layers[.][0-9]{1,2}[.]self_attn[.][qv]_proj[.][ab][.]weight",k) for k in header):
        raise ValueError("unexpected adapter fields")
    if any(set(v)!={"shape","dtype","data_offsets"} or v["dtype"]!="F32" for v in header.values()):
        raise ValueError("adapter metadata")
    if hashlib.sha256(raw).hexdigest()!=json.loads(path.with_name("training.json").read_text())["adapter_sha"]:
        raise ValueError("adapter checksum")
    return raw


def run_gpu(bodies,phase="base",targets=None,adapter=None):
    for body in bodies:
        validate_body(body)
    job = {"data":bodies,"phase":phase}

    if adapter:
        job.update(phase="restore",adapter=base64.b64encode(adapter_bytes(adapter)).decode())
    elif phase in ("tiny","bench","full"):
        if len(targets)!=len(bodies) or any(not 0<len(t)<50 or sorted(set(t))!=t
                or any(type(i) is not int or not 0<=i<50 for i in t) for t in targets):
            raise ValueError("invalid training indices")
        job["targets"] = targets
    elif phase!="base":
        raise ValueError("invalid phase")

    folder = Path("data/qwen3-1.7b/model").resolve()
    if not (folder/"REVISION").is_file():
        raise FileNotFoundError("Local Qwen3 checkpoint missing. No upload or download attempted.")
    with tempfile.TemporaryDirectory() as scratch:
        # No inherited credentials, SSH socket, user configs or online model resolution.
        env = dict(PATH="/usr/bin:/bin", HOME=scratch, TMPDIR=scratch, HF_HOME=scratch,
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                   TOKENIZERS_PARALLELISM="false", CUDA_CACHE_DISABLE="1")
        p = subprocess.run([sys.executable,"-I","-B",str(WORKER.resolve())],
                           cwd=folder.parent,env=env,input=json.dumps(job).encode(),
                           stdout=subprocess.PIPE,check=True)
    return json.loads(p.stdout)
