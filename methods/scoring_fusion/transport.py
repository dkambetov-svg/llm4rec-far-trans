"""Use an existing multiplexed connection only, with no authentication fallback."""
import base64
import json
import hashlib
import re
from pathlib import Path
import shlex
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
    code = WORKER.read_text()
    if adapter:
        job.update(phase="restore",adapter=base64.b64encode(adapter_bytes(adapter)).decode())
    elif phase in ("tiny","bench","full"):
        if len(targets)!=len(bodies) or any(not 0<len(t)<50 or sorted(set(t))!=t
                or any(type(i) is not int or not 0<=i<50 for i in t) for t in targets):
            raise ValueError("invalid training indices")
        job["targets"] = targets
    elif phase!="base":
        raise ValueError("invalid phase")
    if job["phase"]!="base":
        code = WORKER.with_name("lora.py").read_text()+"\n"+code
    sock = Path.home()/".ssh"/"llm4rec-gleb.sock"
    if not sock.is_socket():
        raise RuntimeError("Open the local course SSH control socket first")
    command = ["ssh","-F","/dev/null","-a","-x","-T","-o","ClearAllForwardings=yes",
               "-o","BatchMode=yes","-o","PubkeyAuthentication=no","-o","IdentityAgent=none",
               "-o","ProxyCommand=false","-S",str(sock),"course-gpu",
               "cd ~/qwen3-1.7b && env -i PATH=/usr/bin:/bin HOME=$HOME HF_HUB_OFFLINE=1 "
               "TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -c "
               +shlex.quote(code)]
    p = subprocess.run(command,input=json.dumps(job).encode(),stdout=subprocess.PIPE)
    if p.returncode:
        raise RuntimeError(f"GPU job failed ({p.returncode})")
    return json.loads(p.stdout)
