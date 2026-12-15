"""Use an existing SSH master only. No fallback connection."""
import zlib
import base64
import json
import hashlib
import re
from pathlib import Path
import shlex
import subprocess
from .features import validate_body
from .adapter import checksum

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
    if hashlib.sha256(raw).hexdigest()!=checksum(path):
        raise ValueError("adapter checksum")
    return raw


def run_gpu(bodies,phase="base",targets=None,adapter=None,loss="pair"):
    for body in bodies:
        validate_body(body)
    job = {"data":bodies,"phase":phase}

    if adapter:
        job.update(phase="restore",adapter=base64.b64encode(adapter_bytes(adapter)).decode())
    elif phase in ("tiny","bench","full"):
        if len(targets)!=len(bodies) or any(not 0<len(t)<50 or sorted(set(t))!=t
                or any(type(i) is not int or not 0<=i<50 for i in t) for t in targets):
            raise ValueError("invalid training indices")
        if loss not in ("pair","list"):
            raise ValueError("loss")
        job.update(targets=targets,loss=loss)
    elif phase!="base":
        raise ValueError("invalid phase")

    return remote("gpu",job)


BOOT = """import io, json, os, sys, tempfile, zlib
with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
    os.environ.update(HOME=tmp, TMPDIR=tmp, HF_HOME=tmp, XDG_CACHE_HOME=tmp)
    tempfile.tempdir=tmp
    source,body=zlib.decompress(sys.stdin.buffer.read()).split(b"\\n",1)
    source=json.loads(source)
    sys.stdin=io.StringIO(body.decode())
    exec(compile(source,'<worker>','exec'),{'__name__':'__main__'})
"""


def remote(mode, job):
    files = {"ensemble":("ensemble_worker.py",), "status":("status_worker.py",), "paired":("paired_worker.py",), "large":("lora.py","worker.py","large_worker.py"), "robust":("robust_worker.py",), "gpu":("lora.py","worker.py"), "fusion":("orders.py",),
             "metrics":("metrics_worker.py",), "selection":("selection_worker.py",)}[mode]
    code = "\n".join(WORKER.with_name(f).read_text() for f in files)
    if mode=="large":
        guard='if __name__ == "__main__":\n    main()'
        if code.count(guard)!=1:
            raise ValueError("unexpected worker entry")
        code=code.replace(guard,"")
    socket = Path.home()/".ssh"/"llm4rec-gleb.sock"
    if not socket.is_socket():
        raise ConnectionError("Open the course SSH master first")
    command = ("cd ~/qwen3-1.7b && umask 077 && env -i PATH=/usr/bin:/bin "
               "HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1 "
               "CUDA_CACHE_DISABLE=1 TOKENIZERS_PARALLELISM=false .venv/bin/python -I -B -c "
               + shlex.quote(BOOT))
    args = ["ssh","-F","/dev/null","-a","-x","-T","-o","BatchMode=yes",
            "-o","PubkeyAuthentication=no","-o","IdentityAgent=none",
            "-o","ClearAllForwardings=yes","-o","ProxyCommand=false",
            "-S",str(socket),"course-gpu",command]
    payload = json.dumps(code)+"\n"+json.dumps(job,allow_nan=False)
    p = subprocess.run(args,input=zlib.compress(payload.encode(),3),env={"PATH":"/usr/bin:/bin"},
                       stdout=subprocess.PIPE,check=True)
    return json.loads(p.stdout)
