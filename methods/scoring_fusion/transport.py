"""Use an existing multiplexed connection only, with no authentication fallback."""
import json
from pathlib import Path
import shlex
import subprocess
from .features import validate_body

WORKER = Path(__file__).with_name("worker.py")


def run_gpu(bodies):
    for body in bodies:
        validate_body(body)
    sock = Path.home()/".ssh"/"llm4rec-gleb.sock"
    if not sock.is_socket():
        raise RuntimeError("Open the local course SSH control socket first")
    command = ["ssh","-F","/dev/null","-a","-x","-T","-o","ClearAllForwardings=yes",
               "-o","BatchMode=yes","-o","PubkeyAuthentication=no","-o","IdentityAgent=none",
               "-o","ProxyCommand=false","-S",str(sock),"course-gpu",
               "cd ~/qwen3-1.7b && env -i PATH=/usr/bin:/bin HOME=$HOME HF_HUB_OFFLINE=1 "
               "TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -c "
               +shlex.quote(WORKER.read_text())]
    p = subprocess.run(command,input=json.dumps(bodies).encode(),stdout=subprocess.PIPE,check=True)
    return json.loads(p.stdout)
