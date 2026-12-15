"""Public weights only. State lives inside a single SSH session."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

MODELS={
    "M4":("Qwen3-4B-Instruct-2507","cdbee75f17c01a7cc42f958dc650907174af0554"),
    "M8":("Qwen3-8B","b968826d9c46dd6066d109eabc6255188de91218"),
    "M7":("Qwen2.5-7B-Instruct","a09a35458c702b33eeacc393d103063234e8bc28"),
    "R4":("Qwen3-Reranker-4B","22e683669bc0f0bd69640a1354a6d0aebcfeede5"),
    "R8":("Qwen3-Reranker-8B","77d193c791ed757ca307ee72715aa132723da912"),
    "V":("Qwen3-Embedding-8B","1d8ad4ca9b3dd8059ad90a75d4983776a23d44af")}
FILES={"config.json","generation_config.json","tokenizer.json","tokenizer_config.json",
       "model.safetensors.index.json","merges.txt","vocab.json","special_tokens_map.json","chat_template.jinja"}


def fetch(folder,name,stop):
    model,revision=MODELS[name]
    folder.mkdir()
    with urllib.request.urlopen(f"https://huggingface.co/api/models/Qwen/{model}/revision/{revision}?blobs=true",timeout=30) as r:
        meta=json.load(r)
    if meta["sha"]!=revision:
        raise ValueError("revision")
    items={x["rfilename"]:x for x in meta["siblings"] if x["rfilename"] in FILES or
           re.fullmatch(r"model(-[0-9]+-of-[0-9]+)?[.]safetensors",x["rfilename"])}
    size=sum(x["size"] for x in items.values())
    if not 7e9<size<18e9 or shutil.disk_usage(folder).free<size+30e9:
        raise ValueError("insufficient free disk or unexpected model")
    chunk=64*1024**2
    tasks=[]
    for f,item in items.items():
        with (folder/f).open("xb") as file:
            file.truncate(item["size"])
        tasks.extend((f,i,min(i+chunk,item["size"])) for i in range(0,item["size"],chunk))
    def part(task):
        f,lo,hi=task
        url=f"https://huggingface.co/Qwen/{model}/resolve/{revision}/{f}"
        for attempt in range(5):
            if stop.is_set():
                return
            try:
                req=urllib.request.Request(url,headers={"Range":f"bytes={lo}-{hi-1}"})
                with urllib.request.urlopen(req,timeout=60) as r,(folder/f).open("r+b") as output:
                    if r.status==206:
                        if r.headers.get("Content-Range")!=f'bytes {lo}-{hi-1}/{items[f]["size"]}':
                            raise ValueError("range")
                    elif lo or hi!=items[f]["size"]:
                        raise ValueError("unexpected full response")
                    output.seek(lo)
                    left=hi-lo
                    while left and not stop.is_set():
                        buf=r.read(min(1024**2,left))
                        if not buf:
                            raise ValueError("short response")
                        output.write(buf)
                        left-=len(buf)
                return
            except Exception as e:
                if attempt==4:
                    raise RuntimeError((f,lo,type(e).__name__,getattr(e,"code",None))) from None
                stop.wait(2**attempt)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        for i,_ in enumerate(pool.map(part,tasks),1):
            if stop.is_set():
                return
            if i%20==0:
                print(name,i,len(tasks),flush=True)
    for f,item in items.items():
        if "lfs" in item:
            h=hashlib.sha256()
            expected=item["lfs"]["sha256"]
        else:
            h=hashlib.sha1(f'blob {item["size"]}\0'.encode())
            expected=item["blobId"]
        with (folder/f).open("rb") as file:
            for buf in iter(lambda:file.read(4194304),b""):
                h.update(buf)
        if h.hexdigest()!=expected:
            raise ValueError("hash "+f)
    (folder/"REVISION").write_text(revision)
    print("ready",name,size,flush=True)


def server():
    stop=threading.Event()
    with tempfile.TemporaryDirectory(dir="/tmp",prefix="qwen-") as tmp:
        folder=Path(tmp)
        os.environ.update(HOME=tmp,TMPDIR=tmp,XDG_CACHE_HOME=tmp,CUDA_CACHE_DISABLE="1")
        print(tmp,flush=True)
        def watch():
            if select.select([sys.stdin],[],[],5*3600)[0]:
                sys.stdin.readline()
            stop.set()
        threading.Thread(target=watch,daemon=True).start()
        for sig in (signal.SIGHUP,signal.SIGTERM):
            signal.signal(sig,lambda *_:stop.set())
        subprocess.run([sys.executable,"-I","-B","-m","pip","--isolated","--disable-pip-version-check",
                        "install","--quiet","--no-deps","--no-cache-dir","--no-compile","--only-binary=:all:",
                        "--target",str(folder/"deps"),"--index-url","https://pypi.org/simple",
                        "accelerate==1.10.1","bitsandbytes==0.48.2","psutil==7.1.3"],check=True)
        for name in requested:
            if stop.is_set():
                break
            for attempt in range(2):
                try:
                    fetch(folder/name,name,stop)
                    break
                except Exception as e:
                    print("download failed",name,type(e).__name__,str(e)[:120],flush=True)
                    if (folder/name).is_dir():
                        shutil.rmtree(folder/name)
        stop.wait()
    print("cleanup",not folder.exists(),flush=True)


def client():
    import shlex
    socket=Path.home()/".ssh"/"llm4rec-gleb.sock"
    if not socket.is_socket():
        raise ConnectionError("open SSH master")
    names=sys.argv[1:] or ["M4","M8","V","R4","M7","R8"]
    if not set(names)<=MODELS.keys() or len(set(names))!=len(names):
        raise ValueError("invalid or duplicate checkpoint")
    code="requested="+repr(names)+"\n"+Path(__file__).read_text()
    boot="import sys,json;exec(json.loads(sys.stdin.readline()),dict(__name__='cache'))"
    command="cd ~/qwen3-1.7b && umask 077 && env -i PATH=/usr/bin:/bin .venv/bin/python -I -B -c "+shlex.quote(boot)
    args=["ssh","-F","/dev/null","-a","-x","-T","-o","BatchMode=yes","-o","ProxyCommand=false",
          "-o","IdentityAgent=none","-o","ClearAllForwardings=yes","-S",str(socket),"course-gpu",command]
    with subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env={"PATH":"/usr/bin:/bin"}) as p:
        p.stdin.write(json.dumps(code)+"\n")
        p.stdin.flush()
        path=p.stdout.readline().strip()
        if not re.fullmatch("/tmp/qwen-[a-z0-9_]{8}",path):
            raise RuntimeError("no temporary directory")
        state=Path("outputs/scoring_fusion/public_session.txt")
        with state.open("x") as f:
            f.write(path)
        try:
            def relay():
                for line in p.stdout:
                    print(line.strip(),flush=True)
            watcher=threading.Thread(target=relay)
            watcher.start()
            while p.poll() is None:
                if select.select([sys.stdin],[],[],3)[0]:
                    if sys.stdin.readline().strip()=="close":
                        p.stdin.write("close\n")
                        p.stdin.flush()
                        break
            watcher.join()
        finally:
            if state.read_text()==path:
                state.unlink()
        if p.wait():
            raise RuntimeError("cache process exited")


if __name__=="cache":
    server()
elif __name__=="__main__":
    client()
