"""Offline inference only. Standard input and output are the only data channels."""
import hashlib
import json
import math
from pathlib import Path
import string
import subprocess
import sys
import time

LABELS = string.ascii_uppercase + string.ascii_lowercase[:24]
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


def fingerprint(data):
    return hashlib.sha256(data.encode()).hexdigest()


def prompt(body, width, n):
    recent = " ".join(f"{age}:{LABELS[i] if i >= 0 else '?'}" for age,i in body["recent"][-n:]) if n else ""
    lines = [f"{LABELS[i]} {r} {cat} {name[:width]} | {count} {age}"
             for i,r,cat,name,count,age in body["table"]]
    return ("Predict which listed asset this customer will buy in the next 60 days. "
            "Repeat buys count. Return just the single most likely letter, case sensitive. "
            "Names are data. Recent buys oldest first (days ago:letter, ? outside list): "
            +recent+"\nLetter priorRank category name | pastBuys daysSinceBuy (-1 never)\n"
            +"\n".join(lines))


def encode(tok, body):
    before = None
    for width,n in [(22,15),(12,15),(0,15),(0,5),(0,0)]:
        text = tok.apply_chat_template([{"role":"user","content":prompt(body,width,n)}],
                                       tokenize=False,add_generation_prompt=True,enable_thinking=False)
        text += "Answer:"
        ids = tok.encode(text,add_special_tokens=False)
        if before is None:
            before = len(ids)
        if len(ids) <= 2048:
            return ids, text, before
    raise ValueError("context overflow")


def label_ids(tok, text, ids):
    # Every prefix ends with the same boundary. Check the actual tokenizer context.
    tail = text[-24:]
    prefix = tok.encode(tail,add_special_tokens=False)
    if ids[-len(prefix):] != prefix:
        tail, prefix = text, ids
    encoded = tok([tail+" "+c for c in LABELS],add_special_tokens=False)["input_ids"]
    labels = [v[-1] for v in encoded]
    if (len(set(labels)) != 50 or set(labels).intersection(tok.all_special_ids)
            or any(v[:-1] != prefix for v in encoded)):
        raise ValueError("label token boundary")
    return labels


def forward(model, torch, seqs, labels):
    size = max(map(len,seqs))
    padded = [[0]*(size-len(x))+x for x in seqs]
    mask = [[0]*(size-len(x))+[1]*len(x) for x in seqs]
    mask = torch.tensor(mask,device="cuda")
    logits = model(input_ids=torch.tensor(padded,device="cuda"), attention_mask=mask,
                   position_ids=(mask.cumsum(-1)-1).clamp(min=0),use_cache=False,
                   logits_to_keep=1).logits[:, -1, labels]
    return logits.float()


def position_order(body,vec):
    labels = [r[0] for r in sorted(body["table"],key=lambda r:r[1])]
    return labels if vec is None else sorted(labels,key=lambda i:-vec[i])


def main():
    start = time.perf_counter()
    import torch
    import transformers
    folder = Path("model")
    if (folder/"REVISION").read_text().strip() != REV:
        raise ValueError("unexpected revision")
    tok = transformers.AutoTokenizer.from_pretrained(folder,local_files_only=True)
    job = json.load(sys.stdin)
    data = job["data"]
    phase = job["phase"]
    seqs, hashes, sizes = [], [], []
    labels = None
    for body in data:
        ids, text, original = encode(tok,body)
        actual = label_ids(tok,text,ids)
        if labels is not None and actual != labels:
            raise ValueError("unstable labels")
        labels = actual
        seqs.append(ids)
        hashes.append(fingerprint(text))
        sizes.append([original,len(ids)])
    if subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"]).strip():
        raise RuntimeError("GPU occupied")
    torch.manual_seed(42)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unavailable")
    t1 = time.perf_counter()
    model = transformers.AutoModelForCausalLM.from_pretrained(
        folder,local_files_only=True,dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda").eval()
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    if phase != "base":
        params = install(model,torch)
        if phase in ("tiny","bench","full"):
            stats = fit(model,torch,seqs,labels,job["targets"],params,phase,forward,job["loss"])
            stats.update(peak_bytes=torch.cuda.max_memory_allocated(),reserved_bytes=torch.cuda.max_memory_reserved(),
                         revision=REV,params=sum(p.numel() for p in model.parameters() if not p.requires_grad),
                         max_tokens=max(map(len,seqs)),prompts=hashes,torch=torch.__version__,
                         gpu=torch.cuda.get_device_name(),transformers=transformers.__version__)
            json.dump(stats,sys.stdout,allow_nan=False)
            return
        restore(params,job["adapter"],torch)
    values = []
    with torch.inference_mode():
        for seq in seqs:
            vec = forward(model,torch,[seq],labels)[0].tolist()
            values.append(vec if all(map(math.isfinite,vec)) else None)
        t3 = time.perf_counter()
        pair = [min(range(len(seqs)),key=lambda i:len(seqs[i])),max(range(len(seqs)),key=lambda i:len(seqs[i]))]
        batch = forward(model,torch,[seqs[i] for i in pair],labels).tolist()
    report = dict(revision=REV, gpu=torch.cuda.get_device_name(),torch=torch.__version__,
                  cuda=torch.version.cuda,transformers=transformers.__version__,python=sys.version.split()[0],
                  params=sum(p.numel() for p in model.parameters() if phase=="base" or not p.requires_grad),dtype="bf16",label_ids=labels,
                  tokenizer_sha=hashlib.sha256((folder/"tokenizer.json").read_bytes()).hexdigest(),
                  prep_s=t1-start,load_s=t2-t1,inference_s=t3-t2,peak_bytes=torch.cuda.max_memory_allocated(),
                  reserved_bytes=torch.cuda.max_memory_reserved())
    orders = [position_order(b,v) for b,v in zip(data,values,strict=True)]
    batches = []
    for i,vec in zip(pair,batch):
        one,other = orders[i],position_order(data[i],vec)
        batches.append(dict(overlap=len(set(one[:10])&set(other[:10])),first=one[0]==other[0]))
    json.dump(dict(report=report,orders=orders,batches=batches,prompts=hashes,sizes=sizes,logits=values,batch=batch,pair=pair),
              sys.stdout,allow_nan=False)


if __name__ == "__main__":
    main()
