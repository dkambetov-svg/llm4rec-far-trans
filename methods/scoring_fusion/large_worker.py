"""Runs after the shared tokenizer, forward and adapter helpers."""
import re
import os


def large_load(job):
    key=job["key"]
    base=Path(job["cache"])
    if not re.fullmatch("/tmp/qwen-[a-z0-9_]{8}",str(base)):
        raise ValueError("cache path")
    folder=base/key
    if (folder/"REVISION").read_text()!=job["rev"]:
        raise ValueError("cache revision")
    if subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"]).strip():
        raise RuntimeError("GPU occupied")
    sys.path.insert(0,str(base/"deps"))
    os.environ["TRITON_CACHE_DIR"]=os.environ["TMPDIR"]+"/triton"
    import torch,transformers
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unavailable")
    torch.manual_seed(42)
    tok=transformers.AutoTokenizer.from_pretrained(folder,local_files_only=True,padding_side="left")
    cls=transformers.AutoModel if key=="V" else transformers.AutoModelForCausalLM
    config=transformers.AutoConfig.from_pretrained(folder,local_files_only=True)
    with torch.device("meta"):
        count=sum(p.numel() for p in cls.from_config(config).parameters())
    options=dict(dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True,
                 device_map={"":0},use_safetensors=True,output_loading_info=True)
    if job["nf4"]:
        options["quantization_config"]=transformers.BitsAndBytesConfig(
            load_in_4bit=True,bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True)
    model,info=cls.from_pretrained(folder,**options)
    if any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")):
        raise ValueError(str(info)[:400])
    if any(p.device.type!="cuda" for p in model.parameters()):
        raise RuntimeError("offload")
    model.eval()
    torch.cuda.synchronize()
    report=dict(params=count,revision=job["rev"],nf4=job["nf4"],gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,
                tokenizer_sha=hashlib.sha256((folder/"tokenizer.json").read_bytes()).hexdigest())
    return model,tok,torch,report


def large_rank(model,tok,torch,job,report):
    data=job["data"]
    seqs,hashes,sizes=[],[],[]
    labels=None
    for body in data:
        ids,text,original=encode(tok,body)
        actual=label_ids(tok,text,ids)
        if labels is not None and actual!=labels:
            raise ValueError("unstable labels")
        labels=actual
        seqs.append(ids)
        hashes.append(fingerprint(text))
        sizes.append([original,len(ids)])
    report.update(label_ids=labels,max_tokens=max(map(len,seqs)))
    if job.get("fit"):
        return qlora_fit(model,torch,job,seqs,labels,report,hashes)
    if job.get("adapter"):
        restore(install(model,torch,strict=False),job["adapter"],torch)
    report["pilot_indices"]=[max(range(len(seqs)),key=lambda i:len(seqs[i]))]
    report["pilot_indices"]+=[i for i in range(len(data)) if i not in report["pilot_indices"]][:19]
    values=[None]*len(data)
    start=time.perf_counter()
    with torch.inference_mode():
        for n,i in enumerate(report["pilot_indices"]+[j for j in range(len(data)) if j not in report["pilot_indices"]],1):
            values[i]=forward(model,torch,[seqs[i]],labels)[0].tolist()
            if not all(map(math.isfinite,values[i])):
                raise ValueError("nonfinite")
            if n==20:
                report.update(pilot_s=time.perf_counter()-start,pilot_bytes=torch.cuda.max_memory_allocated())
                print("pilot ok",report["pilot_s"],report["pilot_bytes"],file=sys.stderr,flush=True)
            if n%100==0:
                print(n,len(data),file=sys.stderr,flush=True)
    return dict(orders=[position_order(b,v) for b,v in zip(data,values)],logits=values,
                sizes=sizes,prompts=hashes)


def launch_large():
    start=time.perf_counter()
    job=json.load(sys.stdin)
    model,tok,torch,report=large_load(job)
    ready=time.perf_counter()
    if job["key"].startswith("R"):
        result=rerank(model,tok,torch,job,report)
    elif job["key"]=="V":
        result=embed(model,tok,torch,job,report)
    else:
        result=large_rank(model,tok,torch,job,report)
    report.update(load_s=ready-start,compute_s=time.perf_counter()-ready,
                  peak_bytes=torch.cuda.max_memory_allocated(),reserved_bytes=torch.cuda.max_memory_reserved())
    result["report"]=report
    json.dump(result,sys.stdout,allow_nan=False)


def qlora_fit(model,torch,job,seqs,labels,report,hashes):
    params=install(model,torch,strict=False)
    result=fit(model,torch,seqs,labels,job["targets"],params,"full",forward,"pair")
    result["prompts"]=hashes
    return result


def rerank(model,tok,torch,job,report):
    prefix=('<|im_start|>system\nDecide if the Document matches the purchase intent of the Query. '
            'Answer only yes or no.<|im_end|>\n<|im_start|>user\n')
    suffix='<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    tokens=[tok.encode(x,add_special_tokens=False) for x in ("no","yes")]
    if any(len(x)!=1 for x in tokens):
        raise ValueError("yes/no labels")
    report.update(labels=tokens,batch_size=16)
    labels=[x[0] for x in tokens]
    orders,hashes,values=[],[],[]
    maxlen=0
    start=time.perf_counter()
    for i,body in enumerate(job["data"]):
        cards={j:f"{cat} {name}" for j,_,cat,name,_,_ in body["table"]}
        history=", ".join(f"{age}d {cards.get(j,'other')}" for age,j in body["recent"])
        query=(prefix+"<Instruct>: Predict the next 60 days of purchases. Include repeats.\n"
               "<Query>: Previous purchases, days ago, oldest first: "+history+"\n<Document>: ")
        prompts=[query+f"{cards[j]} | previous buys {n}, days since last buy {age} (-1 never)"+suffix
                 for j,_,_,_,n,age in body["table"]]
        hashes.append(fingerprint(json.dumps(prompts)))
        ids=tok(prompts,add_special_tokens=False)["input_ids"]
        maxlen=max(maxlen,max(map(len,ids)))
        if maxlen>2048:
            raise ValueError("context")
        scores=[]
        with torch.inference_mode():
            for j in range(0,50,16):
                logits=forward(model,torch,ids[j:j+16],labels)
                scores.extend((logits[:,1]-logits[:,0]).tolist())
        if not all(map(math.isfinite,scores)):
            raise ValueError("invalid yes/no logits")
        by_label=[None]*50
        for row,v in zip(body["table"],scores):
            by_label[row[0]]=v
        values.append(by_label)
        orders.append(position_order(body,by_label))
        if i==19:
            report.update(pilot_s=time.perf_counter()-start,pilot_bytes=torch.cuda.max_memory_allocated())
        if i%50==49:
            print("reranked",i+1,file=sys.stderr,flush=True)
    report["max_tokens"]=maxlen
    return dict(orders=orders,prompts=hashes,logits=values)


def embed(model,tok,torch,job,report):
    from collections import Counter
    texts=job["texts"]
    docs=[Counter(re.findall(r"(?u)\b\w\w+\b",t.lower())) for t in texts]
    df=Counter(w for d in docs for w in d)
    vocab=sorted(df)
    tf=torch.tensor([[d[t]*(1+math.log((1+len(docs))/(1+df[t]))) for t in vocab] for d in docs])
    blocks=[]
    with torch.inference_mode():
        for i in range(0,len(texts),16):
            tokens=tok(texts[i:i+16],padding=True,return_tensors="pt").to("cuda")
            blocks.append(model(**tokens,use_cache=False).last_hidden_state[:,-1].float().cpu())
    def profile(vectors):
        vectors=torch.nn.functional.normalize(vectors)
        orders=[]
        for pool,history in job["profiles"]:
            if not history:
                orders.append(list(range(50)))
                continue
            v=sum(vectors[idx]*count for idx,count in history)
            scores=(vectors[pool]@torch.nn.functional.normalize(v,dim=0)).tolist()
            if not all(map(math.isfinite,scores)):
                raise ValueError("nonfinite cosine")
            orders.append(sorted(range(50),key=lambda j:-scores[j]))
        return orders
    report.update(cards=len(texts),batch_size=16)
    return dict(orders=profile(torch.cat(blocks)),tfidf=profile(tf))


launch_large()
