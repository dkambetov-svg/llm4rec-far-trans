"""Small in-memory torch adapter for the offline course host. No package installation."""
import base64


def install(model, torch, strict=True):
    class Projection(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.a = torch.nn.Linear(base.in_features,8,bias=False,device="cuda",dtype=torch.float32)
            self.b = torch.nn.Linear(8,base.out_features,bias=False,device="cuda",dtype=torch.float32)
            torch.nn.init.zeros_(self.b.weight)
            self.drop = torch.nn.Dropout(0.05)

        def forward(self, x):
            delta = self.b(self.a(self.drop(x.float()))) * 2.0
            return self.base(x) + delta.to(x.dtype)

    model.requires_grad_(False)
    for layer in model.model.layers:
        att = layer.self_attn
        for key in ("q_proj","v_proj"):
            setattr(att,key,Projection(getattr(att,key)))
    params = {k:p for k,p in model.named_parameters() if p.requires_grad}
    if strict and sum(p.numel() for p in params.values()) != 1605632:
        raise ValueError("adapter dimension mismatch")
    model.eval()
    return params


def restore(params, blob, torch):
    from safetensors.torch import load
    state = load(base64.b64decode(blob,validate=True))
    if state.keys()!=params.keys():
        raise ValueError("adapter names")
    with torch.no_grad():
        for k,v in state.items():
            if v.shape != params[k].shape or v.dtype != torch.float32 or not torch.isfinite(v).all():
                raise ValueError("invalid adapter")
            params[k].copy_(v)


def fit(model, torch, seqs, labels, targets, params, phase, forward, objective="pair"):
    import time
    import math
    from safetensors.torch import save
    start = time.perf_counter()
    torch.manual_seed(42)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    optimizer = torch.optim.AdamW(params.values(),lr=1e-4,weight_decay=0.01)
    versions = [p._version for p in model.parameters() if not p.requires_grad]

    def example(i):
        z = forward(model,torch,[seqs[i]],labels)[0]
        pos = torch.zeros(50,dtype=torch.bool,device="cuda")
        pos[targets[i]] = True
        gaps = z[pos][:,None]-z[~pos][None,:]
        loss = (-torch.log_softmax(z,dim=0)[pos].mean() if objective=="list"
                else torch.nn.functional.softplus(-gaps).mean())
        return loss,gaps.mean()

    def gap():
        model.eval()
        with torch.no_grad():
            return sum(example(i)[1].item() for i in range(8))/8

    initial = gap()
    epochs = 24 if phase=="tiny" else 1
    steps = math.ceil(len(seqs)/8)*epochs
    warm = math.ceil(steps*0.05)
    losses, progress = [], []
    model.train()
    for _ in range(epochs):
        for off in range(0,len(seqs),8):
            if off%512==0:
                print("train",off,len(seqs),file=sys.stderr,flush=True)
            optimizer.zero_grad(set_to_none=True)
            indices = range(off,min(off+8,len(seqs)))
            avg = 0.0
            for i in indices:
                loss,_ = example(i)
                (loss/len(indices)).backward()
                avg += loss.item()/len(indices)
            norm = torch.nn.utils.clip_grad_norm_(params.values(),1.0,error_if_nonfinite=True)
            if norm.item()==0 or not math.isfinite(avg):
                raise ValueError("invalid gradient")
            optimizer.param_groups[0]["lr"] = 1e-4*min(1.0,(len(losses)+1)/warm)
            optimizer.step()
            losses.append(avg)
        if phase=="tiny" and len(losses)%4==0:
            progress.append((len(losses),gap()))
            model.train()
    if versions != [p._version for p in model.parameters() if not p.requires_grad]:
        raise ValueError("base modified")
    final = gap()
    model.gradient_checkpointing_disable()
    torch.cuda.synchronize()
    stats = dict(train_s=time.perf_counter()-start,steps=steps,initial_gap=initial,
                 final_gap=final,losses=losses,progress=progress,trainable=sum(p.numel() for p in params.values()))
    if phase=="tiny" and final<=initial:
        raise ValueError(("tiny-set gap did not improve",initial,progress,losses))
    if phase=="full":
        stats["adapter"] = base64.b64encode(save({k:p.detach().cpu() for k,p in params.items()})).decode()
        with torch.inference_mode():
            stats["probe"] = [forward(model,torch,[seq],labels)[0].tolist() for seq in seqs[:8]]
    return stats
