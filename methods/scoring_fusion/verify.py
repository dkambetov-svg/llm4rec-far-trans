"""Fresh-process check on the training probes before evaluating a new adapter."""
import argparse
from pathlib import Path
from shared.runs import read
from shared.protocol import save,digest
from .train import dataset
from .transport import run_gpu


def verify(folder):
    stats = read(folder/"training.json")
    bodies,targets,_,_ = dataset(stats.get("plan","S1"))
    if stats["phase"]!="full" or digest([bodies,targets])!=stats["input_sha"]:
        raise ValueError("training input changed")
    result = run_gpu(bodies[:8],adapter=folder/"adapter_model.safetensors")
    if result["prompts"] != stats["prompts"][:8] or result["logits"] != stats["probe"]:
        raise ValueError("reloaded adapter did not reproduce training probes")
    save(folder/"verified.json",dict(adapter_sha=stats["adapter_sha"],examples=8,
                                     logits_sha=digest(result["logits"])))
    print("reload OK, 8 x 50 identical logits")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    verify(p.parse_args().folder)
