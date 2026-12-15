"""Generate one Qwen response per prompt and append it to a private JSONL journal.

Standalone on purpose: needs only torch + transformers and the prompts file from
methods/generative/prompts.py, so it runs on Kaggle without the course data.
    python generate.py --prompts may_gen_v1.jsonl --out may_journal_v1.jsonl --limit 10
    python generate.py --prompts may_gen_v1.jsonl --out may_journal_v1.jsonl

The journal is read by methods.generative.replay. One response per user, no retries,
no replacement of bad answers. Infrastructure errors stop the run instead of being
logged; rerunning resumes only when prompts and settings are identical.
"""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
CONTEXT = 8192
MAX_NEW = 512


def sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Qwen:
    def __init__(self, model=MODEL, revision=REVISION):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the main run")
        major, _ = torch.cuda.get_device_capability()
        # T4 (sm75) has no native BF16; it would be emulated, so use FP16 there.
        dtype = torch.bfloat16 if major >= 8 else torch.float16
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(model, revision=revision,
                                                          torch_dtype=dtype).to("cuda").eval()
        self.settings = dict(
            model=model, revision=revision,
            resolved_revision=getattr(self.model.config, "_commit_hash", None),
            dtype=str(dtype).replace("torch.", ""), gpu=torch.cuda.get_device_name(0),
            torch=torch.__version__, transformers=transformers.__version__,
            python=platform.python_version(), do_sample=False, enable_thinking=False,
            max_new_tokens=MAX_NEW, context=CONTEXT, batch_size=1)

    def __call__(self, prompt):
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
        inputs = self.tok(text, return_tensors="pt").to("cuda")
        n = inputs["input_ids"].shape[1]
        if n + MAX_NEW > CONTEXT:
            raise ValueError(f"Prompt has {n} tokens, over the {CONTEXT - MAX_NEW} input limit")
        self.torch.cuda.synchronize()
        start = time.perf_counter()
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False,
                                      temperature=None, top_p=None, top_k=None,
                                      pad_token_id=self.tok.eos_token_id)
        self.torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        new = out[0, n:].tolist()
        stop = "stop" if new and new[-1] in self.stop_ids() else "length"
        return dict(response=self.tok.decode(new, skip_special_tokens=True), finish_reason=stop,
                    input_tokens=n, output_tokens=len(new), generation_s=seconds,
                    peak_memory_gb=round(self.torch.cuda.max_memory_allocated() / 2**30, 3))

    def stop_ids(self):
        ids = self.model.generation_config.eos_token_id
        return set(ids if isinstance(ids, list) else [ids])


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run(prompts_path, out_path, backend, limit=None):
    """Append responses for prompts that are not yet in the journal. Returns a summary."""
    prompts = read_jsonl(prompts_path)
    ids = [p["user_id"] for p in prompts]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate users in prompts file")
    for p in prompts:
        if sha_text(p["prompt"]) != p["prompt_sha256"]:
            raise ValueError("Prompt text does not match its SHA")
    out_path = Path(out_path)
    done = {}
    if out_path.exists():
        for e in read_jsonl(out_path):
            done[e["user_id"]] = e
    by_id = {p["user_id"]: p for p in prompts}
    for uid, e in done.items():
        p = by_id.get(uid)
        if p is None or e["prompt_sha256"] != p["prompt_sha256"] or e["settings"] != backend.settings:
            raise ValueError("Journal was made from other prompts or settings; use a new --out")
    todo = [p for p in prompts if p["user_id"] not in done][:limit]
    started = time.perf_counter()
    with out_path.open("a", encoding="utf-8") as f:
        for i, p in enumerate(todo, 1):
            result = backend(p["prompt"])  # any exception stops the run, nothing is logged
            entry = dict(user_id=p["user_id"], candidates_sha256=p["candidates_sha256"],
                         prompt_sha256=p["prompt_sha256"], template_version=p["template_version"],
                         truncation_level=p.get("truncation_level", 0),
                         settings=backend.settings, **result)
            f.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} new, {len(done) + i}/{len(prompts)} total, "
                      f"{time.perf_counter() - started:.0f}s", flush=True)
    entries = read_jsonl(out_path)
    return dict(journal=str(out_path), users=len(entries), of=len(prompts),
                complete=len(entries) == len(prompts),
                journal_sha256=hashlib.sha256(out_path.read_bytes()).hexdigest(),
                finish_length=sum(e["finish_reason"] == "length" for e in entries),
                max_input_tokens=max((e["input_tokens"] for e in entries), default=None),
                generation_s=round(sum(e["generation_s"] for e in entries), 1),
                peak_memory_gb=max((e["peak_memory_gb"] for e in entries), default=None),
                settings=backend.settings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, help="process at most N new users (pilot)")
    args = parser.parse_args()
    print(json.dumps(run(args.prompts, args.out, Qwen(), args.limit), indent=2))
