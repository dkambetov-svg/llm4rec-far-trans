"""Publish allowlisted run metadata. No personal data, raw responses or system paths."""
import json
from pathlib import Path
from shared.protocol import OUT, KIT, sha
from shared.runs import inspect_run, read
from methods.scoring_fusion.july import evaluate, roster
from methods.scoring_fusion.selection_worker import CANDIDATES


def receipts():
    entries = roster(OUT)[0]
    selection = evaluate(OUT, {}, local=True)
    if (selection != read(OUT/"july_selection.json")
            or selection["result"]["llm"] != {"winner":"B"}
            or selection["result"]["classical"] != {"winner":"L"}):
        raise ValueError("Frozen July result changed")
    selection.update(entries=entries, candidates=list(CANDIDATES),
                     lock_commit="55b66741e35d5b16bbd0d0cd92559db181aa3b45",
                     decision_commit="aa68c37147c307b1c57e3d79275cbafa7ef5ac31")
    source = OUT/"generative/official_B_v1"
    m = inspect_run(source)
    journal = OUT/"generative/journals/official_journal_v1.jsonl"
    cfg = read(source/"config.json")
    if sha(journal)!=cfg["journal_sha256"] or m["dirty"]:
        raise ValueError("Journal or revision differs")
    config = dict(model="Qwen/Qwen3-1.7B",revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                  batch_size=1, do_sample=False, enable_thinking=False, max_new_tokens=512,
                  context=8192, gpu="Tesla T4", dtype="float16", python="3.13.18",
                  torch="2.14.1+cu130", transformers="4.57.6")
    config["resolved_revision"]=config["revision"]
    logged = [json.loads(line) for line in journal.read_text().splitlines()]
    if len(logged)!=433 or any(e["settings"]!=config for e in logged):
        raise ValueError("Generation setup mismatch")
    provenance = dict(
        run=m["run"], replay_commit=m["git"], prompt_commit="915e82b9d4ac9b7f37888cbf4786373562933a6a",
        snapshot=m["snapshot"], pool_sha256=m["pool_sha"], settings=config,
        journal_sha256=sha(journal), prompt_file_sha256="9aed80b0fdef01d9ba6dd117e3df9ce8afd1d4808a737f73c2266a40c169e6ac",
        evaluator_sha256=sha(KIT/"fkn_final_evaluate.py"), protocol_sha256=sha(KIT/"protocol.json"),
        predictions_sha256=sha(source/"predictions.csv"), timing=read(source/"runtime.json")["generation_s"],
        template="gen_v1", policy="B", input_order="P2", raw_invalid=34, full_fallbacks=0,
        code_sha256={f:sha(Path("methods/generative")/f) for f in
                     ("generate.py","prompts.py","recovery.py","replay.py")})
    return {"evidence/"+name+".json":(json.dumps(obj,indent=2,sort_keys=True)+"\n").encode()
            for name,obj in [("provenance",provenance),("july_selection",selection)]}
