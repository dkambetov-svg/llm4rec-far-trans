"""No access to real July inputs or the network."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from shared import runs
from shared.protocol import digest, save, sha, starter
from methods.scoring_fusion import july
from methods.scoring_fusion.selection_worker import ALL, CLASSIC, metrics, select


def fake_job():
    return dict(counts=[1]*300,times={},methods={
        n:dict(hits=[1]*300,changes=[1]*300,fallbacks=0) for n in ALL})


class Selection(unittest.TestCase):
    def test_metric_against_starter(self):
        rows=[]
        masks=[]
        counts=[]
        for mask in range(1024):
            truth={i for i in range(10) if mask & (1<<i)}
            if mask%3:
                truth.update(range(10,22))
            rows.append(dict(ndcg_at_10=starter.ndcg10(list(range(10)),truth),relevant_count=len(truth)))
            masks.append(mask)
            counts.append(len(truth))
        ref=starter.aggregate(rows)
        for k,v in metrics(counts,masks).items():
            self.assertEqual(v,ref[k])
        self.assertIsNone(metrics([0],[0])["ndcg_at_10_nonempty"])
        with self.assertRaises(ValueError):
            metrics([1],[3])

    def test_ties_and_controls(self):
        job=fake_job()
        self.assertIn("needs_comparable_timing",select(job)["llm"])
        job["times"]={n:1 for n in ALL}
        self.assertEqual(select(job)["llm"]["winner"],"A")
        job["methods"]["A"]["fallbacks"]=3
        self.assertEqual(select(job)["llm"]["winner"],"B")
        job["times"]["A"]=0.5
        self.assertEqual(select(job)["llm"]["winner"],"A")
        job["methods"]["A"]["changes"]=[0]*300
        self.assertEqual(select(job)["llm"]["winner"],"B")
        job["times"]["L"]=0.1
        self.assertEqual(select(job)["classical"]["winner"],"L")
        job["methods"]["L"]["hits"][0]=2
        self.assertEqual(select(job)["classical"]["winner"],"popularity")
        del job["methods"]["D"]
        with self.assertRaises(ValueError):
            select(job)

    def test_freeze_and_handoff(self):
        pool=[f"asset{i}" for i in range(50)]
        rows={f"synthetic{i}":dict(candidates=pool,pools={k:pool for k in ("P0","P1","P2")},
                                  controls={k:pool[:10] for k in CLASSIC[:4]}) for i in range(300)}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            decision=root/"decision"
            decision.write_text("")
            path=root/"slices/july/labels.json"
            save(path,{u:pool[:1] for u in rows})
            meta=dict(split="july",users_sha=digest(list(rows)),files={"labels.json":sha(path)},
                      pools={k:digest(pool) for k in ("P0","P1","P2")})
            snap=(meta,rows,dict.fromkeys(pool))
            sources={}
            with (patch.object(runs,"OUT",root),patch.object(july,"OUT",root),
                  patch.object(runs,"snapshot",return_value=snap),
                  patch.object(july,"frozen",return_value=snap),
                  patch.object(july,"DECISIONS",decision),
                  patch.object(july,"remote",side_effect=lambda mode,data:select(data)) as remote):
                for n in (*CLASSIC,"A","B","D","S0","S1","S5","M4","H","F"):
                    folder=july.location(root,n)
                    config={}
                    if n in ("A","B","D"):
                        config=dict(policy=n,journal_sha256="a"*64)
                    if n=="H":
                        config=dict(signal=sources["M4"],control=sources["L"])
                    if n=="F":
                        config=dict(signal=sources["B"])
                    if n in ("B","L","M4"):
                        order=folder.parent/"artifacts"/folder.name/"order.json"
                        save(order,{u:pool[:10] if n=="B" else pool for u in rows})
                        sources[n]=dict(run=folder.name,order_sha256=sha(order))
                        if n!="B":
                            config["order_sha256"]=sha(order)
                    if n in ("S0","S1","S5"):
                        config.update(worker_sha="w",input_sha="i",prompts_sha="p",revision="r",tokenizer_sha="t")
                    if n=="M4":
                        from methods.scoring_fusion.public_cache import MODELS
                        config.update(input_sha="i",revision=MODELS["M4"][1],nf4=False)
                    if n=="S5":
                        from methods.scoring_fusion.adapter import PIN5
                        config["adapter_sha"]=PIN5
                    if n in ("H","F"):
                        config.update(weights=[.75,.25],offset=10)
                    method="C" if n in ("P0","P1","P2") else n
                    key="all" if n in CLASSIC[:4] else n if method=="C" else "P2"
                    runs.record(folder.parent.name,folder.name,"july",key,method,
                                {u:pool[:10] for u in rows},config,{"generation_s":1})
                entries=july.roster(root)[0]
                path.rename(root/"hidden")
                with self.assertRaisesRegex(ValueError,"freeze"):
                    july.evaluate(root,{})
                remote.assert_not_called()
                (root/"hidden").rename(path)
                decision.write_text("July roster SHA-256 "+digest(entries))
                result=july.evaluate(root,{})
                self.assertEqual(result["result"]["eligible"],[])
                data=json.dumps(remote.call_args.args[1])
                for forbidden in ("asset","synthetic","journal","SHA"):
                    self.assertNotIn(forbidden,data)
                folder=july.location(root,"D")
                config=folder/"config.json"
                config.write_text(json.dumps(dict(policy="D",journal_sha256="f"*64)))
                manifest=folder/"manifest.json"
                m=runs.read(manifest)
                m["files"]["config.json"]=sha(config)
                manifest.write_text(json.dumps(m))
                with self.assertRaisesRegex(ValueError,"journals"):
                    july.roster(root)
