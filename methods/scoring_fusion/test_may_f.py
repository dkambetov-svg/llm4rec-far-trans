import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from shared.protocol import digest,save,sha
from shared.runs import read
from methods.scoring_fusion import may_f
from methods.scoring_fusion.orders import calculate
from methods.scoring_fusion.paired_worker import analyze


class MayF(unittest.TestCase):
    def test_hash_before_any_remote_work(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(may_f,"remote") as remote:
            p=Path(tmp)/"bad.json"
            save(p,{})
            with self.assertRaisesRegex(ValueError,"original"):
                may_f.audit(p)
            remote.assert_not_called()

    def test_orders(self):
        pool=[str(i) for i in range(50)]
        rows={"u":dict(candidates=pool)}
        for bad in ({},{"u":pool[:9]},{"u":["0"]*10},{"u":pool[:9]+["outside"]}):
            with self.assertRaises(ValueError):
                may_f.positions(rows,bad)

    def test_order_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            pool=[f"asset{i}" for i in range(50)]
            rows={f"person{i}":dict(candidates=pool) for i in range(300)}
            path=root/"order.json"
            labels=root/"slices/may/labels.json"
            save(path,{u:pool[:10] for u in rows})
            save(labels,{u:pool[:1] for u in rows})
            meta=dict(files={"labels.json":sha(labels)})
            def worker(mode,job):
                self.assertNotIn("person",json.dumps(job))
                self.assertNotIn("asset",json.dumps(job))
                return {"fusion":calculate,"paired":analyze}[mode](job)
            with (patch.multiple(may_f,ROOT=root,OUT=root,B_SHA=sha(path),MAY_SHA=digest(meta),
                                 REFERENCES=(1.,1.),remote=worker),
                  patch.object(may_f,"frozen",return_value=(meta,rows,{})) as snap):
                report=may_f.audit(path)
                snap.assert_called_once_with("may")
                self.assertEqual(report["F_minus_B"]["delta"],0.)
                self.assertEqual(report["F_minus_C"]["score"],1.)
                self.assertEqual(report["changed_vs_C"],0)
                self.assertEqual(read(root/"diagnostics/may_F_order_only/report.json"),report)
