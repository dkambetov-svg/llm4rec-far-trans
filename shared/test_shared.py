import csv
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from shared.prepare import WINDOWS, candidates
from shared.protocol import OFF, digest, starter
from shared.runs import FIELDS, compare, diagnostics, load_csv, record, score, validate


class Contract(unittest.TestCase):
    def setUp(self):
        self.ids = [f"{i:02}" for i in range(60)]
        self.rows = {u: dict(candidates=self.ids[:50],history={"00":2}) for u in "ab"}
        self.pred = {u:self.ids[:10] for u in "ab"}

    def test_calendar(self):
        ends = [date.fromisoformat(t) + timedelta(days=60) for _, t in WINDOWS.values()]
        self.assertEqual(ends[-1].isoformat(), OFF["end_exclusive"])
        for n, end in enumerate(ends[:-1]):
            self.assertLessEqual(end.isoformat(), list(WINDOWS.values())[n+1][1])

    def test_pool_order(self):
        buys = [("2021-04-30","58"), ("2021-04-30","57"), ("2021-04-01","59")]
        buys += [buys[-1]]*2
        pools = candidates(self.ids[:50],buys,"2021-05-01")
        self.assertEqual(pools["P0"],self.ids[:50])
        self.assertEqual(pools["P1"][:3],["57","58","59"])
        self.assertEqual(pools["P2"][:3],["59","57","58"])
        self.assertEqual(pools,candidates(self.ids[:50],reversed(buys),"2021-05-01"))
        self.assertNotEqual(digest(pools["P1"]),digest(pools["P2"]))

    def test_cutoff(self):
        with self.assertRaises(ValueError):
            candidates(self.ids,[("2021-05-01","00")],"2021-05-01")

    def test_truth_and_ceiling(self):
        m, _ = diagnostics(self.rows,self.pred,{"a":["00","59"],"b":[]})
        self.assertAlmostEqual(m["ceiling"],0.5/(1+1/1.584962500721156))
        self.assertEqual(m["ceiling"],m["ndcg_at_10"])
        self.assertEqual(m["repeat_hits"],1)
        self.assertEqual(m["new_hits"],0)
        self.assertEqual(m["recall50"],0.5)
        self.assertEqual(m["empty_truth_users"],1)
        self.assertEqual(starter.ndcg10(self.ids,{"06"}),1/3)

    def test_predictions(self):
        validate(self.pred,self.rows,self.ids)
        for ids in [self.ids[:9],["00"]*10,self.ids[-10:]]:
            with self.assertRaises(ValueError):
                validate(dict(self.pred,a=ids),self.rows,self.ids)
        with self.assertRaises(ValueError):
            validate({"a":self.ids[:10]},self.rows,self.ids)

    def test_csv_errors(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"p.csv"
            for bad in [["A","a",1,"02"],["B","a",2,"03"],["A","a",11,"00"]]:
                with p.open("w") as f:
                    csv.writer(f).writerows([FIELDS,["A","a",1,"00"],bad])
                with self.assertRaises(ValueError):
                    load_csv(p,"A")

    def test_record_and_tamper(self):
        meta = dict(users_sha="test",pools={"P2":"ordered"})
        with tempfile.TemporaryDirectory() as d, patch("shared.runs.OUT",Path(d)), \
                patch("shared.runs.snapshot",return_value=(meta,self.rows,{})):
            args = ("scoring_fusion","test","july","P2","X",self.pred,{},{"generation_s":1})
            path = record(*args)
            self.assertEqual(load_csv(path/"predictions.csv","X"),self.pred)
            with self.assertRaises(FileExistsError):
                record(*args)
            with self.assertRaisesRegex(ValueError,"Freeze"):
                score(path)
            (path/"predictions.csv").write_text("edited")
            with self.assertRaisesRegex(ValueError,"modified"):
                compare([path])


if __name__ == "__main__":
    unittest.main()
