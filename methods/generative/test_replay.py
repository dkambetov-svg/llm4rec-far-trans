import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from methods.generative.replay import replay
from shared import runs
from shared.protocol import digest


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pool = [f"{i:02}" for i in range(1, 51)]
        responses = [json.dumps(self.pool[:10][::-1]), '["07","07","XX","03"]', '["07"']
        self.entries = [dict(user_id=str(i), response=r, generation_s=1,
                             candidates_sha256=digest(self.pool)) for i, r in enumerate(responses)]
        rows = {e["user_id"]: {"candidates": self.pool} for e in self.entries}
        meta = {"users_sha": digest(list(rows)), "pools": {"P2": digest(self.pool)}}
        mock = patch.object(runs, "snapshot", return_value=(meta, rows, {}))
        mock.start()
        self.addCleanup(mock.stop)

    def run_replay(self, output="first"):
        journal = self.root / "responses.jsonl"
        journal.write_text("".join(json.dumps(e) + "\n" for e in self.entries))
        with patch.object(runs, "OUT", self.root/output):
            return replay("may", journal)

    def test_two_independent_exports(self):
        hashes = self.run_replay()
        self.assertEqual(hashes, self.run_replay("second"))
        self.assertEqual(hashes, self.run_replay())
        root = self.root/"first"/"generative"
        for policy, prefix in zip("ABD", (["01","02"], ["07","03"], ["03","07"])):
            folder = root/f"may_{policy}_v1"
            orders = runs.load_csv(folder/"predictions.csv", policy)
            self.assertEqual(orders["0"], self.pool[:10][::-1])
            self.assertEqual(orders["1"][:2], prefix)
            self.assertEqual(orders["2"], self.pool[:10])
            cfg = runs.read(folder/"config.json")
            self.assertTrue(cfg["diagnostics"]["2"]["fallback"])
            self.assertEqual(cfg["journal_sha256"], runs.sha(self.root/"responses.jsonl"))
            if policy == "B":
                self.assertEqual(orders, runs.read(root/"artifacts/may_B_v1/order.json"))

    def test_equal_to_c_without_fallback(self):
        self.entries[1]["response"] = '["01","01"]'
        self.run_replay()
        d = runs.read(self.root/"first/generative/may_B_v1/config.json")["diagnostics"]["1"]
        self.assertEqual((d["retained"], d["added"], d["equals_C"], d["fallback"]),
                         (1, 9, True, False))

    def test_invalid_journal_before_writes(self):
        original = self.entries
        for entries in (original[:-1], original + original[:1],
                        [dict(original[0], candidates_sha256=digest(self.pool[::-1]))] + original[1:],
                        [dict(original[0], error="CUDA OOM")] + original[1:]):
            with self.subTest(entries=entries):
                self.entries = entries
                with self.assertRaises(ValueError):
                    self.run_replay()
                self.assertFalse((self.root/"first").exists())
