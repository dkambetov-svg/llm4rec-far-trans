import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from methods.generative import generate, prompts
from methods.generative.replay import replay
from shared import runs
from shared.protocol import digest

POOL = [f"XS{i:010}" for i in range(1, 51)]
ASSETS = {i: dict(assetName=f"Fund number {i} with a fairly long descriptive name",
                  assetCategory="MTF", assetSubCategory="Equity", sector="Not_Available",
                  industry="") for i in POOL}


def row(uid="CUST-SECRET-42"):
    return dict(user_id=uid, cutoff="2021-05-01", candidates=list(POOL),
                profile=dict(customerType=dict(value="Mass", status="observed"),
                             riskLevel=dict(value="Predicted_Income", status="estimated"),
                             investmentCapacity=dict(value="Not_Available", status="missing")),
                history={POOL[3]: 1, POOL[7]: 4},
                recent_buys=[["2021-02-03", POOL[7]], ["2021-04-20", POOL[3]],
                             ["2021-04-20", POOL[7]]])


class FakeBackend:
    settings = dict(model="fake", dtype="none")

    def __init__(self, answers):
        self.answers = iter(answers)

    def __call__(self, prompt):
        return dict(response=next(self.answers), finish_reason="stop", input_tokens=len(prompt),
                    output_tokens=5, generation_s=0.5, peak_memory_gb=0.0)


class PromptTests(unittest.TestCase):
    def test_sections_order_and_no_id(self):
        text = prompts.build(row(), ASSETS)
        self.assertNotIn("CUST-SECRET-42", text)
        cand = text[text.index("CANDIDATES"):]
        positions = [cand.index(f"{i}. {isin} ") for i, isin in enumerate(POOL, 1)]
        self.assertEqual(positions, sorted(positions))
        self.assertLess(text.index("LONG-TERM HISTORY"), text.index("RECENT PURCHASES"))
        self.assertIn(f"- {POOL[7]} x4", text)
        self.assertIn(f"Most recent Buy event: 2021-04-20 {POOL[7]}", text)
        self.assertIn("estimated", text)
        self.assertIn("exactly 10 different ISIN", text)
        self.assertNotIn("Not_Available, ", text)

    def test_truncation_keeps_all_candidates(self):
        counts = iter([9000, 8000, 7000])
        entry = next(prompts.make({"u1": row("u1")}, ASSETS, lambda _: next(counts)))
        self.assertEqual(entry["truncation_level"], 2)
        for isin in POOL:
            self.assertIn(isin, entry["prompt"][entry["prompt"].index("CANDIDATES"):])
        self.assertEqual(entry["candidates_sha256"], digest(POOL))
        self.assertEqual(entry["prompt_sha256"], prompts.sha_text(entry["prompt"]))

    def test_rejects_unsorted_or_future_events(self):
        bad = row()
        bad["recent_buys"] = [["2021-05-01", POOL[0]]]
        with self.assertRaises(ValueError):
            prompts.build(bad, ASSETS)


class GenerateReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = {f"u{i}": row(f"u{i}") for i in range(3)}
        self.prompts = self.root / "p.jsonl"
        self.prompts.write_text("".join(json.dumps(e) + "\n"
                                        for e in prompts.make(self.rows, ASSETS)))

    def test_pilot_resume_and_replay(self):
        out = self.root / "journal.jsonl"
        answers = [json.dumps(POOL[:10][::-1]), '["%s","%s","XX"]' % (POOL[6], POOL[6]), "sorry"]
        first = generate.run(self.prompts, out, FakeBackend(answers[:1]), limit=1)
        self.assertFalse(first["complete"])
        summary = generate.run(self.prompts, out, FakeBackend(answers[1:]))
        self.assertTrue(summary["complete"])
        self.assertEqual(len(out.read_text().splitlines()), 3)
        meta = {"users_sha": digest(list(self.rows)), "pools": {"P2": digest(POOL)}}
        with patch.object(runs, "snapshot", return_value=(meta, self.rows, ASSETS)), \
                patch.object(runs, "OUT", self.root / "outputs"):
            hashes = replay("may", out)
        self.assertEqual(set(hashes), set("ABD"))

    def test_refuses_other_settings(self):
        out = self.root / "journal.jsonl"
        generate.run(self.prompts, out, FakeBackend(["[]"]), limit=1)
        other = FakeBackend(["[]"])
        other.settings = dict(model="fake", dtype="float16")
        with self.assertRaises(ValueError):
            generate.run(self.prompts, out, other)

    def test_error_is_not_logged(self):
        out = self.root / "journal.jsonl"

        class Broken(FakeBackend):
            def __call__(self, prompt):
                raise RuntimeError("CUDA error")
        with self.assertRaises(RuntimeError):
            generate.run(self.prompts, out, Broken([]))
        self.assertEqual(out.read_text(), "")


if __name__ == "__main__":
    unittest.main()
