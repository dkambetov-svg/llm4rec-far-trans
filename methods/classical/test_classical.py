"""Synthetic tests of the classical orders and of the input rules they rely on.

    python -m unittest discover -s methods/classical -p 'test_*.py'
"""
import csv
import json
import random
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from methods.classical import classical as c
from shared.prepare import candidates as build_pools
from shared.protocol import starter

T = "2021-05-01"
END = (date.fromisoformat(T) + timedelta(days=60)).isoformat()
POOL = [f"A{i:02}" for i in range(50)]


def scores(name, events):
    return c.METHODS[name](c.past_buys(events, T), T)


def top(name, events, pool=POOL):
    return c.rank(pool, scores(name, events))


def days_before(n):
    return (date.fromisoformat(T) - timedelta(days=n)).isoformat()


class Orders(unittest.TestCase):
    def test_hand_example(self):
        # A30 bought twice long ago, A20 once yesterday, A10 once 30 days ago.
        events = [("2021-01-01", "A30", "Buy"), ("2021-01-02", "A30", "Buy"),
                  ("2021-04-30", "A20", "Buy"), ("2021-04-01", "A10", "Buy")]
        self.assertEqual(top("last_buy", events)[:4], ["A20", "A10", "A30", "A00"])
        self.assertEqual(top("buy_count", events)[:4], ["A30", "A10", "A20", "A00"])
        self.assertEqual(top("decay30", events)[:4], ["A20", "A10", "A30", "A00"])
        self.assertEqual(scores("decay30", events)["A10"], 0.5)

    def test_decay_sums_repeats(self):
        # Three buys 30 days ago (1.5) beat one buy yesterday (below 1).
        events = [("2021-04-01", "A40", "Buy")] * 3 + [("2021-04-30", "A41", "Buy")]
        self.assertEqual(top("decay30", events)[:2], ["A40", "A41"])
        self.assertEqual(top("last_buy", events)[:2], ["A41", "A40"])

    def test_equal_scores_keep_pool_position(self):
        events = [("2021-04-10", i, "Buy") for i in ("A09", "A33", "A21")]
        pool = ["A33", "A09"] + [i for i in POOL if i not in ("A33", "A09")]
        for name in c.METHODS:
            self.assertEqual(top(name, events, pool)[:3], ["A33", "A09", "A21"])

    def test_no_buys_is_pool_order(self):
        for name in c.METHODS:
            self.assertEqual(top(name, []), POOL)
            self.assertEqual(top(name, [("2021-04-01", "A40", "Sell")]), POOL)

    def test_cutoff_day_and_later_are_ignored(self):
        past = [("2021-04-20", "A05", "Buy"), ("2021-04-02", "A07", "Buy")]
        future = [(T, "A44", "Buy"), (T + " 00:00:01", "A45", "Buy"),
                  ("2021-06-01", "A46", "Buy")]
        for name in c.METHODS:
            self.assertEqual(top(name, past + future), top(name, past))

    def test_all_fifty_kept_and_event_order_irrelevant(self):
        rng = random.Random(42)
        for _ in range(50):
            events = [(days_before(rng.randint(1, 400)), f"A{rng.randrange(60):02}",
                       rng.choice(["Buy", "Sell"])) for _ in range(rng.randrange(40))]
            pool = rng.sample(POOL, 50)
            shuffled = rng.sample(events, len(events))
            for name in c.METHODS:
                order = top(name, events, pool)
                self.assertEqual(sorted(order), POOL)
                self.assertEqual(order, top(name, shuffled, pool))

    def test_bought_outside_pool_is_not_added(self):
        for name in c.METHODS:
            self.assertEqual(top(name, [("2021-04-30", "ZZ", "Buy")]), POOL)

    def test_repeated_candidates_rejected(self):
        with self.assertRaises(ValueError):
            c.rank(["A00", "A00"], {})

    def test_decay_duplicates_p2(self):
        # P2 is built from the same score, so decay30 is not a new method.
        rng = random.Random(7)
        for _ in range(30):
            buys = sorted((days_before(rng.randint(1, 300)), f"A{rng.randrange(60):02}")
                          for _ in range(rng.randrange(60)))
            pool = build_pools(POOL, buys, T)["P2"]
            order = top("decay30", [(d, i, "Buy") for d, i in buys], pool)
            self.assertEqual(order[:20], pool[:20])

    def test_main_records_top10_and_full_order(self):
        rows = {"u": dict(candidates=POOL, cutoff=T, events=[["2021-04-30", "A49", "Buy"]])}
        calls = []
        with tempfile.TemporaryDirectory() as d, patch.object(c, "OUT", Path(d)), \
                patch.object(c, "snapshot", return_value=({"pools": {"P2": "x"}}, rows, {})), \
                patch.object(c, "record", side_effect=lambda *a: calls.append(a)), \
                patch("builtins.print"):
            c.main()
            for args in calls:
                path = Path(d) / "classical" / "artifacts" / args[1] / "order.json"
                full = json.loads(path.read_text(encoding="utf8"))
                self.assertNotIn(b"\r", path.read_bytes())
                self.assertEqual(full["u"][0], "A49")
                self.assertEqual(sorted(full["u"]), POOL)
                self.assertEqual(full["u"][:10], args[5]["u"])
                self.assertEqual(args[6]["order_sha256"], c.sha(path))
        self.assertEqual([a[1] for a in calls],
                         ["may_last_buy_v1", "may_buy_count_v1", "may_decay30_v1"])


class InputRules(unittest.TestCase):
    """The starter rules on small CSVs: what becomes history, a target, or nothing."""

    def write(self, root, extra):
        def table(name, header, data):
            with (root / name).open("w", encoding="utf8", newline="") as f:
                csv.writer(f).writerows([header, *data])
        assets = POOL + ["FUTUREPRICE", "FUTUREMETA"]
        table("asset_information.csv",
              ["ISIN", "assetName", "assetCategory", "assetSubCategory", "sector", "industry",
               "marketID", "timestamp"],
              [[i, i, "Stock", f"S{n % 5}", f"X{n % 3}", "", "M",
                T if i == "FUTUREMETA" else "2020-01-01"] for n, i in enumerate(assets)])
        table("close_prices.csv", ["ISIN", "timestamp", "closePrice"],
              [[i, T if i == "FUTUREPRICE" else "2020-01-01", "1"] for i in assets])
        table("customer_information.csv",
              ["customerID", "customerType", "riskLevel", "investmentCapacity", "timestamp"],
              [["u", "Mass", "Balanced", "", "2020-01-01"]])
        before = days_before(1)
        last = (date.fromisoformat(END) - timedelta(days=1)).isoformat()
        buys = [("A01", 1, before), ("A01", 1, before),        # exact duplicate row
                ("A01", 2, "2021-03-01"),                      # genuine repeat
                ("A02", -3, before),                           # reconstructed position
                ("FUTUREPRICE", 4, before), ("FUTUREMETA", 5, before),
                ("A03", 6, T), ("A04", 7, last), ("A05", 8, END),
                ("A01", 9, T), ("FUTUREPRICE", 10, T)]
        table("transactions.csv",
              ["customerID", "ISIN", "transactionID", "transactionType", "timestamp"],
              [["u", i, n, "Buy", d] for i, n, d in buys]
              + [["u", "A06", 11, "Sell", T]] + list(extra))

    def inputs(self, extra=()):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.write(root, extra)
            assets, _, history, truth, _, excluded = starter.load_data(root, T, 60)
            events = starter.scan_recent_events(root, T, assets)
        return assets, history, truth, events, excluded

    def test_history_targets_and_borders(self):
        assets, history, truth, events, excluded = self.inputs()
        self.assertEqual(set(assets), set(POOL))
        self.assertEqual(dict(history["u"]), {"A01": 2})
        # Day t counts as a target, day t+60 does not. A repeat is a valid target.
        self.assertEqual(truth["u"], {"A01", "A03", "A04"})
        self.assertEqual(excluded["exact_duplicate_rows"], 1)
        self.assertEqual(excluded["reconstructed_initial_position_rows"], 1)
        self.assertEqual(c.buy_count(c.past_buys(events["u"], T), T), history["u"])

    def test_future_rows_do_not_change_inputs(self):
        base = self.inputs()
        changed = self.inputs([["u", "A30", 50, "Buy", "2021-05-02"],
                               ["u", "A31", 51, "Buy", END]])
        for part in (0, 1, 3):  # assets, history, events
            self.assertEqual(base[part], changed[part])
        self.assertEqual(changed[2]["u"] - base[2]["u"], {"A30"})


if __name__ == "__main__":
    unittest.main()
