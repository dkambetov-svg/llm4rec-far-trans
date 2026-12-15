"""Synthetic tests of the L features, grouping, training and loading."""
import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from methods.classical import features as f
from methods.classical.paired import summary
from shared.protocol import starter

try:
    import numpy as np
    from methods.classical import predict, train
except ImportError:
    train = None

T = "2021-05-01"
POOL = [f"A{i:02}" for i in range(50)]
ASSETS = {i: dict(ISIN=i, assetCategory="Bond" if n % 2 else "Stock", assetSubCategory=f"S{n % 5}",
                  sector="", industry="", marketID="M") for n, i in enumerate(POOL + ["ZZ"])}
TOKENS = {i: starter.tokens(a) for i, a in ASSETS.items()}
EVENTS = [["2021-04-01", "A00", "Buy"], ["2021-04-11", "A00", "Buy"], ["2021-04-11", "A00", "Buy"],
          ["2021-04-26", "A00", "Buy"], ["2021-01-01", "A01", "Buy"], ["2021-04-28", "A01", "Sell"],
          ["2021-04-30", "A02", "Sell"], ["2021-04-26", "ZZ", "Buy"]]


def user(events=EVENTS, pool=POOL):
    return dict(candidates=pool, cutoff=T, events=events)


def table(row, b30=None, b90=None):
    zero = f.Counter()
    out = f.user_rows(row, ASSETS, TOKENS, b30 or zero, b90 or zero)
    return {i: dict(zip(f.FEATURES, r)) for i, r in zip(row["candidates"], out)}


def same(a, b):
    return all(x == y or (math.isnan(x) and math.isnan(y))
               for r, s in zip(a, b) for x, y in zip(r, s))


class Features(unittest.TestCase):
    def test_hand_values(self):
        t = table(user())
        a = t["A00"]
        self.assertEqual((a["days_since_buy"], a["buys_30"], a["buys_all"]), (5, 4, 4))
        self.assertEqual((a["buy_days_30"], a["buy_days_all"]), (3, 3))
        self.assertEqual((a["median_gap"], a["recency_to_gap"]), (12.5, 0.4))  # gaps 15 and 10
        self.assertAlmostEqual(a["decay30"], 2**(-30/30) + 2 * 2**(-20/30) + 2**(-5/30))
        self.assertAlmostEqual(a["asset_share"], 4 / 6)
        self.assertEqual((a["is_last_bought"], a["never_bought"], a["never_sold"]), (1, 0, 1))
        b = t["A01"]
        self.assertEqual((b["days_since_buy"], b["buy_date_rank"], b["buys_90"]), (120, 2, 0))
        self.assertEqual((b["days_since_sell"], b["sell_date_rank"], b["never_sold"]), (3, 2, 0))
        self.assertTrue(math.isnan(b["median_gap"]))
        self.assertEqual((t["A02"]["never_bought"], t["A02"]["sell_date_rank"]), (1, 1))
        self.assertTrue(math.isnan(t["A02"]["days_since_buy"]))
        # A00 and ZZ are Stock (even index), A01 is Bond.
        self.assertAlmostEqual(t["A04"]["category_share"], 5 / 6)
        self.assertEqual([t[i]["p2_rank"] for i in ("A00", "A49")], [1, 50])

    def test_cbf_equals_starter(self):
        history = {"A00": 4, "A01": 1, "ZZ": 1}
        full = starter.content_scores(history, TOKENS)
        for isin, row in table(user()).items():
            self.assertAlmostEqual(row["cbf"], full[isin], places=12)

    def test_cutoff_day_rejected(self):
        with self.assertRaises(ValueError):
            table(user(EVENTS + [[T, "A03", "Buy"]]))

    def test_buyers_are_distinct_and_windowed(self):
        events = {"u": [["2021-04-30", "A", "Buy"], ["2021-04-29", "A", "Buy"]],
                  "v": [["2021-03-01", "A", "Buy"], ["2021-04-30", "B", "Sell"]]}
        self.assertEqual(f.recent_buyers(events, T, 30), {"A": 1})
        self.assertEqual(f.recent_buyers(events, T, 90), {"A": 2})

    def test_event_order_and_extra_fields_do_not_matter(self):
        row = user(random.Random(1).sample(EVENTS, len(EVENTS)))
        row.update(user_id="secret", labels=["A00"], split="may")
        z = f.Counter()
        self.assertTrue(same(f.user_rows(user(), ASSETS, TOKENS, z, z),
                             f.user_rows(row, ASSETS, TOKENS, z, z)))

    def test_no_identity_or_label_features(self):
        self.assertEqual(len(set(f.FEATURES)), len(f.FEATURES))
        self.assertFalse([n for n in f.FEATURES if "user" in n or "label" in n or "split" in n])

    def test_groups_have_fifty(self):
        rows = {"u": user(), "v": user([["2021-04-01", "A07", "Buy"]])}
        with patch.object(f.starter, "scan_recent_events", return_value={"u": EVENTS}):
            x = f.matrix({"cutoff": T}, rows, ASSETS)
            self.assertEqual(len(x), 100)
            self.assertEqual([r[-1] for r in x], [*range(1, 51)] * 2)
            for broken in (dict(rows["v"], cutoff="2021-03-02"), dict(rows["v"], candidates=POOL[:49])):
                with self.assertRaises(ValueError):
                    f.matrix({"cutoff": T}, dict(rows, v=broken), ASSETS)

    def test_paired_summary(self):
        s = summary([0.5, 0, 0, -0.1], 200)
        self.assertAlmostEqual(s["delta"], 0.1)
        self.assertEqual(s["nonzero"], 2)
        self.assertAlmostEqual(s["delta_without_most_influential"], -0.1 / 3)


@unittest.skipIf(train is None, "lightgbm is not installed")
class Model(unittest.TestCase):
    def data(self, groups=60):
        rng = random.Random(3)
        rows, labels = {}, {}
        for n in range(groups):
            isin = rng.choice(POOL)
            rows[f"u{n}"] = user([["2021-04-20", isin, "Buy"], ["2020-04-20", "A03", "Buy"]],
                                 rng.sample(POOL, 50))
            labels[f"u{n}"] = [isin]
        with patch.object(f.starter, "scan_recent_events", return_value={}):
            x = np.array(f.matrix({"cutoff": T}, rows, ASSETS))
        return rows, labels, x

    def test_labels_follow_rows_and_filter(self):
        rows = {"hit": user(), "empty": user(), "outside": user(), "all": user()}
        y, ok = train.join_labels(rows, dict(hit=["A02", "ZZ"], empty=[], outside=["ZZ"], all=POOL))
        self.assertEqual(ok, [True, False, False, False])
        self.assertEqual([n for n, v in enumerate(y[0]) if v], [2])

    def test_learns_reloads_and_repeats(self):
        rows, labels, x = self.data()
        y = np.array(sum(train.join_labels(rows, labels)[0], []))
        a, b = (train.fit(x, y, [50] * len(rows)) for _ in range(2))
        self.assertEqual(a.model_to_string(), b.model_to_string())
        clean = predict.lgb.Booster(model_str=a.model_to_string())
        full = predict.orders(rows, clean.predict(x))
        self.assertEqual(full, predict.orders(rows, a.predict(x)))
        self.assertTrue(all(full[u][0] == labels[u][0] for u in rows))
        self.assertTrue(all(sorted(v) == POOL for v in full.values()))

    def test_wrong_groups_rejected(self):
        rows, labels, x = self.data(4)
        y = np.array(sum(train.join_labels(rows, labels)[0], []))
        for groups in ([100, 100], [50] * 3):
            with self.assertRaises(ValueError):
                train.fit(x, y, groups)

    def test_ties_and_bad_scores(self):
        rows = {"u": user(pool=POOL[::-1])}
        self.assertEqual(predict.orders(rows, np.zeros(50))["u"], POOL[::-1])
        with self.assertRaises(ValueError):
            predict.orders(rows, np.full(50, np.nan))

    def test_only_history_splits_allowed(self):
        for split in ("may", "july", "official"):
            with self.assertRaises(ValueError):
                train.main("x", [split])

    def test_no_prediction_for_trained_date(self):
        info = dict(splits=dict(train5=dict(cutoff=T)))
        with patch.object(predict, "load", return_value=(None, info)), \
                patch.object(predict, "snapshot", return_value=({"cutoff": T}, {}, {})), \
                self.assertRaisesRegex(ValueError, "trained"):
            predict.main("x", "may", "x")

    def test_tampered_model_rejected(self):
        with tempfile.TemporaryDirectory() as d, patch.object(predict, "OUT", Path(d)):
            folder = Path(d) / "classical" / "artifacts" / "m"
            folder.mkdir(parents=True)
            (folder / "model.txt").write_text("edited")
            (folder / "train.json").write_text(json.dumps(dict(model_sha256="0")))
            with self.assertRaisesRegex(ValueError, "changed"):
                predict.load("m")


if __name__ == "__main__":
    unittest.main()
