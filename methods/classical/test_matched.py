import unittest
from methods.classical.matched import features


class MatchedTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(cutoff="2021-05-01", history={"a":3}, recent_buys=[("2021-04-30","a")],
                        candidates=["a","b"], profile={})
        self.assets = {"a":{"assetName":"energy fund"}, "b":{"assetName":"tech fund"}}

    def test_only_prompt_fields(self):
        before = list(features(self.row,self.assets))
        self.row.update(events=[("2021-04-28","b","Sell")],user_id="x",labels=["b"])
        self.assertEqual(before,list(features(self.row,self.assets)))
        self.assertEqual(before[0][:6],[1,3,3,1,1,1])
        self.assertGreater(before[0][8],before[1][8])

    def test_cutoff(self):
        self.row["recent_buys"]=[("2021-05-01","a")]
        with self.assertRaises(ValueError):
            list(features(self.row,self.assets))
