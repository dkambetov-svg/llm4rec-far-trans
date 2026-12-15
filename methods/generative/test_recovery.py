import json
import math
import unittest

from methods.generative.recovery import recover


POOL = [f"{i:02}" for i in range(1, 51)]
C = POOL[:10]


class RecoveryTests(unittest.TestCase):
    def check(self, raw, a, b, d, repaired=False, valid=False):
        result = recover(raw, POOL)
        for policy, expected in zip("ABD", (a, b, d)):
            self.assertEqual(result[policy], expected)
        self.assertEqual(set(result["B"]), set(result["D"]))
        self.assertEqual(len(set(result["B"])), 10)
        self.assertEqual(result["valid"], valid)
        self.assertEqual(result["syntax_repaired"], repaired)
        self.assertEqual(result, recover(raw, POOL))
        return result

    def test_target_07(self):
        tail = [x for x in C if x not in ("03", "07")]
        result = self.check('["07","07","XX","03"]', C, ["07","03"] + tail, ["03","07"] + tail)
        for policy, expected in zip("ABD", (1/3, 1, 1/math.log2(3))):
            self.assertAlmostEqual(1/math.log2(result[policy].index("07") + 2), expected)

    def test_full_fallback(self):
        for raw in ('[]', '{"ids":["07"]}', '[7,3]', '["XX"]', '["07"', 'buy 07 then 03'):
            with self.subTest(raw=raw):
                self.check(raw, C, C, C)

    def test_first_ten_before_sort(self):
        first = POOL[1:11]
        self.check(json.dumps(POOL[:11][::-1]), C, first[::-1], first)

    def test_valid_permutation(self):
        ranking = POOL[20:30][::-1]
        self.check(json.dumps(ranking), ranking, ranking, ranking, valid=True)

    def test_wrappers(self):
        ranking = C[::-1]
        for wrapper in ("```json\n{}\n```", "result: {}."):
            with self.subTest(wrapper=wrapper):
                self.check(wrapper.format(json.dumps(ranking)), ranking, ranking, ranking, True, True)

    def test_recovery_equal_to_c(self):
        result = self.check('["01","01",2,"XX"]', C, C, C)
        self.assertEqual(result["retained"], 1)
