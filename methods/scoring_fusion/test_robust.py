import unittest
from methods.scoring_fusion.robust_worker import calculate


class Robustness(unittest.TestCase):
    def test_vote_excludes_rows_and_breaks_ties_by_original_rank(self):
        base=list(range(50))
        a=[1,2,0]+base[3:]
        b=[2,0,1]+base[3:]
        data=[dict(orders=[base,a,b,base[::-1]],hits=[0],count=1),
              dict(orders=[base]*4,hits=[],count=0)]
        result=calculate(data)
        self.assertEqual(result["mean_rank"],result["base"])
        self.assertEqual(result["base"]["ndcg"],.5)
        self.assertEqual(result["rows43"]["ndcg"],0.)
        self.assertEqual(result["rows43"]["overlap"],5.)
        self.assertEqual(result["rows43"]["losses"],1)
        data[0]["orders"][1]=[0]*50
        with self.assertRaises(ValueError):
            calculate(data)
