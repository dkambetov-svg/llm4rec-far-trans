import unittest
from unittest.mock import patch
from methods.scoring_fusion.features import project, validate_body
from methods.scoring_fusion.fusion import fuse
from methods.scoring_fusion.score import rank
from methods.scoring_fusion.worker import prompt,label_ids


class Scoring(unittest.TestCase):
    def setUp(self):
        self.p = [f"SEC{i:03}" for i in range(50)]
        self.assets = {a:dict(assetCategory="Stock",assetName="Company",timestamp="2021-01-01")
                       for a in self.p}
        self.row = dict(candidates=self.p,user_id="private-id",cutoff="2021-05-01",
                        events=[["2021-04-29",self.p[2],"Buy"]],history={self.p[2]:1})

    def test_invariance(self):
        a,b = project(self.row,self.assets)
        c,d = project(self.row,self.assets,"labels")
        e,f = project(self.row,self.assets,"rows")
        self.assertNotEqual(b,d)
        self.assertEqual(b,f)
        self.assertEqual(sorted(a["table"]),sorted(e["table"]))
        self.assertNotEqual(a["table"],e["table"])
        for x,y in ((a,b),(c,d),(e,f)):
            self.assertEqual(y[x["recent"][0][1]],self.p[2])
            self.assertEqual(x["recent"][0][0],2)
            for i,pos,*_ in x["table"]:
                self.assertEqual(y[i],self.p[pos-1])
            self.assertNotIn("SEC",prompt(x,22,15))
            self.assertNotIn("private-id",str(x))
            self.assertEqual(rank(self.p,y,[self.p.index(i) for i in y]),self.p[::-1])

    def test_reject(self):
        body,_ = project(self.row,self.assets)
        with self.assertRaises(ValueError):
            validate_body(dict(body,user_id="leak"))
        self.row["events"][0][0] = self.row["cutoff"]
        with self.assertRaises(ValueError):
            project(self.row,self.assets)

    def test_rank(self):
        self.assertEqual(rank(self.p,self.p[::-1],[0.0]*50),self.p)
        self.assertEqual(rank(self.p,self.p,None),self.p)
        with self.assertRaises(ValueError):
            rank(self.p,self.p,[float("nan")]*50)

    def test_fusion(self):
        p = self.p
        self.assertEqual(fuse(p,p,"H"),p)
        self.assertEqual(fuse(p,p[:10],"F"),p)
        self.assertEqual(fuse(p,p[::-1],"H",True),p)
        for kind,n in (("H",50),("F",10)):
            sig = p[::-1][:n]
            def score(a):
                return 0.75/(11+p.index(a))+(0.25/(11+sig.index(a)) if a in sig else 0)
            self.assertEqual(fuse(p,sig,kind),sorted(p,key=lambda a:-score(a)))
            for bad in [sig[:-1],sig[:-1]+["x"],sig[:-1]+sig[:1]]:
                with self.assertRaises(ValueError):
                    fuse(p,bad,kind)

    def test_boundary(self):
        class Tokenizer:
            all_special_ids=[]
            def encode(self,text,**kwargs):
                return [1]
            def __call__(self,texts,**kwargs):
                return {"input_ids":[[1,2]]*50}
        with self.assertRaises(ValueError):
            label_ids(Tokenizer(),"test",[1])
