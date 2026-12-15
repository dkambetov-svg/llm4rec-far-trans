from methods.scoring_fusion.orders import calculate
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


class Integration(unittest.TestCase):
    def test_missing_socket(self):
        from methods.scoring_fusion import transport
        with patch.object(transport.Path,"is_socket",return_value=False), patch.object(transport.subprocess,"run") as call:
            with self.assertRaises(ConnectionError):
                transport.run_gpu([])
            call.assert_not_called()

    def test_workers(self):
        from methods.scoring_fusion.worker import position_order
        from methods.scoring_fusion.metrics_worker import calculate as metric
        body={"table":[[49-i,i+1] for i in reversed(range(50))]}
        for vec in (None,[1.]*50):
            self.assertEqual(position_order(body,vec),list(reversed(range(50))))
        self.assertEqual(position_order(body,list(range(50,0,-1))),list(range(50)))
        self.assertEqual(metric([(0,[False]*10),(1,[True]+[False]*9)]),.5)

    def test_isolated_transport(self):
        import json
        from methods.scoring_fusion import transport
        body = {"table":[[i,i+1,"Bond","test",0,-1] for i in range(50)],"recent":[]}
        with patch.object(transport.Path,"is_socket",return_value=True), patch.object(transport.subprocess,"run") as call:
            call.return_value.stdout = b'{}'
            transport.run_gpu([body])
            cmd = call.call_args.args[0]
            self.assertEqual(cmd[0],"ssh")
            self.assertIn("ProxyCommand=false",cmd)
            self.assertIn("IdentityAgent=none",cmd)
            self.assertIn("HF_HUB_OFFLINE=1",cmd[-1])
            self.assertEqual(call.call_args.kwargs["env"],{"PATH":"/usr/bin:/bin"})
            import zlib
            code,job=zlib.decompress(call.call_args.kwargs["input"]).splitlines()
            compile(json.loads(code),"<worker>","exec")
            self.assertEqual(json.loads(job),{"data":[body],"phase":"base"})
            call.reset_mock()
            for extra in ("user_id","raw","env","profile","labels"):
                with self.assertRaises(ValueError):
                    transport.run_gpu([{**body,extra:"unexpected"}])
            call.assert_not_called()

    def test_fusion_and_handoff(self):
        from pathlib import Path
        import tempfile
        from shared import runs
        from shared.protocol import save,sha
        from methods.scoring_fusion import fusion
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            pool=[str(i) for i in range(50)]
            meta=dict(users_sha="cohort",pools={"P2":"ordered"},split="may")
            rows={u:{"candidates":pool} for u in ["a","b"]}
            def make(role,method,orders,fail=None):
                path=root/role/"artifacts"/method/"order.json"
                save(path,orders)
                return runs.record(role,method,"may","P2",method,{u:r[:10] for u,r in orders.items()},
                                   {"order_sha256":sha(path)},{"generation_s":1.0},fail)
            with patch.object(runs,"OUT",root),patch.object(fusion,"ROOT",root/"scoring_fusion"), \
                    patch.object(runs,"snapshot",return_value=(meta,rows,{})), \
                    patch.object(fusion,"remote",side_effect=lambda mode,job:calculate(job)),patch.object(fusion,"frozen",return_value=(meta,rows,{})):
                k=make("classical","L",{u:pool[::-1] for u in rows})
                x=make("scoring_fusion","S0",{u:pool for u in rows},{"b":"nonfinite"})
                b=make("generative","B",{u:pool[:10] for u in rows})
                h=fusion.combine("H","may","testH",x,k)
                f=fusion.combine("F","may","testF",b)
                self.assertEqual(runs.load_csv(h/"predictions.csv","H")["b"],pool[::-1][:10])
                self.assertEqual(runs.load_csv(f/"predictions.csv","F")["a"],pool[:10])
                with self.assertRaises(ValueError):
                    fusion.combine("F","may","kInvalid",b,k)
                with self.assertRaises(ValueError):
                    fusion.source(k,{**meta,"users_sha":"other"},rows,"H")
                with self.assertRaises(ValueError):
                    fusion.source(x,meta,rows,"H","0"*64)
                (root/"generative/artifacts/B/order.json").write_text("{}")
                with self.assertRaises(ValueError):
                    fusion.combine("F","may","tampered",b)

    def test_independent_metric(self):
        from methods.scoring_fusion.audit import ndcg
        self.assertAlmostEqual(ndcg(["x","a"],["a","z"]), 0.38685280723454163)
        self.assertEqual(ndcg(["x"],[]),0)
