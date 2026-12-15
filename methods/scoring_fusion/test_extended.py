import json
import unittest
from unittest.mock import patch
import zlib

from methods.scoring_fusion import transport
from methods.scoring_fusion.large import vector_inputs
from methods.scoring_fusion.train import PLANS
from methods.scoring_fusion.paired_worker import analyze


class Extended(unittest.TestCase):
    def test_isolated_differences(self):
        for a,b,field in [("S1","S2",1),("S1","S4",2),("S2","S3",0),("S1","S5",0),("S3","S5",1)]:
            self.assertEqual([i for i in range(3) if PLANS[a][i]!=PLANS[b][i]],[field])

    def test_aggregate(self):
        report=analyze(dict(counts=[1]*300,masks=[[1]+[0]*299,[0]*300],pairs=[[0,1]]))[0]
        self.assertEqual(report["wins"],1)
        self.assertEqual(report["leave_one_out"][0],0.)
        self.assertEqual(report["delta"],1/300)

    def test_features(self):
        rows={"secret_user":{"history":{"secret_asset":2},"candidates":["secret_asset"]}}
        data=vector_inputs(rows,{"secret_asset":{"assetName":"Acme","assetCategory":"Stock"}})
        self.assertNotIn("secret",json.dumps(data))
        self.assertEqual(data["profiles"],[[[0],[[0,2]]]])

    def test_remote_code(self):
        with patch.object(transport.Path,"is_socket",return_value=True),patch.object(transport.subprocess,"run") as call:
            call.return_value.stdout=b'{}'
            for mode in ("gpu","large","paired","metrics","fusion","selection","robust"):
                transport.remote(mode,{"probe":42})
                src,body=zlib.decompress(call.call_args.kwargs["input"]).splitlines()
                self.assertEqual(json.loads(body),{"probe":42})
                compile(json.loads(src),"<job>","exec")
