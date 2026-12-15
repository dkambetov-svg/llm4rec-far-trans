"""Integration check with the generative branch on three synthetic responses only."""
from methods.scoring_fusion.orders import calculate
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from shared import runs
from shared.protocol import digest,sha
from . import fusion


def main():
    from methods.generative.replay import replay
    pool=[f"{i:02}" for i in range(1,51)]
    responses=[json.dumps(pool[:10][::-1]),'["07","07","XX","03"]','["07"']
    rows={str(i):{"candidates":pool} for i in range(3)}
    meta=dict(split="may",users_sha=digest(list(rows)),pools={"P2":digest([[u,pool] for u in rows])})
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        journal=root/"responses.jsonl"
        with journal.open("x") as f:
            for uid,text in enumerate(responses):
                print(json.dumps(dict(user_id=str(uid),response=text,generation_s=1,
                                      candidates_sha256=digest(pool))),file=f)
        snap=(meta,rows,{})
        with (patch.object(runs,"OUT",root),patch.object(fusion,"ROOT",root/"scoring_fusion"),
              patch.object(runs,"snapshot",return_value=snap),patch.object(fusion,"remote",side_effect=lambda mode,job:calculate(job)),patch.object(fusion,"frozen",return_value=snap)):
            replay("may",journal)
            b=root/"generative/may_B_v1"
            orders=b.parent/"artifacts/may_B_v1/order.json"
            order=runs.read(orders)
            if order["1"][:3]!=["07","03","01"] or order["2"]!=pool[:10]:
                raise ValueError("unexpected B")
            f=fusion.combine("F","may","test_F",b,signal_sha=sha(orders))
            lists=runs.load_csv(f/"predictions.csv","F")
            for u,ids in lists.items():
                if ids!=fusion.fuse(pool,order[u],"F")[:10]:
                    raise ValueError("handoff mismatch")
            if lists["2"]!=pool[:10] or len(lists)!=3:
                raise ValueError("fallback did not reproduce C")
    print("B to F verified on valid, recoverable and malformed synthetic responses")


if __name__=="__main__":
    main()
