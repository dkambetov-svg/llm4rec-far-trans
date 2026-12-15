"""Sequential, resumable May trials. Only a free CUDA device can start a job."""
import argparse
import time
from . import large,more,paired_more
from .fusion import ROOT
from .transport import remote


def status():
    return remote("status",dict(cache=(ROOT/"public_session.txt").read_text().strip()))


def sweep(queue,minutes):
    until=time.monotonic()+minutes*60
    failed=[]
    last=None
    while queue and time.monotonic()<until:
        state=status()
        eligible=[n for n in queue if n.startswith("S") or large.PLANS[n][0] in state["ready"]]
        if state!=last:
            print("status",state,flush=True)
            last=state
        if state["busy"] or not eligible:
            time.sleep(45)
            continue
        name=eligible[0]
        print("starting",name,flush=True)
        try:
            if name.startswith("S"):
                more.run(name)
            else:
                large.run(name)
            paired_more.main([name,"V0"] if name=="V" else [name])
            print("finished",name,flush=True)
        except Exception as e:
            if status()["busy"]:
                print("device in use, waiting before resume",flush=True)
                time.sleep(45)
                continue
            import traceback
            traceback.print_exc()
            failed.append(name)
        queue.remove(name)
    if failed or queue:
        raise RuntimeError(dict(failed=failed,remaining=queue))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("names",nargs="+",choices=["S3","S5",*large.PLANS])
    p.add_argument("--minutes",default=185,type=int)
    args=p.parse_args()
    sweep(args.names,args.minutes)
