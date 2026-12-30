"""Audit FC1/FC2 M-block boundaries against the independent physical TopK routes."""
import argparse
import csv
from pathlib import Path
import numpy as np

from routes import P,generate,physical_ids


def audit(logical):
    world,bs,k=logical.shape
    physical=physical_ids(logical)
    flat=physical.reshape(-1);totals=np.bincount(flat,minlength=world*P).reshape(world,P)
    assert totals.sum()==world*bs*k
    waves=bs>=448
    head=np.bincount(physical[:world//2].ravel(),minlength=world*P).reshape(world,P) if waves else totals
    summary=dict(rows=0,fc1_tiles=0,fc2_head_tiles=0,fc2_tail_tiles=0,cross_fc1_boundary=0,
                 fc1_flag_stores=0,activation_flag_stores=0)
    for rank in range(world):
        for e,n0 in enumerate(totals[rank]):
            n=int(n0);cut=int(head[rank,e]);visited=np.zeros(n,np.uint8)
            up=(n+255)//256;summary["fc1_tiles"]+=up;summary["fc1_flag_stores"]+=up*12
            for phase,(first,end,cores) in enumerate(((0,cut,28),(cut,n,8))):
                owners=min(16,cores)
                for lb in range(first,end,256):
                    m=min(256,end-lb);summary["fc2_tail_tiles" if phase else "fc2_head_tiles"]+=1
                    summary["cross_fc1_boundary"]+=int(lb//256!=(lb+m-1)//256)
                    shards=min(2*owners,(m+7)//8)
                    summary["activation_flag_stores"]+=shards
                    # Each active pair starts on exactly one of the first min(16,cores) columns,
                    # even when the assignment rotates at the expert/M boundary.
                    for lane in range(shards):
                        lo=lb+m*lane//shards;hi=lb+m*(lane+1)//shards
                        visited[lo:hi]+=1
                        if lo<hi:
                            required=set(range(lo//256,(hi-1)//256+1))
                            assert required==set(np.arange(lo,hi)//256) and max(required)<up
            assert np.all(visited==1)
            summary["rows"]+=n
    summary["peak_expert"]=int(totals.max())
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--routes",type=Path,help="optional directory with two field bs448-*/routes.npy files")
    p.add_argument("--out",type=Path,required=True);args=p.parse_args()
    results=[]
    for bs in (4,10,60,448,512):
        for load in ("balanced","p99"):
            ids=np.load(args.routes/f"bs448-{load}"/"routes.npy",allow_pickle=False) if bs==448 and args.routes else generate(64,bs,load)
            results.append(dict(bs=bs,load=load,**audit(ids)))
    with args.out.open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=results[0]);out.writeheader();out.writerows(results)
